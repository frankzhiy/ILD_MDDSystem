#!/usr/bin/env python3
"""Batch import ILD guideline PDFs and metadata from Excel into RAGFlow."""

from __future__ import annotations

import argparse
import json
import os
import time
import urllib.error
import urllib.parse
import urllib.request
import uuid
import zipfile
import xml.etree.ElementTree as ET
from pathlib import Path

MAIN_NS = "http://schemas.openxmlformats.org/spreadsheetml/2006/main"
NS = {"m": MAIN_NS}


def load_manifest(xlsx_path: Path) -> list[tuple[str, dict]]:
    """Read (pdf_filename, metadata_dict) rows from Sheet 1 of the workbook."""
    with zipfile.ZipFile(xlsx_path, "r") as z:
        shared_strings: list[str] = []
        if "xl/sharedStrings.xml" in z.namelist():
            ss_root = ET.fromstring(z.read("xl/sharedStrings.xml"))
            shared_strings = [
                "".join(t.text or "" for t in si.findall(".//m:t", NS))
                for si in ss_root.findall("m:si", NS)
            ]

        s1_root = ET.fromstring(z.read("xl/worksheets/sheet1.xml"))

    def read_cell(c: ET.Element) -> str:
        t = c.attrib.get("t", "")
        if t == "s":
            v = c.find("m:v", NS)
            return shared_strings[int(v.text)] if v is not None and v.text is not None else ""
        if t == "inlineStr":
            return "".join(x.text or "" for x in c.findall(".//m:t", NS))
        v = c.find("m:v", NS)
        return v.text if v is not None and v.text is not None else ""

    headers: dict[str, str] = {}
    records: list[tuple[str, dict]] = []

    for row in s1_root.findall(".//m:sheetData/m:row", NS):
        rnum = int(row.attrib["r"])
        vals = {
            "".join(ch for ch in c.attrib["r"] if ch.isalpha()): read_cell(c).strip()
            for c in row.findall("m:c", NS)
        }
        if rnum == 4:
            headers = vals
            continue
        if rnum < 5 or not vals:
            continue

        col_by_name = {v: k for k, v in headers.items()}
        filename = vals[col_by_name["本地PDF文件名"]]
        meta_json = vals[col_by_name["ragflow_metadata_json"]]
        records.append((filename, json.loads(meta_json)))

    return records


class RagFlowClient:
    def __init__(self, base_url: str, api_key: str) -> None:
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key

    def _request(
        self,
        method: str,
        path: str,
        body: bytes | None = None,
        content_type: str | None = None,
    ) -> dict:
        url = f"{self.base_url}{path}"
        headers = {"Authorization": f"Bearer {self.api_key}"}
        if content_type:
            headers["Content-Type"] = content_type
        req = urllib.request.Request(url, data=body, headers=headers, method=method)
        try:
            with urllib.request.urlopen(req, timeout=120) as resp:
                data = json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as e:
            detail = e.read().decode("utf-8", errors="replace")
            raise RuntimeError(f"HTTP {e.code} {method} {path}: {detail}") from e
        if data.get("code") != 0:
            raise RuntimeError(f"RAGFlow API error on {method} {path}: {data}")
        return data

    def list_documents(self, dataset_id: str) -> dict[str, dict]:
        docs: dict[str, dict] = {}
        page = 1
        while True:
            resp = self._request(
                "GET",
                f"/api/v1/datasets/{dataset_id}/documents?page={page}&page_size=100",
            )
            batch = resp.get("data", {}).get("docs", [])
            for d in batch:
                docs[d["name"]] = d
            if len(batch) < 100:
                break
            page += 1
        return docs

    def upload_document(self, dataset_id: str, file_path: Path) -> dict:
        boundary = f"----RagFlowBoundary{uuid.uuid4().hex}"
        file_bytes = file_path.read_bytes()
        escaped_name = file_path.name.replace('"', '\\"')
        parts = [
            f"--{boundary}\r\n".encode("utf-8"),
            f'Content-Disposition: form-data; name="file"; filename="{escaped_name}"\r\n'.encode("utf-8"),
            b"Content-Type: application/pdf\r\n\r\n",
            file_bytes,
            f"\r\n--{boundary}--\r\n".encode("utf-8"),
        ]
        body = b"".join(parts)
        resp = self._request(
            "POST",
            f"/api/v1/datasets/{dataset_id}/documents",
            body=body,
            content_type=f"multipart/form-data; boundary={boundary}",
        )
        uploaded = resp.get("data", [])
        if not uploaded:
            raise RuntimeError(f"Upload returned empty data for {file_path.name}: {resp}")
        return uploaded[0]

    def update_metadata(
        self, dataset_id: str, document_id: str, name: str, meta_fields: dict
    ) -> None:
        payload = json.dumps(
            {"name": name, "meta_fields": meta_fields}, ensure_ascii=False
        ).encode("utf-8")
        self._request(
            "PATCH",
            f"/api/v1/datasets/{dataset_id}/documents/{document_id}",
            body=payload,
            content_type="application/json",
        )

    def parse_documents(self, dataset_id: str, document_ids: list[str]) -> None:
        payload = json.dumps({"document_ids": document_ids}).encode("utf-8")
        self._request(
            "POST",
            f"/api/v1/datasets/{dataset_id}/chunks",
            body=payload,
            content_type="application/json",
        )


def main() -> None:
    parser = argparse.ArgumentParser(description="Import ILD guidelines into RAGFlow.")
    parser.add_argument("--base-url", default="http://localhost:8090")
    parser.add_argument("--dataset-id", default="f596fa2059024ff1a392cc1a6edc6c4b")
    parser.add_argument(
        "--xlsx",
        default="/Users/bme_dtx/Desktop/建库指南/ILD辅助决策_文献元数据与入库清单.xlsx",
    )
    parser.add_argument("--pdf-dir", default="/Users/bme_dtx/Desktop/建库指南")
    parser.add_argument("--only", help="Only process PDFs starting with this prefix, e.g. 001")
    parser.add_argument("--batch-size", type=int, default=5, help="Docs per parse batch")
    parser.add_argument("--no-parse", action="store_true", help="Skip triggering parsing")
    args = parser.parse_args()

    api_key = os.environ.get("RAGFLOW_API_KEY", "").strip()
    if not api_key:
        raise SystemExit("Error: RAGFLOW_API_KEY environment variable is required.")

    records = load_manifest(Path(args.xlsx))
    if args.only:
        records = [(fn, m) for fn, m in records if fn.startswith(args.only)]
        if not records:
            raise SystemExit(f"No records matched --only {args.only}")

    client = RagFlowClient(args.base_url, api_key)
    existing = client.list_documents(args.dataset_id)
    print(f"Found {len(existing)} existing document(s) in dataset {args.dataset_id}.")

    pdf_dir = Path(args.pdf_dir)
    to_parse: list[tuple[str, str]] = []

    for fn, meta in records:
        pdf_path = pdf_dir / fn
        if not pdf_path.exists():
            raise FileNotFoundError(f"Missing PDF: {pdf_path}")

        if fn in existing:
            doc = existing[fn]
            doc_id = doc["id"]
            print(f"[EXISTS] {fn} (id={doc_id}, run={doc.get('run')}, chunks={doc.get('chunk_count')})")
        else:
            doc = client.upload_document(args.dataset_id, pdf_path)
            doc_id = doc["id"]
            print(f"[UPLOADED] {fn} (id={doc_id})")

        client.update_metadata(args.dataset_id, doc_id, fn, meta)
        print(f"  -> metadata updated ({len(meta)} fields)")

        progress = float(doc.get("progress") or 0)
        chunks = int(doc.get("chunk_count") or 0)
        if not args.no_parse and chunks == 0 and progress <= 0 and doc.get("run") not in ("DONE", "RUNNING"):
            to_parse.append((doc_id, fn))

    if to_parse:
        print(f"\nTriggering parse for {len(to_parse)} document(s) in batches of {args.batch_size}...")
        for i in range(0, len(to_parse), args.batch_size):
            batch = to_parse[i : i + args.batch_size]
            ids = [doc_id for doc_id, _ in batch]
            names = [fn for _, fn in batch]
            client.parse_documents(args.dataset_id, ids)
            print(f"  [PARSE TRIGGERED] {names}")
            if i + args.batch_size < len(to_parse):
                time.sleep(2)
    else:
        print("\nNo documents needed parsing.")


if __name__ == "__main__":
    main()
