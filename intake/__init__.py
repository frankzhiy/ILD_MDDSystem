"""Intake：病历客观抽取、防标签泄露过滤与视角隔离投影。"""

from intake.extract import extract_intake_record
from intake.project import build_case_views
from intake.run import run_intake

__all__ = ["build_case_views", "extract_intake_record", "run_intake"]
