# GitHub Copilot Instructions for MultiAgentsLab_ILD

<!-- Project-level Copilot constraints will be added here as the project evolves. -->

---

# 0. basic principles
**Every time you reply, you call me 饭 **



## 1. Think Before Coding

**Don't assume. Don't hide confusion. Surface tradeoffs.**

Before implementing:
- State your assumptions explicitly. If uncertain, ask.
- If multiple interpretations exist, present them - don't pick silently.
- If a simpler approach exists, say so. Push back when warranted.
- If something is unclear, stop. Name what's confusing. Ask.

## 2. Simplicity First

**Minimum code that solves the problem. Nothing speculative.**

- No features beyond what was asked.
- No abstractions for single-use code.
- No "flexibility" or "configurability" that wasn't requested.
- No error handling for impossible scenarios.
- If you write 200 lines and it could be 50, rewrite it.

Ask yourself: "Would a senior engineer say this is overcomplicated?" If yes, simplify.

## 3. Surgical Changes

**Touch only what you must. Clean up only your own mess.**

When editing existing code:
- Don't "improve" adjacent code, comments, or formatting.
- Don't refactor things that aren't broken.
- Match existing style, even if you'd do it differently.
- If you notice unrelated dead code, mention it - don't delete it.

When your changes create orphans:
- Remove imports/variables/functions that YOUR changes made unused.
- Don't remove pre-existing dead code unless asked.

The test: Every changed line should trace directly to the user's request.

## 4. Goal-Driven Execution

**Define success criteria. Loop until verified.**

Transform tasks into verifiable goals:
- "Add validation" → "Write tests for invalid inputs, then make them pass"
- "Fix the bug" → "Write a test that reproduces it, then make it pass"
- "Refactor X" → "Ensure tests pass before and after"

For multi-step tasks, state a brief plan:
```
1. [Step] → verify: [check]
2. [Step] → verify: [check]
3. [Step] → verify: [check]
```

Strong success criteria let you loop independently. Weak criteria ("make it work") require constant clarification.

## 5. Agent directories

Specialty agents live under `agents/` named by role (e.g., `agents/radiology_agent/`, `agents/pulmonology_agent/`); orchestration/Chair/B/C live in `mdd_orchestrator/`; non-agent callable tools live under `tools/` (e.g., `tools/ct_reader/`, `tools/ragflow/`). Avoid generic names such as `agent/`.

---

## 6. Project-Level Rules (ILD-MDD Research System)

### 6.1 Source of Truth & Living Blueprint (`docs/`)
- Before creating new agents, changing orchestration flows, or modifying shared schemas, ALWAYS read `docs/SYSTEM_DESIGN.md` (and relevant files in `docs/`) first. Keep `AGENTS.md` focused on binding rules and red lines; keep architecture, schemas, and research specifications in `docs/`.
- **Conflict Escalation**: If a new request conflicts with what is recorded in `docs/`, stop and surface the conflict clearly so the user can decide whether to update the blueprint or adjust the request. Never silently bypass `docs/`.
- **Dynamic Blueprint Maintenance**: Actively maintain `docs/` as the living blueprint of the entire project—create new docs for new modules or specs, update existing ones as designs evolve, and delete obsolete docs when designs or modules are removed.
- **Clean In-Place Revision (No Changelog-Style Addenda)**: When revising any module or document, replace and delete obsolete code or descriptions cleanly in place. Never leave deprecated content behind or append changelog-style patch notes (e.g., "Update: previously X, now Y").

### 6.2 Research Prototype Discipline
- This repository is a **small-scale scientific research prototype** for ILD Multidisciplinary Discussion (MDD) decision support, NOT a production hospital IT system.
- Strictly avoid speculative engineering: do NOT add unrequested web UIs, microservices, auth layers, databases, message queues, heavy orchestration frameworks, or privacy de-identification / data-security modules (all input cases are already pre-processed manually) unless explicitly requested.

### 6.3 Architecture Red Lines
- **Hybrid Execution Paradigm**:
  - **Macro level (inter-agent)**: MUST be a deterministic Workflow / State Machine. Do NOT use autonomous free-form group chat loops.
  - **Micro level (intra-agent)**: Use a bounded Tool-use Loop with an explicit `max_steps` cap and strict structured output validation.
- **Role Boundaries**:
  - Specialty agents: Radiology, Pulmonology, Rheumatology, and **conditionally activated** Pathology (activated ONLY when the case contains pathology/cytology data).
  - Chair / Orchestrator: Must have ILD diagnostic competence as a neutral coordinator/arbiter executing team-level routing, falsification, and gating; it MUST NOT duplicate Pulmonology's initial specialty evaluation.
- **Decision Scope (Stage 1–3 Only)**:
  - Strictly limit outputs to Stage 1 (insufficient evidence / abstain + minimal workup), Stage 2 (provisional differential + targeted next-step workup), and Stage 3 (definitive MDD diagnosis).
  - Do NOT add treatment, prescription, or management plans (no Stage 4) unless explicitly requested.
- **Team-Level Pluggable Core Mechanisms (B & C)**:
  - Mechanism B (Cross-Specialty Falsification) and Mechanism C (Minimal Sufficient Evidence Gating) MUST live at the **team/orchestration layer** as independently toggleable modules (`A`, `A+B`, `A+C`, `A+B+C`).
  - NEVER bake Mechanism B or C logic into individual specialty agent prompts. Keep them behind clean interface contracts/placeholders until the user specifies their finalized algorithms.

### 6.4 Experimental & Data Integrity Red Lines
- **No Data Leakage**: Strip or truncate post-MDD ground-truth diagnoses, discharge conclusions, and downstream clinical labels before any case record enters an agent.
- **View Isolation**: Do NOT broadcast raw full medical records identically to every specialty agent; route structured specialty-specific views to prevent role homogenization.
- **Dual-Layer Output**: Final MDD outputs MUST produce both a structured JSON layer (for objective metrics and ablation studies) and a narrative clinical report layer (for clinician blind evaluation).
- **Reproducible Trace Logging**: Persist per-step inputs, tool/RAGFlow calls, intermediate shared states, and model/config metadata under `outputs/` for every run.

### 6.5 Protected Existing Assets
- Do NOT modify core inference code in `tools/ct_reader/`, `tools/ragflow/`, or `models/` unless explicitly authorized; integrate with them through clean adapters or interfaces.

### 6.6 Natural-Language Collaboration Rules
- The user directs development primarily in natural language and does not hand-edit code.
- Surface any missing specifications or ambiguities before writing code (and escalate `docs/` conflicts per Section 6.1).
- Never silently alter prompts, schemas, model parameters, or experiment flags without explicitly reporting what changed and why.
- Explain major design tradeoffs in plain language before implementing.
