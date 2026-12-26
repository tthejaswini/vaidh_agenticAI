# VAIDH Agentic AI — Mehta & Rao Legal Assistant

Integrated multi-module agentic AI system for legal matter organization, evolving memory, autonomous legal investigation, proactive workflow execution, and automated evaluation/self-improvement.

## Submission Quick Links

| Deliverable | Direct Link |
| :--- | :--- |
| **Demo Video (6m 30s, 1080p)** | [submission/2_vaidh_demo_video.mp4](submission/2_vaidh_demo_video.mp4) ([Download Raw](https://github.com/tthejaswini/vaidh-agentic-ai-assignment/raw/main/submission/2_vaidh_demo_video.mp4)) |
| **Handwritten Report (17-page PDF)** | [submission/3_handwritten_report.pdf](submission/3_handwritten_report.pdf) |
| **Code & Results Archive (`.zip`)** | [Download `main.zip`](https://github.com/tthejaswini/vaidh-agentic-ai-assignment/archive/refs/heads/main.zip) |
| **Consolidated Results (`CSV`)** | [runs/results.csv](runs/results.csv) |
| **Gradio App Entrypoint** | [ui/app.py](ui/app.py) |
| **CLI Benchmark Adapter** | [adapter/agent.py](adapter/agent.py) |

---

## Agentic App Flow & Architecture

Both the **6-tab Gradio UI** (`ui/app.py`) and the **CLI benchmark adapter** (`adapter/agent.py`) execute through the same core runtime (`src/vaidh/core/`) with isolated per-case / per-session sandbox state.

```mermaid
flowchart TD
    User["User / Benchmark Harness (CLI or Gradio UI)"] --> Gate["Permission & Role Gate\n(story/characters.json: matter + visibility)"]
    Gate --> Core["Shared Core Runner (src/vaidh/core/)"]

    Core --> Orch["Task 1: DAG Orchestrator\n(single / static / sequential / parallel+adaptive)"]
    Orch --> Tools["NLP & Retrieval Tools\n(8 NLP units + BGE-M3 NumPy / BM25 fallback)"]
    Orch --> Mem["Task 2: Evolving Memory\n(qualification-preserving, supersession, lesson gate)"]
    Orch --> Inv["Task 3: Investigation Engine\n(S1-S4 + verifier + contradiction reopen)"]
    Orch --> WF["Task 4: Proactive Workflow\n(observation windows, approvals, fault/restart)"]

    Tools --> State["Atomic StateStore (src/vaidh/state.py)\n(idempotency ledger + stale-approval guard)"]
    Mem --> State
    Inv --> State
    WF --> State

    State --> Eval["Task 5: Evaluation & Self-Improvement\n(deterministic checks, 3-way evaluator, prompt optimiser)"]
```

### How It Was Built (5-Layer Design)

1. **Permissioned Tools & Dual-Profile Retrieval (`src/vaidh/tools/`)**:
   - Enforces role, matter, and visibility boundaries (`nisha`, `arjun`, `meera`, `kavya`, `dev`, `farah`) from `story/characters.json` before any document or memory is read.
   - Wraps 8 independent NLP units and runs cosine-similarity search over saved 1,024-dim `BAAI/bge-m3` vectors (`rag/plain/` and `rag/metadata/`), with Okapi BM25 fallback (`bm25_fallback`) when local encoder weights are absent.
2. **DAG Orchestration & Adaptive Replanning (`src/vaidh/orchestrator/`)**:
   - Compares 4 execution modes (`single_agent`, `static_pipeline`, `plan_sequential`, `plan_parallel_adaptive`), scheduling independent DAG branches in parallel and replanning mid-run when tool outputs or contradictions change dependencies.
3. **Evolving Memory with Supersession & Lesson Gate (`src/vaidh/memory/`)**:
   - Compares 4 memory strategies (`recent_only`, `summary`, `retrieval`, `proposed`), preserving legal qualifications during compression, cleanly superseding/deleting outdated facts, and gating cross-case lessons to prevent pollution.
4. **Autonomous Investigation & Contradiction Reopen (`src/vaidh/investigation/`)**:
   - Implements `S1`–`S4` (`S1_retrieve_then_answer` through `S4_adversarial_reopen`), pairing claim extraction with an independent verifier that re-opens investigation when newer evidence (e.g., meeting notes or `response_v2`) contradicts earlier findings.
5. **Proactive Workflows, Atomic State & Crash Recovery (`src/vaidh/state.py`, `src/vaidh/workflow/`)**:
   - Persists sandbox state atomically via `StateStore` with an idempotency ledger, exact approval binding (`S05`/`S07`), a generic code-level stale-approval guard, fault injection (`fail_before_commit_once`, `commit_then_timeout_once`), and external `event_cursor.json` tracking so killed worker subprocesses resume without duplicate writes.
6. **Evaluation Isolation & Prompt Optimiser (`evaluate/`)**:
   - Strictly isolates `common/expected.json` and `research/reference_evidence.json` inside `evaluate/` and `common/check.py` (never read by agent, tool, or memory code). Includes attribution, 3-way evaluator comparison, and rollback-guarded prompt optimisation.

---

## Repository Structure

```text
.
├── submission/                  # Final video (2_vaidh_demo_video.mp4) & handwritten report (3_handwritten_report.pdf)
├── src/vaidh/                   # Core agentic runtime (core, tools, state, memory, orchestrator, investigation, workflow)
├── ui/                          # 6-tab Gradio UI sharing src/vaidh/ core with isolated session state
├── adapter/                     # CLI adapters (agent.py, baseline.py) for common/check.py
├── evaluate/                    # Task 1–5 evaluators, stress scoring, prompt optimiser, and consolidate.py
├── runs/                        # Raw & consolidated benchmark traces, CSVs, and summaries
├── VAIDH_Agentic_AI_Data_230/   # Benchmark dataset, RAG embeddings, story scenario, and common/check.py
├── package_zip.py               # Reproducible submission zip builder & secret scanner
├── requirements.txt             # Python dependencies
└── .env.example                 # Environment variable template (GEMINI_API_KEY, GROQ_API_KEY)
```

---

## Setup

1. Create and activate the virtual environment (Python 3.10+, tested on Python 3.14):
   ```sh
   python3 -m venv .venv
   .venv/bin/pip install -r requirements.txt
   ```
2. Configure your free-tier Gemini API key (and optional Groq fallback key):
   ```sh
   cp .env.example .env
   # Edit .env and set GEMINI_API_KEY (and GROQ_API_KEY if running Groq configs)
   ```
3. Validate the data pack and codebase regression check (`selfcheck`):
   ```sh
   cd VAIDH_Agentic_AI_Data_230 && ../.venv/bin/python verify_data.py && cd ..
   PYTHONPATH=.:src .venv/bin/python -m vaidh.selfcheck
   ```

## Model Versions & Hardware

- **Primary Model (`gemini-3.1-flash-lite`)**: Used for Task 1 v3 rerun (`runs/task1_v3_gemini31/`, post-fix planner reruns), Task 5 stress reruns, matched reduced-budget comparison, and Adapter v1 (`https://generativelanguage.googleapis.com/v1beta/openai/`, `temperature=0.0`, 500 req/day free tier, ledger cap 450/day).
- **Adapter v2 & Task 3 Model (`gemini-3.5-flash-lite`)**: Used for Adapter v2 (`runs/common/*_v2_35lite.json`) and Task 3 investigation (`R01`/`R02`/`R03`), 500 req/day free tier, ledger cap 450/day.
- **Task 2, Task 4 & Partial Task 1 v2 Model (`gemma-4-26b-a4b-it`)**: Used for Task 2 primary config, Task 4 workflow replay (`reactive`/`proactive`/`adaptive` + `E_NOISE`), and partial Task 1 v2 (`max_output_tokens=4096` for thinking + JSON), 14,400 req/day free tier, ledger cap 12,000/day.
- **Task 2 Secondary, Optimiser & First Stress Model (`openai/gpt-oss-120b`)**: Used via Groq (`https://api.groq.com/openai/v1`, `temperature=0.0`, 100 req/day free tier, ledger cap 90/day) for Task 2 second model config, Task 5 optimiser/evaluators, and the first Task 5 stress run.
- **Retrieval**: Saved 1,024-dim `BAAI/bge-m3` chunk vectors in `rag/plain/` and `rag/metadata/` via NumPy cosine similarity (`query_embeddings.npy` for example queries), with Okapi **BM25 fallback** (`bm25_fallback`) or cached `.venv-embed` query embeddings.
- **Hardware**: Laptop with Intel Core i5-1235U (12 threads, AVX2), 14 GB RAM, Intel UHD iGPU (CPU-only local execution), Linux.
- **Results & Cost**: `$0.00` API spend on free tier; consolidated results are in `runs/results.csv` (original raw append log preserved at `runs/results_raw_log.csv`).

## Run the Gradio UI

```sh
PYTHONPATH=.:src .venv/bin/python ui/app.py
```

The UI shares the exact same core (`src/vaidh/`) as the CLI adapter and isolates sandbox state per session under `runs/ui_sessions/<session_id>/`. Tabs:
1. **Matter**: Role-switched chat (`nisha`, `arjun`, `meera`, `kavya`, `dev`, `farah`) with matter + visibility filtering.
2. **Plan and Trace**: Task 1 DAG planner, parallel intervals, replans, and tool trace.
3. **Memory**: Context builder, source/version/visibility records, and disk-reloaded worker restart.
4. **Investigation**: Task 3 strategies (`S1`–`S4`) on `R01`/`R02`/`R03` with claims and verifier verdicts.
5. **Workflow**: Step-by-step story replay (`E01`–`E16`), observation windows, exact trusted approvals (`S05`/`S07`), fault injection, worker restart, and saved state/receipts.
6. **Evaluation**: Live results table (`runs/results.csv` & `runs/task4/rows.csv`) and prompt versions/hashes.

## Reset vs. Resume

- **Reset**: Delete `runs/ui_sessions/<session_id>/` (for UI sessions) or per-experiment folders (`runs/task1/`, `runs/task4/`, etc.) to start fresh from `story/initial_workspace.json`. Delete `runs/cache/` to force uncached model calls.
- **Resume**: Experiment runners (`evaluate/task1.py`, `evaluate/task3.py`, `evaluate/task4.py`, `evaluate/task5_stress_scoring.py`) skip existing completed JSON outputs in `runs/`, resuming from remaining cases/strategies. In Task 4 (`StoryReplayEngine`), `event_cursor.json` is stored outside the worker and `StateStore` persists atomically to disk, allowing killed workers to relaunch and resume without duplicate writes.

## Run Experiments, Ablations & Regression Checks

- **Regression Test (`selfcheck`)**:
  ```sh
  PYTHONPATH=.:src .venv/bin/python -m vaidh.selfcheck
  ```
- **Task 1 (Orchestration)**:
  ```sh
  PYTHONPATH=.:src .venv/bin/python -m vaidh.orchestrator.run --case T1-B --approach plan_parallel_adaptive
  PYTHONPATH=.:src .venv/bin/python -m evaluate.task1 --v2
  ```
- **Task 2 (Memory & Context — `gemma-4-26b-a4b-it` vs `openai/gpt-oss-120b` + Lesson Transfer)**:
  ```sh
  PYTHONPATH=.:src .venv/bin/python -m evaluate.task2
  ```
- **Task 3 (Legal Investigation — `R01`, `R02`, `R03`)**:
  ```sh
  PYTHONPATH=.:src .venv/bin/python -m evaluate.task3
  ```
- **Task 4 (Proactive Workflows — `E01`–`E16` + `E_NOISE` + Fault/Restart)**:
  ```sh
  PYTHONPATH=.:src .venv/bin/python -m evaluate.task4
  ```
- **Task 5 (Optimiser Loop, Component Ablation, Reduced-Budget Run, Evaluators)**:
  ```sh
  # Runs attribution, 3-condition prompt optimiser with rollback, component ablation, and reduced-budget comparison:
  PYTHONPATH=.:src .venv/bin/python -m evaluate.task5
  # 3-way evaluator comparison (deterministic vs LLM-as-judge vs hybrid) on 20 frozen traces:
  PYTHONPATH=.:src .venv/bin/python -m evaluate.task5_evaluators
  ```
- **Custom Stress Cases (`STRESS-S1`, `STRESS-S2` across `static` / `manual` / `automatic`)**:
  ```sh
  # Freeze sha256 manifest:
  PYTHONPATH=src:. .venv/bin/python evaluate/task5_stress_scoring.py --freeze-only
  # Run frozen stress comparison:
  PYTHONPATH=src:. .venv/bin/python evaluate/task5_stress_scoring.py --model openai/gpt-oss-120b --trials 1 --extra-s2-trials 2
  ```
- **Common Benchmark Adapter & `C10`/`C12` Repeats (36 runs via `check.py`)**:
  ```sh
  cd VAIDH_Agentic_AI_Data_230/common
  ../../.venv/bin/python check.py --output ../../runs/common/baseline.json --agent ../../.venv/bin/python ../../adapter/baseline.py
  ../../.venv/bin/python check.py --output ../../runs/common/proposed.json --agent ../../.venv/bin/python ../../adapter/agent.py
  ../../.venv/bin/python check.py --only C10 C12 --repeat 3 --output ../../runs/common/base3.json --agent ../../.venv/bin/python ../../adapter/baseline.py
  ../../.venv/bin/python check.py --only C10 C12 --repeat 3 --output ../../runs/common/proposed3.json --agent ../../.venv/bin/python ../../adapter/agent.py
  ```
- **Consolidate All Results**:
  ```sh
  PYTHONPATH=src:. .venv/bin/python evaluate/consolidate.py
  ```

## Results Files

- **Consolidated & Raw CSVs**: `runs/results.csv` (consolidated), `runs/results_consolidated.csv`, `runs/results_raw_log.csv`.
- **Common Benchmark (`runs/common/`)**: `baseline.json`, `proposed.json`, `base3.json`, `proposed3.json`, `baseline_v2_35lite.json`, `proposed_v2_35lite.json`, `proposed3_v2_35lite.json`, `proposed_v2_gemma.json`, `proposed_postfix_31lite.json`, `proposed_postfix2_31lite.json`.
- **Task 1**: `runs/task1/`, `runs/task1_summary.json`, `runs/task1_prelim_gptoss20b/`, `runs/task1_v2/`, `runs/task1_v2_prelim_flashlite/`, `runs/task1_v2_summary.json`, `runs/task1_v3_gemini31/`, `runs/task1_v3_summary.json`, `runs/task1_v3_postfix/`, `runs/task1_v3_postfix_summary.json`.
- **Task 2**: `runs/task2_memory_results.json`, `runs/task2/rows.csv`.
- **Task 3**: `runs/task3/` (`S1_retrieve_then_answer/`, `S2_iterative/`, `S3_iterative_verified/`, `S4_adversarial_reopen/`, `R03_v1_only.json`, `R03_v2_plus_meeting.json`, `rows.csv`), `runs/task3_summary.json`.
- **Task 4**: `runs/task4/` (`reactive.json`, `proactive.json`, `adaptive.json`, `noise_stress.json`, `rows.csv`, `v0_flash_lite/`), `runs/task4_summary.json`.
- **Task 5**: `runs/task5/` (`attribution.json`, `evaluators/`, `evaluators_offline.json`, `optimiser_log.json`, `prompt_versions.json`, `stress_frozen.json`, `stress_results.json`, `stress_results_gemma_attempt_503.json`, `stress_results_groq_gptoss120b.json`, `stress_results_post_fix.json`, `stress_results_post_fix2.json`, `stress_results_post_fix3.json`, `task5_summary.json`).

## AI Assistance & Reused Libraries

- **AI Assistance**: Claude Code and Antigravity were used for planning, architecture specification, code implementation, and automated test/trace auditing; the user set the overall plan, made all design and provider decisions, and reviewed all deliverables.
- **Reused Data & Libraries**: `VAIDH_Agentic_AI_Data_230` dataset, precomputed 8 NLP annotations, saved `BAAI/bge-m3` chunk embeddings, `common/check.py`, `openai` SDK, `numpy`, `gradio`, `pandas`.
- **Own Contribution**:
  - `src/vaidh/tools/`: Permission manager (`story/characters.json` matter + visibility), 8 independent NLP unit wrappers, dual-profile NumPy + BM25 retrieval.
  - `src/vaidh/state.py`: Atomic disk-persisted sandbox `StateStore` with fault injection (`fail_before_commit_once`, `commit_then_timeout_once`), idempotency ledger, and stale-approval rejection.
  - `src/vaidh/memory/`: 4 memory strategies (`recent_only`, `summary`, `retrieval`, `proposed`), qualification-preserving compression, supersession/deletion, lesson pollution gate.
  - `src/vaidh/orchestrator/`: 4 orchestration approaches (`single_agent`, `static_pipeline`, `plan_sequential`, `plan_parallel_adaptive`) with DAG parallel execution and mid-run replanning.
  - `src/vaidh/investigation/`: 4 investigation strategies (`S1`–`S4`) with independent verifier and contradiction-reopen loop.
  - `src/vaidh/workflow/`: External-cursor story replay (`reactive`, `proactive`, `adaptive`), observation windows (`E02`, `E05`, `E08`, `E_NOISE`), exact approval binding, and real subprocess worker kill/restart recovery.
  - `src/vaidh/core/`, `adapter/`, `evaluate/`, `ui/`: Shared case runner, CLI adapters, deterministic evaluators, prompt optimiser, and Gradio UI.

## Assumptions & Known Limitations

- **Small sample sizes**: Evaluation covers 12 common cases, 3 orchestration cases, 3 investigation questions, 2–3 Task 2 memory cases, and 2 stress cases (`STRESS-S1`, `STRESS-S2`).
- **Free-tier rate limits & outages**: Gemini 15 RPM / 500 RPD limits and transient Google AI Studio 503 outages on `gemma-4-26b-a4b-it` caused infrastructure failures on several Task 1 v2 / early stress runs (marked `infrastructure_failure`, not agent failures).
- **Planner v2 superseded by v3**: Task 1 v2 partial `gemma` runs were superseded by the full 12-cell `gemini-3.1-flash-lite` Task 1 v3 rerun (`runs/task1_v3_gemini31/`) and post-fix planner reruns.
- **Stress S2 failure & post-fix guard**: `STRESS-S2` initially failed 9/9 on `gemini-3.1-flash-lite` (`stale_approval_executed_outbox`) because approvals stored in `state["memory"]` bypassed the list-only guard; a generic code-level stale-approval guard was added afterward for the post-fix rerun.
- **Retrieval fallback**: Without local `BAAI/bge-m3` weights loaded in the main `.venv`, arbitrary court queries use `bm25_fallback` or precomputed `.npy` vectors.
- **Eval isolation**: `common/expected.json` and `research/reference_evidence.json` are strictly isolated inside `evaluate/` and `common/check.py`.
