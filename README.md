# LangGraph Claims Triage

A durable, local-first multi-agent insurance claims triage workflow built with **LangGraph**, **Pydantic**, **SQLite checkpointing**, **OpenTelemetry**, and local **Ollama** (`llama3.2:3b`) — zero paid API calls.

## Problem

Naive multi-agent demos pass free-text chatter between LLM prompts, mix deterministic business rules into prompts, loop indefinitely on missing data, and lose all progress if the process restarts before a human approves a payout.

This project demonstrates a bounded, inspectable, durable agent workflow:
- **Typed Pydantic handoffs** (`ClaimData`, `InvestigationResult`, `ReviewDecision`) between nodes instead of raw strings.
- **Deterministic policy checks in Python** (coverage, limits, prior claims history) separated from LLM extraction and rationale synthesis.
- **Hard `max_steps` loop guard** enforced in graph routing code with deterministic escalation fallback.
- **Durable SQLite checkpointing + `interrupt()`** human-in-the-loop gate that pauses before payout approval and resumes in a brand-new process via `thread_id` without re-running earlier nodes.

## Workflow Architecture

```mermaid
flowchart LR
    S((Start)) --> E[extractor<br/>Ollama + Pydantic]
    E --> I[investigator<br/>Deterministic Python rules]
    I --> R[reviewer<br/>Deterministic action + LLM rationale]
    R -- "needs_more_info<br/>(steps < max_steps)" --> I
    R -- "needs_more_info<br/>(steps >= max_steps)" --> F[escalate_fallback]
    R -- "approve" --> H[human_approval<br/>SQLite interrupt]
    R -- "reject / escalate" --> END((End))
    F --> END
    H --> END
```

## Quick Start

Requires Python 3.13+, [`uv`](https://docs.astral.sh/uv/), and local [Ollama](https://ollama.com/) with `llama3.2:3b` pulled (`ollama pull llama3.2:3b`).

```bash
uv sync
```

### Pause & Resume Demo (Across Process Restart)

1. Start a claim that qualifies for payout — the graph pauses at `human_approval` and persists its state to `triage_checkpoints.db`:

```bash
uv run python src/triage/main.py run \
  --thread claim-101 \
  --claim "Hi, I'm Marko Petrovic, policy POL-101. Someone hit my parked car yesterday, repair quote is 1800 EUR."
```

Output:
```text
=== PAUSED FOR HUMAN APPROVAL ===
{'question': 'Approve payout recommendation?', 'policy_id': 'POL-101', 'estimated_amount': 1800.0, ...}
```

2. Close the terminal / start a brand-new process and resume by `thread_id`:

```bash
uv run python src/triage/main.py resume --thread claim-101 --decision approve
```

Output (instant — resumes from the SQLite snapshot without re-running `extractor` or `reviewer`):
```text
=== COMPLETED ===
Final status: approved_by_human
Total steps: 4
```

## Evaluation Results

Evaluated across 12 synthetic claim scenarios (`eval/claims.json`) on local Ollama `llama3.2:3b` (`temperature=0`). Full breakdown in [`docs/eval-results.md`](docs/eval-results.md).

```bash
uv run python eval/run_eval.py
```

| Run | Change | Decision Accuracy | Termination Rate | Loop-Back Runs | Avg Steps |
| --- | --- | --- | --- | --- | --- |
| Run 1 | Initial reviewer prompt (single `needs_more_info` example) | 10/12 (83%) | 12/12 (100%) | 5/12 | 3.83 |
| Run 2 | Stricter reviewer prompt forbidding unnecessary loops | 8/12 (67%) | 12/12 (100%) | 1/12 | 3.17 |
| Run 3 | Deterministic `_determine_action()` in Python; LLM writes rationale only | **11/12 (92%)** | **12/12 (100%)** | **1/12** | **3.17** |

## Observability & Tests

- **OpenTelemetry:** `src/triage/tracing.py` wraps every node (`triage.run -> node.extractor, node.investigator, node.reviewer, node.human_approval`) with console spans showing execution path, step counts, and latency.
- **Fast unit tests (no Ollama required):** cover routing priority, `max_steps` loop-guard termination, and real SQLite checkpoint pause + resume (verifying `extractor` runs only once).

```bash
uv run pytest -v
```

## Tradeoffs & Design Decisions

- **Loop guard in code, not prompts:** A small LLM can ignore "do not retry more than N times." Enforcing `steps >= max_steps` in `route_after_review()` guarantees 100% termination and safe human escalation.
- **Deterministic routing vs. LLM judgment:** Prompt-tuning a 3B local model traded false loops (Run 1) for over-rejection (Run 2). Keeping business-rule action selection in Python and reserving the LLM for unstructured extraction and human-readable rationales lifted accuracy to 92% with 1/12 expected loop-back.
- **Nullable `within_limit` (`bool | None`):** Modeling unknown amounts as `None` instead of `False` prevented the 3B model from misreading missing amounts as over-limit rejections.
- **SQLite vs. PostgreSQL checkpointer:** `SqliteSaver` keeps local development zero-dependency while using the exact same LangGraph checkpointer interface; swapping to `langgraph-checkpoint-postgres` is a one-line change for multi-instance production deployments.
