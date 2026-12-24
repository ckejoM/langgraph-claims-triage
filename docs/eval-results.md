# Multi-Agent Claims Triage — Eval Results

Evaluated locally on Ollama (`llama3.2:3b`, `temperature=0`) across 12 synthetic claim scenarios (`eval/claims.json`) covering clean approvals, exact-limit edge case, over-limit rejections, inactive/unknown policies, uncovered incidents, frequent-claimant escalations, and missing-info loop-backs.

## Iteration Summary

| Run | Change | Decision Accuracy | Termination Rate | Loop-Back Runs | Avg Steps |
| --- | --- | --- | --- | --- | --- |
| Run 1 | Initial reviewer prompt (single `needs_more_info` example) | 10/12 (83%) | 12/12 (100%) | 5/12 | 3.83 |
| Run 2 | Stricter reviewer prompt forbidding unnecessary `needs_more_info` | 8/12 (67%) | 12/12 (100%) | 1/12 | 3.17 |
| Run 3 | Deterministic `_determine_action()` in Python; LLM writes rationale only | **11/12 (92%)** | **12/12 (100%)** | **1/12** | **3.17** |

## Run 3 Breakdown

| ID | Category | Expected | Actual | Steps | Loop | Result |
| --- | --- | --- | --- | --- | --- | --- |
| c01 | clean_approve | approve | approve | 3 | No | PASS |
| c02 | exact_limit_approve | approve | approve | 3 | No | PASS |
| c03 | clean_health_approve | approve | reject | 3 | No | FAIL |
| c04 | over_limit_reject | reject | reject | 3 | No | PASS |
| c05 | health_over_limit_reject | reject | reject | 3 | No | PASS |
| c06 | inactive_policy_reject | reject | reject | 3 | No | PASS |
| c07 | unknown_policy_reject | reject | reject | 3 | No | PASS |
| c08 | uncovered_incident_reject | reject | reject | 3 | No | PASS |
| c09 | frequent_claimant_escalate | escalate | escalate | 3 | No | PASS |
| c10 | frequent_claimant_travel_escalate | escalate | escalate | 3 | No | PASS |
| c11 | missing_amount_loop_escalate | escalate | escalate | 5 | Yes | PASS |
| c12 | over_limit_beats_frequent_reject | reject | reject | 3 | No | PASS |

## Key Engineering Finding

- **Run 1 -> Run 2:** The single `needs_more_info` example biased the 3B model into looping on 5/12 cases (including cases that only passed by hitting the `max_steps` escalation fallback). Tightening the prompt eliminated false loops (5 -> 1) and cut average steps (3.83 -> 3.17), but introduced an over-rejection bias (83% -> 67%).
- **Run 2 -> Run 3:** Moving deterministic `risk_flags -> action` routing into Python code while keeping the LLM for natural-language rationale raised accuracy to **92%** with **1/12** expected loop-back and **100%** termination.
- **Remaining failure (`c03`):** Upstream extraction ambiguity on the 3B local model (`dental health procedure`), confirming that structured extraction is where model size matters most once business rules are deterministic.
