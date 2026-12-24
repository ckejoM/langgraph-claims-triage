import json
from pathlib import Path
from langchain_ollama import ChatOllama
from langgraph.types import interrupt
from triage.models import ClaimData, InvestigationResult, ReviewDecision
from triage.state import TriageState

DATA_DIR = Path(__file__).resolve().parents[2] / "data"

EXTRACTOR_PROMPT = (
    "Extract structured insurance claim data from the user text. "
    "Use null for any field not explicitly stated. "
    "List any missing required details (policy_id, claimant_name, "
    "incident_type, estimated_amount) in missing_fields."
)

REJECT_FLAGS = {
    "policy_not_found",
    "inactive_policy",
    "incident_not_covered",
    "over_coverage_limit",
}


def _load_json(filename: str) -> dict:
    return json.loads((DATA_DIR / filename).read_text(encoding="utf-8"))


def _determine_action(risk_flags: list[str]) -> str:
    flags = set(risk_flags)
    if flags & REJECT_FLAGS:
        return "reject"
    if "missing_amount" in flags:
        return "needs_more_info"
    if "frequent_claimant" in flags:
        return "escalate"
    return "approve"


def extractor_node(state: TriageState) -> dict:
    llm = ChatOllama(model="llama3.2:3b", temperature=0)
    structured_llm = llm.with_structured_output(ClaimData)

    claim = structured_llm.invoke([
        ("system", EXTRACTOR_PROMPT),
        ("human", state["raw_claim"]),
    ])
    return {
        "claim": claim,
        "steps": state.get("steps", 0) + 1,
    }


def investigator_node(state: TriageState) -> dict:
    claim = state["claim"]
    policies = _load_json("policies.json")
    prior_claims = _load_json("prior_claims.json")

    policy_id = (claim.policy_id or "").strip().upper()
    policy = policies.get(policy_id)

    if not policy:
        result = InvestigationResult(
            policy_found=False,
            risk_flags=["policy_not_found"],
            notes=[f"Policy '{policy_id}' was not found."],
        )
        return {"investigation": result, "steps": state.get("steps", 0) + 1}

    risk_flags: list[str] = []
    notes: list[str] = []

    active = bool(policy["active"])
    if not active:
        risk_flags.append("inactive_policy")

    covered = claim.incident_type in policy["covered_incidents"]
    if not covered:
        risk_flags.append("incident_not_covered")

    limit = float(policy["limit"])
    if claim.estimated_amount is None:
        within_limit = None
        risk_flags.append("missing_amount")
    elif claim.estimated_amount > limit:
        within_limit = False
        risk_flags.append("over_coverage_limit")
    else:
        within_limit = True

    history = prior_claims.get(policy_id, [])
    if len(history) >= 2:
        risk_flags.append("frequent_claimant")
        notes.append(f"{len(history)} prior claims on record.")

    result = InvestigationResult(
        policy_found=True,
        policy_active=active,
        covered_incident=covered,
        coverage_limit=limit,
        within_limit=within_limit,
        prior_claims_count=len(history),
        risk_flags=risk_flags,
        notes=notes,
    )
    return {
        "investigation": result,
        "steps": state.get("steps", 0) + 1,
    }


def reviewer_node(state: TriageState) -> dict:
    inv = state["investigation"]
    action = _determine_action(inv.risk_flags)

    llm = ChatOllama(model="llama3.2:3b", temperature=0)
    structured_llm = llm.with_structured_output(ReviewDecision)

    payload = (
        f"Assigned action (do not change): {action}\n"
        f"Claim:\n{state['claim'].model_dump_json(indent=2)}\n\n"
        f"Investigation:\n{inv.model_dump_json(indent=2)}"
    )
    decision = structured_llm.invoke([
        ("system", "Write a concise rationale (and follow_up_question if needs_more_info) for the assigned action."),
        ("human", payload),
    ])
    decision.action = action
    return {
        "decision": decision,
        "steps": state.get("steps", 0) + 1,
    }


def escalate_fallback_node(state: TriageState) -> dict:
    max_steps = state.get("max_steps", 5)
    return {
        "decision": ReviewDecision(
            action="escalate",
            rationale=f"Max step limit ({max_steps}) reached without resolving missing information.",
        )
    }


def human_approval_node(state: TriageState) -> dict:
    claim = state["claim"]
    decision = state["decision"]

    human_response = interrupt({
        "question": "Approve payout recommendation?",
        "policy_id": claim.policy_id,
        "estimated_amount": claim.estimated_amount,
        "reviewer_rationale": decision.rationale,
    })
    approved = str(human_response).strip().lower() in {"approve", "yes", "y", "true"}
    return {
        "human_approved": approved,
        "final_status": "approved_by_human" if approved else "rejected_by_human",
        "steps": state.get("steps", 0) + 1,
    }
