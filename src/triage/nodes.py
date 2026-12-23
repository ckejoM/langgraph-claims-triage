import json
from pathlib import Path
from langchain_ollama import ChatOllama
from triage.models import ClaimData, InvestigationResult
from triage.state import TriageState

DATA_DIR = Path(__file__).resolve().parents[2] / "data"

EXTRACTOR_PROMPT = (
    "Extract structured insurance claim data from the user text. "
    "Use null for any field not explicitly stated. "
    "List any missing required details (policy_id, claimant_name, "
    "incident_type, estimated_amount) in missing_fields."
)

def _load_json(filename: str) -> dict:
    return json.loads((DATA_DIR / filename).read_text(encoding="utf-8"))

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
        within_limit = False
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