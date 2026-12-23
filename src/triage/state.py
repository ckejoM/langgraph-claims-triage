from typing import TypedDict
from triage.models import ClaimData, InvestigationResult, ReviewDecision

class TriageState(TypedDict, total=False):
    raw_claim: str
    claim: ClaimData
    investigation: InvestigationResult
    decision: ReviewDecision
    steps: int
    max_steps: int
    human_approved: bool | None
    final_status: str