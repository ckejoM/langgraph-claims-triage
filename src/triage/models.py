from typing import Literal
from pydantic import BaseModel, Field


class ClaimData(BaseModel):
    policy_id: str | None = Field(
        default=None,
        description="Policy identifier like POL-101, if mentioned",
    )
    claimant_name: str | None = Field(
        default=None,
        description="Name of the person filing the claim",
    )
    incident_type: Literal["auto", "home", "health", "travel", "unknown"] = "unknown"
    estimated_amount: float | None = Field(
        default=None,
        ge=0,
        description="Estimated damage amount in EUR",
    )
    summary: str = Field(description="One-sentence summary of the incident")
    missing_fields: list[str] = Field(
        default_factory=list,
        description="Required details missing from the raw text",
    )


class InvestigationResult(BaseModel):
    policy_found: bool
    policy_active: bool = False
    covered_incident: bool = False
    coverage_limit: float = 0.0
    within_limit: bool | None = None
    prior_claims_count: int = 0
    risk_flags: list[str] = Field(default_factory=list)
    notes: list[str] = Field(default_factory=list)


class ReviewDecision(BaseModel):
    action: Literal["approve", "reject", "escalate", "needs_more_info"]
    rationale: str = Field(
        description="Short reason grounded in claim data and investigation results",
    )
    follow_up_question: str | None = Field(
        default=None,
        description="What extra check is needed when action is needs_more_info",
    )