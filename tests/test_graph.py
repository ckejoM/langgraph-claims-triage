from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.types import Command
from triage import graph as graph_module
from triage.models import ClaimData, ReviewDecision
from triage.nodes import _determine_action


def test_determine_action_priority():
    assert _determine_action([]) == "approve"
    assert _determine_action(["frequent_claimant"]) == "escalate"
    assert _determine_action(["missing_amount"]) == "needs_more_info"
    assert _determine_action(["over_coverage_limit", "frequent_claimant"]) == "reject"


def test_route_after_review():
    approve_state = {"decision": ReviewDecision(action="approve", rationale="ok"), "steps": 3}
    assert graph_module.route_after_review(approve_state) == "human_approval"

    reject_state = {"decision": ReviewDecision(action="reject", rationale="no"), "steps": 3}
    assert graph_module.route_after_review(reject_state) == "end"

    loop_state = {
        "decision": ReviewDecision(action="needs_more_info", rationale="missing"),
        "steps": 3,
        "max_steps": 5,
    }
    assert graph_module.route_after_review(loop_state) == "investigator"

    capped_state = {
        "decision": ReviewDecision(action="needs_more_info", rationale="missing"),
        "steps": 5,
        "max_steps": 5,
    }
    assert graph_module.route_after_review(capped_state) == "escalate_fallback"


def test_loop_guard_terminates_and_escalates(monkeypatch):
    def fake_extractor(state):
        return {
            "claim": ClaimData(
                policy_id="POL-101",
                claimant_name="Marko Petrovic",
                incident_type="auto",
                estimated_amount=None,
                summary="Scratched car, no quote",
                missing_fields=["estimated_amount"],
            ),
            "steps": state.get("steps", 0) + 1,
        }

    def fake_reviewer(state):
        return {
            "decision": ReviewDecision(action="needs_more_info", rationale="Amount missing"),
            "steps": state.get("steps", 0) + 1,
        }

    monkeypatch.setattr(graph_module, "extractor_node", fake_extractor)
    monkeypatch.setattr(graph_module, "reviewer_node", fake_reviewer)

    graph = graph_module.build_graph()
    result = graph.invoke({"raw_claim": "no amount", "max_steps": 5})

    assert result["steps"] == 5
    assert result["decision"].action == "escalate"


def test_sqlite_checkpoint_pause_and_resume(monkeypatch, tmp_path):
    extract_calls = 0

    def fake_extractor(state):
        nonlocal extract_calls
        extract_calls += 1
        return {
            "claim": ClaimData(
                policy_id="POL-101",
                claimant_name="Marko Petrovic",
                incident_type="auto",
                estimated_amount=1500.0,
                summary="Minor parking damage",
            ),
            "steps": state.get("steps", 0) + 1,
        }

    def fake_reviewer(state):
        return {
            "decision": ReviewDecision(action="approve", rationale="Clean claim"),
            "steps": state.get("steps", 0) + 1,
        }

    monkeypatch.setattr(graph_module, "extractor_node", fake_extractor)
    monkeypatch.setattr(graph_module, "reviewer_node", fake_reviewer)

    db_file = str(tmp_path / "checkpoints.db")
    config = {"configurable": {"thread_id": "test-thread-1"}}

    with SqliteSaver.from_conn_string(db_file) as checkpointer:
        g1 = graph_module.build_graph(checkpointer=checkpointer)
        paused = g1.invoke({"raw_claim": "parking damage"}, config=config)
        assert "__interrupt__" in paused
        assert extract_calls == 1

    with SqliteSaver.from_conn_string(db_file) as checkpointer:
        g2 = graph_module.build_graph(checkpointer=checkpointer)
        resumed = g2.invoke(Command(resume="approve"), config=config)
        assert resumed["human_approved"] is True
        assert resumed["final_status"] == "approved_by_human"
        assert resumed["steps"] == 4
        assert extract_calls == 1