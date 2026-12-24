from langgraph.graph import END, START, StateGraph
from triage.tracing import traced_node
from triage.nodes import extractor_node, investigator_node, reviewer_node, escalate_fallback_node, human_approval_node
from triage.state import TriageState

DEFAULT_MAX_STEPS = 5

def route_after_review(state: TriageState) -> str:
    action = state["decision"].action
    if action == "approve":
        return "human_approval"
    if action != "needs_more_info":
        return "end"
    max_steps = state.get("max_steps", DEFAULT_MAX_STEPS)
    if state.get("steps", 0) >= max_steps:
        return "escalate_fallback"
    return "investigator"

def build_graph(checkpointer=None):
    builder = StateGraph(TriageState)

    builder.add_node("extractor", traced_node("extractor", extractor_node))
    builder.add_node("investigator", traced_node("investigator", investigator_node))
    builder.add_node("reviewer", traced_node("reviewer", reviewer_node))
    builder.add_node("escalate_fallback", traced_node("escalate_fallback", escalate_fallback_node))
    builder.add_node("human_approval", traced_node("human_approval", human_approval_node))

    builder.add_edge(START, "extractor")
    builder.add_edge("extractor", "investigator")
    builder.add_edge("investigator", "reviewer")
    builder.add_conditional_edges(
        "reviewer",
        route_after_review,
        {
            "investigator": "investigator",
            "escalate_fallback": "escalate_fallback",
            "human_approval": "human_approval",
            "end": END,
        },
    )
    builder.add_edge("escalate_fallback", END)
    builder.add_edge("human_approval", END)

    return builder.compile(checkpointer=checkpointer)