from langgraph.graph import END, START, StateGraph
from triage.nodes import extractor_node, investigator_node, reviewer_node
from triage.state import TriageState

def route_after_review(state: TriageState) -> str:
    if state["decision"].action == "needs_more_info":
        return "investigator"
    return "end"

def build_graph():
    builder = StateGraph(TriageState)

    builder.add_node("extractor", extractor_node)
    builder.add_node("investigator", investigator_node)
    builder.add_node("reviewer", reviewer_node)

    builder.add_edge(START, "extractor")
    builder.add_edge("extractor", "investigator")
    builder.add_edge("investigator", "reviewer")
    builder.add_conditional_edges(
        "reviewer",
        route_after_review,
        {
            "investigator": "investigator",
            "end": END,
        },
    )

    return builder.compile()