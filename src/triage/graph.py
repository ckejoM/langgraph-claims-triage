from langgraph.graph import END, START, StateGraph
from triage.nodes import extractor_node, investigator_node
from triage.state import TriageState


def build_graph():
    builder = StateGraph(TriageState)

    builder.add_node("extractor", extractor_node)
    builder.add_node("investigator", investigator_node)

    builder.add_edge(START, "extractor")
    builder.add_edge("extractor", "investigator")
    builder.add_edge("investigator", END)

    return builder.compile()