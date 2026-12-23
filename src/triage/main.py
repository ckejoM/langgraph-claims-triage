from langgraph.checkpoint.sqlite import SqliteSaver
from triage.graph import build_graph


def main():
    sample_claim = (
        "Hi, my name is Marko Petrovic, policy POL-101. "
        "Someone hit my parked car yesterday and the repair shop quoted 1800 EUR."
    )
    config = {"configurable": {"thread_id": "claim-001"}}

    with SqliteSaver.from_conn_string("triage_checkpoints.db") as checkpointer:
        graph = build_graph(checkpointer=checkpointer)
        result = graph.invoke({"raw_claim": sample_claim}, config=config)

        print("=== REVIEW DECISION ===")
        print(result["decision"].model_dump_json(indent=2))
        print(f"Total steps: {result['steps']}")

        snapshot = graph.get_state(config)
        print("\n=== SAVED CHECKPOINT ===")
        print("Next node:", snapshot.next)
        print("Saved keys:", list(snapshot.values.keys()))


if __name__ == "__main__":
    main()