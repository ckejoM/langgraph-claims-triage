import argparse
from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.types import Command
from triage.graph import build_graph
from triage.tracing import get_tracer, setup_tracing

DB_PATH = "triage_checkpoints.db"


def main():
    setup_tracing()
    parser = argparse.ArgumentParser(description="LangGraph Claims Triage CLI")
    sub = parser.add_subparsers(dest="cmd", required=True)

    run_p = sub.add_parser("run", help="Start triage for a claim")
    run_p.add_argument("--thread", required=True, help="Unique thread_id for this claim")
    run_p.add_argument("--claim", required=True, help="Raw claim text")

    res_p = sub.add_parser("resume", help="Resume a paused claim at human approval")
    res_p.add_argument("--thread", required=True, help="thread_id of the paused claim")
    res_p.add_argument("--decision", choices=["approve", "reject"], required=True)

    args = parser.parse_args()
    config = {"configurable": {"thread_id": args.thread}}

    with SqliteSaver.from_conn_string(DB_PATH) as checkpointer:
        graph = build_graph(checkpointer=checkpointer)

        with get_tracer().start_as_current_span("triage.run") as span:
            span.set_attribute("triage.thread_id", args.thread)
            span.set_attribute("triage.command", args.cmd)
            if args.cmd == "run":
                result = graph.invoke({"raw_claim": args.claim}, config=config)
            else:
                result = graph.invoke(Command(resume=args.decision), config=config)

        if "__interrupt__" in result:
            print("=== PAUSED FOR HUMAN APPROVAL ===")
            print(result["__interrupt__"][0].value)
            print(f"\nRun next:\n  uv run python main.py resume --thread {args.thread} --decision approve")
        else:
            print("=== COMPLETED ===")
            print("Decision:", result["decision"].model_dump_json(indent=2))
            print("Final status:", result.get("final_status", result["decision"].action))
            print("Total steps:", result["steps"])


if __name__ == "__main__":
    main()