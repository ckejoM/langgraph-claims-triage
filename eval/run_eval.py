import json
import time
from pathlib import Path
from langgraph.checkpoint.sqlite import SqliteSaver
from triage.graph import build_graph

CLAIMS_FILE = Path(__file__).resolve().parent / "claims.json"

def main():
    cases = json.loads(CLAIMS_FILE.read_text(encoding="utf-8"))
    results = []

    with SqliteSaver.from_conn_string(":memory:") as checkpointer:
        graph = build_graph(checkpointer=checkpointer)

        for case in cases:
            config = {"configurable": {"thread_id": f"eval-{case['id']}"}}
            start = time.perf_counter()
            try:
                out = graph.invoke({"raw_claim": case["text"]}, config=config)
                elapsed = time.perf_counter() - start
                actual = out["decision"].action
                steps = out["steps"]
                terminated = True
            except Exception as exc:
                elapsed = time.perf_counter() - start
                actual = f"ERROR: {exc}"
                steps = 0
                terminated = False

            looped = steps > 3
            matched = actual == case["expected_action"]
            results.append({
                "id": case["id"],
                "expected": case["expected_action"],
                "actual": actual,
                "matched": matched,
                "steps": steps,
                "looped": looped,
                "terminated": terminated,
                "latency_s": round(elapsed, 2),
            })
            status = "PASS" if matched else "FAIL"
            print(
                f"{case['id']} [{status}] expected={case['expected_action']:<8} "
                f"actual={actual:<8} steps={steps} loop={looped} ({elapsed:.2f}s)"
            )

    total = len(results)
    correct = sum(r["matched"] for r in results)
    terminated_count = sum(r["terminated"] for r in results)
    loop_count = sum(r["looped"] for r in results)
    avg_steps = sum(r["steps"] for r in results) / total

    print("\n=== EVAL SUMMARY ===")
    print(f"Decision accuracy : {correct}/{total} ({correct / total:.0%})")
    print(f"Termination rate  : {terminated_count}/{total} ({terminated_count / total:.0%})")
    print(f"Loop-back runs    : {loop_count}/{total}")
    print(f"Average steps     : {avg_steps:.2f}")


if __name__ == "__main__":
    main()