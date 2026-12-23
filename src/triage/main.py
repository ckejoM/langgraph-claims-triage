from triage.graph import build_graph


def main():
    graph = build_graph()

    # sample_claim = (
    #     "Hi, my name is Marko Petrovic, policy POL-101. "
    #     "Someone hit my parked car yesterday and the repair shop quoted 6000 EUR."
    # )

    sample_claim = (
        "Hi, my name is Marko Petrovic, policy POL-101. "
        "Someone scratched my parked car yesterday, I don't have a repair quote yet."
    )

    result = graph.invoke({"raw_claim": sample_claim})

    print("=== EXTRACTED CLAIM ===")
    print(result["claim"].model_dump_json(indent=2))
    print("\n=== INVESTIGATION ===")
    print(result["investigation"].model_dump_json(indent=2))
    print("\n=== REVIEW DECISION ===")
    print(result["decision"].model_dump_json(indent=2))
    print(f"\nTotal steps: {result['steps']}")


if __name__ == "__main__":
    main()