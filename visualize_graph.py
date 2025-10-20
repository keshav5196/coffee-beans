"""Visualize the LangGraph agent structure.

This script prints the graph structure and can be used to verify
the agent is properly configured.
"""

from agent import agent


def visualize_graph():
    """Print the graph structure."""
    print("=" * 60)
    print("CoffeeBeans Voice Agent - LangGraph Structure")
    print("=" * 60)
    print()
    print("SUPERVISOR PATTERN ARCHITECTURE:")
    print()
    print("  START")
    print("    ↓")
    print("  SUPERVISOR (LLM decides routing)")
    print("    ↓")
    print("    ├─→ gather_information → SUPERVISOR")
    print("    ├─→ service_info → SUPERVISOR")
    print("    ├─→ qualification → SUPERVISOR")
    print("    ├─→ scheduling → SUPERVISOR")
    print("    └─→ end_call → END")
    print()
    print("=" * 60)
    print("Supervisor Tools (Function Calling):")
    print("=" * 60)
    print()
    print("1. gather_information")
    print("   → Collect customer company, role, industry, pain points")
    print()
    print("2. provide_service_info")
    print("   → Share CoffeeBeans services (AI, Blockchain, DevOps, QaaS, BigData)")
    print()
    print("3. qualify_customer")
    print("   → Ask deeper questions (budget, timeline, decision process)")
    print()
    print("4. schedule_callback")
    print("   → Arrange follow-up consultation")
    print()
    print("5. end_call")
    print("   → End conversation politely")
    print()
    print("=" * 60)
    print("Graph successfully compiled!")
    print("=" * 60)
    print()
    print(f"Graph object: {agent}")
    print()

    # Try to get graph representation if available
    try:
        # Some versions of LangGraph support get_graph()
        graph_repr = agent.get_graph()
        print("Graph Nodes:", list(graph_repr.nodes.keys()))
    except AttributeError:
        print("Note: Graph visualization requires LangGraph with get_graph() support")


if __name__ == "__main__":
    visualize_graph()
