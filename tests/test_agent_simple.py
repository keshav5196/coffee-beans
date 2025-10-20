"""Simple test to see if agent works."""

from langchain_core.messages import HumanMessage
from agent import agent
from state import AgentState

# Create initial state
state = {
    "messages": [],
    "next_worker": "gather_information",
    "customer_info": {},
    "pain_points": [],
    "info_gathered": False,
    "qualification_data": {},
    "is_qualified_lead": False,
    "discussed_services": [],
    "conversation_stage": "greeting",
    "should_end": False,
    "turn_count": 0,
    "call_sid": "test_session",
}

print("Testing agent with a simple message...")
print("=" * 80)

# Add a user message
state["messages"].append(HumanMessage(content="Hi, I'm interested in your services"))
state["turn_count"] = 1

print("Invoking agent...")
try:
    result = agent.invoke(state)
    print("✓ Agent invoked successfully!")
    print("=" * 80)

    # Get the AI response
    from langchain_core.messages import AIMessage
    ai_messages = [m for m in result["messages"] if isinstance(m, AIMessage)]

    if ai_messages:
        print(f"\nAgent response: {ai_messages[-1].content}")
        print(f"\nConversation stage: {result.get('conversation_stage')}")
        print(f"Next worker: {result.get('next_worker')}")
    else:
        print("⚠️  No AI messages found in result")
        print(f"Result keys: {result.keys()}")
        print(f"Messages: {result['messages']}")

except Exception as e:
    print(f"❌ Error invoking agent: {e}")
    import traceback
    traceback.print_exc()
