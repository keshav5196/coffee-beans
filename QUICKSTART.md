# Quick Start Guide

## Setup (5 minutes)

### 1. Configure Environment

```bash
# Copy environment template
cp .env.example .env

# Edit .env and add your API keys
# Get Groq API key: https://console.groq.com (FREE)
# Get Twilio trial: https://console.twilio.com (FREE)
```

### 2. Install Dependencies

```bash
# uv automatically creates venv and installs dependencies
uv sync
```

### 3. Test the Agent Locally

```bash
# Visualize the graph structure
uv run python visualize_graph.py

# Run tests
uv run pytest tests/test_agent.py -v
```

### 4. Test Agent Conversation (Without Twilio)

Create a test script `test_conversation.py`:

```python
from agent import agent
from langchain_core.messages import HumanMessage

# Initial state
state = {
    "messages": [HumanMessage(content="Yes, I have a few minutes")],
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
    "call_sid": "test-123",
}

# Run agent
result = agent.invoke(state)

# See response
print("\nAgent response:")
print(result["messages"][-1].content)
print(f"\nNext worker: {result['next_worker']}")
```

Run it:
```bash
uv run python test_conversation.py
```

## Running with Twilio

### 1. Start the Server

```bash
uv run python main.py
```

Server runs at `http://localhost:8000`

### 2. Expose with ngrok

```bash
# Install ngrok: https://ngrok.com/download
ngrok http 8000
```

Copy the ngrok URL (e.g., `https://abc123.ngrok.io`)

### 3. Configure Twilio

1. Go to Twilio Console → Phone Numbers
2. Click your phone number
3. Under "Voice Configuration":
   - Webhook: `https://your-ngrok-url.ngrok.io/voice/outbound`
   - Method: POST
4. Under "Status Callback":
   - URL: `https://your-ngrok-url.ngrok.io/voice/status`

### 4. Make a Test Call

In Twilio Console:
1. Go to Phone Numbers → Manage → Active numbers
2. Click "Make a Test Call"
3. Or use Twilio API to make outbound call

## Key Files

- `agent.py` - LangGraph supervisor + worker nodes ⭐
- `main.py` - FastAPI server with Twilio webhooks
- `state.py` - Conversation state schema
- `prompts.py` - All prompts and CoffeeBeans data
- `session.py` - Session management
- `config.py` - Settings

## Interview Prep

### Key Talking Points

1. **Supervisor Pattern**: LLM routes to specialized workers via function calling
2. **State Management**: Maintains context across stateless webhooks
3. **Modularity**: Each worker is independent and testable
4. **Scalability**: Easy to add new workers without changing graph structure

### Demo Flow

1. Show `visualize_graph.py` output
2. Walk through `agent.py` - explain supervisor and workers
3. Explain routing logic in `route_supervisor()`
4. Show how state flows through nodes
5. Run test to demonstrate conversation

### Extension Ideas

- Add human-in-the-loop escalation
- Parallel worker execution
- Persist conversations (LangGraph checkpointer)
- Add RAG for dynamic service info
- Implement LangSmith tracing

## Troubleshooting

**Tests failing with "Field required" errors?**
```bash
cp .env.test .env
```

**Graph compilation errors?**
Check that all conditional edges have proper mappings.

**Twilio webhook not working?**
1. Check ngrok is running
2. Verify webhook URL in Twilio console
3. Check server logs for errors

## Next Steps

1. Get API keys
2. Test locally with `test_conversation.py`
3. Set up Twilio webhook
4. Make test call
5. Iterate on prompts based on results

Good luck with your interview! 🚀
