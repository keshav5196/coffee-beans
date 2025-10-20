"""LangGraph agent with supervisor pattern for voice conversations."""

from typing import Literal
from langchain_core.messages import HumanMessage, AIMessage, SystemMessage
from langchain_groq import ChatGroq
from langgraph.graph import StateGraph, END
from langgraph.prebuilt import ToolNode

from config import settings
from state import AgentState
from prompts import (
    SUPERVISOR_PROMPT,
    INFORMATION_GATHERING_PROMPT,
    SERVICE_INFO_PROMPT,
    QUALIFICATION_PROMPT,
    SCHEDULING_PROMPT,
    COFFEEBEANS_SERVICES,
    get_service_info_for_prompt,
)


# =============================================================================
# LLM SETUP
# =============================================================================

llm = ChatGroq(
    model=settings.groq_model,
    api_key=settings.groq_api_key,
    temperature=0.7,
)


# =============================================================================
# SUPERVISOR TOOLS DEFINITION
# =============================================================================

def gather_information_tool(state: AgentState) -> dict:
    """Tool to gather customer information."""
    return {"name": "gather_information"}


def provide_service_info_tool(service_type: str = "General") -> dict:
    """Tool to provide service information.

    Args:
        service_type: Type of service (AI, Blockchain, DevOps, QaaS, BigData, or General)
    """
    return {"name": "provide_service_info", "service_type": service_type}


def qualify_customer_tool() -> dict:
    """Tool to qualify the customer."""
    return {"name": "qualify_customer"}


def schedule_callback_tool() -> dict:
    """Tool to schedule a callback."""
    return {"name": "schedule_callback"}


def end_call_tool() -> dict:
    """Tool to end the call."""
    return {"name": "end_call"}


# Define tools for function calling
supervisor_tools = [
    {
        "type": "function",
        "function": {
            "name": "gather_information",
            "description": "Ask customer about their company, role, industry, and challenges. Use this FIRST when customer agrees to chat. Only call once per conversation.",
            "parameters": {
                "type": "object",
                "properties": {},
                "required": []
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "provide_service_info",
            "description": "Provide information about CoffeeBeans services, tailored to customer's industry and needs if known.",
            "parameters": {
                "type": "object",
                "properties": {
                    "service_type": {
                        "type": "string",
                        "enum": ["AI", "Blockchain", "DevOps", "QaaS", "BigData", "General"],
                        "description": "The type of service to discuss"
                    }
                },
                "required": []
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "qualify_customer",
            "description": "Ask deeper qualifying questions about budget, timeline, and decision process. Use after customer shows strong interest.",
            "parameters": {
                "type": "object",
                "properties": {},
                "required": []
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "schedule_callback",
            "description": "Schedule a follow-up call or consultation. Use when customer is busy or wants to continue later.",
            "parameters": {
                "type": "object",
                "properties": {},
                "required": []
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "end_call",
            "description": "End the conversation politely. Use when customer wants to disconnect or conversation is complete.",
            "parameters": {
                "type": "object",
                "properties": {},
                "required": []
            }
        }
    }
]


# =============================================================================
# SUPERVISOR NODE
# =============================================================================

def supervisor_node(state: AgentState) -> AgentState:
    """Supervisor that decides which worker node to call next.

    Uses function calling to intelligently route to appropriate worker.
    """
    # Build context for supervisor
    context_parts = [
        f"Turn count: {state.get('turn_count', 0)}",
        f"Conversation stage: {state.get('conversation_stage', 'greeting')}",
        f"Info gathered: {state.get('info_gathered', False)}",
    ]

    if state.get('customer_info'):
        context_parts.append(f"Customer info: {state['customer_info']}")

    if state.get('pain_points'):
        context_parts.append(f"Pain points: {state['pain_points']}")

    if state.get('discussed_services'):
        context_parts.append(f"Discussed services: {state['discussed_services']}")

    context = "\n".join(context_parts)

    # Create messages for supervisor
    messages = [
        SystemMessage(content=SUPERVISOR_PROMPT),
        SystemMessage(content=f"Current context:\n{context}"),
    ]
    messages.extend(state["messages"])

    # Call LLM with function calling
    response = llm.bind_tools(supervisor_tools).invoke(messages)

    # Extract function call if present
    next_worker = "provide_service_info"  # Default

    if response.tool_calls:
        tool_call = response.tool_calls[0]
        next_worker = tool_call["name"]

        # Store any parameters (like service_type)
        if "service_type" in tool_call.get("args", {}):
            state["service_type"] = tool_call["args"]["service_type"]

    # Update state
    state["next_worker"] = next_worker

    return state


# =============================================================================
# WORKER NODES
# =============================================================================

def information_gathering_node(state: AgentState) -> AgentState:
    """Gather initial information about the customer."""
    # Don't ask again if we already gathered info
    if state.get("info_gathered"):
        state["next_worker"] = "provide_service_info"
        return state

    # Create prompt for information gathering
    messages = [
        SystemMessage(content=INFORMATION_GATHERING_PROMPT),
    ]

    # Get the last user message for context
    user_messages = [m for m in state["messages"] if isinstance(m, HumanMessage)]
    if user_messages:
        messages.append(user_messages[-1])

    # Generate response
    response = llm.invoke(messages)

    # Add AI response to messages
    state["messages"].append(AIMessage(content=response.content))

    # Try to extract info from conversation
    # In a real system, you'd use NER or structured extraction here
    # For now, we'll just mark it as attempted
    state["info_gathered"] = True
    state["conversation_stage"] = "discovery"

    return state


def service_info_node(state: AgentState) -> AgentState:
    """Provide information about CoffeeBeans services."""
    # Build personalized context
    context_parts = [get_service_info_for_prompt()]

    if state.get("customer_info"):
        customer_info = state["customer_info"]
        context_parts.append(f"\nCustomer context:")
        context_parts.append(f"- Company: {customer_info.get('company_name', 'Unknown')}")
        context_parts.append(f"- Role: {customer_info.get('role', 'Unknown')}")
        context_parts.append(f"- Industry: {customer_info.get('industry', 'Unknown')}")

    if state.get("pain_points"):
        context_parts.append(f"- Pain points: {', '.join(state['pain_points'])}")

    service_type = state.get("service_type", "General")
    context_parts.append(f"\nFocus on: {service_type}")

    context = "\n".join(context_parts)

    # Create prompt
    prompt = SERVICE_INFO_PROMPT.format(services_data=context)
    messages = [
        SystemMessage(content=prompt),
    ]

    # Get last user message
    user_messages = [m for m in state["messages"] if isinstance(m, HumanMessage)]
    if user_messages:
        messages.append(user_messages[-1])

    # Generate response
    response = llm.invoke(messages)

    # Add to discussed services
    if service_type not in state.get("discussed_services", []):
        if "discussed_services" not in state:
            state["discussed_services"] = []
        state["discussed_services"].append(service_type)

    # Add AI response
    state["messages"].append(AIMessage(content=response.content))
    state["conversation_stage"] = "presentation"

    return state


def qualification_node(state: AgentState) -> AgentState:
    """Ask qualifying questions to assess lead quality."""
    messages = [
        SystemMessage(content=QUALIFICATION_PROMPT),
    ]

    # Add context about what we know
    if state.get("customer_info") or state.get("pain_points"):
        context = "What we know: "
        if state.get("customer_info"):
            context += f"Company: {state['customer_info']}, "
        if state.get("pain_points"):
            context += f"Challenges: {state['pain_points']}"
        messages.append(SystemMessage(content=context))

    # Get last user message
    user_messages = [m for m in state["messages"] if isinstance(m, HumanMessage)]
    if user_messages:
        messages.append(user_messages[-1])

    # Generate response
    response = llm.invoke(messages)

    # Add AI response
    state["messages"].append(AIMessage(content=response.content))
    state["conversation_stage"] = "qualification"

    return state


def scheduling_node(state: AgentState) -> AgentState:
    """Schedule a callback or next meeting."""
    messages = [
        SystemMessage(content=SCHEDULING_PROMPT),
    ]

    # Get last user message
    user_messages = [m for m in state["messages"] if isinstance(m, HumanMessage)]
    if user_messages:
        messages.append(user_messages[-1])

    # Generate response
    response = llm.invoke(messages)

    # Add AI response
    state["messages"].append(AIMessage(content=response.content))
    state["conversation_stage"] = "closing"
    state["should_end"] = True  # After scheduling, prepare to end

    return state


# =============================================================================
# ROUTING FUNCTIONS
# =============================================================================

def route_supervisor(
    state: AgentState,
) -> Literal["gather_information", "service_info", "qualification", "scheduling", "end"]:
    """Route from supervisor to appropriate worker node."""
    next_worker = state.get("next_worker", "service_info")

    # Map supervisor decisions to node names
    routing_map = {
        "gather_information": "gather_information",
        "provide_service_info": "service_info",
        "qualify_customer": "qualification",
        "schedule_callback": "scheduling",
        "end_call": "end",
    }

    return routing_map.get(next_worker, "service_info")


def should_continue(state: AgentState) -> Literal["supervisor", "end"]:
    """Decide if conversation should continue after worker node.

    In request-response mode (notebook/HTTP), we end after each worker completes
    so the user can provide the next message. Each user message triggers a new
    invoke cycle: supervisor -> worker -> end.
    """
    # Always end after worker completes - wait for next user message
    # This prevents infinite loops in request-response patterns
    return "end"


# =============================================================================
# GRAPH CONSTRUCTION
# =============================================================================

def create_agent() -> StateGraph:
    """Create and compile the LangGraph agent with supervisor pattern."""
    # Initialize graph
    workflow = StateGraph(AgentState)

    # Add nodes
    workflow.add_node("supervisor", supervisor_node)
    workflow.add_node("gather_information", information_gathering_node)
    workflow.add_node("service_info", service_info_node)
    workflow.add_node("qualification", qualification_node)
    workflow.add_node("scheduling", scheduling_node)

    # Set entry point
    workflow.set_entry_point("supervisor")

    # Add conditional edges from supervisor to workers
    workflow.add_conditional_edges(
        "supervisor",
        route_supervisor,
        {
            "gather_information": "gather_information",
            "service_info": "service_info",
            "qualification": "qualification",
            "scheduling": "scheduling",
            "end": END,
        }
    )

    # All worker nodes return to supervisor for next decision
    workflow.add_conditional_edges(
        "gather_information",
        should_continue,
        {"supervisor": "supervisor", "end": END}
    )
    workflow.add_conditional_edges(
        "service_info",
        should_continue,
        {"supervisor": "supervisor", "end": END}
    )
    workflow.add_conditional_edges(
        "qualification",
        should_continue,
        {"supervisor": "supervisor", "end": END}
    )
    workflow.add_conditional_edges(
        "scheduling",
        should_continue,
        {"supervisor": "supervisor", "end": END}
    )

    # Compile the graph
    return workflow.compile()


# Create the agent instance
agent = create_agent()
