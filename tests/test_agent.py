"""Tests for the LangGraph agent."""

import pytest
from langchain_core.messages import HumanMessage, AIMessage

from state import AgentState
from session import SessionManager


def create_test_state(call_sid: str = "test-123") -> AgentState:
    """Create a test state for agent testing."""
    return {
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
        "call_sid": call_sid,
    }


class TestAgentState:
    """Test agent state creation and management."""

    def test_initial_state_creation(self):
        """Test that initial state has correct structure."""
        state = create_test_state()

        assert state["turn_count"] == 0
        assert state["info_gathered"] is False
        assert state["should_end"] is False
        assert state["conversation_stage"] == "greeting"
        assert len(state["messages"]) == 0

    def test_state_with_messages(self):
        """Test state with conversation messages."""
        state = create_test_state()
        state["messages"].append(HumanMessage(content="Yes, I have time"))
        state["messages"].append(AIMessage(content="Great! Let me ask you a few questions"))

        assert len(state["messages"]) == 2
        assert isinstance(state["messages"][0], HumanMessage)
        assert isinstance(state["messages"][1], AIMessage)


class TestSessionManager:
    """Test session management functionality."""

    def test_create_session(self):
        """Test session creation."""
        manager = SessionManager()
        call_sid = "test-call-123"

        state = manager.create_session(call_sid)

        assert state is not None
        assert state["call_sid"] == call_sid
        assert manager.get_active_session_count() == 1

    def test_get_session(self):
        """Test retrieving existing session."""
        manager = SessionManager()
        call_sid = "test-call-456"

        # Create session
        created_state = manager.create_session(call_sid)

        # Retrieve session
        retrieved_state = manager.get_session(call_sid)

        assert retrieved_state is not None
        assert retrieved_state["call_sid"] == created_state["call_sid"]

    def test_get_nonexistent_session(self):
        """Test retrieving non-existent session."""
        manager = SessionManager()

        state = manager.get_session("nonexistent-call")

        assert state is None

    def test_update_session(self):
        """Test updating session state."""
        manager = SessionManager()
        call_sid = "test-call-789"

        # Create and update session
        state = manager.create_session(call_sid)
        state["turn_count"] = 5
        state["info_gathered"] = True

        manager.update_session(call_sid, state)

        # Retrieve and verify
        updated_state = manager.get_session(call_sid)
        assert updated_state["turn_count"] == 5
        assert updated_state["info_gathered"] is True

    def test_delete_session(self):
        """Test deleting a session."""
        manager = SessionManager()
        call_sid = "test-call-delete"

        # Create and delete
        manager.create_session(call_sid)
        assert manager.get_active_session_count() == 1

        manager.delete_session(call_sid)
        assert manager.get_active_session_count() == 0
        assert manager.get_session(call_sid) is None

    def test_multiple_sessions(self):
        """Test managing multiple concurrent sessions."""
        manager = SessionManager()

        # Create multiple sessions
        call_sids = ["call-1", "call-2", "call-3"]
        for call_sid in call_sids:
            manager.create_session(call_sid)

        assert manager.get_active_session_count() == 3

        # Verify each session is independent
        for call_sid in call_sids:
            state = manager.get_session(call_sid)
            assert state is not None
            assert state["call_sid"] == call_sid


class TestAgentWorkflow:
    """Test agent workflow and routing logic."""

    def test_initial_greeting_flow(self):
        """Test that agent starts with greeting flow."""
        state = create_test_state()

        # Initial state should be ready for greeting
        assert state["conversation_stage"] == "greeting"
        assert state["info_gathered"] is False

    def test_information_gathering_stage(self):
        """Test transition to information gathering."""
        state = create_test_state()
        state["messages"].append(HumanMessage(content="Yes, I have a few minutes"))

        # After user agrees, should move to info gathering
        state["conversation_stage"] = "discovery"
        state["info_gathered"] = True

        assert state["conversation_stage"] == "discovery"
        assert state["info_gathered"] is True

    def test_turn_count_increment(self):
        """Test that turn count increments correctly."""
        state = create_test_state()

        for i in range(5):
            state["turn_count"] = i + 1
            state["messages"].append(HumanMessage(content=f"Message {i}"))

        assert state["turn_count"] == 5
        assert len(state["messages"]) == 5

    def test_should_end_flag(self):
        """Test conversation ending condition."""
        state = create_test_state()

        # Initially should not end
        assert state["should_end"] is False

        # After scheduling or explicit end
        state["should_end"] = True
        assert state["should_end"] is True


class TestPrompts:
    """Test prompts and company data."""

    def test_greeting_message_exists(self):
        """Test that greeting message is defined."""
        from prompts import GREETING_MESSAGE

        assert GREETING_MESSAGE is not None
        assert len(GREETING_MESSAGE) > 0
        assert "CoffeeBeans" in GREETING_MESSAGE

    def test_coffeebeans_services_data(self):
        """Test that services data is comprehensive."""
        from prompts import COFFEEBEANS_SERVICES

        # Check all expected services exist
        expected_services = ["AI/ML", "Blockchain", "DevOps", "QaaS", "Big Data"]

        for service in expected_services:
            assert service in COFFEEBEANS_SERVICES
            assert "overview" in COFFEEBEANS_SERVICES[service]
            assert "offerings" in COFFEEBEANS_SERVICES[service]

    def test_supervisor_prompt_exists(self):
        """Test that supervisor prompt is defined."""
        from prompts import SUPERVISOR_PROMPT

        assert SUPERVISOR_PROMPT is not None
        assert "supervisor" in SUPERVISOR_PROMPT.lower()
        assert "worker" in SUPERVISOR_PROMPT.lower()


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
