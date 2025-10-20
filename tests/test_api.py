"""Tests for FastAPI endpoints."""

import pytest
from fastapi.testclient import TestClient

# Note: These tests require API keys to be set
# For unit testing without API calls, mock the agent


@pytest.fixture
def client():
    """Create test client."""
    from main import app
    return TestClient(app)


class TestHealthEndpoints:
    """Test health and utility endpoints."""

    def test_root_endpoint(self, client):
        """Test root endpoint returns API information."""
        response = client.get("/")

        assert response.status_code == 200
        data = response.json()
        assert "name" in data
        assert "version" in data
        assert "endpoints" in data

    def test_health_check(self, client):
        """Test health check endpoint."""
        response = client.get("/health")

        assert response.status_code == 200
        data = response.json()
        assert "status" in data
        assert data["status"] == "healthy"
        assert "active_sessions" in data


class TestTwilioEndpoints:
    """Test Twilio webhook endpoints."""

    def test_outbound_endpoint_returns_twiml(self, client):
        """Test outbound call endpoint returns valid TwiML."""
        response = client.post(
            "/voice/outbound",
            data={"CallSid": "test-call-123"},
        )

        assert response.status_code == 200
        assert response.headers["content-type"] == "application/xml"
        assert b"<Response>" in response.content
        assert b"<Gather>" in response.content

    def test_process_endpoint_structure(self, client):
        """Test process endpoint accepts required parameters."""
        # This will fail without valid API keys, but tests endpoint structure
        response = client.post(
            "/voice/process",
            data={
                "CallSid": "test-call-456",
                "SpeechResult": "Yes, I have time",
            },
        )

        # Will return TwiML even if agent fails
        assert response.status_code == 200
        assert b"<Response>" in response.content

    def test_status_callback_endpoint(self, client):
        """Test status callback endpoint."""
        response = client.post(
            "/voice/status",
            data={
                "CallSid": "test-call-789",
                "CallStatus": "completed",
            },
        )

        assert response.status_code == 200
        assert response.text == "OK"


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
