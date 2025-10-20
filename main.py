"""FastAPI application for CoffeeBeans voice agent with Twilio integration."""

from fastapi import FastAPI, Form, Request
from fastapi.responses import Response
from twilio.twiml.voice_response import VoiceResponse, Gather
from langchain_core.messages import HumanMessage

from agent import agent
from session import session_manager
from config import settings
from prompts import GREETING_MESSAGE


# =============================================================================
# FASTAPI APP SETUP
# =============================================================================

app = FastAPI(
    title="CoffeeBeans Voice Agent",
    description="Outbound voice agent using LangGraph supervisor pattern",
    version="0.1.0",
)


# =============================================================================
# TWILIO WEBHOOK ENDPOINTS
# =============================================================================

@app.post("/voice/outbound")
async def handle_outbound_call(request: Request):
    """Handle initial outbound call - send greeting.

    This endpoint is called when Twilio connects an outbound call.
    """
    # Get Twilio call identifier
    form_data = await request.form()
    call_sid = form_data.get("CallSid", "unknown")

    # Create new session
    state = session_manager.create_session(call_sid)

    # Create TwiML response with greeting
    response = VoiceResponse()

    # Use Gather to collect speech input
    gather = Gather(
        input="speech",
        action="/voice/process",
        timeout=3,
        speech_timeout="auto",
        language="en-US",
    )

    # Say the greeting
    gather.say(GREETING_MESSAGE, voice="Polly.Joanna")

    response.append(gather)

    # If no input, prompt again
    response.say("I didn't catch that. Are you there?", voice="Polly.Joanna")

    return Response(content=str(response), media_type="application/xml")


@app.post("/voice/process")
async def process_speech(
    request: Request,
    SpeechResult: str = Form(default=""),
    CallSid: str = Form(...),
):
    """Process user speech and generate agent response.

    This endpoint is called after user speaks (from Gather).
    """
    # Get or create session
    state = session_manager.get_session(CallSid)

    if state is None:
        # Session expired or doesn't exist - end call gracefully
        response = VoiceResponse()
        response.say(
            "I'm sorry, our session has expired. Please call back. Goodbye!",
            voice="Polly.Joanna"
        )
        response.hangup()
        return Response(content=str(response), media_type="application/xml")

    # Add user message to state
    if SpeechResult:
        state["messages"].append(HumanMessage(content=SpeechResult))
        state["turn_count"] = state.get("turn_count", 0) + 1

    # Run through LangGraph agent
    try:
        updated_state = agent.invoke(state)

        # Update session
        session_manager.update_session(CallSid, updated_state)

        # Get the last AI message
        ai_messages = [
            m for m in updated_state["messages"]
            if hasattr(m, "content") and m.type == "ai"
        ]
        agent_response = ai_messages[-1].content if ai_messages else "I'm sorry, I didn't understand that."

        # Create TwiML response
        response = VoiceResponse()

        # Check if we should end the call
        if updated_state.get("should_end") or updated_state.get("next_worker") == "end_call":
            # End call
            response.say(agent_response, voice="Polly.Joanna")
            response.say("Thank you for your time. Goodbye!", voice="Polly.Joanna")
            response.hangup()
            session_manager.delete_session(CallSid)
        else:
            # Continue conversation - gather next input
            gather = Gather(
                input="speech",
                action="/voice/process",
                timeout=3,
                speech_timeout="auto",
                language="en-US",
            )
            gather.say(agent_response, voice="Polly.Joanna")
            response.append(gather)

            # Fallback if no response
            response.say("Are you still there?", voice="Polly.Joanna")
            response.redirect("/voice/process")

        return Response(content=str(response), media_type="application/xml")

    except Exception as e:
        # Error handling
        print(f"Error processing speech: {e}")
        response = VoiceResponse()
        response.say(
            "I'm sorry, I'm experiencing technical difficulties. Please try again later.",
            voice="Polly.Joanna"
        )
        response.hangup()
        session_manager.delete_session(CallSid)
        return Response(content=str(response), media_type="application/xml")


@app.post("/voice/status")
async def call_status(request: Request):
    """Handle call status callbacks from Twilio.

    Optional endpoint to track call completion, errors, etc.
    """
    form_data = await request.form()
    call_sid = form_data.get("CallSid")
    call_status = form_data.get("CallStatus")

    print(f"Call {call_sid} status: {call_status}")

    # Clean up session if call completed
    if call_status in ["completed", "busy", "no-answer", "failed", "canceled"]:
        session_manager.delete_session(call_sid)

    return Response(content="OK")


# =============================================================================
# UTILITY ENDPOINTS
# =============================================================================

@app.get("/health")
async def health_check():
    """Health check endpoint."""
    active_sessions = session_manager.get_active_session_count()
    return {
        "status": "healthy",
        "active_sessions": active_sessions,
        "groq_model": settings.groq_model,
    }


@app.get("/")
async def root():
    """Root endpoint with API information."""
    return {
        "name": "CoffeeBeans Voice Agent",
        "version": "0.1.0",
        "description": "Outbound voice agent using LangGraph supervisor pattern",
        "endpoints": {
            "outbound_call": "/voice/outbound",
            "process_speech": "/voice/process",
            "call_status": "/voice/status",
            "health": "/health",
            "docs": "/docs",
        }
    }


# =============================================================================
# RUN SERVER
# =============================================================================

if __name__ == "__main__":
    import uvicorn

    uvicorn.run(
        "main:app",
        host=settings.app_host,
        port=settings.app_port,
        reload=settings.debug,
    )
