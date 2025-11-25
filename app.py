import os
from typing import Optional
from fastapi import FastAPI
from dotenv import load_dotenv
from openinference.instrumentation.google_adk import GoogleADKInstrumentor
from langfuse import get_client
from google.adk.runners import Runner
from google.adk.sessions.database_session_service import DatabaseSessionService
from agent import root_agent
from google.genai import types
import json

APP_NAME="google-adk-agent"
USER_ID="hello-world"

load_dotenv()

GoogleADKInstrumentor().instrument()

app = FastAPI()

lf = get_client()
if not lf.auth_check():
    raise ValueError("Langfuse auht failed")

session_service = DatabaseSessionService(db_url=os.getenv("DB_URL"))

@app.get("/trace-by-adk-event-id")
async def get_trace_by_adk_event_id(session_id: str, adk_event_id: str):
    filters = [
        {
            "type": "string",
            "column": "sessionId",
            "operator": "=",
            "value": session_id,
        },
        {
            "type": "stringObject",
            "column": "metadata",
            "operator": "=",
            "value": adk_event_id,
            "key": "adkEventId"
        }
    ]
    result = await lf.async_api.trace.list(
        page=1,
        limit=1,
        filter=json.dumps(filters)
    )
    return result

@app.post("/generate")
async def generate(query: str, session_id: Optional[str] = None):
    runner = Runner(
        agent=root_agent,
        app_name=APP_NAME,
        session_service=session_service
    )

    s = None
    if session_id:
        s = await session_service.get_session(app_name=APP_NAME, session_id=session_id, user_id=USER_ID)
    if not s:
        s = await session_service.create_session(app_name=APP_NAME, user_id=USER_ID)

    content = types.Content(parts=[types.Part(text=query)], role="user")

    evts = []

    adk_id = None
    with lf.start_as_current_span(name="generate") as lf_span:
        async for event in runner.run_async(
            session_id=s.id,
            user_id=USER_ID,
            new_message=content
        ):
            evts.append(event)
            if event.is_final_response():
                adk_id = event.id

        lf_span.update(metadata={"adkEventId": adk_id})

    return {
        "events": evts,
        "session_id": s.id
    }

@app.get('/events')
async def get_events(session_id: str):
    s = await session_service.get_session(app_name=APP_NAME, session_id=session_id, user_id=USER_ID)
    if not s:
        raise Exception("Could not get session")

    traces = await lf.async_api.trace.list(session_id=session_id)
    traces = (traces.data or []) if traces else []

    def _find_trace_id(adk_event_id: str):
        for t in traces:
            if t.metadata.get("adkEventId") == adk_event_id:
                return t.id
        return None

    full_events = []
    for e in s.events:
        t_id = _find_trace_id(e.id) if e.author != "user" else None
        full_events.append({"event": e, "trace_id": t_id})

    return full_events