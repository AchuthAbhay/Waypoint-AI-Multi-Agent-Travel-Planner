from pathlib import Path
import json
import queue
import re
import threading
import traceback

import groq

import uvicorn
from fastapi import FastAPI, Request
from fastapi.responses import HTMLResponse, JSONResponse, Response, StreamingResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from pydantic import BaseModel, Field

from backend import (
    NoPendingApprovalError,
    NoPendingQuestionError,
    answer_clarification,
    run_travel_agent,
    resume_travel_agent,
    stream_clarification,
    stream_resume_travel_agent,
    stream_travel_agent,
)

BASE_DIR = Path(__file__).resolve().parent

app = FastAPI(
    title="Waypoint AI",
    description=(
        "LangGraph Multi-Agent Travel Planner with Supervisor, Guardrails, "
        "Human-in-the-Loop, and FastAPI Frontend"
    ),
    version="2.0.0",
)

app.mount(
    "/static",
    StaticFiles(directory=str(BASE_DIR / "static")),
    name="static",
)

templates = Jinja2Templates(directory=str(BASE_DIR / "templates"))


def _rate_limit_message(exc: Exception) -> str | None:
    """A friendly message when every Groq model is out of quota."""
    if not isinstance(exc, groq.RateLimitError):
        return None
    wait = re.search(r"try again in (\w[\w.]*?)\.?(?:\s|$)", str(exc))
    when = ""
    if wait:
        # "2m6.14s" -> "2m6s"
        when = " Please try again in about " + re.sub(r"[.]\d+", "", wait.group(1)) + "."
    return "The AI service's usage limit has been reached." + when


def _rate_limited(exc: Exception) -> JSONResponse | None:
    message = _rate_limit_message(exc)
    if message is None:
        return None
    return JSONResponse(status_code=429, content={"success": False, "error": message})


def _error(status: int, message: str) -> JSONResponse:
    return JSONResponse(status_code=status, content={"success": False, "error": message})


# How often to send an SSE comment while an agent is busy, so proxies do not
# close a connection that is quiet during a long LLM call.
KEEPALIVE_SECONDS = 10


def _event_stream(events) -> StreamingResponse:
    """
    Send workflow events as Server-Sent Events.

    The graph runs in its own thread and hands events over a queue, so the
    response can send keep-alives while a single step takes a long time.
    """
    done = object()
    channel: queue.Queue = queue.Queue()

    def run() -> None:
        try:
            for event in events:
                channel.put(event)
        except Exception as exc:
            message = _rate_limit_message(exc)
            if message is None:
                print("STREAM ERROR:", exc)
                traceback.print_exc()
            channel.put({
                "type": "error",
                "status": 429 if message else 500,
                "error": message or str(exc),
            })
        finally:
            channel.put(done)

    threading.Thread(target=run, daemon=True).start()

    def body():
        while True:
            try:
                item = channel.get(timeout=KEEPALIVE_SECONDS)
            except queue.Empty:
                yield ": keep-alive\n\n"
                continue
            if item is done:
                return
            yield f"data: {json.dumps(item, ensure_ascii=False, default=str)}\n\n"

    return StreamingResponse(
        body(),
        media_type="text/event-stream",
        # no-transform/X-Accel-Buffering stop proxies from buffering the stream.
        headers={"Cache-Control": "no-cache, no-transform", "X-Accel-Buffering": "no"},
    )


class TravelRequest(BaseModel):
    message: str
    # Accepted for backwards compatibility but ignored: every new travel
    # request starts its own thread.
    thread_id: str | None = None


class ClarificationAnswer(BaseModel):
    thread_id: str = Field(min_length=1)
    answer: str


class ApprovalRequest(BaseModel):
    thread_id: str = Field(min_length=1)
    approved: bool
    feedback: str = ""


@app.get("/", response_class=HTMLResponse)
async def home(request: Request):
    return templates.TemplateResponse(
        request=request,
        name="index.html",
        context={},
    )


# These endpoints are plain `def` (not `async def`) on purpose: the agent
# workflow is synchronous and long-running, so FastAPI runs it in a worker
# thread instead of blocking the event loop for every other request.
@app.post("/api/travel")
def travel_planner(request_data: TravelRequest):
    try:
        user_message = request_data.message.strip()

        if not user_message:
            return JSONResponse(
                status_code=400,
                content={
                    "success": False,
                    "error": "Message cannot be empty.",
                },
            )

        result = run_travel_agent(user_input=user_message)

        return JSONResponse(
            content={
                "success": True,
                **result,
            }
        )

    except Exception as exc:
        if (limited := _rate_limited(exc)) is not None:
            return limited
        print("ERROR:", exc)
        traceback.print_exc()

        return JSONResponse(
            status_code=500,
            content={
                "success": False,
                "error": str(exc),
            },
        )


@app.post("/api/travel/approve")
def approve_travel_plan(request_data: ApprovalRequest):
    try:
        if not request_data.approved and not request_data.feedback.strip():
            return JSONResponse(
                status_code=400,
                content={
                    "success": False,
                    "error": "Please provide revision feedback when rejecting the draft.",
                },
            )

        result = resume_travel_agent(
            thread_id=request_data.thread_id,
            approved=request_data.approved,
            feedback=request_data.feedback,
        )

        return JSONResponse(
            content={
                "success": True,
                **result,
            }
        )

    except NoPendingApprovalError as exc:
        return JSONResponse(
            status_code=409,
            content={
                "success": False,
                "error": str(exc),
            },
        )

    except Exception as exc:
        if (limited := _rate_limited(exc)) is not None:
            return limited
        print("APPROVAL ERROR:", exc)
        traceback.print_exc()

        return JSONResponse(
            status_code=500,
            content={
                "success": False,
                "error": str(exc),
            },
        )


@app.post("/api/travel/clarify")
def clarify_travel_request(request_data: ClarificationAnswer):
    try:
        if not request_data.answer.strip():
            return JSONResponse(
                status_code=400,
                content={"success": False, "error": "Please answer the question."},
            )

        result = answer_clarification(
            thread_id=request_data.thread_id,
            answer=request_data.answer,
        )
        return JSONResponse(content={"success": True, **result})

    except NoPendingQuestionError as exc:
        return JSONResponse(
            status_code=409,
            content={"success": False, "error": str(exc)},
        )

    except Exception as exc:
        if (limited := _rate_limited(exc)) is not None:
            return limited
        print("CLARIFY ERROR:", exc)
        traceback.print_exc()
        return JSONResponse(
            status_code=500,
            content={"success": False, "error": str(exc)},
        )


# Streaming versions of the three endpoints above: the same validation and
# result, plus progress events while the agents work. Validation errors are
# returned as normal JSON before the stream starts.
@app.post("/api/travel/stream")
def travel_planner_stream(request_data: TravelRequest):
    user_message = request_data.message.strip()
    if not user_message:
        return _error(400, "Message cannot be empty.")
    return _event_stream(stream_travel_agent(user_message))


@app.post("/api/travel/approve/stream")
def approve_travel_plan_stream(request_data: ApprovalRequest):
    if not request_data.approved and not request_data.feedback.strip():
        return _error(400, "Please provide revision feedback when rejecting the draft.")
    try:
        events = stream_resume_travel_agent(
            request_data.thread_id, request_data.approved, request_data.feedback
        )
    except NoPendingApprovalError as exc:
        return _error(409, str(exc))
    return _event_stream(events)


@app.post("/api/travel/clarify/stream")
def clarify_travel_request_stream(request_data: ClarificationAnswer):
    if not request_data.answer.strip():
        return _error(400, "Please answer the question.")
    try:
        events = stream_clarification(request_data.thread_id, request_data.answer)
    except NoPendingQuestionError as exc:
        return _error(409, str(exc))
    return _event_stream(events)


@app.get("/health")
async def health_check():
    return {
        "status": "ok",
        "message": "Waypoint AI API is running",
        "features": [
            "supervisor_agent",
            "input_guardrail",
            "human_in_the_loop",
            "clarifying_questions",
            "parallel_agents",
            "streaming_progress",
        ],
    }


@app.get("/favicon.ico")
async def favicon():
    return Response(status_code=204)


if __name__ == "__main__":
    uvicorn.run(
        "app:app",
        host="127.0.0.1",
        port=8000,
        reload=True,
    )