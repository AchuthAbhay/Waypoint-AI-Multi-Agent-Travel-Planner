from pathlib import Path
import re
import traceback

import groq

import uvicorn
from fastapi import FastAPI, Request
from fastapi.responses import HTMLResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from pydantic import BaseModel, Field

from backend import (
    NoPendingApprovalError,
    NoPendingQuestionError,
    answer_clarification,
    run_travel_agent,
    resume_travel_agent,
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


def _rate_limited(exc: Exception) -> JSONResponse | None:
    """A friendly 429 when every Groq model is out of quota."""
    if not isinstance(exc, groq.RateLimitError):
        return None
    wait = re.search(r"try again in (\w[\w.]*?)\.?(?:\s|$)", str(exc))
    when = ""
    if wait:
        # "2m6.14s" -> "2m6s"
        when = " Please try again in about " + re.sub(r"[.]\d+", "", wait.group(1)) + "."
    return JSONResponse(
        status_code=429,
        content={
            "success": False,
            "error": "The AI service's usage limit has been reached." + when,
        },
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