# Waypoint AI

![Waypoint AI](ss/waypointai.png)

Waypoint AI is a LangGraph-powered multi-agent travel planning assistant with a FastAPI web UI. It coordinates a supervisor agent, input guardrails, flight/hotel/weather/budget specialist agents, and a human-in-the-loop approval step before producing a final polished itinerary.

## Project Overview

This project was designed to help travelers generate practical, budget-aware destination plans from a natural-language travel request. Users enter a prompt such as a city, country, or full trip brief, and the system assembles a plan that includes:

- flight discovery and route intelligence via AviationStack MCP
- hotel and destination research via Tavily MCP
- weather and forecast intelligence through a local weather MCP server
- budget feasibility analysis
- a final itinerary draft approved or revised by a human reviewer

The app exposes a web frontend and REST API that can return JSON responses for planning and human approval flow.

## Architecture

The main pieces of the repository are:

- [app.py](app.py): FastAPI application entrypoint and API routes.
- [backend.py](backend.py): LangGraph travel workflow, supervisor, guardrails, agents, and final generation logic.
- [mcp_client.py](mcp_client.py): MCP client bootstrapping, LLM configuration, route-to-tool setup, and external MCP integrations.
- [custom_weather_mcp_server.py](custom_weather_mcp_server.py): Local weather MCP server used by the weather-agent flow.
- [templates/index.html](templates/index.html): Jinja/HTML frontend shell.
- [static/script.js](static/script.js): browser-side API calls and UI rendering logic.
- [static/style.css](static/style.css): frontend styling.

## Features

### Supervisor + Guardrails

The graph begins with a supervisor that decides which specialist agents should run and validates the user input through an input guardrail. Requests can be blocked early when they fail validation.

### Clarifying Questions

If a request is too vague to plan (for example "give me all country flight info" or "plan my holiday"), the supervisor pauses and asks the traveller one question covering the missing details (destination, departure city, dates, budget). The answer is added to the request and the supervisor plans again. At most one question is asked per request.

### Multi-Agent Planning

The research agents run in parallel, then the plan is assembled:

1. In parallel: flight agent, hotel agent, weather agent, and visa & currency (facts) agent
2. Budget agent (uses the flight, hotel and facts results)
3. Itinerary agent
4. Human approval
5. Final response synthesis

### Human-in-the-Loop

The itinerary is reviewed by a human before the final response is generated. The reviewer can approve the draft or send revision feedback. A revision planner then decides which agents to re-run (in parallel) and the revised draft goes back for review.

### Live Progress

While the agents work, the page shows each step as it starts and finishes (for example "Searching flights... 4.2s"), including the agents that run in parallel. The streaming endpoints send Server-Sent Events:

- `POST /api/travel/stream` - start a request
- `POST /api/travel/clarify/stream` - answer a clarifying question
- `POST /api/travel/approve/stream` - approve or revise a draft

Each stream sends `started`, then `progress` events (`node`, `status`: running / done / failed), then one `result` (the same fields as the JSON endpoints) or an `error`. The original JSON endpoints still work.

### FastAPI + Static Frontend

The HTML frontend is served with FastAPI and the static assets are mounted under the `/static` path.

## Tech Stack

- Python 3.12+
- FastAPI
- LangGraph
- LangChain
- Groq LLM integration
- MCP (Model Context Protocol)
- AviationStack MCP
- Tavily MCP
- Weather MCP server
- PostgreSQL checkpointing support

## Environment Variables

Create a `.env` file in the project root. The application depends on these values:

```env
GROQ_API_KEY=your_groq_api_key
TAVILY_API_KEY=your_tavily_api_key
AVIATION_STACK_API_KEY=your_aviationstack_key
OPENWEATHER_API_KEY=your_openweather_key
DUFFEL_API_KEY=your_duffel_access_token
DATABASE_URL=postgresql://user:password@host:port/dbname
```

Notes:

- `GROQ_API_KEY` is required for the language model.
- `TAVILY_API_KEY` is required for Tavily-based destination research.
- `AVIATION_STACK_API_KEY` is needed for AviationStack MCP route/listing calls.
- `OPENWEATHER_API_KEY` is needed for weather lookup through the local MCP weather service.
- `DUFFEL_API_KEY` is optional. With it, flight prices, times and stops come from Duffel's airline offers; without it (or if a search fails) the app falls back to fares found by web search. A test-mode token returns test data, which the plan labels as not real.
- `DATABASE_URL` is used for LangGraph checkpoint persistence if PostgreSQL-backed memory is enabled.

## Local Setup

Install dependencies:

```bash
pip install -r requirements.txt
```

Or with the configured project metadata:

```bash
pip install -e .
```

Run the API server:

```bash
python app.py
```

The API will be served at:

```text
http://127.0.0.1:8000
```

The frontend homepage is served at:

```text
http://127.0.0.1:8000/
```

## API Endpoints

### GET /

Returns the TripMate AI interface.

### POST /api/travel

Accepts a new user request body:

```json
{
  "message": "Plan a 7 days Japan trip from India under 2 lakhs.",
  "thread_id": "optional-existing-thread-id"
}
```

Returns a JSON payload with the `answer` and workflow metadata.

### POST /api/travel/approve

Accepts human approval or revision instructions:

```json
{
  "thread_id": "thread-id-from-first-response",
  "approved": true,
  "feedback": "Optional feedback when the draft needs revision"
}
```

### GET /health

Returns basic service diagnostics and declared feature flags.

## Usage Notes

- The first request creates a thread ID that can be reused for follow-up approval/resume activity.
- If the user rejects the plan, `feedback` is routed through the graph and inserted into the final-answer generation instructions.
- If live airline or flight data is unavailable, the system should avoid inventing fare bands and instead state that live flight data cannot be confirmed.

## Development Guidance

This project is a good fit for adding stronger UI polish, better API error surfaces, broader analytics, and richer memory/resume logic. If you expand the workflow, keep the API contract consistent with the JSON fields that the UI expects.


