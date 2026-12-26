import os
import certifi
from dotenv import load_dotenv

load_dotenv()
os.environ["SSL_CERT_FILE"] = certifi.where()
os.environ["REQUESTS_CA_BUNDLE"] = certifi.where()

from typing import Any, TypedDict, Annotated
import datetime
import math
import operator
import uuid
import asyncio
import json
import re
from psycopg.rows import dict_row
from psycopg_pool import ConnectionPool
from langgraph.graph import StateGraph, START, END
import groq
from langchain_core.runnables import Runnable
from langgraph.checkpoint.postgres import PostgresSaver
from langgraph.types import Command, interrupt
from langchain_core.messages import (
    AnyMessage,
    HumanMessage,
    AIMessage,
    SystemMessage,
)
from langchain_groq import ChatGroq
import airportsdata
import pycountry
import requests


# aviation_mcp_call stays available in mcp_client, but the free AviationStack
# plan rejects the reference endpoints (list_airports, routes), so the flight
# agent uses offline airport data plus a sourced web search instead.
from mcp_client import (
    tavily_mcp_search,
    extract_destination,
    forecast_mcp_search,
    weather_mcp_search,
)


def get_database_url():
    database_url = os.getenv("DATABASE_URL")

    if not database_url:
        raise ValueError(
            "DATABASE_URL is missing. "
            "Please add your Render PostgreSQL External Database URL to .env"
        )

    if "sslmode=" not in database_url:
        separator = "&" if "?" in database_url else "?"
        database_url = f"{database_url}{separator}sslmode=require"

    return database_url


# Same lookup as mcp_client: GROQ_API_KEY, or the first GROQ_API_KEY_<n>.
from mcp_client import GROQ_API_KEY
from duffel_client import duffel_token, search_round_trip

if not GROQ_API_KEY:
    raise ValueError(
        "GROQ_API_KEY is missing. Add GROQ_API_KEY (or GROQ_API_KEY_1) to your .env file."
    )

# =========================
# LLMs
# =========================
# Groq's free tier allows ~8,000 tokens per minute *per model*, and a single
# request (prompt + max_tokens) larger than that is rejected outright with 413.
# So: every call gets an explicit max_tokens, prompts are kept lean, routing
# work runs on a smaller model with its own limit, and 429s are retried
# (the Groq SDK honours the retry-after header).
MAIN_MODEL = "openai/gpt-oss-120b"
FAST_MODEL = "openai/gpt-oss-20b"

# gpt-oss reasoning tokens count toward max_tokens; "low" keeps them from
# eating the whole budget and returning an empty answer.
main_llm = ChatGroq(
    model=MAIN_MODEL,
    api_key=GROQ_API_KEY,
    max_retries=6,
    reasoning_effort="low",
)

fast_llm = ChatGroq(
    model=FAST_MODEL,
    api_key=GROQ_API_KEY,
    max_retries=6,
    reasoning_effort="low",
)

# Once the large model's daily token quota (TPD) is used up, every call fails
# with a 429 for minutes or hours. Fall back to the small model, which has a
# separate quota, instead of failing the whole request.
llm = main_llm.with_fallbacks([fast_llm], exceptions_to_handle=(groq.RateLimitError,))

# Output caps per call (input + cap must stay well under 8k tokens).
MAX_TOKENS = {
    "routing": 1024,
    "flight": 1200,
    "budget": 1500,
    "itinerary": 3000,
    "final": 3000,
}

# =========================
# State - original fields kept, new control fields added
# =========================
class TravelState(TypedDict, total=False):
    messages: Annotated[list[AnyMessage], operator.add]
    user_query: str

    # Supervisor + guardrail state
    guardrail_allowed: bool
    guardrail_reason: str
    selected_agents: list[str]
    trip_constraints: dict[str, Any]
    supervisor_reasoning: str

    # Original specialist results
    flight_results: str
    flight_sources: str
    hotel_results: str
    weather_results: str
    itinerary: str

    # New budget + HITL state
    budget_results: str
    travel_facts: str
    unsourced_fares: list[str]
    # Computed flight times + airline routing, and draft lines that break them.
    route_facts: dict[str, Any]
    flight_issues: list[str]
    # True when the quoted fares are Duffel test-mode data, not real prices.
    test_fares: bool
    approval_request: str
    approved: bool
    human_feedback: str
    final_response: str

    # Clarifying question asked before planning when key details are missing.
    clarification_question: str
    clarification_rounds: int

    # Summed across nodes: parallel agents each return the calls they made.
    llm_calls: Annotated[int, operator.add]


# =========================
# Shared helpers
# =========================
KNOWN_AGENTS = {
    "flight_agent",
    "hotel_agent",
    "weather_agent",
    "facts_agent",
    "budget_agent",
    "itinerary_agent",
}

AGENT_ORDER = [
    "flight_agent",
    "hotel_agent",
    "weather_agent",
    "facts_agent",
    "budget_agent",
    "itinerary_agent",
]


def _today() -> str:
    return datetime.date.today().strftime("%d %B %Y")


def _invoke(
    system_prompt: str,
    user_prompt: str,
    max_tokens: int,
    model: Runnable | None = None,
) -> str:
    """Call an LLM with an explicit output cap and return non-empty text."""
    response = (model or llm).invoke(
        [
            # Without the date, the model guesses the season and year.
            SystemMessage(content=f"{system_prompt} Today's date is {_today()}."),
            HumanMessage(content=user_prompt),
        ],
        max_tokens=max_tokens,
    )
    text = str(response.content).strip()
    if not text:
        raise RuntimeError(
            "The model returned an empty answer "
            "(its output budget was probably used up by reasoning)."
        )
    return text


def _llm_text(system_prompt: str, user_prompt: str) -> str:
    # Guardrail + supervisor routing: small JSON answers, fast model.
    return _invoke(system_prompt, user_prompt, MAX_TOKENS["routing"], fast_llm)


def _json_from_llm(text: str) -> dict[str, Any]:
    """Extract the first complete JSON object returned by the model."""
    start = text.find("{")
    end = text.rfind("}")

    if start == -1 or end == -1 or end < start:
        raise ValueError("The model did not return a JSON object.")

    return json.loads(text[start : end + 1])


# Keep raw tool output small enough for the downstream prompts
# (Groq tokens-per-minute limits are tight on the free tier).
MAX_TOOL_CHARS = 4000


def _truncate(text: Any, limit: int = MAX_TOOL_CHARS) -> str:
    text = str(text or "")
    if len(text) <= limit:
        return text
    return text[:limit] + "\n...[truncated]"


def _constraint(state: "TravelState", key: str) -> str:
    value = (state.get("trip_constraints") or {}).get(key, "")
    return str(value or "").strip()


def _resolve_destination(state: "TravelState") -> tuple[str, int]:
    """
    Return (destination, extra_llm_calls).

    Uses the supervisor's extracted destination and only falls back
    to a separate LLM extraction when the supervisor did not provide one.
    """
    destination = _constraint(state, "destination")
    if destination:
        return destination, 0

    try:
        return extract_destination(state["user_query"]).strip(" .\"'"), 1
    except Exception as exc:
        print(f"Destination extraction failed: {type(exc).__name__}: {exc}")
        return "", 1


def _empty_constraints() -> dict[str, Any]:
    return {
        "destination": "",
        "weather_city": "",
        "origin": "",
        "home_currency": "",
        "destination_currency": "",
        "start_date": "",
        "duration": "",
        "travellers": 1,
        "budget": "",
        "travel_style": "",
        "special_preferences": [],
    }


# =========================
# Supervisor Agent + Input Guardrail
# =========================
# "Suggest a beach destination..." needs no destination from the user.
_SUGGESTION_REQUEST = re.compile(
    r"\b(suggest|recommend|ideas?|options|where should|which (country|city|place|destination))",
    re.I,
)


def supervisor_agent(state: TravelState):
    query = state["user_query"]
    llm_calls = 0

    guardrail_prompt = f"""
Determine whether the following request belongs to travel planning or travel
information. Valid requests can include destinations, flights, hotels, weather,
budgets, visas, transportation, sightseeing, food, packing, or itineraries.

Block clearly unrelated requests and requests asking for harmful or illegal
instructions. Do not block a valid travel request merely because some details
are missing.

Return strict JSON only:
{{
  "allowed": true,
  "reason": ""
}}

User request:
{query}
"""

    # Fail open on parser/model errors so a temporary JSON-format issue does not
    # break the original travel-planning behavior.
    try:
        guardrail_raw = _llm_text(
            "You are the input guardrail for a travel-planning application. "
            "Return strict JSON only.",
            guardrail_prompt,
        )
        guardrail_result = _json_from_llm(guardrail_raw)
        allowed = bool(guardrail_result.get("allowed", True))
        guardrail_reason = str(guardrail_result.get("reason", "")).strip()
        llm_calls += 1
    except Exception as exc:
        print(f"Guardrail fallback used: {exc}")
        allowed = True
        guardrail_reason = "Guardrail validation fallback allowed the request."

    if not allowed:
        reason = guardrail_reason or (
            "Waypoint AI can only help with travel-planning requests. "
            "Please ask about a destination, flight, hotel, weather, budget, "
            "or itinerary."
        )
        return {
            "guardrail_allowed": False,
            "guardrail_reason": reason,
            "selected_agents": [],
            "trip_constraints": _empty_constraints(),
            "supervisor_reasoning": reason,
            "final_response": reason,
            "messages": [AIMessage(content=f"Guardrail blocked request: {reason}")],
            "llm_calls": llm_calls,
        }

    supervisor_prompt = f"""
You are the supervisor of a multi-agent travel-planning system.
Choose only the specialist agents needed for the request.

Available agents:
- flight_agent: flights, airports, airlines, routes, airfare, or booking advice
- hotel_agent: hotels, accommodation, neighborhoods, or places to stay
- weather_agent: weather, climate, season, forecast, or packing advice
- budget_agent: cost, affordability, price limits, or budget feasibility
- itinerary_agent: creates the integrated travel plan and must always be included

For a request to plan a whole trip, include every specialist agent.

Return strict JSON only using this schema:
{{
  "selected_agents": ["flight_agent", "hotel_agent", "weather_agent", "budget_agent", "itinerary_agent"],
  "trip_constraints": {{
    "destination": "",
    "weather_city": "",
    "origin": "",
    "home_currency": "",
    "destination_currency": "",
    "start_date": "",
    "duration": "",
    "travellers": 1,
    "budget": "",
    "travel_style": "",
    "special_preferences": []
  }},
  "reasoning": "",
  "clarifying_question": ""
}}

Clarifying question:
- Set clarifying_question to ONE short, friendly question only when the request
  cannot be planned without more details: no destination for a trip, flight,
  hotel or weather request (for example "all country flight info" or "plan my
  holiday"), or flights requested without a departure city.
- Ask for every essential missing detail in that one question (destination,
  departure city, dates or trip length, budget).
- Leave it "" when the destination and departure city are both known.
- Leave it "" when the user asks you to suggest or compare destinations (for
  example "suggest a beach destination in Asia for December"): the planner
  will recommend one, so do not ask where they want to go.

Constraint rules:
- destination: the destination city or country as the user wrote it.
- weather_city: a single city name for a weather lookup. If the destination is
  a country, use its main tourist city (for example "Tokyo" for Japan).
- origin: the departure city or country, or "" if not given.
- home_currency: ISO 4217 code of the traveller's home currency (from the
  origin, or the currency the budget is written in), for example "INR".
- destination_currency: ISO 4217 code used at the destination, e.g. "JPY".
- start_date: departure date as YYYY-MM-DD, always in the future. If only a
  month is given, use its 10th. "" if the user gave no date or month.
- travellers: number of people travelling, 1 if not stated.

User request:
{query}
"""

    try:
        supervisor_raw = _llm_text(
            "You route work to travel specialist agents. Return strict JSON only.",
            supervisor_prompt,
        )
        parsed = _json_from_llm(supervisor_raw)
        requested_agents = parsed.get("selected_agents", [])
        selected_agents = [
            name for name in AGENT_ORDER
            if name in requested_agents and name in KNOWN_AGENTS
        ]

        # The itinerary agent integrates whichever specialist results were selected.
        if "itinerary_agent" not in selected_agents:
            selected_agents.append("itinerary_agent")

        constraints = _empty_constraints()
        parsed_constraints = parsed.get("trip_constraints", {})
        if isinstance(parsed_constraints, dict):
            constraints.update(parsed_constraints)

        # Weather and facts (exchange rate + visa) are cheap lookups with no
        # LLM call and matter for any trip, but the small routing model skips
        # them unless the user literally asks. Enforce them for a destination.
        if str(constraints.get("destination") or "").strip():
            selected_agents = [
                a for a in AGENT_ORDER
                if a in selected_agents or a in ("weather_agent", "facts_agent")
            ]

        reasoning = str(parsed.get("reasoning", "")).strip()
        question = str(parsed.get("clarifying_question") or "").strip()
        if _constraint({"trip_constraints": constraints}, "destination") and _constraint(
            {"trip_constraints": constraints}, "origin"
        ):
            question = ""  # Enough to plan; do not make the traveller wait.
        # The routing model sometimes skips the question; a flight search
        # without a destination only produces a generic template.
        if (
            not question
            and not str(constraints.get("destination") or "").strip()
            and "flight_agent" in selected_agents
            and not _SUGGESTION_REQUEST.search(query)
        ):
            question = (
                "Where would you like to fly to and from, when, and for how long?"
            )
        llm_calls += 1
    except Exception as exc:
        print(f"Supervisor fallback used: {exc}")
        # Original workflow behavior is preserved as the fallback.
        selected_agents = AGENT_ORDER.copy()
        constraints = _empty_constraints()
        reasoning = (
            "Supervisor parsing failed, so the original full travel workflow "
            "was selected as a safe fallback."
        )
        question = ""

    # Ask at most MAX_CLARIFICATIONS times, then plan with what we have.
    if state.get("clarification_rounds", 0) >= MAX_CLARIFICATIONS:
        question = ""

    return {
        "guardrail_allowed": True,
        "guardrail_reason": guardrail_reason,
        "selected_agents": selected_agents,
        "trip_constraints": constraints,
        "supervisor_reasoning": reasoning,
        "clarification_question": question,
        "messages": [AIMessage(content="Supervisor created the agent plan.")],
        "llm_calls": llm_calls,
    }


# =========================
# Guardrail blocked response
# =========================
def guardrail_blocked_agent(state: TravelState):
    reason = state.get("final_response") or state.get("guardrail_reason") or (
        "This request was blocked by the travel input guardrail."
    )
    return {
        "final_response": reason,
        "messages": [AIMessage(content=reason)],
    }


# =========================
# Clarifying question - Human-in-the-Loop before planning
# =========================
MAX_CLARIFICATIONS = 1


def clarify_agent(state: TravelState):
    question = state.get("clarification_question", "")
    # Do not wrap interrupt() in try/except. LangGraph uses it to pause execution.
    reply = interrupt(
        {
            "type": "clarification",
            "question": question,
            "supervisor_reasoning": state.get("supervisor_reasoning", ""),
            "expected_response": {"answer": "The traveller's reply"},
        }
    )
    answer = str((reply or {}).get("answer", "")).strip()
    query = state["user_query"]
    if answer:
        query = f"{query}\n\nMore details from the traveller ({question}): {answer}"

    # Back to the supervisor, which re-reads the enriched request.
    return {
        "user_query": query,
        "clarification_question": "",
        "clarification_rounds": state.get("clarification_rounds", 0) + 1,
        "messages": [HumanMessage(content=answer or "(no answer)")],
    }


# =========================
# Flight Agent - offline airports + sourced fare search
# =========================
_AIRPORTS: dict[str, dict[str, Any]] | None = None
_MILITARY = re.compile(r"air base|air force|\bafb\b|naval|army|military", re.I)


def _is_country(place: str) -> bool:
    try:
        pycountry.countries.lookup(place)
        return True
    except LookupError:
        return False


def _find_airports(place: str, limit: int = 3) -> list[dict[str, Any]]:
    """Airports serving a city (offline airportsdata; international first)."""
    global _AIRPORTS
    place = (place or "").strip()
    if not place:
        return []
    if _AIRPORTS is None:
        _AIRPORTS = airportsdata.load("IATA")

    # IATA codes first: "BLR" is Bengaluru, not Belarus's ISO code.
    if len(place) == 3 and place.upper() in _AIRPORTS:
        return [_AIRPORTS[place.upper()]]
    if _is_country(place):
        return []

    def civil(airport: dict[str, Any]) -> bool:
        return not _MILITARY.search(airport["name"])

    key = place.lower()
    matches = [a for a in _AIRPORTS.values() if a["city"].lower() == key and civil(a)]
    if not matches:
        matches = [a for a in _AIRPORTS.values() if a["subd"].lower() == key and civil(a)]
    matches.sort(key=lambda a: "international" not in a["name"].lower())
    return matches[:limit]


def _describe_airports(place: str) -> str:
    if not place:
        return "Not specified by the user."
    airports = _find_airports(place)
    if airports:
        return "; ".join(f"{a['name']} ({a['iata']})" for a in airports)
    if _is_country(place):
        return (
            f"Only the country ({place}) was given, not a city: list its main "
            "international gateway airports."
        )
    return f"No airport match found for '{place}'."


# =========================
# Route facts (deterministic): flight times and airline routing
# =========================
# The LLMs guess flight times and call connecting flights "direct" (Etihad to
# Dubai, Korean Air to Tokyo). These facts come from airport coordinates and
# airline hubs instead, and the draft is checked against them.

# Main gateways for common origin countries (airportsdata has no traffic data).
_MAJOR_GATEWAYS = {
    "IN": ["DEL", "BOM", "BLR", "MAA", "HYD", "CCU"],
    "US": ["JFK", "LAX", "ORD", "SFO", "ATL"],
    "GB": ["LHR", "MAN"],
    "CA": ["YYZ", "YVR"],
    "AU": ["SYD", "MEL"],
    "AE": ["DXB", "AUH"],
    "JP": ["HND", "NRT", "KIX"],
    "CN": ["PEK", "PVG", "CAN"],
    "TH": ["BKK", "HKT"],
    "DE": ["FRA", "MUC"],
    "SG": ["SIN"],
}

# Hub carriers fly nonstop only to and from their hub. Matched ignoring case
# ("KOREAN AIR"), except the codes ANA, JAL and KLM; "Arab Emirates" is the country.
_HUB_AIRLINES = [
    ("Emirates", r"(?<!Arab )\bEmirates\b", ["DXB"]),
    ("flydubai", r"\b[Ff]ly ?[Dd]ubai\b", ["DXB"]),
    ("Etihad", r"\bEtihad\b", ["AUH"]),
    ("Air Arabia", r"\bAir Arabia\b", ["SHJ"]),
    ("Qatar Airways", r"\bQatar Airways\b", ["DOH"]),
    ("Gulf Air", r"\bGulf Air\b", ["BAH"]),
    ("Oman Air", r"\bOman Air\b", ["MCT"]),
    ("Saudia", r"\bSaudia\b", ["JED", "RUH"]),
    ("Kuwait Airways", r"\bKuwait Airways\b", ["KWI"]),
    ("Turkish Airlines", r"\bTurkish Airlines\b", ["IST"]),
    ("Korean Air", r"\bKorean Air\b", ["ICN"]),
    ("Asiana", r"\bAsiana\b", ["ICN"]),
    ("Cathay Pacific", r"\bCathay\b", ["HKG"]),
    ("SriLankan Airlines", r"\bSri ?Lankan\b", ["CMB"]),
    ("Singapore Airlines", r"\bSingapore Airlines\b", ["SIN"]),
    ("Scoot", r"\bScoot\b", ["SIN"]),
    ("Thai Airways", r"\bThai Airways\b", ["BKK"]),
    ("Malaysia Airlines", r"\bMalaysia Airlines\b", ["KUL"]),
    ("Vietnam Airlines", r"\bVietnam Airlines\b", ["HAN", "SGN"]),
    ("China Eastern", r"\bChina Eastern\b", ["PVG"]),
    ("China Southern", r"\bChina Southern\b", ["CAN"]),
    ("Air China", r"\bAir China\b", ["PEK"]),
    ("ANA", r"(?-i:\bANA\b)|\bAll Nippon\b", ["HND", "NRT"]),
    ("Japan Airlines", r"\bJapan Airlines\b|(?-i:\bJAL\b)", ["HND", "NRT"]),
    ("Lufthansa", r"\bLufthansa\b", ["FRA", "MUC"]),
    ("British Airways", r"\bBritish Airways\b", ["LHR"]),
    ("Virgin Atlantic", r"\bVirgin Atlantic\b", ["LHR"]),
    ("Air France", r"\bAir France\b", ["CDG"]),
    ("KLM", r"(?-i:\bKLM\b)", ["AMS"]),
    ("Finnair", r"\bFinnair\b", ["HEL"]),
    ("Ethiopian Airlines", r"\bEthiopian\b", ["ADD"]),
    ("Kenya Airways", r"\bKenya Airways\b", ["NBO"]),
]
_HUB_AIRLINES = [(label, re.compile(rx, re.I), hubs) for label, rx, hubs in _HUB_AIRLINES]

# Older names the model or a web page may use for the same city.
_CITY_ALIASES = {
    "new delhi": ["delhi"],
    "bangalore": ["bengaluru"],
    "mumbai": ["bombay"],
    "chennai": ["madras"],
    "kolkata": ["calcutta"],
}

# Cruise speed plus taxi/climb time: within about an hour of airline schedules.
_KMH = 800
_OVERHEAD_H = 0.5
_CONNECTION_H = 2.0


def _airport(code: str) -> dict[str, Any] | None:
    _find_airports("")  # loads the database
    return (_AIRPORTS or {}).get(code)


def _endpoint(place: str) -> dict[str, Any]:
    """Airports for a city, IATA code or country, as plain (checkpointable) data."""
    place = (place or "").strip()
    if not place:
        return {"place": "", "iata": [], "country": ""}
    airports = _find_airports(place)
    if airports:
        return {"place": place, "iata": [a["iata"] for a in airports], "country": ""}
    if _is_country(place):
        cc = pycountry.countries.lookup(place).alpha_2
        codes = [c for c in _MAJOR_GATEWAYS.get(cc, []) if _airport(c)]
        if not codes:
            codes = [
                a["iata"] for a in (_AIRPORTS or {}).values()
                if a["country"] == cc and a["iata"]
                and "international" in a["name"].lower()
                and not _MILITARY.search(a["name"])
            ][:8]
        return {"place": place, "iata": codes, "country": cc}
    return {"place": place, "iata": [], "country": ""}


def _flight_hours(a: str, b: str) -> float:
    pa, pb = _airport(a), _airport(b)
    lat1, lon1, lat2, lon2 = map(math.radians, (pa["lat"], pa["lon"], pb["lat"], pb["lon"]))
    h = (math.sin((lat2 - lat1) / 2) ** 2
         + math.cos(lat1) * math.cos(lat2) * math.sin((lon2 - lon1) / 2) ** 2)
    km = 2 * 6371 * math.asin(math.sqrt(h))
    return km / _KMH + _OVERHEAD_H


def _half(hours: float) -> float:
    return max(0.5, round(hours * 2) / 2)


def _span(values: list[float]) -> tuple[float, float]:
    return _half(min(values)), _half(max(values))


def _fmt_span(span: tuple[float, float]) -> str:
    lo, hi = (f"{v:g}" for v in span)
    return f"about {lo} h" if lo == hi else f"about {lo}-{hi} h"


def _serves(endpoint: dict[str, Any], hub: str) -> bool:
    if endpoint["country"]:
        airport = _airport(hub)
        return bool(airport) and airport["country"] == endpoint["country"]
    return hub in endpoint["iata"]


def _nonstop_span(route: dict[str, Any]) -> tuple[float, float] | None:
    pairs = [(o, d) for o in route["origin"]["iata"] for d in route["dest"]["iata"] if o != d]
    return _span([_flight_hours(o, d) for o, d in pairs]) if pairs else None


def _airline_routing(route: dict[str, Any], hubs: list[str]) -> dict[str, Any]:
    """Can a hub carrier fly this route nonstop, or must it connect at its hub?"""
    # A nonstop flight actually on sale beats the hub table.
    for label, rx, label_hubs in _HUB_AIRLINES:
        if label_hubs is hubs and any(rx.search(n) for n in route.get("nonstop_airlines", [])):
            return {"nonstop": True}
    origin, dest = route["origin"], route["dest"]
    if any(_serves(origin, h) or _serves(dest, h) for h in hubs):
        return {"nonstop": True}
    hub = hubs[0]
    totals = [
        _flight_hours(o, hub) + _flight_hours(hub, d) + _CONNECTION_H
        for o in origin["iata"] for d in dest["iata"]
    ]
    city = (_airport(hub) or {}).get("city", hub)
    return {"nonstop": False, "hub": f"{city} ({hub})", "total": _span(totals)}


def _city_label(code: str) -> str:
    airport = _airport(code) or {}
    return f"{airport.get('city', code)} ({code})"


def _route_facts(origin: str, destination: str, search_text: str) -> dict[str, Any]:
    search_text = _plain(search_text)
    route = {"origin": _endpoint(origin), "dest": _endpoint(destination), "text": ""}
    if not route["origin"]["iata"] or not route["dest"]["iata"]:
        route["text"] = (
            "Route facts: the departure or arrival airport is unknown, so no flight "
            "time can be computed. Do not state flight times or call flights nonstop."
        )
        return route

    dest_name = route["dest"]["place"]
    per_origin = []
    for o in route["origin"]["iata"][:6]:
        span = _span([_flight_hours(o, d) for d in route["dest"]["iata"] if d != o] or [0])
        per_origin.append(f"{_city_label(o)} {_fmt_span(span)}")
    lines = [
        "Route facts (computed from airport locations - use these, not memory):",
        f"- Nonstop flight time to {dest_name}: " + "; ".join(per_origin)
        + ". Estimates, +/- 1 h depending on direction and winds.",
    ]
    for label, rx, hubs in _HUB_AIRLINES:
        if not rx.search(search_text):
            continue
        routing = _airline_routing(route, hubs)
        if routing["nonstop"]:
            lines.append(f"- {label}: its hub is on this route, so it may fly nonstop.")
        else:
            lines.append(
                f"- {label}: NOT nonstop on this route. It connects in "
                f"{routing['hub']}: {_fmt_span(routing['total'])} in total "
                "including a ~2 h connection."
            )
    lines.append(
        "- Any other airline: do not call it nonstop or direct unless a search "
        "result says so."
    )
    route["text"] = "\n".join(lines)
    return route


FLIGHT_AGENT_PROMPT = """
User Query:
{query}

Departure airports (offline airport database):
{origin_airports}

Arrival airports (offline airport database):
{destination_airports}

{route_facts}

Web search results about this route (not live prices):
{fare_results}

Write short flight notes, under 200 words:
1. Departure and arrival airports.
2. Airlines on this route: only airlines named in the search results above.
3. Flight time and routing: use ONLY the route facts above. Never call an
   airline nonstop or direct when the route facts say it connects.
4. Indicative fares: ONLY figures that appear in the search results. Keep each
   fare's exact departure city, airline and dates as the source gives them, then
   the source site in brackets, labelled "indicative, not live".
   If no fare appears in the results, write exactly:
   "No sourced fare found - check live fares on Google Flights or Skyscanner."
5. One or two booking tips.
Never estimate or invent a fare or a flight time.
"""


# =========================
# Live fares (Duffel)
# =========================
# City codes search every airport of a city at once (Haneda and Narita).
_CITY_CODES = {
    "tokyo": "TYO", "osaka": "OSA", "seoul": "SEL", "beijing": "BJS",
    "shanghai": "SHA", "london": "LON", "paris": "PAR", "rome": "ROM",
    "milan": "MIL", "stockholm": "STO", "new york": "NYC", "new york city": "NYC",
    "chicago": "CHI", "washington": "WAS", "toronto": "YTO", "montreal": "YMQ",
    "jakarta": "JKT", "sao paulo": "SAO", "rio de janeiro": "RIO",
    "buenos aires": "BUE",
}
# Used when the traveller gave no dates or trip length.
_DEFAULT_LEAD_DAYS = 30
_DEFAULT_TRIP_DAYS = 7
# Airlines publish schedules a little under a year ahead.
_MAX_LEAD_DAYS = 330
_MAX_ADULTS = 9

TEST_FARE_NOTICE = (
    "> **Test data:** the flight prices below come from Duffel's test mode. "
    "They are not real fares."
)


def _search_code(endpoint: dict[str, Any]) -> str:
    city_code = _CITY_CODES.get(endpoint["place"].strip().lower())
    return city_code or (endpoint["iata"][0] if endpoint["iata"] else "")


def _trip_dates(state: TravelState) -> tuple[datetime.date, datetime.date, bool]:
    """(departure, return, whether the departure date had to be assumed)."""
    today = datetime.date.today()
    assumed = False
    try:
        depart = datetime.date.fromisoformat(_constraint(state, "start_date"))
    except ValueError:
        depart = None
    if depart and depart <= today:
        # The model sometimes picks the wrong year ("in March" -> last March).
        # Adding days instead of replacing the year keeps 29 February valid.
        depart += datetime.timedelta(days=365 * ((today - depart).days // 365 + 1))
    if depart is None or not today < depart <= today + datetime.timedelta(days=_MAX_LEAD_DAYS):
        depart = today + datetime.timedelta(days=_DEFAULT_LEAD_DAYS)
        assumed = True

    match = re.search(r"(\d+)\s*-?\s*(night|day|week)?", _constraint(state, "duration").lower())
    number, unit = (int(match.group(1)), match.group(2)) if match else (_DEFAULT_TRIP_DAYS, "day")
    if unit == "night":
        nights = number
    else:
        # A 5-day trip flies home on day 5, four nights later.
        nights = number * (7 if unit == "week" else 1) - 1
    return depart, depart + datetime.timedelta(days=min(max(nights, 1), 90)), assumed


def _adults(state: TravelState) -> int:
    match = re.search(r"\d+", _constraint(state, "travellers"))
    return min(max(int(match.group()), 1), _MAX_ADULTS) if match else 1


def _is_nonstop(offer: dict[str, Any]) -> bool:
    return all(leg["stops"] == 0 for leg in offer["slices"])


def _travel_minutes(offer: dict[str, Any]) -> int:
    return sum(leg["minutes"] or 10_000 for leg in offer["slices"])


def _pick_offers(offers: list[dict[str, Any]], wishes: str, limit: int = 4) -> list[dict[str, Any]]:
    """
    A useful spread from offers sorted by price: the cheapest, the cheapest
    nonstop, any airline the traveller named, then other airlines by price.
    """
    wishes = wishes.lower()
    picked = offers[:1] + [o for o in offers if _is_nonstop(o)][:1]
    seen = {o["airline"] for o in picked}
    others = [o for o in offers if o["airline"] not in seen]
    others.sort(key=lambda o: o["airline"].lower() not in wishes)  # stable: price order kept
    for offer in others:
        if offer["airline"] not in seen:
            seen.add(offer["airline"])
            picked.append(offer)
    unique = list({id(o): o for o in picked}.values())[:limit]
    return sorted(unique, key=lambda o: o["amount"])


def _describe_leg(label: str, leg: dict[str, Any]) -> str:
    if leg["stops"] == 0:
        routing = "nonstop"
    else:
        routing = f"{leg['stops']} stop" + ("s" if leg["stops"] > 1 else "")
        if leg["via"]:
            routing += " via " + ", ".join(_city_label(code) for code in leg["via"])
    time = ""
    if leg["minutes"]:
        time = f", {leg['minutes'] // 60} h {leg['minutes'] % 60} min in total"
    return (
        f"{label} {_city_label(leg['from'])} {leg['departs']:%d %b %H:%M} -> "
        f"{_city_label(leg['to'])} {leg['arrives']:%d %b %H:%M}, {routing}{time}"
    )


def _live_fares(state: TravelState, route: dict[str, Any]) -> dict[str, Any] | None:
    """Real offers for the trip as ready-made flight notes, or None."""
    origin, dest = _search_code(route["origin"]), _search_code(route["dest"])
    if not duffel_token() or not origin or not dest or origin == dest:
        return None

    depart, back, assumed = _trip_dates(state)
    adults = _adults(state)
    found = search_round_trip(origin, dest, depart, back, adults)
    if not found["offers"]:
        return None

    # Show every price in the traveller's currency, so offers can be compared.
    home = _valid_currency(_constraint(state, "home_currency"))
    # Test mode adds a made-up airline that always wins on price.
    offers = [o for o in found["offers"] if o["airline"] != "Duffel Airways"] or found["offers"]
    rates: dict[str, float | None] = {}
    for currency in {o["currency"] for o in offers}:
        rates[currency] = 1.0 if currency == home else None
        if home and currency != home:
            try:
                rate = _exchange_rate(currency, home)
                rates[currency] = rate[0] if rate else None
            except Exception as exc:
                print(f"FARE CONVERSION ERROR: {type(exc).__name__}: {exc}", flush=True)
    if all(rates.values()):
        # Many offers share a price: the quicker one comes first.
        offers.sort(key=lambda o: (round(o["amount"] * rates[o["currency"]]), _travel_minutes(o)))

    def price(offer: dict[str, Any], share: int = 1) -> str:
        native = f"{offer['currency']} {offer['amount'] / share:,.0f}"
        rate = rates[offer["currency"]]
        if offer["currency"] == home or not rate:
            return native
        return f"{home} {offer['amount'] / share * rate:,.0f} (converted from {native})"

    people = "1 adult" if adults == 1 else f"{adults} adults"
    wishes = f"{state['user_query']} {state.get('human_feedback', '')}"
    lines = []
    chosen = _pick_offers(offers, wishes)
    for number, offer in enumerate(chosen, 1):
        each = f", which is {price(offer, adults)} each" if adults > 1 else ""
        out, home_leg = offer["slices"][0], offer["slices"][-1]
        operators = {n for leg in offer["slices"] for n in leg["operated_by"]} - {offer["airline"]}
        lines.append(
            f"{number}. {offer['airline']}: {price(offer)} round trip for {people}{each}. "
            f"{_describe_leg('Out:', out)}. {_describe_leg('Back:', home_leg)}."
            + (f" Operated by {', '.join(sorted(operators))}." if operators else "")
        )

    kind = "Live airline fares" if found["live"] else "TEST DATA, not real fares"
    notes = [
        f"{kind} (source: Duffel, searched {_today()}), economy round trip:",
        f"Trip dates: {depart:%A %d %B %Y} to {back:%A %d %B %Y} "
        f"({(back - depart).days} hotel nights)."
        + (" The traveller gave no usable start date, so these dates are assumed." if assumed else ""),
    ]
    if route["origin"]["country"]:
        notes.append(
            f"Only a country was given to depart from, so {_city_label(origin)} is assumed."
        )
    notes += lines
    notes.append("Prices change quickly: check the price again before booking.")
    return {
        "text": "\n".join(notes),
        "test": not found["live"],
        "start": depart.isoformat(),
        "nonstop_airlines": [o["airline"] for o in offers if _is_nonstop(o)],
    }


def flight_agent(state: TravelState):
    query = state["user_query"]
    origin = _constraint(state, "origin")
    destination, extra_calls = _resolve_destination(state)
    arrival_city = _constraint(state, "weather_city") or destination

    if not destination:
        return {
            "flight_results": (
                "No destination was given, so no route could be looked up. "
                "Ask the traveller where they want to fly to."
            ),
            "flight_sources": "",
            "messages": [AIMessage(content="Flight agent: no destination given.")],
            "llm_calls": extra_calls,
        }

    # Real offers need no LLM: the notes are written from the data, so prices,
    # times and stops cannot be invented. Otherwise fall back to web search.
    route = _route_facts(origin, arrival_city, "")
    live = None
    try:
        live = _live_fares(state, route)
    except Exception as exc:
        print(f"DUFFEL ERROR: {type(exc).__name__}: {exc}", flush=True)
    if live:
        route["trip_start"] = live["start"]
        route["nonstop_airlines"] = sorted(set(live["nonstop_airlines"]))
        return {
            "flight_results": live["text"],
            "flight_sources": "",
            "route_facts": route,
            "test_fares": live["test"],
            "messages": [AIMessage(content="Live fares found.")],
            "llm_calls": extra_calls,
        }

    fare_results = ""
    try:
        month = datetime.date.today().strftime("%B %Y")
        fare_query = (
            f"flight ticket price {origin or 'cheapest'} to {arrival_city} "
            f"economy round trip airlines {month}"
        )
        fare_results = _clean_search_results(
            asyncio.run(tavily_mcp_search(fare_query)),
            max_results=4,
            snippet_chars=350,
        )
    except Exception as exc:
        print(f"FLIGHT AGENT SEARCH ERROR: {type(exc).__name__}: {exc}", flush=True)

    route = _route_facts(origin, arrival_city, fare_results)
    prompt = FLIGHT_AGENT_PROMPT.format(
        query=query,
        origin_airports=_describe_airports(origin),
        destination_airports=_describe_airports(arrival_city),
        route_facts=route["text"],
        fare_results=fare_results or "No search results available.",
    )

    try:
        flight_data = _invoke(
            "You are a careful flight researcher. You never invent prices.",
            prompt,
            MAX_TOKENS["flight"],
        )
        extra_calls += 1
    except Exception as exc:
        print(f"FLIGHT AGENT LLM ERROR: {type(exc).__name__}: {exc}", flush=True)
        flight_data = (
            "Flight research is unavailable right now. "
            "No sourced fare found - check live fares on Google Flights or Skyscanner."
        )

    return {
        "flight_results": flight_data,
        "flight_sources": fare_results,
        "route_facts": route,
        "test_fares": False,
        "messages": [AIMessage(content="Flight research completed.")],
        "llm_calls": extra_calls,
    }


# =========================
# Hotel Agent - original behavior kept
# =========================
def _clean_search_results(raw: str, max_results: int = 5, snippet_chars: int = 450) -> str:
    """
    Turn Tavily's raw JSON into short "title (url): snippet" lines.

    The raw payload carries a lot of empty fields and long page dumps that
    only burn tokens in every downstream prompt.
    """
    try:
        data = json.loads(raw)
        results = data.get("results", []) if isinstance(data, dict) else []
    except (TypeError, ValueError):
        return _truncate(raw, 2500)

    lines = []
    for item in results[:max_results]:
        if not isinstance(item, dict):
            continue
        snippet = " ".join(str(item.get("content", "")).split())[:snippet_chars]
        lines.append(f"- {item.get('title', 'Untitled')} ({item.get('url', '')}): {snippet}")

    return "\n".join(lines) if lines else _truncate(raw, 2500)


def hotel_agent(state: TravelState):
    destination, extra_calls = _resolve_destination(state)
    budget = _constraint(state, "budget")
    words: list[str] = []
    for part in (
        _constraint(state, "travel_style"),
        f"budget {budget}" if budget else "",
    ):
        for word in part.split():
            # Avoid queries like "budget budget budget".
            if word.lower() not in (w.lower() for w in words):
                words.append(word)
    details = " ".join(words)
    query = (
        f"Best hotels and areas to stay in {destination} {details}".strip()
        if destination
        else f"Best hotels for {state['user_query']}"
    )

    try:
        hotel_results = _clean_search_results(
            asyncio.run(
                tavily_mcp_search(query)
            )
        )

    except Exception as exc:
        print(
            f"HOTEL AGENT MCP ERROR: "
            f"{type(exc).__name__}: {exc}",
            flush=True,
        )

        hotel_results = (
            "Live hotel search is temporarily unavailable. "
            "Provide general accommodation and neighborhood "
            "guidance based on the destination and clearly "
            "label it as non-live advice."
        )

    return {
        "hotel_results": hotel_results,
        "messages": [
            AIMessage(
                content="Hotel information processed."
            )
        ],
        "llm_calls": (
            extra_calls
        ),
    }


# =========================
# Weather Agent - original behavior kept
# =========================
def _compact_json(text: str) -> str:
    """Re-serialise pretty-printed JSON without whitespace (saves tokens)."""
    try:
        return json.dumps(json.loads(text), separators=(",", ":"), ensure_ascii=False)
    except (TypeError, ValueError):
        return str(text)


def weather_agent(state: TravelState):
    extra_calls = 0
    city = _constraint(state, "weather_city")
    if not city:
        city, extra_calls = _resolve_destination(state)

    try:
        if not city:
            raise ValueError("No destination city could be determined.")

        weather_data = asyncio.run(
            weather_mcp_search(city)
        )

        forecast_data = asyncio.run(
            forecast_mcp_search(city)
        )

        weather_results = (
            f"Current Weather: {_compact_json(weather_data)}\n"
            f"Forecast: {_compact_json(forecast_data)}"
        )

    except Exception as exc:
        print(
            f"WEATHER AGENT MCP ERROR: "
            f"{type(exc).__name__}: {exc}",
            flush=True,
        )

        weather_results = (
            f"Live weather information for {city or 'the destination'} "
            "is temporarily unavailable. Give general "
            "seasonal guidance and advise the traveler "
            "to verify the forecast before departure."
        )

    return {
        "weather_results": weather_results,
        "messages": [
            AIMessage(
                content="Weather information processed."
            )
        ],
        "llm_calls": extra_calls,
    }


# =========================
# Facts Agent - sourced exchange rate + visa rules (no LLM call)
# =========================
# An LLM cannot fact-check claims that changed after its training cutoff
# (airline mergers, new visa-free schemes, exchange rates), so the planner is
# given sourced facts up front instead.
def _valid_currency(code: str) -> str:
    code = (code or "").strip().upper()
    return code if len(code) == 3 and pycountry.currencies.get(alpha_3=code) else ""


def _exchange_rate(base: str, target: str) -> tuple[float, str] | None:
    """(rate, last update) for 1 unit of base in target, or None."""
    response = requests.get(f"https://open.er-api.com/v6/latest/{base}", timeout=10)
    response.raise_for_status()
    data = response.json()
    rate = (data.get("rates") or {}).get(target)
    if data.get("result") != "success" or not rate:
        return None
    return rate, str(data.get("time_last_update_utc", ""))[:16]


def _exchange_rate_line(home: str, dest: str) -> str:
    if not home or not dest or home == dest:
        return ""
    found = _exchange_rate(home, dest)
    if not found:
        return ""
    rate, updated = found
    return (
        f"Exchange rate ({updated}, source: open.er-api.com): "
        f"1 {home} = {rate:.4f} {dest}; 1 {dest} = {1 / rate:.2f} {home}."
    )


def facts_agent(state: TravelState):
    facts: list[str] = []
    home = _valid_currency(_constraint(state, "home_currency"))
    dest_currency = _valid_currency(_constraint(state, "destination_currency"))
    destination, extra_calls = _resolve_destination(state)
    origin = _constraint(state, "origin")

    try:
        rate_line = _exchange_rate_line(home, dest_currency)
        if rate_line:
            facts.append(rate_line)
    except Exception as exc:
        print(f"FACTS AGENT RATE ERROR: {type(exc).__name__}: {exc}", flush=True)

    if destination:
        try:
            who = f"{origin} passport holders" if origin else "tourists"
            visa_query = (
                f"visa requirements for {who} travelling to {destination} "
                f"{datetime.date.today().year} official"
            )
            visa_results = _clean_search_results(
                asyncio.run(tavily_mcp_search(visa_query)),
                max_results=3,
                snippet_chars=400,
            )
            if visa_results:
                facts.append("Visa sources (web search, verify on the official site):\n" + visa_results)
        except Exception as exc:
            print(f"FACTS AGENT VISA ERROR: {type(exc).__name__}: {exc}", flush=True)

    return {
        "travel_facts": "\n".join(facts) or "No verified facts could be retrieved.",
        "messages": [AIMessage(content="Exchange rate and visa facts gathered.")],
        "llm_calls": extra_calls,
    }


# =========================
# Budget Agent - new specialist
# =========================
def budget_agent(state: TravelState):
    prompt = f"""
Analyze whether this trip is realistic for the user's budget.

User Query:
{state['user_query']}

Trip Constraints:
{state.get('trip_constraints', {})}

Flight Results:
{state.get('flight_results', '')}

Hotel Results:
{state.get('hotel_results', '')}

Weather Results:
{state.get('weather_results', '')}

Verified Facts:
{_truncate(state.get('travel_facts', ''), 1500)}

Return:
1. Estimated cost categories
2. Budget risk areas
3. Money-saving suggestions
4. Overall feasibility

Give clearly labelled rough estimates for accommodation, food, local transport
and activities, and compare the total with the user's stated budget.
Rules:
- Show amounts in the traveller's home currency; convert with the exchange
  rate in Verified Facts only.
- Flights: use only a fare quoted in Flight Results with its source. If there
  is none, write "Flights: check live fares" and give the total EXCLUDING
  flights. Never estimate a fare or fare range yourself.

Be concise: one compact table plus short bullet points, under 300 words.
"""

    budget_text = _invoke(
        "You are a practical travel budget analyst.",
        prompt,
        MAX_TOKENS["budget"],
    )

    return {
        "budget_results": budget_text,
        "messages": [AIMessage(content="Budget assessment generated.")],
        "llm_calls": 1,
    }


# =========================
# Itinerary Agent - original behavior extended with selected results
# =========================
_MONTH = r"(?:jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)[a-z]*"
_WEEKDAY = r"(?:mon|tue(?:s)?|wed(?:nes)?|thu(?:rs)?|fri|sat(?:ur)?|sun)(?:day)?"
# "10 Mar (Fri)", "Feb 10, Friday" and "Fri, 10 March".
_DATE = rf"(?:\d{{1,2}}\s+{_MONTH}|{_MONTH}\s+\d{{1,2}})\b(?:,?\s+\d{{4}})?"
_DATED_WEEKDAY = re.compile(
    rf"(?P<d1>{_DATE})(?P<s1>\s*[(,]\s*)(?P<w1>{_WEEKDAY})\b"
    rf"|\b(?P<w2>{_WEEKDAY})(?P<s2>,?\s+)(?P<d2>{_DATE})",
    re.I,
)


def _fix_weekdays(text: str, start: str) -> str:
    """Correct weekday names next to dates; the models often get them wrong."""
    try:
        first = datetime.date.fromisoformat(start)
    except (TypeError, ValueError):
        return text

    def fix(m: re.Match) -> str:
        date_text, weekday = m["d1"] or m["d2"], m["w1"] or m["w2"]
        day = int(re.search(r"\d{1,2}", date_text).group())
        month = re.search(_MONTH, date_text, re.I).group()[:3].title()
        year = re.search(r"\d{4}", date_text)
        try:
            date = datetime.datetime.strptime(
                f"{day} {month} {year.group() if year else first.year}", "%d %b %Y"
            ).date()
            if not year and date < first - datetime.timedelta(days=180):
                date = date.replace(year=date.year + 1)  # a trip over New Year
        except ValueError:
            return m.group()
        name = f"{date:%A}" if weekday.lower().endswith("day") else f"{date:%a}"
        return f"{date_text}{m['s1']}{name}" if m["d1"] else f"{name}{m['s2']}{date_text}"

    return _DATED_WEEKDAY.sub(fix, text)


def _with_test_notice(text: str) -> str:
    # Added by code, not the LLM, so it can never be dropped or reworded.
    return f"{TEST_FARE_NOTICE}\n\n{text.replace(TEST_FARE_NOTICE, '').strip()}"


def itinerary_agent(state: TravelState):
    feedback = (state.get("human_feedback") or "").strip()
    previous_draft = state.get("itinerary", "")
    is_revision = bool(feedback and previous_draft)
    rerun = set(state.get("selected_agents", []))

    # On a revision only the results of re-run agents are sent: the previous
    # draft already contains the rest, and resending everything would push
    # the prompt past the per-request token limit.
    scale = 0.6 if is_revision else 1.0
    sections: list[str] = []

    def add(title: str, key: str, agent: str, limit: int) -> None:
        value = state.get(key)
        if value and (not is_revision or agent in rerun):
            sections.append(f"{title}:\n{_truncate(value, int(limit * scale))}")

    route_text = (state.get("route_facts") or {}).get("text", "")
    if route_text:
        sections.append(route_text)
    add("Flight Results", "flight_results", "flight_agent", 3000)
    add("Hotel Results", "hotel_results", "hotel_agent", 2500)
    add("Weather Results", "weather_results", "weather_agent", 1000)
    if state.get("travel_facts"):
        sections.append(f"Verified Facts:\n{_truncate(state['travel_facts'], 1500)}")
    add("Budget Results", "budget_results", "budget_agent", 2500)

    revision_section = ""
    if is_revision:
        revision_section = f"""
This is a REVISION. The human reviewer rejected the previous draft.

Reviewer Feedback (apply it carefully):
{feedback}

Previous Draft:
{previous_draft}

Updated specialist results (only for what changed) are below.
"""

    home = _constraint(state, "home_currency") or "the traveller's home currency"
    results = "\n\n".join(sections)
    prompt = f"""
Create a complete travel itinerary.
{revision_section}
User Query:
{state['user_query']}

Trip Constraints:
{state.get('trip_constraints', {})}

{results}

Make the itinerary practical, budget-aware, and easy to follow.
Create a clear draft that is ready for human review.
Keep it under 800 words: a short summary, a day-by-day plan, where to stay,
and a compact budget table. Only include weather advice if weather results
are provided.

Accuracy rules:
- Show prices in {home}. Convert only with the exchange rate in Verified Facts.
- Visa: state requirements only from the visa sources in Verified Facts, name
  the source, and tell the traveller to confirm on the official government
  site. If there is no visa source, say visa rules must be checked.
- Flight prices: only quote fares that appear in Flight Results with a source.
  Otherwise write "check live fares" and give the budget total excluding flights.
- Keep each quoted fare's departure city, airline and dates exactly as in
  Flight Results. If that city is not the one the plan departs from, label it,
  e.g. "example fare from Chennai". If Flight Results states "Trip dates", use
  exactly those dates and say so if they are assumed. Otherwise fare dates are
  examples only and the trip's dates follow the requested length. Never turn a fare into one-way or
  round-trip, or multiply it, unless the source says so.
- Copy fares from Flight Results exactly, without rounding. Base the plan on
  one listed fare and use its departure and arrival times. Plan nothing at the
  destination before the outbound flight lands. On the last day, checkout and
  every activity must end 3 hours before the return flight departs; if it
  leaves in the morning, that day is only the airport transfer.
- Flight times and nonstop vs connecting: as given with the fares in Flight
  Results, otherwise only as given in the Route facts.
- Airlines: only name airlines mentioned in Flight Results.
- End with a short "Sources" list of the URLs you relied on.
"""

    itinerary_text = _invoke(
        "You are an expert travel planner.",
        prompt,
        MAX_TOKENS["itinerary"],
    )

    itinerary_text = _fix_weekdays(
        itinerary_text, (state.get("route_facts") or {}).get("trip_start", "")
    )
    flight_text = f"{state.get('flight_sources', '')}\n{state.get('flight_results', '')}"
    unsourced = _unsourced_fare_lines(itinerary_text, flight_text)
    issues = _flight_issues(itinerary_text, state.get("route_facts") or {}, flight_text)

    approval_request = (
        "Please review the revised draft itinerary. Approve it to create the "
        "final polished plan, or provide more feedback for another revision."
        if is_revision
        else "Please review the generated draft itinerary. Approve it to create the "
        "final polished plan, or provide feedback for revision."
    )
    if unsourced:
        approval_request += (
            "\n\nFact check: these flight prices do not come from any source and "
            "will be replaced with \"check live fares\" in the final plan:\n- "
            + "\n- ".join(unsourced)
        )
    if issues:
        approval_request += (
            "\n\nFact check: these flight details are wrong and will be corrected "
            "in the final plan:\n- " + "\n- ".join(issues)
        )

    if state.get("test_fares"):
        itinerary_text = _with_test_notice(itinerary_text)
        approval_request += (
            "\n\nThe flight prices are Duffel test data, not real fares."
        )

    return {
        "itinerary": itinerary_text,
        "unsourced_fares": unsourced,
        "flight_issues": issues,
        "approval_request": approval_request,
        "messages": [AIMessage(content="Draft itinerary created for human review.")],
        "llm_calls": 1,
    }


# =========================
# Fare fact check (deterministic)
# =========================
_MONEY = re.compile(
    r"(?:₹|rs\.?|inr|usd|us\$|\$|aed|¥|jpy|thb|฿|€|eur|£|gbp)\s?(\d[\d,.\u202f\u00a0 ]*\d|\d)\s?(k|lakh)?"
    r"|(\d[\d,.\u202f\u00a0 ]*\d|\d)\s?(k|lakh)?\s?(?:inr|usd|aed|jpy|thb|eur|gbp|rupees)",
    re.I,
)
# Words that mean "the price of a flight" (bare "flight" is too broad: it
# appears next to metro passes, visa fees and day plans).
_FARE_WORDS = re.compile(
    r"\bfares?\b|airfares?|air ?tickets?|flight (?:cost|price|ticket)s?|"
    r"round[- ]trip|return flights?|\bflights?\b(?=\s*[|:])",
    re.I,
)
_EXCLUDING = re.compile(r"excl|without flight|not includ|before flight", re.I)
# A price only counts as a fare if it sits right after the fare word.
_FARE_WINDOW = 30


# The models write "Korean\u202fAir" and "round\u2011trip": normalise unusual
# spaces and hyphens before any pattern matching.
_ODD_SPACES = str.maketrans({c: " " for c in "\u00a0\u2007\u2009\u200a\u202f"})
_ODD_DASHES = str.maketrans({c: "-" for c in "\u2010\u2011\u2012\u2013\u2014"})


def _plain(text: str) -> str:
    return (text or "").translate(_ODD_SPACES).translate(_ODD_DASHES)


# Bare numbers in a fare table cell ("| Flights | 76,614 |"): comma-grouped
# (incl. lakh style 1,25,114), space-grouped (28 851) or 5+ digits, so years like 2026 are ignored.
_BARE_AMOUNT = re.compile(r"(?<![\d.])(\d{1,3}(?:,\d{2,3})+|\d{1,3}(?: \d{3})+|\d{5,})(?![\d.])")


def _bare_amounts(text: str) -> set[int]:
    return {int(re.sub(r"[, ]", "", m.group(1))) for m in _BARE_AMOUNT.finditer(text)}


def _amounts(text: str) -> set[int]:
    values = set()
    for m in _MONEY.finditer(text):
        number = m.group(1) or m.group(3) or ""
        suffix = (m.group(2) or m.group(4) or "").lower()
        digits = re.sub(r"[^\d.]", "", number.replace(",", ""))
        try:
            value = float(digits)
        except ValueError:
            continue
        value *= {"k": 1_000, "lakh": 100_000}.get(suffix, 1)
        values.add(int(round(value)))
    return values


def _unsourced_fare_lines(draft: str, sources: str) -> list[str]:
    """Lines quoting a flight price that does not appear in any source."""
    sources, draft = _plain(sources), _plain(draft)
    sourced = _amounts(sources) | _bare_amounts(sources)
    flagged = []
    for line in draft.splitlines():
        if _EXCLUDING.search(line):
            continue
        cells = [c for c in line.split("|") if c.strip()]
        # "| Flights (Emirates) | 28,851 |" is a fare row too.
        is_fare_row = line.lstrip().startswith("|") and cells and (
            _FARE_WORDS.search(cells[0]) or re.match(r"\W*flights?\b", cells[0], re.I)
        )
        matches = list(_FARE_WORDS.finditer(line))
        if is_fare_row and not matches:
            matches = [re.search(r"flights?", line, re.I)]
        for match in matches:
            # Table row about a fare: check the whole row; otherwise only the
            # text right after the fare word.
            window = line if is_fare_row else line[match.end(): match.end() + _FARE_WINDOW]
            found = _amounts(window) | (_bare_amounts(window) if is_fare_row else set())
            if any(a not in sourced for a in found if a >= 1000):
                flagged.append(" ".join(line.split())[:160])
                break
    return flagged[:6]


_NONSTOP = re.compile(r"\bnon[- ]?stops?\b|\bdirect\b", re.I)
_NEGATED_NONSTOP = re.compile(r"\b(?:no|not|isn't|without|rarely)\s+(?:a\s+|any\s+)?(?:direct|non[- ]?stop)", re.I)
_FLIGHTISH = re.compile(r"\bfl(?:y|ies|ight|ights|own)\b|airline|airways|✈", re.I)
_DURATION = re.compile(
    r"(\d{1,2}(?:\.\d)?)\s*(?:h|hr|hrs|hours?)\b(?:\s*(\d{1,2})\s*(?:m|min|mins|minutes)\b)?",
    re.I,
)


_STOPOVER = re.compile(r"stop|connect|layover|via|transit", re.I)


def _nearest_duration(line: str, keyword: re.Match) -> re.Match | None:
    """The flight time closest to "nonstop"/"direct", ignoring one-stop times."""
    window_start = max(0, keyword.start() - 25)
    best, best_gap = None, None
    for d in _DURATION.finditer(line, window_start, keyword.end() + 40):
        if _STOPOVER.search(line[d.end(): d.end() + 20]):
            continue  # "6-9 h with one stop"
        gap = keyword.start() - d.end() if d.end() <= keyword.start() else d.start() - keyword.end()
        if best_gap is None or gap < best_gap:
            best, best_gap = d, gap
    return best


def _origin_cities(route: dict[str, Any]) -> dict[str, str]:
    """Spelling -> city, for every international airport of the origin country."""
    codes = route["origin"]["iata"]
    country = route["origin"]["country"] or (_airport(codes[0]) or {}).get("country", "")
    names: dict[str, str] = {}
    for a in (_AIRPORTS or {}).values():
        if a["country"] != country or not a["iata"] or "international" not in a["name"].lower():
            continue
        city = a["city"].lower()
        for spelling in [city, *_CITY_ALIASES.get(city, [])]:
            names[spelling] = city
        names[a["iata"].lower()] = city
    return names


def _cities_in(text: str, names: dict[str, str]) -> set[str]:
    low = text.lower()
    return {city for spelling, city in names.items() if re.search(rf"\b{re.escape(spelling)}\b", low)}


def _short(line: str) -> str:
    return " ".join(line.replace("|", " ").replace("*", "").split())[:120]


def _flight_issues(draft: str, route: dict[str, Any], sources: str) -> list[str]:
    """Nonstop claims, flight times and fare routes that contradict the facts."""
    if not route or not route.get("origin", {}).get("iata") or not route.get("dest", {}).get("iata"):
        return []
    issues: list[str] = []
    span = _nonstop_span(route)
    names = _origin_cities(route)
    draft, sources = _plain(draft), _plain(sources)
    source_lines = [l for l in sources.splitlines() if l.strip()]

    for line in draft.splitlines():
        # A connecting airline shown with a nonstop-length flight time
        # ("Flight MAA -> DXB (Etihad, 3 h)") even without the word "nonstop".
        if _FLIGHTISH.search(line) and not _STOPOVER.search(line):
            for label, rx, hubs in _HUB_AIRLINES:
                if not rx.search(line):
                    continue
                routing = _airline_routing(route, hubs)
                d = _DURATION.search(line)
                if not routing["nonstop"] and d and not _NONSTOP.search(line):
                    hours = float(d.group(1)) + int(d.group(2) or 0) / 60
                    if 1 <= hours < routing["total"][0] * 0.75:
                        issues.append(
                            f'"{_short(line)}": {label} is not nonstop on this route. '
                            f"Fix: delete this flight's time and any \"nonstop\"/\"direct\" "
                            f"and write instead: \"{label} via {routing['hub']}, "
                            f"{_fmt_span(routing['total'])} in total\"."
                        )
        m = _NONSTOP.search(line)
        if m and not _NEGATED_NONSTOP.search(line):
            airlines = [(label, hubs) for label, rx, hubs in _HUB_AIRLINES if rx.search(line)]
            if airlines or _FLIGHTISH.search(line):
                for label, hubs in airlines:
                    routing = _airline_routing(route, hubs)
                    if not routing["nonstop"]:
                        issues.append(
                            f'"{_short(line)}": {label} is not nonstop on this route. '
                            f"Fix: delete this flight's time and any \"nonstop\"/\"direct\" "
                            f"and write instead: \"{label} via {routing['hub']}, "
                            f"{_fmt_span(routing['total'])} in total\"."
                        )
                # A flight time stated right next to "nonstop"/"direct".
                near = _nearest_duration(line, m)
                if near and span and not any(not _airline_routing(route, h)["nonstop"] for _, h in airlines):
                    hours = float(near.group(1)) + int(near.group(2) or 0) / 60
                    lo, hi = span
                    if hours < lo * 0.75 or hours > hi * 1.25 + 0.5:
                        issues.append(
                            f'"{_short(line)}": wrong flight time. '
                            f"Fix: a nonstop flight takes {_fmt_span(span)}, "
                            f"not {near.group(0).strip()}."
                        )

        # A sourced fare moved to another departure city.
        if _FARE_WORDS.search(line) or line.lstrip().startswith("|"):
            line_cities = _cities_in(line, names)
            for amount in (a for a in _amounts(line) if a >= 1000):
                found = [l for l in source_lines if amount in _amounts(l)]
                src_cities = set().union(*(_cities_in(l, names) for l in found)) if found else set()
                if line_cities and src_cities and not (line_cities & src_cities):
                    src = ", ".join(sorted(c.title() for c in src_cities))
                    issues.append(
                        f'"{_short(line)}": the source gives {amount:,} as the fare from '
                        f"{src}, not from {', '.join(sorted(c.title() for c in line_cities))}. "
                        f'Fix: label it "example fare from {src}" wherever it appears.'
                    )
    # Same problem repeated in several rows: report each once.
    return list(dict.fromkeys(issues))[:6]


# =========================
# Human-in-the-Loop approval
# =========================
def human_approval_agent(state: TravelState):
    # Do not wrap interrupt() in try/except. LangGraph uses it to pause execution.
    review = interrupt(
        {
            "type": "approval",
            "question": "Do you approve this itinerary?",
            "draft_itinerary": state.get("itinerary", ""),
            "approval_request": state.get("approval_request", ""),
            "selected_agents": state.get("selected_agents", []),
            "supervisor_reasoning": state.get("supervisor_reasoning", ""),
            "expected_response": {
                "approved": True,
                "feedback": "Optional revision feedback",
            },
        }
    )

    approved = bool(review.get("approved", False))
    human_feedback = str(review.get("feedback", "")).strip()

    return {
        "approved": approved,
        "human_feedback": human_feedback,
        "messages": [AIMessage(content="Human approval step completed.")],
    }


# =========================
# Final Response Agent - original format kept, HITL feedback added
# =========================
def _unsourced_instruction(state: TravelState) -> str:
    lines = state.get("unsourced_fares") or []
    if not lines:
        return ""
    joined = "\n  ".join(lines)
    return (
        "- These flight prices have no source. Silently replace each such price "
        'with "check live fares" and show totals excluding flights:\n  '
        + joined
        + "\n"
    )


def _flight_issue_instruction(state: TravelState) -> str:
    issues = state.get("flight_issues") or []
    if not issues:
        return ""
    facts = (state.get("route_facts") or {}).get("text", "")
    return (
        "- These flight details are wrong. Apply each \"Fix\" everywhere the "
        "detail appears (summary, tables, day plan and Sources), silently:\n  "
        + "\n  ".join(issues)
        + "\n"
        + facts
        + "\n"
    )


def final_agent(state: TravelState):
    # final_agent only runs after the human approved the draft.
    review_instruction = (
        "The user approved the draft. Preserve its decisions while polishing it."
    )
    if state.get("human_feedback"):
        review_instruction += (
            "\nOptional notes from the reviewer: " + state["human_feedback"]
        )

    # Only the approved draft goes in: it already integrates every specialist
    # result. Re-sending the raw results pushed this prompt past Groq's
    # per-request token limit (413) right after the user clicked Approve.
    final_prompt = f"""
Polish the approved travel plan below into the final answer for the user.

Human Review:
{review_instruction}

User Request:
{state['user_query']}

Approved Draft:
{state.get('itinerary', '')}

Format it with these sections, skipping any the draft has no information for:
1. Trip Summary
2. Flight Information
3. Hotel Suggestions
4. Weather Information
5. Day-by-Day Itinerary
6. Estimated Budget
7. Visa & Entry
8. Final Recommendations
9. Sources

Important:
- Keep every decision, place and figure from the approved draft. Do not add
  new facts, prices or recommendations that are not in the draft.
- Keep every sourced fare in the draft with its departure city, airline and
  source. Write "check live fares" only where the draft gives no price. The
  body and the Sources list must agree.
{_unsourced_instruction(state)}{_flight_issue_instruction(state)}- Keep the draft's "Sources" list at the end.
- Write directly to the traveller. Never mention the draft, the reviewer,
  these instructions, or that anything was replaced or kept.
- Be clear and practical.
"""

    try:
        final_text = _invoke(
            "You are a professional AI travel booking assistant.",
            final_prompt,
            MAX_TOKENS["final"],
        )
        calls = 1
    except Exception as exc:
        # Never lose the plan the user just approved: fall back to the draft.
        print(f"FINAL AGENT ERROR, returning approved draft: {type(exc).__name__}: {exc}")
        final_text = state.get("itinerary", "")
        calls = 0

    final_text = _fix_weekdays(
        final_text, (state.get("route_facts") or {}).get("trip_start", "")
    )
    if state.get("test_fares"):
        final_text = _with_test_notice(final_text)

    return {
        "final_response": final_text,
        "messages": [AIMessage(content=final_text)],
        "llm_calls": calls,
    }


# =========================
# Revision Planner - re-plan after the human rejects a draft
# =========================
def revision_planner_agent(state: TravelState):
    feedback = state.get("human_feedback", "")
    constraints = dict(state.get("trip_constraints") or _empty_constraints())

    prompt = f"""
A human reviewer rejected a draft travel plan and gave feedback.
Decide which specialist agents must run again, and update the trip constraints.

Original request: {state['user_query']}
Current constraints (JSON): {json.dumps(constraints, ensure_ascii=False)}
Reviewer feedback: {feedback}

Agents that can be re-run:
- flight_agent: origin, destination, dates or airline preferences changed
- hotel_agent: accommodation wishes changed (cheaper, area, style, nights)
- weather_agent: destination city or dates changed
- facts_agent: destination, origin or currency changed (visa, exchange rate)
- budget_agent: anything that changes cost or the budget limit

In trip_constraints, start_date is YYYY-MM-DD and travellers is a number.
Only re-run agents whose results are affected. Changes to the day plan alone
(add a rest day, reorder sights) need no re-run.

Return strict JSON only:
{{
  "rerun_agents": [],
  "trip_constraints": {json.dumps(constraints, ensure_ascii=False)},
  "reasoning": ""
}}
"""

    try:
        parsed = _json_from_llm(
            _llm_text(
                "You plan revisions for a travel multi-agent system. Return strict JSON only.",
                prompt,
            )
        )
        requested = parsed.get("rerun_agents", [])
        new_constraints = parsed.get("trip_constraints")
        if isinstance(new_constraints, dict):
            constraints.update(new_constraints)
        reasoning = str(parsed.get("reasoning", "")).strip()
    except Exception as exc:
        print(f"Revision planner fallback used: {exc}")
        requested = ["budget_agent"]
        reasoning = "Revision planner failed; re-running the budget check only."

    selected = [
        a for a in AGENT_ORDER
        if (a in requested and a in KNOWN_AGENTS) or a == "itinerary_agent"
    ]
    return {
        "selected_agents": selected,
        "trip_constraints": constraints,
        "supervisor_reasoning": f"Revision: {reasoning}",
        "messages": [AIMessage(content="Revision plan created.")],
        "llm_calls": 1,
    }


# =========================
# Dynamic Supervisor Routing
# =========================
# The research agents only read the request and constraints, so they run in
# parallel (one LangGraph superstep). Budget needs their results, and the
# itinerary needs everything, so those two run after them, in that order.
RESEARCH_AGENTS = ["flight_agent", "hotel_agent", "weather_agent", "facts_agent"]


def _selected_agents(state: TravelState) -> list[str]:
    selected = state.get("selected_agents", [])
    return [agent for agent in AGENT_ORDER if agent in selected]


def _after_research(state: TravelState) -> str:
    return "budget_agent" if "budget_agent" in _selected_agents(state) else "itinerary_agent"


def route_from_supervisor(state: TravelState) -> str | list[str]:
    if not state.get("guardrail_allowed", True):
        return "guardrail_blocked"
    if state.get("clarification_question"):
        return "clarify"

    research = [a for a in _selected_agents(state) if a in RESEARCH_AGENTS]
    # A list fans out: every agent in it runs at the same time.
    return research or _after_research(state)


def route_after_research(state: TravelState) -> str:
    # Each parallel branch routes to the same next node, which LangGraph runs
    # once after the whole superstep has finished.
    return _after_research(state)


def route_after_human_approval(state: TravelState) -> str:
    # Rejected drafts are re-planned (which agents to re-run), rewritten and
    # reviewed again.
    return "final_agent" if state.get("approved") else "revision_planner"


# =========================
# Build Graph
# =========================
graph = StateGraph(TravelState)

graph.add_node("supervisor", supervisor_agent)
graph.add_node("guardrail_blocked", guardrail_blocked_agent)
graph.add_node("clarify", clarify_agent)
graph.add_node("flight_agent", flight_agent)
graph.add_node("hotel_agent", hotel_agent)
graph.add_node("weather_agent", weather_agent)
graph.add_node("facts_agent", facts_agent)
graph.add_node("revision_planner", revision_planner_agent)
graph.add_node("budget_agent", budget_agent)
graph.add_node("itinerary_agent", itinerary_agent)
graph.add_node("human_approval", human_approval_agent)
graph.add_node("final_agent", final_agent)

ROUTE_MAP = {
    name: name
    for name in ["guardrail_blocked", "clarify", *RESEARCH_AGENTS,
                 "budget_agent", "itinerary_agent"]
}
AFTER_RESEARCH_MAP = {"budget_agent": "budget_agent", "itinerary_agent": "itinerary_agent"}

graph.add_edge(START, "supervisor")
graph.add_conditional_edges("supervisor", route_from_supervisor, ROUTE_MAP)
graph.add_edge("clarify", "supervisor")
graph.add_conditional_edges("revision_planner", route_from_supervisor, ROUTE_MAP)

for _agent in RESEARCH_AGENTS:
    graph.add_conditional_edges(_agent, route_after_research, AFTER_RESEARCH_MAP)

graph.add_edge("budget_agent", "itinerary_agent")
graph.add_edge("itinerary_agent", "human_approval")
graph.add_conditional_edges(
    "human_approval",
    route_after_human_approval,
    {"final_agent": "final_agent", "revision_planner": "revision_planner"},
)
graph.add_edge("final_agent", END)
graph.add_edge("guardrail_blocked", END)

# =========================
# PostgreSQL Checkpointer - original persistence kept
# =========================
DATABASE_URL = get_database_url()
# A pool (instead of one long-lived connection) survives the server closing
# idle connections, and is safe to share across FastAPI worker threads.
_pool = ConnectionPool(
    conninfo=DATABASE_URL,
    min_size=1,
    max_size=10,
    kwargs={
        "autocommit": True,
        "row_factory": dict_row,
        "prepare_threshold": 0,
    },
    # Validate each connection before handing it out; dead ones are replaced.
    check=ConnectionPool.check_connection,
    open=True,
)
checkpointer = PostgresSaver(_pool)
checkpointer.setup()

travel_graph = graph.compile(checkpointer=checkpointer)


# =========================
# FastAPI-facing helpers
# =========================
def _interrupt_payload(result: dict[str, Any]) -> dict[str, Any] | None:
    interrupts = result.get("__interrupt__", [])
    if not interrupts:
        return None

    first_interrupt = interrupts[0]
    payload = getattr(first_interrupt, "value", first_interrupt)
    return payload if isinstance(payload, dict) else {"value": payload}


def _serialize_result(
    result: dict[str, Any],
    thread_id: str,
) -> dict[str, Any]:
    messages = result.get("messages", [])
    last_message = messages[-1].content if messages else ""
    answer = result.get("final_response") or last_message
    interrupt_payload = _interrupt_payload(result)

    if interrupt_payload and interrupt_payload.get("type") == "approval":
        answer = interrupt_payload.get("draft_itinerary") or result.get(
            "itinerary", ""
        )

    pause = (interrupt_payload or {}).get("type")
    question = interrupt_payload.get("question", "") if pause == "clarification" else ""
    if question:
        answer = question

    return {
        "thread_id": thread_id,
        "answer": answer,
        "requires_approval": pause == "approval",
        "requires_clarification": pause == "clarification",
        "clarification_question": question,
        "approval_request": (
            interrupt_payload.get("approval_request", "")
            if pause == "approval"
            else result.get("approval_request", "")
        ),
        "flight_results": result.get("flight_results", ""),
        "hotel_results": result.get("hotel_results", ""),
        "weather_results": result.get("weather_results", ""),
        "budget_results": result.get("budget_results", ""),
        "travel_facts": result.get("travel_facts", ""),
        "unsourced_fares": result.get("unsourced_fares", []),
        "flight_issues": result.get("flight_issues", []),
        "test_fares": result.get("test_fares", False),
        "itinerary": (
            interrupt_payload.get("draft_itinerary", "")
            if pause == "approval"
            else result.get("itinerary", "")
        ),
        "selected_agents": result.get("selected_agents", []),
        "trip_constraints": result.get("trip_constraints", {}),
        "supervisor_reasoning": result.get("supervisor_reasoning", ""),
        "guardrail_allowed": result.get("guardrail_allowed", True),
        "guardrail_reason": result.get("guardrail_reason", ""),
        "approved": result.get("approved"),
        "human_feedback": result.get("human_feedback", ""),
        "llm_calls": result.get("llm_calls", 0),
    }


class NoPendingApprovalError(LookupError):
    """Raised when a resume is requested for a thread that is not paused."""


class NoPendingQuestionError(LookupError):
    """Raised when an answer is sent for a thread that asked no question."""


def _pending_pause(config: dict[str, Any]) -> str | None:
    """Return the type of the interrupt the thread is paused at, if any."""
    interrupts = travel_graph.get_state(config).interrupts
    if not interrupts:
        return None
    value = getattr(interrupts[0], "value", None)
    return value.get("type", "approval") if isinstance(value, dict) else "approval"


# =========================
# Streaming runs: progress events while the graph works
# =========================
# Nodes shown to the user; the pause nodes (approval, clarify) and the
# guardrail message are internal.
_VISIBLE_NODES = {
    "supervisor",
    "revision_planner",
    *RESEARCH_AGENTS,
    "budget_agent",
    "itinerary_agent",
    "final_agent",
}


def _initial_state(user_input: str) -> dict[str, Any]:
    return {
        "messages": [HumanMessage(content=user_input)],
        "user_query": user_input,
        "guardrail_allowed": True,
        "guardrail_reason": "",
        "selected_agents": [],
        "trip_constraints": _empty_constraints(),
        "supervisor_reasoning": "",
        "flight_results": "",
        "hotel_results": "",
        "weather_results": "",
        "budget_results": "",
        "itinerary": "",
        "approval_request": "",
        "approved": False,
        "human_feedback": "",
        "final_response": "",
        "clarification_question": "",
        "clarification_rounds": 0,
        "llm_calls": 0,
    }


def _stream_graph(graph_input: Any, config: dict[str, Any], thread_id: str):
    """
    Run the graph and yield events:
      {"type": "started", "thread_id"}
      {"type": "progress", "node", "status": "running" | "done" | "failed",
       "agents": [...] (when the supervisor or revision planner picked agents)}
      {"type": "result", ...the same fields the JSON endpoints return}
    Errors propagate to the caller after a "failed" progress event.
    """
    yield {"type": "started", "thread_id": thread_id}

    # "tasks" mode reports each node when it starts and when it finishes,
    # including parallel nodes, which "updates" alone cannot show.
    running: set[str] = set()
    try:
        for task in travel_graph.stream(graph_input, config, stream_mode="tasks"):
            name = task.get("name")
            if name not in _VISIBLE_NODES:
                continue
            if "result" not in task and "error" not in task:
                running.add(name)
                yield {"type": "progress", "node": name, "status": "running"}
                continue

            running.discard(name)
            if task.get("error"):
                yield {"type": "progress", "node": name, "status": "failed"}
                continue

            event = {"type": "progress", "node": name, "status": "done"}
            result = task.get("result") or {}
            if (
                name in ("supervisor", "revision_planner")
                and result.get("guardrail_allowed", True) is not False
                and not result.get("clarification_question")
            ):
                event["agents"] = result.get("selected_agents", [])
            yield event
    except Exception:
        # A node that raises ends the stream before its finish event.
        for name in sorted(running):
            yield {"type": "progress", "node": name, "status": "failed"}
        raise

    snapshot = travel_graph.get_state(config)
    result = {**snapshot.values, "__interrupt__": list(snapshot.interrupts)}
    yield {"type": "result", **_serialize_result(result, thread_id)}


def _final_result(events) -> dict[str, Any]:
    """Drain a stream and return its result (for the non-streaming API)."""
    result: dict[str, Any] = {}
    for event in events:
        if event["type"] == "result":
            result = {k: v for k, v in event.items() if k != "type"}
    return result


def _thread_config(thread_id: str) -> dict[str, Any]:
    if not thread_id:
        raise ValueError("thread_id is required to continue a travel plan.")
    return {"configurable": {"thread_id": thread_id}}


# The stream_* functions validate before returning the generator, so a bad
# request fails immediately (409/400) instead of halfway through a stream.
def stream_travel_agent(user_input: str):
    """Start a new travel-planning run (a fresh thread for every request)."""
    # Reusing a thread would keep appending to the checkpointed history forever.
    thread_id = f"user_{uuid.uuid4().hex}"
    return _stream_graph(_initial_state(user_input), _thread_config(thread_id), thread_id)


def stream_clarification(thread_id: str, answer: str):
    """Resume a thread paused at a clarifying question, then plan the trip."""
    config = _thread_config(thread_id)
    if _pending_pause(config) != "clarification":
        raise NoPendingQuestionError(
            "This request is not waiting for an answer - please start a new request."
        )
    return _stream_graph(Command(resume={"answer": answer.strip()}), config, thread_id)


def stream_resume_travel_agent(thread_id: str, approved: bool, feedback: str = ""):
    """Resume the paused thread after human review."""
    config = _thread_config(thread_id)
    # Resuming a thread with no pending interrupt silently returns the old
    # result, so reject it explicitly (e.g. double-clicked Approve).
    if _pending_pause(config) != "approval":
        raise NoPendingApprovalError(
            "This travel plan is not waiting for approval. "
            "It may already be finalized - please start a new request."
        )
    return _stream_graph(
        Command(resume={"approved": approved, "feedback": feedback.strip()}),
        config,
        thread_id,
    )


def run_travel_agent(user_input: str):
    """Start a new travel-planning run and pause at human approval."""
    return _final_result(stream_travel_agent(user_input))


def answer_clarification(thread_id: str, answer: str):
    return _final_result(stream_clarification(thread_id, answer))


def resume_travel_agent(thread_id: str, approved: bool, feedback: str = ""):
    return _final_result(stream_resume_travel_agent(thread_id, approved, feedback))
