"""Live flight offers from the Duffel API (https://duffel.com/docs/api/v2)."""

import datetime
import os
import re
from typing import Any

import requests

OFFER_REQUESTS_URL = "https://api.duffel.com/air/offer_requests"
# How long Duffel waits for airlines; our own timeout must be longer.
SUPPLIER_TIMEOUT_MS = 15_000
HTTP_TIMEOUT_S = 40


def duffel_token() -> str:
    return (os.getenv("DUFFEL_API_KEY") or os.getenv("DUFFEL_ACCESS_TOKEN") or "").strip()


def search_round_trip(
    origin: str,
    destination: str,
    depart: datetime.date,
    back: datetime.date,
    adults: int = 1,
) -> dict[str, Any]:
    """
    Search economy round trips between two IATA airport or city codes.

    Returns {"live": bool, "offers": [...]}, cheapest first within a currency.
    "live" is False for a test-mode token, whose prices are not real.
    """
    response = requests.post(
        OFFER_REQUESTS_URL,
        params={"return_offers": "true", "supplier_timeout": SUPPLIER_TIMEOUT_MS},
        headers={
            "Authorization": f"Bearer {duffel_token()}",
            "Duffel-Version": "v2",
            "Accept": "application/json",
        },
        json={
            "data": {
                "slices": [
                    {
                        "origin": origin,
                        "destination": destination,
                        "departure_date": depart.isoformat(),
                    },
                    {
                        "origin": destination,
                        "destination": origin,
                        "departure_date": back.isoformat(),
                    },
                ],
                "passengers": [{"type": "adult"}] * adults,
                "cabin_class": "economy",
                "max_connections": 1,
            }
        },
        timeout=HTTP_TIMEOUT_S,
    )
    if not response.ok:
        raise RuntimeError(f"Duffel returned {response.status_code}: {response.text[:300]}")

    data = response.json().get("data") or {}
    offers = []
    for raw in data.get("offers") or []:
        try:
            offers.append(_parse_offer(raw))
        except (KeyError, IndexError, TypeError, ValueError) as exc:
            print(f"Skipped an unreadable Duffel offer: {type(exc).__name__}: {exc}")
    offers.sort(key=lambda o: o["amount"])
    # A missing flag is treated as test data: never call a price real by accident.
    return {"live": data.get("live_mode") is True, "offers": offers}


def _parse_offer(raw: dict[str, Any]) -> dict[str, Any]:
    return {
        "airline": raw["owner"]["name"],
        "amount": float(raw["total_amount"]),
        "currency": raw["total_currency"],
        "slices": [_parse_slice(s) for s in raw["slices"]],
    }


def _parse_slice(raw: dict[str, Any]) -> dict[str, Any]:
    segments = raw["segments"]
    via = [s["destination"]["iata_code"] for s in segments[:-1]]
    # A single flight can still land on the way (a technical stop).
    technical = sum(len(s.get("stops") or []) for s in segments)
    return {
        "from": segments[0]["origin"]["iata_code"],
        "to": segments[-1]["destination"]["iata_code"],
        "departs": datetime.datetime.fromisoformat(segments[0]["departing_at"]),
        "arrives": datetime.datetime.fromisoformat(segments[-1]["arriving_at"]),
        "minutes": _minutes(raw.get("duration")),
        "via": via,
        "stops": len(via) + technical,
        "operated_by": list(dict.fromkeys(s["operating_carrier"]["name"] for s in segments)),
    }


def _minutes(duration: str | None) -> int | None:
    """ISO 8601 duration ("PT02H26M", "P1DT3H") to minutes."""
    match = re.fullmatch(
        r"P(?:(\d+)D)?(?:T(?:(\d+)H)?(?:(\d+)M)?(?:\d+(?:\.\d+)?S)?)?", duration or ""
    )
    if not match:
        return None
    days, hours, minutes = (int(g or 0) for g in match.groups())
    return (days * 1440 + hours * 60 + minutes) or None
