"""Local language models that argue about tomorrow, through Ollama's chat API.

Models never invent a price. They read the same fact sheet and return a probability
that 18k gold closes higher. In round two they see each other's evidence but not each
other's numbers, which keeps them from simply copying the majority.
"""
from __future__ import annotations

import json
import os
import statistics
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
from xml.etree import ElementTree

import pandas as pd
import requests

OLLAMA = os.environ.get("OLLAMA_HOST_URL", "http://127.0.0.1:11434")
SCHEMA = {
    "type": "object",
    "properties": {"evidence": {"type": "string"}, "p_up": {"type": "number"}},
    "required": ["evidence", "p_up"],
}
ROLES = {
    "currency": "You are a Tehran free-market dollar dealer. You focus on tether, sanctions, "
                "politics and what moves the rial.",
    "bullion": "You are a global bullion analyst. You focus on the ounce, the Fed, the US dollar "
               "and safe-haven demand.",
    "skeptic": "You are a risk manager. You look for reasons the statistical forecast is wrong, "
               "already priced in, or overconfident.",
}
TASK = ("Estimate the probability that 18k gold in Tehran (in rial) closes HIGHER than its last "
        "close. The statistical model is usually well calibrated; move away from it only when the "
        "news gives a concrete reason that it cannot see. Answer in JSON: evidence = the single "
        "most important fact, at most 30 words; p_up = probability from 0.02 to 0.98.")


def ask(model: str, role: str, prompt: str) -> dict | None:
    body = {
        "model": model, "stream": False, "format": SCHEMA,
        "options": {"temperature": 0.3, "num_predict": 160, "num_ctx": 4096, "seed": 7},
        "messages": [{"role": "system", "content": ROLES[role]}, {"role": "user", "content": prompt}],
    }
    if "qwen" in model:
        body["think"] = False
    try:
        reply = requests.post(f"{OLLAMA}/api/chat", json=body, timeout=600)
        reply.raise_for_status()
        answer = json.loads(reply.json()["message"]["content"])
        p = float(answer["p_up"])
        p = p / 100 if 1 < p <= 100 else p
        if not 0 <= p <= 1:
            return None
        return {"evidence": str(answer["evidence"])[:300], "p_up": min(max(p, 0.02), 0.98)}
    except (requests.RequestException, KeyError, ValueError, TypeError):
        return None


def debate(facts: str, seats: dict[str, str]) -> dict:
    """`seats` maps a role to an Ollama model. Unusable answers are left out of the median."""
    first = {role: ask(model, role, f"{facts}\n\n{TASK}") for role, model in seats.items()}
    second = {}
    for role, model in seats.items():
        others = "\n".join(
            f"- {name}: {a['evidence']}" for name, a in first.items() if a and name != role)
        mine = first[role]
        own = f"Your first answer: p_up={mine['p_up']:.2f}, because {mine['evidence']}" if mine else ""
        second[role] = ask(model, role, f"{facts}\n\nColleagues' evidence:\n{others}\n{own}\n"
                                        f"Keep your view unless their evidence is new and concrete.\n\n{TASK}")

    def median(answers):
        votes = [a["p_up"] for a in answers.values() if a]
        return statistics.median(votes) if votes else None

    return {"first": first, "second": second, "blind": median(first), "final": median(second)}


def headlines(first_day, last_day, now: datetime | None = None, per_topic: int = 5) -> list[str]:
    """English Google News headlines dated from `first_day` to `last_day`, both included."""
    topics = ["Iran (sanctions OR nuclear OR war OR rial)", "gold price ounce"]
    now = now or datetime.now(timezone.utc)
    after, before = pd.Timestamp(first_day), pd.Timestamp(last_day) + pd.Timedelta(days=1)
    titles = []
    for topic in topics:
        try:
            reply = requests.get("https://news.google.com/rss/search", timeout=20, params={
                "q": f"{topic} after:{after:%Y-%m-%d} before:{before:%Y-%m-%d}",
                "hl": "en-US", "gl": "US", "ceid": "US:en"})
            reply.raise_for_status()
            items = ElementTree.fromstring(reply.content).iterfind(".//item")
        except (requests.RequestException, ElementTree.ParseError):
            continue
        found = []
        for item in items:
            published = parsedate_to_datetime(item.findtext("pubDate"))
            # `before:` is loose, so late items are dropped here.
            if after.date() <= published.date() < before.date() and published <= now:
                found.append(item.findtext("title").strip())
        titles += list(dict.fromkeys(found))[:per_topic]
    return titles


def fact_sheet(row, p_statistical: float, news: list[str]) -> str:
    pct = lambda v: f"{100 * v:+.2f}%"
    # Small models misread the sign of a bare gap, so the direction is spelled out.
    side, pull = ("BELOW", "upward") if row.gold_gap > 0 else ("ABOVE", "downward")
    lines = [
        "FACTS (all known right now, before the Tehran market opens)",
        f"Tether/toman since the last close: {pct(row.tether_move)}",
        f"Global gold since the last close: {pct(row.paxg_move)}",
        f"The last 18k price is {abs(100 * row.gold_gap):.2f}% {side} its 24/7 fair value: {pull} pull",
        f"18k gold: last day {pct(row.gold18_r1)}, 5 days {pct(row.gold18_r5)}, 20 days {pct(row.gold18_r20)}",
        f"Free-market dollar: last day {pct(row.usd_r1)}, 5 days {pct(row.usd_r5)}",
        f"Statistical model: P(18k gold closes higher) = {p_statistical:.2f}",
        "Headlines since the last close:",
    ]
    return "\n".join(lines + [f"- {t[:160]}" for t in news] + ([] if news else ["- none available"]))
