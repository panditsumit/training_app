"""
Fitness Agent — POC
Searches the web for exercises based on a fitness goal and splits them
into a weekly workout plan saved as JSON.

Usage:
    python fitness_agent.py --goal "Reduce Weight" --days 4
    python fitness_agent.py --goal "Build Muscle" --days 3
"""

import argparse
import json
import os
import re
import sys
from datetime import date
from typing import Optional

from dotenv import load_dotenv
from langchain_ollama import ChatOllama
from langchain_core.messages import HumanMessage, SystemMessage
from tavily import TavilyClient

load_dotenv()

# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------

TAVILY_API_KEY = os.getenv("TAVILY_API_KEY")
OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "nemotron-3-ultra:cloud")

# Trusted fitness sites only
TRUSTED_DOMAINS = [
    "healthline.com",
    "verywellfit.com",
    "mayoclinic.org",
    "nhs.uk",
    "menshealth.com",
    "womenshealthmag.com",
    "self.com",
    "acefitness.org",
]

# Day name labels
DAY_NAMES = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]


# ---------------------------------------------------------------------------
# Web Search
# ---------------------------------------------------------------------------

def search_exercises(goal: str, days: int) -> list[dict]:
    """Run up to 2 Tavily searches and return combined results."""
    if not TAVILY_API_KEY:
        raise EnvironmentError("TAVILY_API_KEY is not set in environment or .env file")

    client = TavilyClient(api_key=TAVILY_API_KEY)

    queries = [
        f"best exercises to {goal} for beginners workout plan",
        f"{goal} {days} day per week workout routine exercises list",
    ]

    all_results: list[dict] = []
    seen_urls: set[str] = set()

    for query in queries:
        print(f"  Searching: {query!r}")
        response = client.search(
            query=query,
            search_depth="basic",
            include_domains=TRUSTED_DOMAINS,
            max_results=5,
        )
        for r in response.get("results", []):
            url = r.get("url", "")
            if url not in seen_urls:
                seen_urls.add(url)
                all_results.append({
                    "title": r.get("title", ""),
                    "url": url,
                    "content": r.get("content", "")[:800],  # trim for prompt size
                })

    return all_results


# ---------------------------------------------------------------------------
# LLM — generate structured workout plan
# ---------------------------------------------------------------------------

def build_plan_with_llm(goal: str, days: int, search_results: list[dict]) -> dict:
    """Ask the LLM to turn raw search snippets into a structured JSON workout plan."""

    llm = ChatOllama(model=OLLAMA_MODEL, temperature=0)

    day_labels = DAY_NAMES[:days]
    sources = [r["url"] for r in search_results]

    context_blocks = "\n\n".join(
        f"[Source {i+1}] {r['title']}\n{r['content']}"
        for i, r in enumerate(search_results)
    )

    system_prompt = (
        "You are a certified personal trainer. "
        "Based on the web content provided, create a practical weekly workout plan. "
        "Output ONLY a valid JSON object — no markdown, no explanation, no extra text."
    )

    user_prompt = f"""
Goal: {goal}
Days per week: {days} ({', '.join(day_labels)})

Web research snippets:
{context_blocks}

Create a weekly workout plan as JSON with this exact structure:
{{
  "goal": "{goal}",
  "days_per_week": {days},
  "weekly_plan": {{
    "Monday": {{
      "focus": "<e.g. Full Body HIIT>",
      "duration_minutes": 45,
      "exercises": [
        {{
          "name": "<exercise name>",
          "sets": 3,
          "reps_or_duration": "<e.g. 12 reps or 30 seconds>",
          "rest_seconds": 30,
          "muscles_targeted": ["<muscle>"],
          "tip": "<one-line form tip>"
        }}
      ]
    }}
  }}
}}

Rules:
- Use only the day labels: {day_labels}
- Include 4–6 exercises per day
- Vary the daily focus (e.g. cardio, strength, HIIT) to avoid overtraining
- All exercises must be appropriate for the goal: {goal}
- Output valid JSON only
"""

    print("  Generating workout plan with LLM...")
    response = llm.invoke([
        SystemMessage(content=system_prompt),
        HumanMessage(content=user_prompt),
    ])

    raw = response.content.strip()
    return _parse_json(raw), sources


def _parse_json(text: str) -> dict:
    """Extract JSON from LLM output, handling markdown fences."""
    match = re.search(r"```(?:json)?\s*(.*?)\s*```", text, re.DOTALL)
    if match:
        text = match.group(1)
    else:
        start = text.find("{")
        if start != -1:
            text = text[start:]

    return json.loads(text.strip())


# ---------------------------------------------------------------------------
# Output
# ---------------------------------------------------------------------------

def save_plan(plan: dict, sources: list[str], goal: str, days: int) -> str:
    """Enrich plan with metadata and write to JSON file."""
    plan["generated_date"] = str(date.today())
    plan["sources"] = sources
    plan["note"] = "POC — always consult a healthcare professional before starting a new exercise program."

    safe_goal = re.sub(r"[^a-z0-9]+", "_", goal.lower()).strip("_")
    filename = f"workout_{safe_goal}_{days}days.json"
    output_path = os.path.join(os.path.dirname(__file__), filename)

    with open(output_path, "w") as f:
        json.dump(plan, f, indent=2)

    return output_path


def print_summary(plan: dict, output_path: str):
    print("\n" + "=" * 60)
    print(f"  Fitness Plan: {plan.get('goal')}")
    print(f"  Days/week:    {plan.get('days_per_week')}")
    print("=" * 60)
    for day, detail in plan.get("weekly_plan", {}).items():
        exercises = detail.get("exercises", [])
        focus = detail.get("focus", "")
        print(f"\n  {day} — {focus} ({detail.get('duration_minutes', '?')} min)")
        for ex in exercises:
            print(f"    • {ex['name']}  {ex['sets']}x{ex['reps_or_duration']}")
    print(f"\n  Saved to: {output_path}")
    print("=" * 60 + "\n")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main(goal: str, days: int):
    print(f"\nFitness Agent starting...")
    print(f"  Goal   : {goal}")
    print(f"  Days/wk: {days}\n")

    print("[1/3] Searching the web for exercises...")
    results = search_exercises(goal, days)
    print(f"      Found {len(results)} relevant sources\n")

    print("[2/3] Building workout plan...")
    plan, sources = build_plan_with_llm(goal, days, results)
    print("      Plan generated\n")

    print("[3/3] Saving JSON output...")
    output_path = save_plan(plan, sources, goal, days)

    print_summary(plan, output_path)
    return output_path


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="AI Fitness Exercise Planner")
    parser.add_argument("--goal", type=str, default="Reduce Weight",
                        help='Fitness goal, e.g. "Reduce Weight", "Build Muscle"')
    parser.add_argument("--days", type=int, default=4,
                        help="Number of workout days per week (1–7)")
    args = parser.parse_args()

    if not 1 <= args.days <= 7:
        print("Error: --days must be between 1 and 7")
        sys.exit(1)

    main(goal=args.goal, days=args.days)
