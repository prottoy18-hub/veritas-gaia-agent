"""
Local Windows/CLI runner for Hugging Face Agents Course Unit 4.
Lets you inspect every question, cache answers locally, retry only failed tasks,
and submit directly to the official Unit 4 leaderboard with your public Space URL.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

# Prevent Windows PowerShell cp1252 ('charmap') crashes on Unicode characters
os.environ.setdefault("PYTHONUTF8", "1")
os.environ.setdefault("PYTHONIOENCODING", "utf-8")
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")

import requests
from dotenv import load_dotenv

from agent import GaiaAgent
from tools import DEFAULT_API_URL

load_dotenv()

CACHE_FILE = Path("answers_cache.json")


def load_cache() -> dict[str, str]:
    if CACHE_FILE.exists():
        return json.loads(CACHE_FILE.read_text(encoding="utf-8"))
    return {}


def save_cache(cache: dict[str, str]) -> None:
    CACHE_FILE.write_text(json.dumps(cache, indent=2, ensure_ascii=False), encoding="utf-8")


def fetch_questions() -> list[dict]:
    resp = requests.get(f"{DEFAULT_API_URL}/questions", timeout=30)
    resp.raise_for_status()
    return resp.json()


def cmd_test_one() -> None:
    resp = requests.get(f"{DEFAULT_API_URL}/random-question", timeout=30)
    resp.raise_for_status()
    item = resp.json()
    print(f"Task ID : {item.get('task_id')}")
    print(f"File    : {item.get('file_name') or 'None'}")
    print(f"Question: {item.get('question')}\n")

    agent = GaiaAgent()
    answer = agent(
        question=item["question"],
        task_id=item["task_id"],
        file_name=item.get("file_name"),
    )
    print(f"\n>>> EXACT-MATCH ANSWER: {answer}")


def cmd_run_all(force_fresh: bool = False, delay_sec: float = 4.0) -> None:
    questions = fetch_questions()
    cache = {} if force_fresh else load_cache()
    agent = GaiaAgent()

    for idx, item in enumerate(questions, start=1):
        task_id = item["task_id"]
        question = item["question"]
        file_name = item.get("file_name")

        if task_id in cache and cache[task_id] and not cache[task_id].startswith("AGENT ERROR:"):
            print(f"[{idx:02d}/{len(questions)}] CACHED {task_id} -> {cache[task_id]}")
            continue

        print(f"\n[{idx:02d}/{len(questions)}] RUNNING {task_id} (file={file_name or 'None'})")
        try:
            answer = agent(question=question, task_id=task_id, file_name=file_name)
            cache[task_id] = answer
            print(f"    -> ANSWER: {answer}")
        except Exception as exc:
            cache[task_id] = f"AGENT ERROR: {exc}"
            print(f"    -> ERROR: {exc}")

        save_cache(cache)
        if delay_sec > 0 and idx < len(questions):
            time.sleep(delay_sec)

    print(f"\nSaved {len(cache)} answers to {CACHE_FILE.resolve()}.")
    print("Review answers_cache.json, then run with --submit to post to the leaderboard.")


def cmd_submit(username: str, agent_code: str) -> None:
    if not CACHE_FILE.exists():
        raise SystemExit("ERROR: answers_cache.json not found. Run --run-all first.")

    questions = fetch_questions()
    cache = load_cache()
    answers_payload = []
    missing = []

    for item in questions:
        tid = item["task_id"]
        ans = cache.get(tid, "")
        if not ans or ans.startswith("AGENT ERROR:"):
            missing.append(tid)
        answers_payload.append({"task_id": tid, "submitted_answer": ans})

    if missing:
        print(f"WARNING: {len(missing)} tasks are missing or errored: {missing}")

    payload = {
        "username": username.strip(),
        "agent_code": agent_code.strip(),
        "answers": answers_payload,
    }
    resp = requests.post(f"{DEFAULT_API_URL}/submit", json=payload, timeout=60)
    resp.raise_for_status()
    result = resp.json()
    print("\n=== OFFICIAL LEADERBOARD SUBMISSION RESULT ===")
    print(json.dumps(result, indent=2))


def main() -> None:
    parser = argparse.ArgumentParser(description="HF Agents Course Unit 4 Local Runner")
    parser.add_argument("--test-one", action="store_true", help="Test on 1 random question")
    parser.add_argument("--run-all", action="store_true", help="Run all 20 questions with caching")
    parser.add_argument("--fresh", action="store_true", help="Ignore existing cache when using --run-all")
    parser.add_argument("--delay", type=float, default=4.0, help="Seconds between questions (rate-limit safety)")
    parser.add_argument("--submit", action="store_true", help="Submit cached answers to the official leaderboard")
    parser.add_argument("--username", type=str, default=os.getenv("HF_USERNAME", ""), help="Your Hugging Face username")
    parser.add_argument(
        "--agent-code",
        type=str,
        default=os.getenv("AGENT_CODE_URL", ""),
        help="Public HF Space/repo URL ending in /tree/main",
    )
    args = parser.parse_args()

    if args.test_one:
        cmd_test_one()
    elif args.run_all:
        cmd_run_all(force_fresh=args.fresh, delay_sec=args.delay)
    elif args.submit:
        if not args.username or not args.agent_code:
            raise SystemExit("ERROR: --submit requires --username and --agent-code (your public HF Space URL).")
        cmd_submit(username=args.username, agent_code=args.agent_code)
    else:
        parser.print_help()


if __name__ == "__main__":
    main()
