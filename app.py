"""
Hugging Face Agents Course — Unit 4 Final Project Gradio App.
Drop-in upgrade to agents-course/Final_Assignment_Template with answer caching,
multimodal file support, and single-question smoke testing.
"""

from __future__ import annotations

import json
import os
import time
from pathlib import Path

import gradio as gr
import pandas as pd
import requests
from dotenv import load_dotenv

from agent import GaiaAgent
from tools import DEFAULT_API_URL

load_dotenv()

CACHE_FILE = Path("answers_cache.json")
REQUEST_DELAY_SEC = float(os.getenv("REQUEST_DELAY_SEC", "4.0"))


def load_cache() -> dict[str, str]:
    if CACHE_FILE.exists():
        try:
            return json.loads(CACHE_FILE.read_text(encoding="utf-8"))
        except Exception:
            return {}
    return {}


def save_cache(cache: dict[str, str]) -> None:
    CACHE_FILE.write_text(json.dumps(cache, indent=2, ensure_ascii=False), encoding="utf-8")


def clear_cache() -> str:
    if CACHE_FILE.exists():
        CACHE_FILE.unlink()
    return "Cache cleared. Next run will evaluate all 20 questions fresh."


def test_random_question() -> tuple[str, str, str]:
    """Fetch 1 random GAIA question and run the agent without submitting."""
    try:
        resp = requests.get(f"{DEFAULT_API_URL}/random-question", timeout=30)
        resp.raise_for_status()
        item = resp.json()
        task_id = item.get("task_id", "")
        question = item.get("question", "")
        file_name = item.get("file_name", "")

        agent = GaiaAgent()
        answer = agent(question=question, task_id=task_id, file_name=file_name)
        meta = f"Task ID: {task_id} | File: {file_name or 'None'}"
        return meta, question, answer
    except Exception as exc:
        return "Test failed", "", f"ERROR: {exc}"


def run_and_submit_all(profile: gr.OAuthProfile | None):
    """Fetch all 20 questions, run the agent (with resume cache), submit, and return score."""
    if not profile:
        return "Please log in to Hugging Face first using the button above.", None

    username = profile.username.strip()
    space_id = os.getenv("SPACE_ID")
    agent_code = (
        f"https://huggingface.co/spaces/{space_id}/tree/main"
        if space_id
        else os.getenv("AGENT_CODE_URL", "")
    )

    questions_url = f"{DEFAULT_API_URL}/questions"
    submit_url = f"{DEFAULT_API_URL}/submit"

    try:
        agent = GaiaAgent()
    except Exception as exc:
        return f"Error initializing agent: {exc}", None

    try:
        resp = requests.get(questions_url, timeout=30)
        resp.raise_for_status()
        questions_data = resp.json()
    except Exception as exc:
        return f"Error fetching questions from {questions_url}: {exc}", None

    cache = load_cache()
    answers_payload = []
    results_log = []

    for idx, item in enumerate(questions_data, start=1):
        task_id = item.get("task_id")
        question_text = item.get("question", "")
        file_name = item.get("file_name", "")
        if not task_id or not question_text:
            continue

        if task_id in cache and cache[task_id] and not cache[task_id].startswith("AGENT ERROR:"):
            submitted_answer = cache[task_id]
            source = "cached"
        else:
            try:
                submitted_answer = agent(
                    question=question_text,
                    task_id=task_id,
                    file_name=file_name,
                )
                cache[task_id] = submitted_answer
                save_cache(cache)
                source = "fresh"
                if REQUEST_DELAY_SEC > 0 and idx < len(questions_data):
                    time.sleep(REQUEST_DELAY_SEC)
            except Exception as exc:
                submitted_answer = f"AGENT ERROR: {exc}"
                source = "error"

        answers_payload.append({"task_id": task_id, "submitted_answer": submitted_answer})
        results_log.append(
            {
                "Task ID": task_id,
                "File": file_name or "-",
                "Status": source,
                "Question": question_text[:120] + ("..." if len(question_text) > 120 else ""),
                "Submitted Answer": submitted_answer,
            }
        )

    if not answers_payload:
        return "No answers were generated.", pd.DataFrame(results_log)

    submission_data = {
        "username": username,
        "agent_code": agent_code,
        "answers": answers_payload,
    }

    try:
        sub_resp = requests.post(submit_url, json=submission_data, timeout=60)
        sub_resp.raise_for_status()
        result_data = sub_resp.json()
        final_status = (
            f"Submission Successful!\n"
            f"User: {result_data.get('username', username)}\n"
            f"Overall Score: {result_data.get('score', 'N/A')}% "
            f"({result_data.get('correct_count', '?')}/{result_data.get('total_attempted', '?')} correct)\n"
            f"Message: {result_data.get('message', 'No message received.')}"
        )
        return final_status, pd.DataFrame(results_log)
    except Exception as exc:
        return f"Submission Failed: {exc}", pd.DataFrame(results_log)


with gr.Blocks(title="Veritas GAIA Agent — HF Agents Course Unit 4") as demo:
    gr.Markdown(
        "# Veritas GAIA Agent\n"
        "Multimodal tool-calling research agent for the Hugging Face AI Agents Course Unit 4 (GAIA Level 1).\n\n"
        "1. Add `GEMINI_API_KEY` and `HF_TOKEN` in **Space Settings → Variables and secrets**.\n"
        "2. Click **Sign in with Hugging Face** below.\n"
        "3. Optionally run **Test 1 Random Question**, then click **Run Evaluation & Submit All Answers**."
    )

    gr.LoginButton()

    with gr.Row():
        run_button = gr.Button("Run Evaluation & Submit All Answers", variant="primary")
        test_button = gr.Button("Test 1 Random Question")
        clear_button = gr.Button("Clear Answer Cache")

    status_output = gr.Textbox(label="Run Status / Submission Result", lines=5, interactive=False)
    results_table = gr.DataFrame(label="Questions and Agent Answers", wrap=True)

    with gr.Accordion("Single Question Smoke Test Output", open=False):
        test_meta = gr.Textbox(label="Task Metadata", interactive=False)
        test_q = gr.Textbox(label="Question", lines=3, interactive=False)
        test_a = gr.Textbox(label="Agent Answer", interactive=False)

    run_button.click(fn=run_and_submit_all, outputs=[status_output, results_table])
    test_button.click(fn=test_random_question, outputs=[test_meta, test_q, test_a])
    clear_button.click(fn=clear_cache, outputs=[status_output])


if __name__ == "__main__":
    demo.launch(debug=True, share=False)
