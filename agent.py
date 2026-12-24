"""
GAIA Level 1 Agent built on Hugging Face smolagents (ToolCallingAgent + LiteLLMModel).
Uses native Gemini tool calling + Python execution tool to eliminate MALFORMED_FUNCTION_CALL
and code-block parsing errors, with 429/503 retries and exact-match normalization.
"""

from __future__ import annotations

import os
import random
import re
import time
from typing import Optional

from smolagents import LiteLLMModel, ToolCallingAgent, VisitWebpageTool

from tools import (
    DEFAULT_API_URL,
    download_task_file_to_disk,
    fetch_webpage_text,
    get_youtube_transcript,
    google_web_search,
    inspect_attached_file,
    run_python_code,
    wikipedia_search,
)

GAIA_SYSTEM_INSTRUCTIONS = """You are an expert research and reasoning agent solving GAIA Level 1 benchmark questions.

CRITICAL RULES FOR EXACT-MATCH SCORING:
1. Your final answer MUST be ONLY the exact answer string—no explanation, no preamble, no "FINAL ANSWER:", no markdown formatting, and no trailing period.
2. Numbers:
   - Do NOT include commas (write 1250, not 1,250) unless explicitly asked.
   - Do NOT include units or currency symbols (write 42, not $42 or 42 meters) unless explicitly asked.
   - Follow rounding instructions strictly (e.g., "round to 2 decimal places", "express in USD with two decimal places").
3. Strings & Names:
   - Write the shortest unambiguous form requested (no articles like "a", "an", "the" unless part of an official title).
   - Never abbreviate names or places unless the question asks for an abbreviation.
4. Comma-separated lists:
   - Use a comma followed by a single space (e.g., "apple, banana, cherry") with no "and" before the last item.
5. Efficiency & Tool Strategy:
   - Be decisive: once you have verified the answer from a tool or Python calculation, immediately return the final answer. Never re-fetch a page you already read.
   - If a local file path is provided in the prompt, ALWAYS inspect it using `inspect_attached_file` (passing the EXACT local path given) or `run_python_code` (`pandas`, `pypdf`, etc.) before answering.
   - If a question contains reversed/encoded text, use `run_python_code` to decode it first, then solve the decoded instruction.
   - For factual lookups (history, biographies, competitions, discographies, sports, geography), use `wikipedia_search` or `google_web_search`.
   - For YouTube links, call `get_youtube_transcript` first.
   - Always use `run_python_code` for arithmetic, sorting, alphabetizing, and Excel/CSV calculations.
"""


def clean_exact_match_answer(raw_answer: object) -> str:
    """Normalize the agent's final output so GAIA exact-match scoring doesn't fail on wrappers."""
    if raw_answer is None:
        return ""
    text = str(raw_answer).strip()
    if (
        text.lower() in {"none", "null", ""}
        or "'type': 'function'" in text
        or '"type": "function"' in text
        or text.startswith("[{'id': 'call_")
    ):
        return ""

    text = re.sub(
        r"^(?:final\s*answer|answer|result|output)\s*[:\-]\s*",
        "",
        text,
        flags=re.IGNORECASE,
    ).strip()

    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    if len(lines) > 1:
        text = lines[-1]

    text = re.sub(r"^[*`\"']+|[*`\"']+$", "", text).strip()

    if text.endswith(".") and not re.search(r"(?:\b[A-Z]\.){2,}$", text):
        text = text[:-1].strip()

    return text


def _synthesize_from_agent_memory(agent: ToolCallingAgent, question: str) -> str:
    """Fallback extraction if the agent hits max_steps and returns empty."""
    api_key = os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")
    if not api_key:
        return ""
    try:
        from google import genai

        snippets = []
        for step in getattr(agent.memory, "steps", [])[-6:]:
            obs = getattr(step, "observations", None)
            if obs:
                snippets.append(str(obs)[:2500])
        if not snippets:
            return ""

        client = genai.Client(api_key=api_key)
        model_name = os.getenv("GEMINI_MULTIMODAL_FALLBACK", "gemini-3.5-flash-lite")
        prompt = (
            f"Based ONLY on the research notes below, output the single exact-match answer "
            f"to this question with ZERO explanation, ZERO punctuation wrappers, and ZERO preamble.\n\n"
            f"QUESTION: {question}\n\n"
            f"RESEARCH NOTES:\n" + "\n---\n".join(snippets)
        )
        resp = client.models.generate_content(model=model_name, contents=prompt)
        return clean_exact_match_answer(resp.text or "")
    except Exception:
        return ""


class GaiaAgent:
    """Wrapper around smolagents.ToolCallingAgent configured for GAIA Level 1 accuracy."""

    def __init__(
        self,
        model_id: Optional[str] = None,
        fallback_model_id: Optional[str] = None,
        max_steps: int = 12,
        api_url: str = DEFAULT_API_URL,
    ) -> None:
        self.api_url = api_url
        self.model_id = model_id or os.getenv("LLM_MODEL_ID", "gemini/gemini-3.5-flash-lite")
        self.fallback_model_id = fallback_model_id or os.getenv(
            "LLM_FALLBACK_MODEL_ID", "gemini/gemini-helium"
        )
        self.max_steps = max_steps

        self.api_key = (
            os.getenv("GEMINI_API_KEY")
            or os.getenv("OPENROUTER_API_KEY")
            or os.getenv("HF_TOKEN")
        )
        self.tools = [
            google_web_search,
            wikipedia_search,
            run_python_code,
            inspect_attached_file,
            get_youtube_transcript,
            fetch_webpage_text,
            VisitWebpageTool(),
        ]

    def _make_model(self, model_id: str) -> LiteLLMModel:
        kwargs = {"model_id": model_id}
        if self.api_key:
            kwargs["api_key"] = self.api_key
        return LiteLLMModel(**kwargs)

    def _build_agent(self, model_id: str) -> ToolCallingAgent:
        return ToolCallingAgent(
            tools=self.tools,
            model=self._make_model(model_id),
            max_steps=self.max_steps,
            verbosity_level=1,
        )

    def __call__(
        self,
        question: str,
        task_id: Optional[str] = None,
        file_name: Optional[str] = None,
        max_retries: int = 4,
    ) -> str:
        """Solve a single GAIA question with file downloading, retries, and model fallback."""
        file_note = ""
        if task_id and file_name:
            local_file = download_task_file_to_disk(
                task_id=task_id,
                file_name=file_name,
                api_url=self.api_url,
            )
            if local_file is not None:
                file_note = (
                    f"\n\nATTACHED FILE:\n"
                    f"- Original filename: {file_name}\n"
                    f"- EXACT local path: {local_file.resolve()}\n"
                    f"Call `inspect_attached_file` with this EXACT local path (or read it in `run_python_code`)."
                )

        full_prompt = (
            f"{GAIA_SYSTEM_INSTRUCTIONS}\n\n"
            f"QUESTION:\n{question}{file_note}\n\n"
            f"Return ONLY the exact final answer."
        )

        current_model = self.model_id
        last_error: Optional[Exception] = None

        for attempt in range(1, max_retries + 1):
            try:
                agent = self._build_agent(current_model)
                raw_result = agent.run(full_prompt)
                cleaned = clean_exact_match_answer(raw_result)
                if not cleaned:
                    cleaned = _synthesize_from_agent_memory(agent, question)
                return cleaned
            except Exception as exc:
                last_error = exc
                err_str = str(exc).lower()
                is_transient = any(
                    token in err_str
                    for token in (
                        "429",
                        "503",
                        "unavailable",
                        "high demand",
                        "overloaded",
                        "rate limit",
                        "quota",
                        "resource_exhausted",
                        "timeout",
                        "malformed_function_call",
                        "internalservererror",
                    )
                )
                if attempt < max_retries and is_transient:
                    if (
                        any(t in err_str for t in ("503", "unavailable", "high demand", "overloaded"))
                        and self.fallback_model_id
                        and current_model != self.fallback_model_id
                    ):
                        print(
                            f"[Fallback] {current_model} returned 503 high demand. "
                            f"Switching to {self.fallback_model_id}..."
                        )
                        current_model = self.fallback_model_id
                        time.sleep(2.0)
                        continue

                    wait_sec = (10 * attempt) + random.uniform(2, 5)
                    print(
                        f"[Retry {attempt}/{max_retries}] Transient error on task {task_id}. "
                        f"Waiting {wait_sec:.1f}s..."
                    )
                    time.sleep(wait_sec)
                    continue
                break

        raise RuntimeError(f"Agent failed after {max_retries} attempts: {last_error}")
