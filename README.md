<div align="center">

# Veritas GAIA Agent

**A multimodal, tool-calling research agent built on `smolagents` and `LiteLLM` for the GAIA Level 1 validation benchmark.**

**Official GAIA Level 1:** `80.0% (16/20)` · **Framework:** `smolagents` · **Python:** `3.10+` · **License:** [MIT](LICENSE) · **Hugging Face:** `fahad-fardin/veritas-gaia-agent`

[Architecture](#architecture) • [Multimodal Toolset](#multimodal--web-toolset) • [Engineering Decisions](#engineering-decisions) • [Quickstart](#quickstart) • [Configuration](#configuration) • [Credentials](#verified-credentials)

</div>

Veritas GAIA Agent solves multi-step, real-world reasoning tasks across web search, Wikipedia tables, YouTube transcripts, spreadsheets, PDFs, images, audio clips, and Python code execution. Built for the Hugging Face AI Agents Course Unit 4 evaluation, it achieved an official score of **80.0% (16/20)** on the GAIA Level 1 benchmark and earned the **Certificate of Excellence**.

---

## Benchmark Performance

| Metric | Verified Result | Notes |
| :--- | :--- | :--- |
| **Benchmark** | GAIA Level 1 (Validation Split) | Official Hugging Face AI Agents Course Unit 4 Evaluation |
| **Official Score** | **80.0% (16 / 20)** | Exact-match scoring across text, web, code, and multimodal tasks |
| **Execution Mode** | `smolagents.ToolCallingAgent` | Structured JSON tool calls (`max_steps=12`, `max_retries=4`) |
| **Model Routing** | Provider-agnostic via `LiteLLMModel` | Configurable primary + automatic fallback on HTTP `503` spikes |
| **Hugging Face Repo** | `fahad-fardin/veritas-gaia-agent` | Publicly deployed on Hugging Face Hub |

---

## Architecture

The agent separates structured tool invocation, multimodal file parsing, resilient model/API routing, and exact-match post-processing into four decoupled stages:

```mermaid
flowchart TD
    Q["GAIA Task Input (Question + Optional Attachment)"] --> A["ToolCallingAgent (smolagents + LiteLLMModel)"]

    A --> T1["inspect_attached_file (Excel, CSV, PDF, Image, Audio, Code)"]
    A --> T2["run_python_code (Sandboxed Execution + Path Guards)"]
    A --> T3["google_web_search (Grounded Search -> DuckDuckGo -> Wikipedia)"]
    A --> T4["wikipedia_search & fetch_webpage_text (Tables & Main Content)"]
    A --> T5["get_youtube_transcript & VisitWebpageTool"]

    T1 -- "Upstream /files HTTP 404" --> HF["GAIA Hub Fallback (hf_hub_download 2023/validation)"]
    HF --> T1

    A -- "HTTP 429 / 503" --> R["Exponential Backoff & Fallback Model Switch"]
    R --> A

    A -- "max_steps Reached" --> S["Memory Synthesizer (_synthesize_from_agent_memory)"]
    A -- "Final Tool Result" --> P["Exact-Match Normalizer (clean_exact_match_answer)"]
    S --> P

    P --> OUT["Verified Exact-Match Output"]
```

---

## Multimodal & Web Toolset

All tools are implemented in [`tools.py`](tools.py) and registered inside [`agent.py`](agent.py):

| Tool | Target Modalities / Sources | Core Behavior & Fallback Path |
| :--- | :--- | :--- |
| `inspect_attached_file` | `.xlsx`, `.csv`, `.pdf`, `.png`, `.jpg`, `.mp3`, `.wav`, `.py`, `.txt` | Routes tabular files to `pandas`/`openpyxl`, PDFs to `pypdf` (with multimodal fallback for scanned pages), and images/audio to multimodal inspection. Falls back to `gaia-benchmark/GAIA` on Hub if `/files/{task_id}` returns `404`. |
| `run_python_code` | Arithmetic, sorting, decoding, script runs | Executes deterministic Python inside a restricted `exec` harness with a blocklist preventing filesystem crawling (`os.walk`, `glob.glob`, `iglob`, `.rglob(`, `scandir`, user profile paths). |
| `google_web_search` | Live web facts & recent references | Queries live search grounding first, then falls back cleanly to DuckDuckGo (`ddgs`) and English Wikipedia on quota limits. |
| `wikipedia_search` | Historical facts, structured lists, tables | Uses the MediaWiki `action=parse` API to preserve HTML tables and infoboxes while stripping navigation chrome. |
| `get_youtube_transcript` | Video-referenced GAIA questions | Fetches captions directly via `youtube-transcript-api`. |
| `fetch_webpage_text` | Articles, documentation, raw pages | Extracts clean main-body text via `BeautifulSoup`, paired with `smolagents.VisitWebpageTool`. |

---

## Engineering Decisions

<details>
<summary><strong>1. Why <code>ToolCallingAgent</code> instead of <code>CodeAgent</code></strong></summary>

Code-writing agent loops frequently fail on strict benchmarks due to markdown fence mismatches or `MALFORMED_FUNCTION_CALL` formatting errors. Using `smolagents.ToolCallingAgent` isolates structured JSON tool routing from computation, while delegating exact math, string manipulation, and tabular verification to the dedicated `run_python_code` tool.

</details>

<details>
<summary><strong>2. Automatic <code>/files/{task_id}</code> HTTP 404 Recovery via GAIA Hub</strong></summary>

During Unit 4 evaluation runs, the course scoring API occasionally returned HTTP `404` for task attachments. `inspect_attached_file` intercepts `404` responses and retrieves the exact file from `gaia-benchmark/GAIA` (`2023/validation/{file_name}`) via `hf_hub_download` when `HF_TOKEN` is configured, preventing silent multimodal failures.

</details>

<details>
<summary><strong>3. Exact-Match Answer Normalization & <code>max_steps</code> Recovery</strong></summary>

GAIA evaluates strict exact-match strings, where a stray `"FINAL ANSWER:"` prefix, markdown bolding, or trailing period marks a correct answer wrong. `clean_exact_match_answer()` strips conversational preambles and formatting artifacts, while `_synthesize_from_agent_memory()` extracts the best verified answer from the execution trace if a complex task hits `max_steps=12`.

</details>

<details>
<summary><strong>4. Rate-Limit Resilience, Sandbox Guards & Windows Console Safety</strong></summary>

- **Retry & Fallback**: Exponential backoff handles `429`/`503` transient errors, automatically switching to `LLM_FALLBACK_MODEL_ID` on sustained `503` spikes.
- **Execution Guardrails**: `run_python_code` blocks directory traversal and user-folder enumeration before execution.
- **Cross-Platform CLI**: `run_local_and_submit.py` reconfigures `stdout`/`stderr` to UTF-8 on Windows PowerShell and caches completed task answers locally during evaluation runs.

</details>

<details>
<summary><strong>5. GAIA Anti-Contamination & Secret Hygiene</strong></summary>

To protect benchmark integrity and API credentials, `.gitignore` strictly excludes `.env`, `answers_cache.json`, downloaded `task_files/`, and raw execution logs (`run_log.txt`). No GAIA ground-truth answers, cached evaluation responses, or API keys are committed to this repository.

</details>

---

## Project Structure

```text
veritas-gaia-agent/
├── agent.py                 # ToolCallingAgent orchestration, fallback routing, exact-match post-processing
├── tools.py                 # Multimodal file inspector, sandboxed Python, web/Wikipedia/YouTube tools
├── app.py                   # Gradio evaluation UI & Hugging Face Space entrypoint
├── run_local_and_submit.py  # Local smoke-test, batched evaluation runner, and leaderboard submitter
├── requirements.txt         # Pinned runtime dependencies
├── env.example             # Template for required environment variables (no secrets)
├── assets/
│   └── certificates/        # Verified Hugging Face AI Agents Course credentials
├── LICENSE                  # MIT License
└── README.md
```

---

## Quickstart

### 1. Clone and Install

**Windows (PowerShell):**
```powershell
gh repo clone prottoy18-hub/veritas-gaia-agent
cd veritas-gaia-agent
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
Copy-Item env.example .env
```

**macOS / Linux (Bash):**
```bash
gh repo clone prottoy18-hub/veritas-gaia-agent
cd veritas-gaia-agent
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cp env.example .env
```

### 2. Configure API Keys

Edit `.env` locally with your credentials (see [Configuration](#configuration)). Never commit `.env`.

### 3. Run Locally or Launch the UI

```bash
# Single-question smoke test
python run_local_and_submit.py --test-one

# Full 20-question evaluation with local caching and rate-limit delay
python run_local_and_submit.py --run-all --delay 6

# Submit cached predictions to the Unit 4 leaderboard
python run_local_and_submit.py --submit --username <hf_username> --agent-code <public_repo_url>

# Launch the interactive Gradio Space app locally
python app.py
```

---

## Configuration

All model identifiers are overridable via environment variables (or Hugging Face Space **Settings → Variables and secrets**) using standard `LiteLLM` provider syntax:

| Variable | Required | Default | Purpose |
| :--- | :--- | :--- | :--- |
| `GEMINI_API_KEY` | Yes | — | API key for the default LLM, search grounding, and multimodal inspection |
| `HF_TOKEN` | Recommended | — | Hugging Face Read token enabling `gaia-benchmark/GAIA` attachment fallback |
| `LLM_MODEL_ID` | No | `gemini/gemini-3.5-flash-lite` | Primary LiteLLM model identifier |
| `LLM_FALLBACK_MODEL_ID` | No | `gemini/gemini-helium` | Automatic fallback model on HTTP `503` spikes |
| `GEMINI_MULTIMODAL_MODEL` | No | `gemini-helium` | Primary model for vision, audio, and scanned-PDF inspection |
| `GEMINI_MULTIMODAL_FALLBACK` | No | `gemini-3.5-flash-lite` | Secondary model for multimodal inspection |
| `GEMINI_SEARCH_MODEL` | No | `gemini-3.5-flash-lite` | Model used for live search grounding |
| `REQUEST_DELAY_SEC` | No | `4.0` | Inter-task pacing delay (seconds) during batch evaluation |

---

## Verified Credentials

Earned through the **Hugging Face AI Agents Course** (December 2026):

| Credential | Scope & Result | Original Document |
| :--- | :--- | :--- |
| **Certificate of Excellence — Unit 4 Final Project** | **80.0% (16/20)** on GAIA Level 1 Validation | [PDF](assets/certificates/unit4_certificate_excellence.pdf) |
| **Certificate of Achievement — Unit 1** | Fundamentals of AI Agents | [PDF](assets/certificates/unit1_certificate_achievement.pdf) |

<details open>
<summary><strong>Preview Official Certificates</strong></summary>

<br>

| Unit 4 — Certificate of Excellence (80.0% GAIA Level 1) | Unit 1 — Certificate of Achievement |
| :---: | :---: |
| ![Unit 4 Certificate of Excellence](assets/certificates/unit4_certificate_excellence.webp) | ![Unit 1 Certificate of Achievement](assets/certificates/unit1_certificate_achievement.webp) |

</details>

---

## License

Released under the [MIT License](LICENSE) — Copyright (c) 2026 Fahad Fardin.
