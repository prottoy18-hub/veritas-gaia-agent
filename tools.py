"""
Multimodal and web tools for the Hugging Face Agents Course Unit 4 (GAIA Level 1) agent.
"""

from __future__ import annotations

import os
import re
from pathlib import Path
from typing import Optional
from urllib.parse import parse_qs, urlparse

import pandas as pd
import requests
from bs4 import BeautifulSoup
from pypdf import PdfReader
from smolagents import tool

DEFAULT_API_URL = "https://agents-course-unit4-scoring.hf.space"
FILES_CACHE_DIR = Path(__file__).resolve().parent / "task_files"
FILES_CACHE_DIR.mkdir(exist_ok=True)


def download_task_file_to_disk(
    task_id: str,
    file_name: Optional[str] = None,
    api_url: str = DEFAULT_API_URL,
) -> Optional[Path]:
    """
    Download an evaluation task's attached file from the Unit 4 API.
    If the official /files/{task_id} endpoint returns 404 (known upstream GAIA path bug),
    automatically fall back to downloading 2023/validation/{file_name} from gaia-benchmark/GAIA
    using HF_TOKEN.
    """
    if not task_id:
        return None

    safe_name = Path(file_name).name if file_name else f"{task_id}.bin"
    dest = FILES_CACHE_DIR / safe_name
    if dest.exists() and dest.stat().st_size > 0:
        return dest

    url = f"{api_url.rstrip('/')}/files/{task_id}"
    try:
        resp = requests.get(url, timeout=60)
        if resp.status_code == 200:
            if not file_name:
                cd = resp.headers.get("content-disposition", "")
                match = re.search(r'filename="?([^";]+)"?', cd)
                if match:
                    dest = FILES_CACHE_DIR / Path(match.group(1)).name
            dest.write_bytes(resp.content)
            print(f"[File] Saved {dest} ({dest.stat().st_size} bytes)")
            return dest
        print(f"[File] Official API returned HTTP {resp.status_code} for {task_id}; trying GAIA Hub fallback...")
    except Exception as exc:
        print(f"[File] Official API error for {task_id}: {exc}; trying GAIA Hub fallback...")

    # Fallback: official gaia-benchmark/GAIA dataset on Hugging Face Hub
    hf_token = os.getenv("HF_TOKEN")
    if file_name and hf_token:
        try:
            import shutil
            from huggingface_hub import hf_hub_download

            cached_path = hf_hub_download(
                repo_id="gaia-benchmark/GAIA",
                repo_type="dataset",
                filename=f"2023/validation/{safe_name}",
                token=hf_token,
            )
            shutil.copy2(cached_path, dest)
            print(f"[File] Fallback downloaded {safe_name} from gaia-benchmark/GAIA ({dest.stat().st_size} bytes)")
            return dest
        except Exception as exc:
            print(f"[File] GAIA Hub fallback failed for {safe_name}: {exc}")
    elif file_name and not hf_token:
        print(
            "[File] HF_TOKEN not set — set HF_TOKEN after accepting gaia-benchmark/GAIA "
            "terms to enable attachment fallback."
        )

    return None


def _analyze_media_with_gemini(file_path: Path, prompt: str) -> str:
    """Use Gemini multimodal API to inspect images, scanned PDFs, or audio with 503 fallback."""
    api_key = os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")
    if not api_key:
        return (
            "ERROR: GEMINI_API_KEY is not set. Set GEMINI_API_KEY in your Space secrets "
            "or .env file to enable image/audio analysis."
        )

    try:
        from google import genai
        from google.genai import types
    except ImportError:
        return "ERROR: google-genai package is not installed. Run: pip install google-genai"

    ext = file_path.suffix.lower()
    mime_map = {
        ".png": "image/png",
        ".jpg": "image/jpeg",
        ".jpeg": "image/jpeg",
        ".webp": "image/webp",
        ".gif": "image/gif",
        ".mp3": "audio/mpeg",
        ".wav": "audio/wav",
        ".m4a": "audio/mp4",
        ".ogg": "audio/ogg",
        ".flac": "audio/flac",
        ".pdf": "application/pdf",
    }
    mime_type = mime_map.get(ext, "application/octet-stream")
    primary_model = os.getenv("GEMINI_MULTIMODAL_MODEL", "gemini-helium")
    fallback_model = os.getenv("GEMINI_MULTIMODAL_FALLBACK", "gemini-3.5-flash-lite")

    client = genai.Client(api_key=api_key)
    file_bytes = file_path.read_bytes()

    models_to_try = [primary_model]
    if fallback_model and fallback_model != primary_model:
        models_to_try.append(fallback_model)

    last_exc: Optional[Exception] = None
    for model_name in models_to_try:
        try:
            response = client.models.generate_content(
                model=model_name,
                contents=[
                    types.Part.from_bytes(data=file_bytes, mime_type=mime_type),
                    prompt,
                ],
            )
            return (response.text or "").strip()
        except Exception as exc:
            last_exc = exc
            if any(t in str(exc).lower() for t in ("503", "unavailable", "high demand", "429")):
                continue
            break

    return f"ERROR analyzing media with Gemini: {last_exc}"


def _html_to_clean_text_with_tables(html: str) -> str:
    """Convert HTML into concise text while preserving tables as pipe-delimited rows."""
    soup = BeautifulSoup(html, "html.parser")

    # Prefer main article container when available
    root = (
        soup.select_one("#mw-content-text .mw-parser-output")
        or soup.select_one("#mw-content-text")
        or soup.find("main")
        or soup.find("article")
        or soup.body
        or soup
    )

    for selector in (
        "script",
        "style",
        "noscript",
        "nav",
        "header",
        "footer",
        "aside",
        ".mw-editsection",
        ".navbox",
        ".vertical-navbox",
        ".reflist",
        ".references",
        ".mw-jump-link",
        "sup.reference",
    ):
        for tag in root.select(selector):
            tag.decompose()

    # Format tables cleanly so each row is a single readable line
    for table in root.find_all("table"):
        row_lines = []
        for tr in table.find_all("tr"):
            cells = [
                re.sub(r"\s+", " ", cell.get_text(" ", strip=True))
                for cell in tr.find_all(["th", "td"])
            ]
            if any(cells):
                row_lines.append(" | ".join(cells))
        table.replace_with(soup.new_string("\n" + "\n".join(row_lines) + "\n"))

    lines = [re.sub(r"\s+", " ", ln).strip() for ln in root.get_text("\n").splitlines()]
    lines = [ln for ln in lines if ln]
    return "\n".join(lines)


@tool
def inspect_attached_file(file_path: str, question: str = "") -> str:
    """
    Inspect a downloaded task file (Excel, CSV, PDF, image, audio, Python, or text) and return
    its extracted contents or multimodal analysis.

    Args:
        file_path: Local path to the downloaded file.
        question: Optional specific question to answer about an image, audio, or document.
    """
    path = Path(file_path)
    if not path.exists():
        return f"ERROR: File not found at {file_path}"

    ext = path.suffix.lower()

    if ext in {".xlsx", ".xls"}:
        try:
            excel = pd.ExcelFile(path)
            sections = [f"Excel file '{path.name}' with sheets: {excel.sheet_names}"]
            for sheet in excel.sheet_names:
                df = pd.read_excel(path, sheet_name=sheet)
                sections.append(
                    f"\n--- Sheet: {sheet} (shape={df.shape}) ---\n"
                    f"Columns: {list(df.columns)}\n"
                    f"{df.to_string(index=False)}"
                )
            return "\n".join(sections)[:16000]
        except Exception as exc:
            return f"ERROR reading Excel file: {exc}"

    if ext == ".csv":
        try:
            df = pd.read_csv(path)
            return (
                f"CSV file '{path.name}' (shape={df.shape})\n"
                f"Columns: {list(df.columns)}\n"
                f"{df.to_string(index=False)}"
            )[:16000]
        except Exception as exc:
            return f"ERROR reading CSV file: {exc}"

    if ext == ".pdf":
        try:
            reader = PdfReader(str(path))
            pages = []
            for idx, page in enumerate(reader.pages, start=1):
                text = (page.extract_text() or "").strip()
                pages.append(f"--- Page {idx} ---\n{text}")
            joined = "\n\n".join(pages).strip()
            if len(joined) < 80:
                prompt = (
                    f"Extract all text and tables verbatim from this PDF. "
                    f"Focus on answering: {question}"
                    if question
                    else "Extract all text, numbers, and tables verbatim from this PDF."
                )
                return _analyze_media_with_gemini(path, prompt)
            return joined[:16000]
        except Exception as exc:
            return f"ERROR reading PDF file: {exc}"

    if ext in {".png", ".jpg", ".jpeg", ".webp", ".gif"}:
        prompt = (
            f"Inspect this image with extreme precision. Transcribe all visible text, numbers, "
            f"labels, or board positions accurately, and answer this question: {question}"
            if question
            else "Inspect this image with extreme precision and transcribe all text, numbers, "
            "objects, and spatial details."
        )
        return _analyze_media_with_gemini(path, prompt)

    if ext in {".mp3", ".wav", ".m4a", ".ogg", ".flac"}:
        prompt = (
            f"Provide a complete, verbatim transcript of this audio clip first, then directly "
            f"answer: {question}"
            if question
            else "Provide a complete, exact, word-for-word transcript of this audio clip."
        )
        return _analyze_media_with_gemini(path, prompt)

    try:
        return path.read_text(encoding="utf-8", errors="replace")[:16000]
    except Exception as exc:
        return f"ERROR reading text file: {exc}"


@tool
def wikipedia_search(query: str, max_chars: int = 10000) -> str:
    """
    Search English Wikipedia and return the article text WITH tables preserved cleanly.
    Use this for biographies, history, albums/discographies, competitions, sports records, and science facts.

    Args:
        query: The topic or exact Wikipedia page title to look up.
        max_chars: Maximum number of characters to return (default 10000).
    """
    headers = {"User-Agent": "HF-Agents-Course-Unit4-StudentBot/1.0"}
    api_url = "https://en.wikipedia.org/w/api.php"
    try:
        search_resp = requests.get(
            api_url,
            params={
                "action": "query",
                "list": "search",
                "srsearch": query,
                "srlimit": 3,
                "format": "json",
            },
            headers=headers,
            timeout=20,
        )
        search_resp.raise_for_status()
        hits = search_resp.json().get("query", {}).get("search", [])
        if not hits:
            return f"No Wikipedia results found for '{query}'."

        top_title = hits[0]["title"]
        other_titles = [h["title"] for h in hits[1:]]

        # Use action=parse so tables and infoboxes are preserved
        parse_resp = requests.get(
            api_url,
            params={
                "action": "parse",
                "page": top_title,
                "prop": "text",
                "redirects": 1,
                "format": "json",
            },
            headers=headers,
            timeout=20,
        )
        parse_resp.raise_for_status()
        html = parse_resp.json().get("parse", {}).get("text", {}).get("*", "")
        clean_text = _html_to_clean_text_with_tables(html) if html else ""
        header = f"Wikipedia Article: {top_title}\nOther matches: {other_titles}\n\n"
        return (header + clean_text)[:max_chars]
    except Exception as exc:
        return f"Wikipedia lookup failed: {exc}"


@tool
def get_youtube_transcript(youtube_url: str) -> str:
    """
    Fetch the text transcript/captions of a YouTube video from its URL.
    Use this whenever a question references a YouTube video link.

    Args:
        youtube_url: Full YouTube URL (e.g., https://www.youtube.com/watch?v=...).
    """
    parsed = urlparse(youtube_url)
    video_id = ""
    if "youtu.be" in parsed.netloc:
        video_id = parsed.path.lstrip("/")
    elif "youtube.com" in parsed.netloc:
        qs = parse_qs(parsed.query)
        video_id = qs.get("v", [""])[0]
        if not video_id and "/shorts/" in parsed.path:
            video_id = parsed.path.split("/shorts/")[-1].split("/")[0]

    if not video_id:
        return f"ERROR: Could not extract YouTube video ID from '{youtube_url}'."

    try:
        from youtube_transcript_api import YouTubeTranscriptApi

        api = YouTubeTranscriptApi()
        if hasattr(api, "fetch"):
            snippets = api.fetch(video_id)
            text = " ".join(s.text for s in snippets)
        else:
            snippets = YouTubeTranscriptApi.get_transcript(video_id)
            text = " ".join(s["text"] for s in snippets)
        return text[:15000]
    except Exception as exc:
        return f"ERROR fetching YouTube transcript for {video_id}: {exc}"


@tool
def google_web_search(query: str) -> str:
    """
    Search the live web using Google Search grounding (with DuckDuckGo and Wikipedia fallback
    on quota limits) and return factual search findings with source URLs.

    Args:
        query: Specific search query to look up on the web.
    """
    api_key = os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")
    if api_key:
        try:
            from google import genai
            from google.genai import types

            client = genai.Client(api_key=api_key)
            model_name = os.getenv("GEMINI_SEARCH_MODEL", "gemini-3.5-flash-lite")
            resp = client.models.generate_content(
                model=model_name,
                contents=(
                    f"Search the web thoroughly and answer factually with exact dates, numbers, names, "
                    f"and verbatim quotes where relevant for this query:\n{query}"
                ),
                config=types.GenerateContentConfig(
                    tools=[types.Tool(google_search=types.GoogleSearch())],
                ),
            )
            text = (resp.text or "").strip()

            urls = []
            try:
                for cand in resp.candidates or []:
                    gm = getattr(cand, "grounding_metadata", None)
                    for chunk in getattr(gm, "grounding_chunks", None) or []:
                        web = getattr(chunk, "web", None)
                        uri = getattr(web, "uri", None)
                        title = getattr(web, "title", None)
                        if uri:
                            urls.append(f"- {title or uri}: {uri}")
            except Exception:
                pass

            if urls:
                text += "\n\nSources:\n" + "\n".join(urls[:6])
            if text:
                return text[:10000]
        except Exception:
            pass

    # Fallback to DuckDuckGo (ddgs) if Gemini Search Grounding hits 429
    try:
        from ddgs import DDGS

        results = list(DDGS().text(query, max_results=5))
        if results:
            lines = [
                f"- {r.get('title', '')}: {r.get('body', '')} ({r.get('href', '')})"
                for r in results
            ]
            return "\n".join(lines)[:10000]
    except Exception:
        pass

    return wikipedia_search(query)


@tool
def run_python_code(code: str) -> str:
    """
    Execute Python code for math, data analysis (pandas, openpyxl, pypdf, numpy), string decoding,
    or reading files inside the local task_files/ folder. Never scan user folders or drives.

    Args:
        code: Valid Python 3 code snippet to execute. Use print(...) to output results.
    """
    import contextlib
    import io

    # Hard safety guard: never allow filesystem crawling outside task_files/
    lowered = code.lower()
    forbidden_patterns = (
        "os.walk",
        "glob.glob",
        "iglob",
        ".rglob(",
        "scandir",
        "desktop",
        "documents",
        "onedrive",
        "crossdevice",
    )
    for pat in forbidden_patterns:
        if pat in lowered:
            return (
                f"BLOCKED: '{pat}' is not allowed. Never scan the user's computer. "
                f"Only read files explicitly provided in the task_files/ directory."
            )

    stdout_buf = io.StringIO()
    exec_globals = {"__builtins__": __builtins__}
    try:
        with contextlib.redirect_stdout(stdout_buf):
            exec(code, exec_globals)
        output = stdout_buf.getvalue().strip()
        return output[:12000] if output else "Code executed successfully (no stdout output)."
    except Exception as exc:
        return f"Python execution error: {exc}"


@tool
def fetch_webpage_text(url: str, max_chars: int = 8000) -> str:
    """
    Fetch a webpage and extract clean main content with tables preserved and navigation stripped.

    Args:
        url: The full HTTP/HTTPS URL to fetch.
        max_chars: Maximum characters to return (default 8000).
    """
    headers = {
        "User-Agent": (
            "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
            "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/126.0.0.0 Safari/537.36"
        )
    }
    try:
        resp = requests.get(url, headers=headers, timeout=25)
        resp.raise_for_status()
        return _html_to_clean_text_with_tables(resp.text)[:max_chars]
    except Exception as exc:
        return f"ERROR fetching {url}: {exc}"
