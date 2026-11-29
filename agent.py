"""GAIA final assignment agent built with LangGraph (AWS version).

Runs in SageMaker AI Code Editor (or anywhere with AWS credentials).
Authentication uses the IAM execution role, so no API keys are needed.

  - Reasoning / tool calling / image understanding: Amazon Bedrock (Claude, Converse API)
  - Audio transcription: Amazon Transcribe (batch job via S3)
  - HF_TOKEN / HF_USERNAME: read from SSM Parameter Store if not already set

Environment variables:
  AWS_REGION        default "ap-northeast-1"
  BEDROCK_MODEL_ID  inference profile ID, e.g. jp.anthropic.claude-sonnet-4-6
  GAIA_S3_BUCKET    S3 bucket used to hand audio files to Transcribe
Optional:
  SSM_PREFIX                default "/gaia-agent"  (reads <prefix>/hf-token and <prefix>/hf-username)
  TRANSCRIBE_LANGUAGE_CODE  default "en-US"
  TEMPERATURE               default "0". Set to "" for models that reject it.
"""
import atexit
import contextlib
import io
import mimetypes
import multiprocessing as mp
import os
import re
import tempfile
import threading
import time
import traceback
import uuid
from typing import Annotated, TypedDict

import boto3
import requests
from botocore.config import Config
from langchain_aws import ChatBedrockConverse
from langchain_core.messages import AIMessage, AnyMessage, HumanMessage, SystemMessage
from langchain_core.tools import tool
from langgraph.errors import GraphRecursionError
from langgraph.graph import START, StateGraph
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode, tools_condition

API_URL = "https://agents-course-unit4-scoring.hf.space"
USER_AGENT = "GAIA-course-agent/1.0 (educational project; python-requests)"

# Bedrock throttling (the AWS counterpart of Azure's 429) is retried with backoff.
BOTO_CONFIG = Config(
    retries={"max_attempts": 8, "mode": "adaptive"},
    read_timeout=300,
    connect_timeout=10,
)


def _region() -> str:
    return os.environ.get("AWS_REGION") or os.environ.get("AWS_DEFAULT_REGION") or "ap-northeast-1"


def _model_id() -> str:
    return os.environ.get("BEDROCK_MODEL_ID", "jp.anthropic.claude-sonnet-4-6")


def _bedrock_client():
    return boto3.client("bedrock-runtime", region_name=_region(), config=BOTO_CONFIG)


def load_hf_secrets() -> None:
    """Fill HF_TOKEN / HF_USERNAME from SSM Parameter Store unless already set."""
    prefix = os.environ.get("SSM_PREFIX", "/gaia-agent").rstrip("/")
    wanted = {"HF_TOKEN": f"{prefix}/hf-token", "HF_USERNAME": f"{prefix}/hf-username"}
    missing = {env: name for env, name in wanted.items() if not os.environ.get(env)}
    if not missing:
        return
    ssm = boto3.client("ssm", region_name=_region())
    for env, name in missing.items():
        try:
            value = ssm.get_parameter(Name=name, WithDecryption=True)["Parameter"]["Value"]
            os.environ[env] = value
        except Exception as e:
            print(f"(SSM) could not read {name}: {e}")


SYSTEM_PROMPT = """You are a careful research assistant answering questions from the GAIA benchmark.

How to work:
- Think step by step. Use tools to look things up instead of guessing.
- Use web_search to find sources, then fetch_webpage to read the most promising page (Wikipedia is often useful).
- Use run_python for any calculation, counting, sorting, or for reading attached files (pandas is available).
- Use describe_image for attached images and transcribe_audio for attached audio files.
- For an image, call describe_image once with a precise request for everything you need in a structured form
  (e.g. for a chessboard: board orientation, then every piece with its square, then the position as FEN).
  Do not ask the same thing again and again; reason from the first good description.
- You have a limited number of steps. Do not install packages or build tools from scratch unless there is no other way.
- Read the question very carefully, including tricky details and the exact answer format requested.

How to answer:
- When you are done, end your reply with a line of the form:
FINAL ANSWER: <answer>
- <answer> must be as short as possible: a number, a few words, or a comma-separated list.
- Never put explanations, markdown or apologies in <answer>. If unsure, give your single best guess.
- Numbers: no thousands separators and no units unless the question asks for them.
- Strings: no articles or abbreviations unless asked; write digits as numerals unless told otherwise.
- Follow any formatting the question requests (ordering, capitalization, decimal places, etc.).
"""


# ---------------------------------------------------------------- tools
@tool
def web_search(query: str) -> str:
    """Search the web. Returns titles, URLs and short snippets of the top results."""
    from ddgs import DDGS

    try:
        results = DDGS(timeout=15).text(query, max_results=6)
    except Exception as e:
        return f"Search error: {e}. Try a different query or fetch a Wikipedia URL directly."
    if not results:
        return "No results."
    return "\n\n".join(
        f"{r.get('title')}\n{r.get('href')}\n{r.get('body')}" for r in results
    )


@tool
def fetch_webpage(url: str, start: int = 0) -> str:
    """Fetch a web page and return its text as Markdown (tables included).
    Output is limited to 15000 characters; pass start=15000, 30000, ... to read further."""
    from bs4 import BeautifulSoup
    from markdownify import markdownify

    try:
        resp = requests.get(url, timeout=20, headers={"User-Agent": USER_AGENT})
        resp.raise_for_status()
    except Exception as e:
        return f"Fetch error: {e}"
    soup = BeautifulSoup(resp.text, "html.parser")
    for tag in soup(["script", "style", "nav", "footer", "header"]):
        tag.decompose()
    text = re.sub(r"\n{3,}", "\n\n", markdownify(str(soup)))
    chunk = text[start : start + 15000]
    if start + 15000 < len(text):
        chunk += f"\n\n[... truncated, total {len(text)} chars. Use start={start + 15000} to continue]"
    return chunk


def _py_worker(conn) -> None:
    """Child process: executes code sent over the pipe, keeping variables between calls."""
    env: dict = {"__name__": "__main__"}
    while True:
        try:
            code = conn.recv()
        except (EOFError, KeyboardInterrupt):
            return
        if code is None:
            return
        buf = io.StringIO()
        try:
            with contextlib.redirect_stdout(buf), contextlib.redirect_stderr(buf):
                exec(code, env)
            out = buf.getvalue()
        except BaseException:
            out = buf.getvalue() + "\n" + traceback.format_exc(limit=2)
        conn.send(out)


class _PythonSandbox:
    """Runs run_python code in a separate process so it can be killed on timeout.
    (Tools run in worker threads, and a thread stuck in exec() cannot be stopped.)"""

    def __init__(self):
        self._ctx = mp.get_context("spawn")
        self._proc = None
        self._conn = None
        self._lock = threading.Lock()

    def _start(self):
        parent, child = self._ctx.Pipe()
        self._proc = self._ctx.Process(target=_py_worker, args=(child,), daemon=True)
        self._proc.start()
        child.close()
        self._conn = parent

    def reset(self):
        if self._proc is not None and self._proc.is_alive():
            self._proc.kill()
            self._proc.join(5)
        self._proc = None
        self._conn = None

    def run(self, code: str, timeout: float) -> str:
        with self._lock:
            if self._proc is None or not self._proc.is_alive():
                self._start()
            self._conn.send(code)
            if self._conn.poll(timeout):
                try:
                    return self._conn.recv()
                except EOFError:
                    self.reset()
                    return "Python process crashed. Variables were reset."
            self.reset()
            return (
                f"TIMEOUT: the code ran longer than {timeout:.0f} seconds and was stopped. "
                "All variables were reset. Do not retry the same approach: use a much faster "
                "method (smaller search, fewer iterations) or reason it out without code."
            )


_SANDBOX = _PythonSandbox()
atexit.register(_SANDBOX.reset)


@tool
def run_python(code: str) -> str:
    """Execute Python code and return what it prints. Always use print() to show results.
    pandas and openpyxl are available. Variables persist between calls within one question.
    Each call is limited to about 60 seconds, so avoid brute-force searches."""
    timeout = float(os.environ.get("PYTHON_TIMEOUT", "60"))
    out = _SANDBOX.run(code, timeout)
    return out[:10000] if out else "(no output - use print())"


_IMAGE_FORMATS = {"png": "png", "jpg": "jpeg", "jpeg": "jpeg", "gif": "gif", "webp": "webp"}


@tool
def describe_image(path: str, question: str) -> str:
    """Look at a local image file (png/jpg/gif/webp) and answer a question about it.
    Be specific in `question`, e.g. 'List every piece on the chessboard with its square'."""
    try:
        ext = os.path.splitext(path)[1].lower().lstrip(".")
        if ext not in _IMAGE_FORMATS:
            mime = mimetypes.guess_type(path)[0] or ""
            ext = mime.split("/")[-1] if mime.startswith("image/") else "png"
        fmt = _IMAGE_FORMATS.get(ext, "png")
        with open(path, "rb") as f:
            data = f.read()
        resp = _bedrock_client().converse(
            modelId=_model_id(),
            messages=[{
                "role": "user",
                "content": [
                    {"image": {"format": fmt, "source": {"bytes": data}}},
                    {"text": question},
                ],
            }],
            inferenceConfig={"maxTokens": 2048},
        )
        blocks = resp["output"]["message"]["content"]
        return "".join(b.get("text", "") for b in blocks) or "(empty)"
    except Exception as e:
        return f"Image error: {e}"


_MEDIA_FORMATS = {"mp3", "mp4", "wav", "flac", "ogg", "amr", "webm", "m4a"}


@tool
def transcribe_audio(path: str) -> str:
    """Transcribe a local audio file (mp3/wav/m4a/flac/ogg) to text."""
    bucket = os.environ.get("GAIA_S3_BUCKET")
    if not bucket:
        return "Audio transcription is not configured (GAIA_S3_BUCKET is not set)."
    ext = os.path.splitext(path)[1].lower().lstrip(".")
    if ext not in _MEDIA_FORMATS:
        return f"Unsupported audio format for Amazon Transcribe: .{ext}"

    region = _region()
    s3 = boto3.client("s3", region_name=region)
    transcribe = boto3.client("transcribe", region_name=region)
    job_id = uuid.uuid4().hex[:12]
    job_name = f"gaia-{job_id}"
    key = f"transcribe-input/{job_id}/{os.path.basename(path)}"
    try:
        s3.upload_file(path, bucket, key)
        transcribe.start_transcription_job(
            TranscriptionJobName=job_name,
            Media={"MediaFileUri": f"s3://{bucket}/{key}"},
            MediaFormat=ext,
            LanguageCode=os.environ.get("TRANSCRIBE_LANGUAGE_CODE", "en-US"),
        )
        print(f"     (Transcribe job {job_name} started)", flush=True)
        deadline = time.time() + 600
        while True:
            job = transcribe.get_transcription_job(TranscriptionJobName=job_name)["TranscriptionJob"]
            status = job["TranscriptionJobStatus"]
            if status == "COMPLETED":
                break
            if status == "FAILED":
                return f"Transcription error: {job.get('FailureReason', 'unknown')}"
            if time.time() > deadline:
                return "Transcription error: timed out after 10 minutes."
            time.sleep(5)
        # Without OutputBucketName, Transcribe keeps the result and returns a presigned URL.
        uri = job["Transcript"]["TranscriptFileUri"]
        result = requests.get(uri, timeout=60).json()
        return " ".join(t["transcript"] for t in result["results"]["transcripts"]) or "(empty transcript)"
    except Exception as e:
        return f"Transcription error: {e}"
    finally:
        with contextlib.suppress(Exception):
            s3.delete_object(Bucket=bucket, Key=key)
        with contextlib.suppress(Exception):
            transcribe.delete_transcription_job(TranscriptionJobName=job_name)


TOOLS = [web_search, fetch_webpage, run_python, describe_image, transcribe_audio]


# ---------------------------------------------------------------- graph
class State(TypedDict):
    messages: Annotated[list[AnyMessage], add_messages]


def build_graph():
    kwargs = {}
    temperature = os.environ.get("TEMPERATURE", "0")
    if temperature != "":
        kwargs["temperature"] = float(temperature)
    llm = ChatBedrockConverse(
        model=_model_id(),
        region_name=_region(),
        client=_bedrock_client(),
        max_tokens=4096,
        **kwargs,
    )
    llm_with_tools = llm.bind_tools(TOOLS)

    def assistant(state: State):
        msg = llm_with_tools.invoke(state["messages"])
        for tc in getattr(msg, "tool_calls", None) or []:
            print(f"  -> {tc['name']}({str(tc['args'])[:120]})", flush=True)
        return {"messages": [msg]}

    graph = StateGraph(State)
    graph.add_node("assistant", assistant)
    graph.add_node("tools", ToolNode(TOOLS))
    graph.add_edge(START, "assistant")
    graph.add_conditional_edges("assistant", tools_condition)  # tool call -> tools, else END
    graph.add_edge("tools", "assistant")
    return graph.compile(), llm


# ---------------------------------------------------------------- input clean-up
_COMMON_WORDS = {
    "the", "a", "an", "of", "and", "to", "is", "in", "if", "you", "this", "that", "what",
    "write", "word", "as", "answer", "for", "it", "are", "be", "on", "with", "how", "which",
}


def _english_score(text: str) -> int:
    return sum(w in _COMMON_WORDS for w in re.findall(r"[a-z]+", text.lower()))


def unreverse_if_needed(question: str) -> str:
    """Some GAIA questions are written backwards. Bedrock's input filter can block such
    obfuscated-looking text, so hand the model the readable version instead."""
    reversed_q = question[::-1]
    if _english_score(reversed_q) >= 3 and _english_score(reversed_q) > 2 * _english_score(question):
        print("  (question looks reversed; passing the un-reversed text)", flush=True)
        return (
            "The original question was written backwards (character by character). "
            "Here it is reversed so that it reads normally:\n\n" + reversed_q
        )
    return question


# ---------------------------------------------------------------- helpers
def download_task_file(task_id: str, file_name: str) -> str:
    path = os.path.join(tempfile.gettempdir(), file_name)
    sources = [(f"{API_URL}/files/{task_id}", {})]
    token = os.environ.get("HF_TOKEN")
    if token:
        sources.append((
            f"https://huggingface.co/datasets/gaia-benchmark/GAIA/resolve/main/2023/validation/{file_name}",
            {"Authorization": f"Bearer {token}"},
        ))
    errors = []
    for url, headers in sources:
        try:
            resp = requests.get(url, headers=headers, timeout=60)
            resp.raise_for_status()
            with open(path, "wb") as f:
                f.write(resp.content)
            return path
        except Exception as e:
            errors.append(f"{url} -> {e}")
    raise RuntimeError(" / ".join(errors))


_FINAL_RE = re.compile(r"FINAL ANSWER[*_`]*:?[*_`]*[ \t]*(.*)", re.I)


def _to_text(content) -> str:
    if isinstance(content, list):  # Bedrock Converse returns content blocks
        content = "".join(b.get("text", "") if isinstance(b, dict) else str(b) for b in content)
    return (content or "").strip()


def has_final_answer(content) -> bool:
    return bool(_FINAL_RE.search(_to_text(content)))


def clean_answer(content) -> str:
    full = _to_text(content)
    text = full
    last = None
    for last in _FINAL_RE.finditer(full):
        pass
    if last:  # use the last FINAL ANSWER line only
        text = last.group(1).strip()
        if not re.sub(r"[*_`\s]+", "", text):  # "FINAL ANSWER:" alone -> answer is on the next line
            text = next((ln for ln in full[last.end():].splitlines() if ln.strip()), "")
    text = text.splitlines()[0] if text else ""
    text = re.sub(r"[*_`]+", "", text)  # drop markdown emphasis
    return text.strip().strip('"').rstrip(".").strip()


# ---------------------------------------------------------------- agent
class BasicAgent:
    def __init__(self):
        load_hf_secrets()
        self.graph, self.llm = build_graph()
        self.recursion_limit = int(os.environ.get("RECURSION_LIMIT", "40"))
        print(f"BasicAgent initialized with Bedrock model {_model_id()} ({_region()})")

    def __call__(self, question: str, task_id: str | None = None, file_name: str | None = None) -> str:
        _SANDBOX.reset()  # fresh Python variables for every question
        prompt = unreverse_if_needed(question)
        if task_id and file_name:
            try:
                path = download_task_file(task_id, file_name)
                prompt += (
                    f"\n\nAttached file saved at: {path}\n"
                    "(Read data/code files with run_python, images with describe_image, "
                    "audio with transcribe_audio.)"
                )
            except Exception as e:
                prompt += f"\n\n(The attached file could not be downloaded: {e})"
        answer = ""
        for attempt in (1, 2):  # retry once when the model returns nothing usable
            messages = [SystemMessage(SYSTEM_PROMPT), HumanMessage(prompt)]
            try:
                for state in self.graph.stream(
                    {"messages": messages},
                    config={"recursion_limit": self.recursion_limit},
                    stream_mode="values",
                ):
                    messages = state["messages"]  # keep the latest state for the fallback
                last = messages[-1]
                if has_final_answer(last.content):
                    answer = clean_answer(last.content)
                elif _to_text(last.content):
                    print("  (no 'FINAL ANSWER:' line; asking the model to restate its answer)")
                    answer = self._ask_without_tools(messages, (
                        "Your reply above did not end with the required final line. Restate your answer "
                        "as exactly one line in the form 'FINAL ANSWER: <answer>', following the answer "
                        "format rules. Do not add anything else."
                    ))
                else:
                    answer = ""
                if not answer:
                    stop = (getattr(last, "response_metadata", None) or {}).get("stopReason")
                    print(f"  (empty answer, attempt {attempt}; stopReason={stop}; raw={str(last.content)[:300]!r})")
            except GraphRecursionError:
                print(f"  (step limit {self.recursion_limit} reached; asking for a best guess from what was found)")
                answer = self._ask_without_tools(messages, (
                    "You have run out of steps. Do not call any tools. Based only on what you found so far, "
                    "give your single best answer now, ending with a line 'FINAL ANSWER: <answer>'."
                ))
            except Exception as e:
                print(f"Agent error (attempt {attempt}): {type(e).__name__}: {e}")
                answer = ""
            if answer:
                break
        print(f"Answer: {answer!r}")
        return answer

    def _ask_without_tools(self, messages: list, instruction: str) -> str:
        """Follow-up call without tools (out of steps, or the final line was missing)."""
        msgs = list(messages)
        # a trailing tool request has no tool result yet, which Bedrock would reject
        while msgs and isinstance(msgs[-1], AIMessage) and msgs[-1].tool_calls:
            msgs.pop()
        msgs.append(HumanMessage(instruction))
        try:
            reply = self.llm.invoke(msgs).content
        except Exception as e:
            print(f"  (follow-up call failed: {type(e).__name__}: {e})")
            return ""
        return clean_answer(reply) if has_final_answer(reply) else ""