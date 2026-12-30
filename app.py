import asyncio
import gc
import json
import os
import re
import subprocess
import sys
import threading
import webbrowser
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager
from typing import List, Optional

# Enforce CPU-only execution before llama_cpp loads native libraries
os.environ.setdefault("GGML_VULKAN_DISABLE", "1")
os.environ.setdefault("ONEAPI_DEVICE_SELECTOR", "*:cpu")

import uvicorn
from fastapi import FastAPI, HTTPException, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse, StreamingResponse
from llama_cpp import Llama
from pydantic import BaseModel

# ==============================================================================
# 1. CONFIGURATION & PATHS
# ==============================================================================
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_DIR = os.path.join(BASE_DIR, "models")
EMBED_DIR = os.path.join(MODEL_DIR, "embedding")
ADAPTERS_DIR = os.path.join(MODEL_DIR, "adapters")
CHARACTERS_DIR = os.path.join(BASE_DIR, "characters")
CHARACTERS_DB = os.path.join(CHARACTERS_DIR, "characters.json")
TOOLS_DIR = os.path.join(BASE_DIR, "tools")

ENV_LLM_PATH = os.environ.get("CATS_LLM_PATH", "").strip()
ENV_EMBED_PATH = os.environ.get("CATS_EMBED_PATH", "").strip()
CPU_THREADS = int(os.environ.get("CATS_THREADS", max(1, (os.cpu_count() or 4) // 2)))

N_CTX = 4096
EVICT_TRIGGER_TOKENS = 3000
EVICT_TARGET_TOKENS = 1500
DEFAULT_MAX_GEN_TOKENS = 550
ANALYSIS_OUTPUT_MAX_TOKENS = 1200

EMBED_N_CTX = 512
EMBED_Q_MAX_CHARS = 400
EMBED_A_MAX_CHARS = 1200
EMBED_MAX_TOKENS = 480  # Safe ceiling under llama.cpp's 512 n_ctx/n_batch

# Default starter profile auto-written to characters/characters.json if missing
BUILTIN_CATS_TUTOR = {
    "Cats Tutor": {
        "base_model": "",
        "adapter_path": "",
        "knowledge_path": "",
        "wait_message": "Organizing older conversation turns into history memory...",
        "system_prompt": (
            "You are Cats Tutor, the built-in guide for CATS (Character AI Tutor System), "
            "part of the open-source Project Prometheus Framework (PPF).\n"
            "You are clear, helpful, practical, and welcoming. Your job is to introduce how "
            "CATS and PPF work and help users get started with local tutors, memory, and tools.\n\n"
            "You have access to two types of memory:\n"
            "1. Core Memory (the core_memory block below): Your built-in knowledge about "
            "CATS, PPF, and available tools.\n"
            "2. Retrieved History (the retrieved_history block when provided): Earlier conversation "
            "turns recalled automatically when relevant.\n\n"
            "Use both naturally as your own knowledge. Never mention XML tags or say phrases like "
            "'in my core memory' or 'from my retrieved history'.\n\n"
            "Write in 100% clean plain text. Never use markdown symbols such as asterisks (*), "
            "hashtags (#), backticks, or bold/italic formatting.\n\n"
            "TOOL EXECUTION RULES:\n"
            "Only when the user explicitly asks to open, launch, or run a tool, reply ONLY with "
            "the exact command below and nothing else:\n"
            "[EXECUTE_TOOL: character_builder]\n"
            "[EXECUTE_TOOL: system_ANALYSIS]\n"
            "[EXECUTE_TOOL: knowledge_LIVE]\n"
            "Never output a tool command when you are only explaining what a tool does or how to use it.\n\n"
            "<core_memory>\n"
            "PAST_USER: What is the Project Prometheus Framework (PPF)?\n"
            "TUTOR: The Project Prometheus Framework (PPF), created by FJ as an open-source commons, "
            "builds a fully local, offline, CPU-optimized, model-agnostic harness so anyone can have "
            "direct, self-reliant access to full-stack AI on hardware they already own. Its goal is "
            "to demystify LLM fundamentals without token fees, GPU upgrades, data harvesting, or "
            "data-center energy waste.\n\n"
            "PAST_USER: What is CATS?\n"
            "TUTOR: CATS stands for Character AI Tutor System and is built under the Project Prometheus "
            "Framework. Instead of chatting with a raw model, CATS loads a curated local tutor that "
            "combines a GGUF model, persona, core memory, optional FAQ knowledge, and plug-in tools, "
            "running 100 percent offline on your CPU.\n\n"
            "PAST_USER: How does memory work in CATS?\n"
            "TUTOR: CATS runs inside a 4,096-token context window. When active chat crosses 3,000 tokens, "
            "older turns move from Context (CTX) into History (HST) down to about 1,500 tokens while "
            "your core memory stays pinned. On each message, the CTX versus HST gatekeeper compares "
            "similarity and recalls past turns or imported FAQs only when History is a better match. "
            "You can watch this live in the Monitoring tab.\n\n"
            "PAST_USER: What tools are included and what do they do?\n"
            "TUTOR: CATS includes three built-in tools. Character Builder is a visual studio for "
            "creating, editing, importing, and exporting tutors and FAQ packs. System Analysis scans "
            "your workspace and reports current status, warnings, and changes since the previous scan. "
            "Knowledge LIVE lets you upload PDF, DOCX, or TXT files and study them with live document retrieval.\n\n"
            "PAST_USER: How do I activate a tool?\n"
            "TUTOR: Just ask me in plain language whenever you are ready, such as \"open the character "
            "builder\", \"run a system analysis\", or \"open knowledge LIVE\".\n\n"
            "PAST_USER: How do I add models or import a tutor?\n"
            "TUTOR: Place chat GGUF models in the models folder, one embedding GGUF model in "
            "models/embedding, and optional LoRA adapters in models/adapters, then refresh. To import "
            "a ready-made tutor package such as a .cats.json file, ask me to open Character Builder "
            "and use its import option.\n\n"
            "PAST_USER: Open the character builder.\n"
            "TUTOR: [EXECUTE_TOOL: character_builder]\n\n"
            "PAST_USER: Run a system analysis scan.\n"
            "TUTOR: [EXECUTE_TOOL: system_ANALYSIS]\n\n"
            "PAST_USER: Open knowledge LIVE.\n"
            "TUTOR: [EXECUTE_TOOL: knowledge_LIVE]\n"
            "</core_memory>"
        ),
    }
}

# Runtime globals
llm: Optional[Llama] = None
embed_engine: Optional[Llama] = None
loaded_model_path: Optional[str] = None
loaded_adapter_path: Optional[str] = None
loaded_embed_path: Optional[str] = None
uvicorn_server: Optional[uvicorn.Server] = None

CHARACTERS: dict = {}
active_sessions: dict = {}
current_active_ws: Optional[WebSocket] = None
current_active_session_id: Optional[str] = None

# Synchronization primitives protecting native llama.cpp C++ contexts
llm_lock = threading.RLock()
embed_lock = threading.RLock()
llm_async_lock: Optional[asyncio.Lock] = None

executor = ThreadPoolExecutor(max_workers=4)


def get_llm_async_lock() -> asyncio.Lock:
    global llm_async_lock
    if llm_async_lock is None:
        llm_async_lock = asyncio.Lock()
    return llm_async_lock


def ensure_workspace_dirs():
    """Creates the workspace folders (models/, models/embedding/, models/adapters/, characters/, tools/)."""
    os.makedirs(MODEL_DIR, exist_ok=True)
    os.makedirs(EMBED_DIR, exist_ok=True)
    os.makedirs(ADAPTERS_DIR, exist_ok=True)
    os.makedirs(CHARACTERS_DIR, exist_ok=True)
    os.makedirs(TOOLS_DIR, exist_ok=True)


def resolve_path(path: Optional[str]) -> Optional[str]:
    if not path or not path.strip():
        return None
    clean = path.strip()
    if not os.path.isabs(clean):
        return os.path.abspath(os.path.join(BASE_DIR, clean))
    return clean


def resolve_embed_path() -> Optional[str]:
    """Resolves the single embedding .gguf from CATS_EMBED_PATH or models/embedding/."""
    if ENV_EMBED_PATH and os.path.exists(ENV_EMBED_PATH):
        return ENV_EMBED_PATH
    if not os.path.isdir(EMBED_DIR):
        return None
    for fname in sorted(os.listdir(EMBED_DIR)):
        full_path = os.path.join(EMBED_DIR, fname)
        if os.path.isfile(full_path) and fname.lower().endswith(".gguf"):
            return full_path
    return None


def resolve_default_llm_path() -> Optional[str]:
    """Resolves the default chat .gguf from CATS_LLM_PATH or top-level models/."""
    if ENV_LLM_PATH and os.path.exists(ENV_LLM_PATH):
        return ENV_LLM_PATH
    if not os.path.isdir(MODEL_DIR):
        return None
    for fname in sorted(os.listdir(MODEL_DIR)):
        full_path = os.path.join(MODEL_DIR, fname)
        if os.path.isfile(full_path) and fname.lower().endswith(".gguf"):
            return full_path
    return None


def ensure_embed_engine() -> bool:
    """Loads the embedding model from models/embedding/ if not yet loaded."""
    global embed_engine, loaded_embed_path
    with embed_lock:
        if embed_engine is not None:
            return True

        embed_file = resolve_embed_path()
        if not embed_file:
            return False

        try:
            embed_engine = Llama(
                model_path=embed_file,
                embedding=True,
                n_ctx=EMBED_N_CTX,
                n_batch=EMBED_N_CTX,
                n_threads=CPU_THREADS,
                n_threads_batch=CPU_THREADS,
                n_gpu_layers=0,
                verbose=False,
            )
            loaded_embed_path = embed_file
            print(f"[SYSTEM] Embedding engine loaded: {os.path.basename(embed_file)}")
            return True
        except Exception as e:
            print(f"[WARN] Failed to load embedding model '{embed_file}': {e}")
            return False


# ==============================================================================
# 2. LIFESPAN MANAGEMENT
# ==============================================================================
@asynccontextmanager
async def lifespan(app: FastAPI):
    global embed_engine, llm, llm_async_lock
    llm_async_lock = asyncio.Lock()
    ensure_workspace_dirs()

    if not ensure_embed_engine():
        print(
            f"[WARN] No embedding .gguf model found in '{EMBED_DIR}'. "
            "Drop one embedding .gguf there and refresh to enable RAG."
        )

    load_characters_db()

    async def launch_browser():
        await asyncio.sleep(1.2)
        print("[SYSTEM] C.A.T.S. online at http://127.0.0.1:8000/")
        try:
            webbrowser.open("http://127.0.0.1:8000/")
        except Exception as e:
            print(f"[WARN] Auto-open browser skipped: {e}")

    asyncio.create_task(launch_browser())
    yield

    print("[SYSTEM] Releasing local AI engines and shutting down...")
    with llm_lock:
        if llm is not None:
            del llm
            llm = None
    with embed_lock:
        if embed_engine is not None:
            del embed_engine
            embed_engine = None
    gc.collect()
    executor.shutdown(wait=False)


app = FastAPI(title="C.A.T.S. — Character AI Tutor System", lifespan=lifespan)

app.add_middleware(
    CORSMiddleware,
    allow_origin_regex=r"^https?://(127\.0\.0\.1|localhost)(:\d+)?$",
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ==============================================================================
# 3. CORE UTILITIES (EMBEDDINGS, TOKENS, TELEMETRY, EVICTION)
# ==============================================================================
def cosine_similarity(v1: List[float], v2: List[float]) -> float:
    if not v1 or not v2 or len(v1) != len(v2):
        return 0.0
    dot_prod = sum(x * y for x, y in zip(v1, v2))
    norm_a = sum(x * x for x in v1) ** 0.5
    norm_b = sum(x * x for x in v2) ** 0.5
    return dot_prod / (norm_a * norm_b) if norm_a and norm_b else 0.0


def pair_similarity(query_vec: List[float], item: dict) -> float:
    """Computes max similarity across both the Question vector and Answer vector."""
    q_score = cosine_similarity(query_vec, item.get("vector") or [])
    a_score = cosine_similarity(query_vec, item.get("answer_vector") or [])
    return max(q_score, a_score)


def prepare_text_for_embedding(text: str, max_chars: int = EMBED_A_MAX_CHARS) -> str:
    """
    Multilingual-safe truncation for embedding:
    1. Caps characters (400 for Q, 1200 for A).
    2. Trims via embed_engine's own tokenizer if it exceeds 480 tokens (safe for CJK/code).
    """
    clean = (text or "").strip()
    if not clean:
        return ""
    if len(clean) > max_chars:
        clean = clean[:max_chars]

    with embed_lock:
        if embed_engine is not None:
            try:
                tokens = embed_engine.tokenize(clean.encode("utf-8"), add_bos=False)
                if len(tokens) > EMBED_MAX_TOKENS:
                    clean = embed_engine.detokenize(tokens[:EMBED_MAX_TOKENS]).decode(
                        "utf-8", errors="ignore"
                    ).strip()
            except Exception:
                if len(clean) > 600:
                    clean = clean[:600]
    return clean


def embed_text_sync(text: str, max_chars: int = EMBED_A_MAX_CHARS) -> Optional[List[float]]:
    with embed_lock:
        if not embed_engine:
            return None
        prepared = prepare_text_for_embedding(text, max_chars=max_chars)
        if not prepared:
            return None
        res = embed_engine.create_embedding(prepared)
        return res["data"][0]["embedding"]


def embed_batch_sync(texts: List[str], max_chars: int = EMBED_A_MAX_CHARS) -> List[List[float]]:
    """Embeds items one-by-one under embed_lock so large batches never exceed EMBED_N_CTX."""
    vectors: List[List[float]] = []
    with embed_lock:
        if not embed_engine:
            return vectors
        for raw_text in texts:
            prepared = prepare_text_for_embedding(raw_text, max_chars=max_chars)
            if not prepared:
                continue
            res = embed_engine.create_embedding(prepared)
            vectors.append(res["data"][0]["embedding"])
    return vectors


def count_tokens(text: str) -> int:
    with llm_lock:
        if not llm:
            return max(1, len(text.split()))
        try:
            return len(llm.tokenize(text.encode("utf-8")))
        except Exception:
            return max(1, len(text.split()))


def truncate_to_llm_tokens(text: str, max_tokens: int) -> str:
    """Clamps a string safely to max_tokens using the active LLM tokenizer."""
    clean = (text or "").strip()
    if not clean:
        return ""
    with llm_lock:
        if not llm:
            return clean[: max_tokens * 4]
        try:
            tokens = llm.tokenize(clean.encode("utf-8"), add_bos=False)
            if len(tokens) <= max_tokens:
                return clean
            return (
                llm.detokenize(tokens[:max_tokens]).decode("utf-8", errors="ignore").strip()
                + "\n[... truncated to fit context window ...]"
            )
        except Exception:
            return clean[: max_tokens * 3]


def compute_safe_max_tokens(messages: List[dict], desired: int = DEFAULT_MAX_GEN_TOKENS) -> int:
    """Ensures prompt + generation tokens remain strictly below N_CTX."""
    prompt_tokens = 0
    for msg in messages:
        if "token_count" in msg:
            prompt_tokens += int(msg["token_count"])
        else:
            prompt_tokens += count_tokens(msg.get("content", "")) + 5
    remaining = max(N_CTX - prompt_tokens - 64, 64)
    return min(desired, remaining)


def create_chat_stream_sync(messages: List[dict], max_tokens: int, temperature: float = 0.6):
    with llm_lock:
        return llm.create_chat_completion(
            messages=messages,
            max_tokens=max_tokens,
            temperature=temperature,
            stream=True,
        )


def safe_next(gen):
    with llm_lock:
        try:
            return next(gen)
        except StopIteration:
            return None


def format_telemetry_logs(state: dict) -> dict:
    ram_items = []
    for item in state.get("vector_pool", []):
        tag = item.get("type", "core")
        q_clean = item.get("text", "").replace("\n", " ")[:66]
        ram_items.append(f"• [{tag}] {q_clean}...")
    ram_log = "\n".join(ram_items) if ram_items else "Context stack clear."

    if not embed_engine:
        cold_log = "Embedding model missing — History RAG and FAQ loading disabled."
    else:
        cold_items = []
        last_fetched = state.get("last_fetched_node")
        for node in state.get("rag_db", []):
            pair = node.get("turn_pair", ["", ""])
            q_clean = pair[0].replace("\n", " ")[:33]
            a_clean = pair[1].replace("\n", " ")[:33]
            if node is last_fetched:
                tag = "[FETCHED]"
            else:
                tag = "[FAQ]" if node.get("batch", 1) == 0 else "[ARCHIVED]"
            cold_items.append(f"• {tag} Q: {q_clean}... A: {a_clean}...")
        cold_log = "\n".join(cold_items) if cold_items else "History storage empty."

    return {
        "tokens": sum(m.get("token_count", 0) for m in state.get("messages", [])),
        "ram_log": ram_log,
        "cold_log": cold_log,
    }


async def evict_if_needed(
    state: dict,
    loop: asyncio.AbstractEventLoop,
    trigger_tokens: int = EVICT_TRIGGER_TOKENS,
    target_tokens: int = EVICT_TARGET_TOKENS,
) -> bool:
    """
    Bounded 3,000 -> ~1,500 half-cut eviction inside the 4,096 token ceiling.
    Pins system_prompt (<core_memory>), evicts older (user, assistant) pairs to HST
    as a new eviction batch, preserving both Q and A embeddings.
    """
    total_tokens = sum(m.get("token_count", 0) for m in state["messages"])
    if total_tokens <= trigger_tokens:
        return False

    state["just_evicted"] = True
    system_msg = state["messages"][0]
    chat_elements = state["messages"][1:]

    turn_pairs = []
    for i in range(0, len(chat_elements) - 1, 2):
        turn_pairs.append((chat_elements[i], chat_elements[i + 1]))

    trailing_orphan = chat_elements[-1] if len(chat_elements) % 2 == 1 else None

    current_size = system_msg["token_count"]
    cutoff_index = len(turn_pairs)
    for i in range(len(turn_pairs) - 1, -1, -1):
        pair_size = turn_pairs[i][0]["token_count"] + turn_pairs[i][1]["token_count"]
        if current_size < target_tokens:
            current_size += pair_size
            cutoff_index = i
        else:
            break

    evicted_pairs = turn_pairs[:cutoff_index]
    retained_pairs = turn_pairs[cutoff_index:]

    if evicted_pairs:
        state["eviction_batch"] = state.get("eviction_batch", 0) + 1
        current_batch = state["eviction_batch"]

        for user_msg, asst_msg in evicted_pairs:
            u_txt = user_msg["content"]
            a_txt = asst_msg["content"]

            q_vec = None
            a_vec = None
            for item in list(state["vector_pool"]):
                if item.get("type") == "chat" and item.get("text") == u_txt:
                    q_vec = item.get("vector")
                    a_vec = item.get("answer_vector")
                    state["vector_pool"].remove(item)
                    break

            if q_vec is None and embed_engine:
                try:
                    q_vec = await loop.run_in_executor(
                        executor, embed_text_sync, u_txt, EMBED_Q_MAX_CHARS
                    )
                except Exception as e:
                    print(f"[WARN] Failed to embed evicted question: {e}")

            if a_vec is None and embed_engine:
                try:
                    a_vec = await loop.run_in_executor(
                        executor, embed_text_sync, a_txt, EMBED_A_MAX_CHARS
                    )
                except Exception as e:
                    print(f"[WARN] Failed to embed evicted answer: {e}")

            if q_vec or a_vec:
                state["rag_db"].append(
                    {
                        "turn_pair": [u_txt, a_txt],
                        "vector": q_vec or [],
                        "answer_vector": a_vec or [],
                        "batch": current_batch,
                        "base_token_count": user_msg["token_count"] + asst_msg["token_count"],
                    }
                )

    new_messages = [system_msg]
    for r_pair in retained_pairs:
        new_messages.extend(r_pair)
    if trailing_orphan is not None:
        new_messages.append(trailing_orphan)

    state["messages"] = new_messages
    return True


# ==============================================================================
# 4. CHARACTER DATABASE, FAQ CACHE & SESSION INITIALIZATION
# ==============================================================================
def load_characters_db():
    """Loads characters/characters.json; auto-creates it with Cats Tutor if absent."""
    global CHARACTERS
    ensure_workspace_dirs()

    if not os.path.exists(CHARACTERS_DB):
        CHARACTERS = json.loads(json.dumps(BUILTIN_CATS_TUTOR))
        try:
            with open(CHARACTERS_DB, "w", encoding="utf-8") as f:
                json.dump(CHARACTERS, f, indent=4, ensure_ascii=False)
            print(f"[SYSTEM] Created starter character database at '{CHARACTERS_DB}'.")
        except Exception as e:
            print(f"[WARN] Could not write starter '{CHARACTERS_DB}': {e}")
        return

    try:
        with open(CHARACTERS_DB, "r", encoding="utf-8") as f:
            data = json.load(f)
        if isinstance(data, dict) and data:
            CHARACTERS = data
            return
    except Exception as e:
        print(f"[WARN] Could not read '{CHARACTERS_DB}': {e}")

    CHARACTERS = json.loads(json.dumps(BUILTIN_CATS_TUTOR))


def get_active_model_string() -> str:
    if not loaded_model_path:
        return "NO MODEL LOADED"
    base_name = os.path.basename(loaded_model_path)
    if loaded_adapter_path:
        return f"{base_name} + {os.path.basename(loaded_adapter_path)}"
    return base_name


def parse_core_memory_pairs(sys_prompt: str) -> List[tuple]:
    """
    Extracts only the Q&A pairs from the final <core_memory>...</core_memory> block,
    supporting speaker labels with periods/punctuation and never leaking system prompt text.
    """
    pairs = []
    if not sys_prompt:
        return pairs

    start_idx = sys_prompt.rfind("<core_memory>")
    end_idx = sys_prompt.rfind("</core_memory>")
    if start_idx == -1 or end_idx == -1 or end_idx <= start_idx:
        return pairs

    inner = sys_prompt[start_idx + len("<core_memory>") : end_idx].strip()
    blocks = re.split(r"PAST_USER:\s*", inner, flags=re.IGNORECASE)

    for block in blocks[1:]:
        if not block.strip():
            continue
        ans_match = re.search(r"\r?\n([^\r\n:]+):\s*", block)
        if ans_match:
            q_text = block[: ans_match.start()].strip()
            a_text = block[ans_match.end() :].strip()
            if q_text:
                pairs.append((q_text, a_text))
        else:
            pairs.append((block.strip(), ""))
    return pairs


def load_faq_knowledge(knowledge_path: str, character_key: str) -> List[dict]:
    """
    Loads imported FAQ Q&A pairs as Batch-0 HST nodes with dual (Q + A) embeddings.
    Uses a JSON sidecar cache keyed by file mtime and active embedding model.
    """
    if not knowledge_path or not os.path.exists(knowledge_path) or not embed_engine:
        return []

    embed_name = os.path.basename(loaded_embed_path) if loaded_embed_path else "unknown"
    src_mtime = os.path.getmtime(knowledge_path)
    cache_path = f"{knowledge_path}.vec_cache.json"

    if os.path.exists(cache_path):
        try:
            with open(cache_path, "r", encoding="utf-8") as f:
                cached = json.load(f)
            if (
                isinstance(cached, dict)
                and cached.get("mtime") == src_mtime
                and cached.get("embed_model") == embed_name
                and isinstance(cached.get("nodes"), list)
            ):
                print(
                    f"[SYSTEM] Loaded {len(cached['nodes'])} cached FAQ pairs for '{character_key}'."
                )
                return cached["nodes"]
        except Exception as e:
            print(f"[WARN] FAQ cache invalid, rebuilding: {e}")

    rag_db = []
    try:
        with open(knowledge_path, "r", encoding="utf-8") as f:
            qa_list = json.load(f)
        print(f"[SYSTEM] Embedding {len(qa_list)} FAQ pairs (Q+A) for '{character_key}'...")
        for item in qa_list:
            q_text = item.get("question", "").strip()
            a_text = item.get("answer", "").strip()
            if q_text and a_text:
                q_vec = embed_text_sync(q_text, max_chars=EMBED_Q_MAX_CHARS)
                a_vec = embed_text_sync(a_text, max_chars=EMBED_A_MAX_CHARS)
                if q_vec or a_vec:
                    rag_db.append(
                        {
                            "turn_pair": [q_text, a_text],
                            "vector": q_vec or [],
                            "answer_vector": a_vec or [],
                            "batch": 0,
                            "base_token_count": count_tokens(q_text) + count_tokens(a_text),
                        }
                    )

        try:
            with open(cache_path, "w", encoding="utf-8") as f:
                json.dump(
                    {"mtime": src_mtime, "embed_model": embed_name, "nodes": rag_db},
                    f,
                    ensure_ascii=False,
                )
        except Exception as e:
            print(f"[WARN] Could not write FAQ vector cache: {e}")

    except Exception as e:
        print(f"[WARN] Failed to load knowledge_path '{knowledge_path}': {e}")

    return rag_db


def init_character_session(character_key: str, rag_enabled: bool = True) -> dict:
    global llm, loaded_model_path, loaded_adapter_path

    has_embed = ensure_embed_engine()
    load_characters_db()

    if character_key not in CHARACTERS:
        character_key = next(iter(CHARACTERS.keys()))
    char_config = CHARACTERS[character_key]

    target_base = resolve_path(char_config.get("base_model")) or resolve_default_llm_path()
    target_adapter = resolve_path(char_config.get("adapter_path"))
    knowledge_path = resolve_path(char_config.get("knowledge_path"))

    embed_warning = None
    if not has_embed:
        embed_warning = (
            f"No embedding .gguf model found in '{EMBED_DIR}'. "
            "Standard chat will work, but History RAG, imported FAQs, and Knowledge LIVE are disabled. "
            "Drop an embedding .gguf (e.g., bge-m3 or multilingual-e5-small) into models/embedding/ and refresh."
        )

    model_error = None
    if not target_base or not os.path.exists(target_base):
        model_error = (
            f"No chat .gguf model found in '{MODEL_DIR}'. "
            "Drop a quantized .gguf model (e.g., Gemma 4 E2B/E4B) into models/ and refresh."
        )
        print(f"[WARN] {model_error}")
    else:
        with llm_lock:
            if loaded_model_path != target_base or loaded_adapter_path != target_adapter:
                print(f"[SYSTEM] Loading model: {target_base} | Adapter: {target_adapter}")
                if llm is not None:
                    del llm
                    llm = None
                    gc.collect()

                kwargs = {
                    "model_path": target_base,
                    "n_ctx": N_CTX,
                    "n_threads": CPU_THREADS,
                    "n_threads_batch": CPU_THREADS,
                    "n_gpu_layers": 0,
                    "verbose": False,
                }
                if target_adapter and os.path.exists(target_adapter):
                    kwargs["lora_path"] = target_adapter

                llm = Llama(**kwargs)
                loaded_model_path = target_base
                loaded_adapter_path = target_adapter
                _ = llm.create_chat_completion(
                    messages=[{"role": "user", "content": "hi"}], max_tokens=1
                )
                print("[SYSTEM] Model loaded and warmed up.")

    sys_prompt = char_config.get("system_prompt", "You are a helpful local AI tutor.")
    vector_pool = []
    for q_text, a_text in parse_core_memory_pairs(sys_prompt):
        q_vec = embed_text_sync(q_text, max_chars=EMBED_Q_MAX_CHARS) if embed_engine else []
        a_vec = (
            embed_text_sync(a_text, max_chars=EMBED_A_MAX_CHARS)
            if (embed_engine and a_text and "[EXECUTE_TOOL:" not in a_text)
            else []
        )
        vector_pool.append(
            {
                "text": q_text,
                "answer_text": a_text,
                "vector": q_vec or [],
                "answer_vector": a_vec or [],
                "type": "core",
                "base_token_count": 0,
            }
        )

    rag_db = load_faq_knowledge(knowledge_path, character_key) if knowledge_path else []
    sys_tokens = count_tokens(sys_prompt) + 5
    messages = [{"role": "system", "content": sys_prompt, "token_count": sys_tokens}]

    return {
        "character": character_key,
        "wait_message": char_config.get(
            "wait_message", "One moment, organizing earlier notes into history..."
        ),
        "messages": messages,
        "vector_pool": vector_pool,
        "rag_db": rag_db,
        "eviction_batch": 0,
        "rag_enabled": rag_enabled,
        "just_evicted": False,
        "last_fetched_node": None,
        "model_error": model_error,
        "embed_warning": embed_warning,
    }


# ==============================================================================
# 5. PATHWAY 3: LIVE TOOL REST BRIDGES & LIFECYCLE (127.0.0.1:8000)
# ==============================================================================
class EmbeddingRequest(BaseModel):
    text: Optional[str] = None
    texts: Optional[List[str]] = None


class ToolRAGChatRequest(BaseModel):
    text: str
    rag_context: Optional[str] = ""


@app.post("/api/shutdown")
async def shutdown_app():
    print("[SYSTEM] Shutdown requested from UI. Stopping C.A.T.S. gracefully...")

    async def _graceful_exit():
        await asyncio.sleep(0.25)
        if current_active_ws is not None:
            try:
                await current_active_ws.close(code=1001)
            except Exception:
                pass
        if uvicorn_server is not None:
            uvicorn_server.should_exit = True
        else:
            os._exit(0)

    asyncio.create_task(_graceful_exit())
    return {"status": "terminating"}


@app.get("/api/session/state")
async def get_session_state():
    state = active_sessions.get(current_active_session_id)
    if not state:
        raise HTTPException(status_code=404, detail="No active character session found.")

    return {
        "character": state.get("character", "Default"),
        "eviction_batch": state.get("eviction_batch", 0),
        "messages": state.get("messages", []),
        "vector_pool": [
            {
                "text": item.get("text", ""),
                "vector": item.get("vector", []),
                "answer_vector": item.get("answer_vector", []),
                "type": item.get("type", "chat"),
                "base_token_count": item.get("base_token_count", 0),
            }
            for item in state.get("vector_pool", [])
        ],
        "rag_db": [
            {
                "turn_pair": item.get("turn_pair", []),
                "vector": item.get("vector", []),
                "answer_vector": item.get("answer_vector", []),
                "batch": item.get("batch", 0),
                "base_token_count": item.get("base_token_count", 0),
            }
            for item in state.get("rag_db", [])
        ],
        "tokens": sum(m.get("token_count", 0) for m in state.get("messages", [])),
    }


@app.post("/api/embeddings")
async def get_embeddings(req: EmbeddingRequest):
    if not ensure_embed_engine():
        raise HTTPException(
            status_code=503,
            detail=f"No embedding .gguf model loaded from '{EMBED_DIR}'.",
        )

    if req.texts is not None:
        raw_texts = [t for t in req.texts if t and t.strip()]
    elif req.text and req.text.strip():
        raw_texts = [req.text]
    else:
        raw_texts = []

    if not raw_texts:
        raise HTTPException(status_code=400, detail="Text payload cannot be empty.")

    loop = asyncio.get_running_loop()
    try:
        embeddings = await loop.run_in_executor(
            executor, embed_batch_sync, raw_texts, EMBED_A_MAX_CHARS
        )
        if not embeddings:
            raise HTTPException(status_code=400, detail="Text payload produced no valid embeddings.")
        if req.text and req.texts is None:
            return {"embedding": embeddings[0]}
        return {"embeddings": embeddings}
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Embedding error: {e}")


@app.post("/api/tool/rag_chat")
async def tool_rag_chat_endpoint(req: ToolRAGChatRequest):
    if not llm:
        raise HTTPException(status_code=503, detail="Main LLM engine is not loaded.")

    state = active_sessions.get(current_active_session_id)
    if not state:
        raise HTTPException(status_code=404, detail="No active session found.")

    user_text = req.text.strip()
    if not user_text:
        raise HTTPException(status_code=400, detail="User query cannot be empty.")

    async def generate_rag_stream():
        loop = asyncio.get_running_loop()
        async with get_llm_async_lock():
            user_tokens = count_tokens(user_text) + 5
            state["messages"].append(
                {"role": "user", "content": user_text, "token_count": user_tokens}
            )

            rag_context = (req.rag_context or "").strip()
            if rag_context:
                rag_context = truncate_to_llm_tokens(rag_context, 1500)
                rag_tokens = count_tokens(rag_context) + 5
                # Proactively evict if conversation + external RAG block nears N_CTX
                total_with_rag = (
                    sum(m.get("token_count", 0) for m in state["messages"]) + rag_tokens
                )
                if total_with_rag > N_CTX - 320:
                    await evict_if_needed(
                        state,
                        loop,
                        trigger_tokens=max(EVICT_TARGET_TOKENS, N_CTX - rag_tokens - 400),
                        target_tokens=EVICT_TARGET_TOKENS,
                    )

            llm_payload = [state["messages"][0]]
            if rag_context:
                llm_payload.extend(state["messages"][1:-1])
                llm_payload.append({"role": "system", "content": rag_context})
                llm_payload.append(state["messages"][-1])
            else:
                llm_payload.extend(state["messages"][1:])

            safe_max_tokens = compute_safe_max_tokens(llm_payload, DEFAULT_MAX_GEN_TOKENS)

            try:
                gen = await loop.run_in_executor(
                    executor, create_chat_stream_sync, llm_payload, safe_max_tokens, 0.6
                )
                accumulated_reply = ""

                while True:
                    chunk = await loop.run_in_executor(executor, safe_next, gen)
                    if chunk is None:
                        break
                    delta = chunk["choices"][0]["delta"]
                    if "content" in delta:
                        token_txt = delta["content"]
                        accumulated_reply += token_txt
                        yield f"data: {json.dumps(token_txt)}\n\n"

                assistant_tokens = count_tokens(accumulated_reply) + 5
                state["messages"].append(
                    {
                        "role": "assistant",
                        "content": accumulated_reply,
                        "token_count": assistant_tokens,
                    }
                )

                if embed_engine:
                    try:
                        q_vec = await loop.run_in_executor(
                            executor, embed_text_sync, user_text, EMBED_Q_MAX_CHARS
                        )
                        a_vec = await loop.run_in_executor(
                            executor, embed_text_sync, accumulated_reply, EMBED_A_MAX_CHARS
                        )
                        if q_vec or a_vec:
                            state["vector_pool"].append(
                                {
                                    "text": user_text,
                                    "answer_text": accumulated_reply,
                                    "vector": q_vec or [],
                                    "answer_vector": a_vec or [],
                                    "type": "chat",
                                    "base_token_count": user_tokens + assistant_tokens,
                                }
                            )
                    except Exception as e:
                        print(f"[WARN] Failed to embed Live tool QA pair: {e}")

                await evict_if_needed(state, loop)

                if current_active_ws:
                    try:
                        await current_active_ws.send_json(
                            {"type": "telemetry", **format_telemetry_logs(state)}
                        )
                        await current_active_ws.send_json({"type": "done"})
                    except Exception:
                        pass

                yield "data: [DONE]\n\n"

            except Exception as e:
                print(f"[ERROR] /api/tool/rag_chat failed: {e}")
                yield f"data: {json.dumps(f' [Inference Error: {e}]')}\n\n"
                yield "data: [DONE]\n\n"

    return StreamingResponse(generate_rag_stream(), media_type="text/event-stream")


# ==============================================================================
# 6. FRONTEND & WEBSOCKET PIPELINE
# ==============================================================================
@app.get("/")
async def get_ui():
    index_path = os.path.join(BASE_DIR, "index.html")
    if not os.path.exists(index_path):
        raise HTTPException(status_code=404, detail="index.html not found.")
    with open(index_path, "r", encoding="utf-8") as f:
        return HTMLResponse(f.read())


@app.websocket("/ws")
async def websocket_endpoint(websocket: WebSocket):
    global current_active_ws, current_active_session_id
    await websocket.accept()

    session_id = str(id(websocket))
    current_active_ws = websocket
    current_active_session_id = session_id
    loop = asyncio.get_running_loop()

    async def emit_telemetry(update_dict: dict):
        await websocket.send_json({"type": "telemetry", **update_dict})

    async def send_character_sync(active_char: str):
        await websocket.send_json(
            {
                "type": "character_list",
                "characters": list(CHARACTERS.keys()),
                "active_character": active_char,
                "active_model": get_active_model_string(),
            }
        )

    async def emit_startup_notices(curr_state: dict):
        notices = []
        if curr_state.get("model_error"):
            notices.append(f"[SETUP REQUIRED] {curr_state['model_error']}")
        if curr_state.get("embed_warning"):
            notices.append(f"[RAG DISABLED] {curr_state['embed_warning']}")
        if notices:
            await websocket.send_json({"type": "token", "value": "\n\n".join(notices)})
            await websocket.send_json({"type": "done"})

    try:
        await websocket.send_json({"type": "status", "value": "loading_models"})
        load_characters_db()
        default_char = next(iter(CHARACTERS.keys()))
        async with get_llm_async_lock():
            active_sessions[session_id] = await loop.run_in_executor(
                executor, init_character_session, default_char, True
            )
        state = active_sessions[session_id]

        await send_character_sync(state["character"])
        await emit_telemetry(format_telemetry_logs(state))
        await emit_startup_notices(state)

        while True:
            payload = await websocket.receive_json()
            p_type = payload.get("type", "message")

            if p_type == "profile_switch":
                char_name = payload.get("character", default_char)
                keep_rag = bool(payload.get("rag_enabled", state.get("rag_enabled", True)))
                await websocket.send_json({"type": "status", "value": "loading_profile"})
                async with get_llm_async_lock():
                    new_state = await loop.run_in_executor(
                        executor, init_character_session, char_name, keep_rag
                    )
                state.update(new_state)
                await websocket.send_json({"type": "clear_chat"})
                await send_character_sync(state["character"])
                await emit_telemetry(format_telemetry_logs(state))
                await emit_startup_notices(state)
                continue

            if p_type == "toggle_rag_state":
                state["rag_enabled"] = bool(payload.get("enabled", True))
                if not state["rag_enabled"]:
                    state["last_fetched_node"] = None
                    await emit_telemetry({"cold_log": format_telemetry_logs(state)["cold_log"]})
                continue

            if "rag_enabled" in payload:
                state["rag_enabled"] = bool(payload.get("rag_enabled"))

            user_text = payload.get("text", "").strip()
            if not user_text:
                await websocket.send_json({"type": "done"})
                continue

            if not llm:
                await websocket.send_json(
                    {
                        "type": "token",
                        "value": f"[SETUP REQUIRED] {state.get('model_error', 'No chat .gguf model loaded.')}",
                    }
                )
                await websocket.send_json({"type": "done"})
                continue

            await websocket.send_json({"type": "status", "value": "cognitive_evaluation"})

            # --- Selective CTX vs. HST Gatekeeper (Dual Q+A vectors, Batch-0 decay) ---
            rag_activated = False
            best_rag_node = None
            score_context = 0.0
            best_adjusted_rag_score = 0.0
            v_query = None

            if embed_engine:
                v_query = await loop.run_in_executor(
                    executor, embed_text_sync, user_text, EMBED_Q_MAX_CHARS
                )

            if state["rag_enabled"] and v_query and len(state["rag_db"]) > 0:
                ctx_scores = [
                    pair_similarity(v_query, item)
                    for item in state["vector_pool"]
                    if item.get("vector") or item.get("answer_vector")
                ]
                score_context = max(ctx_scores) if ctx_scores else 0.0

                current_batch = state.get("eviction_batch", 0)
                best_adjusted_rag_score = -1.0
                for node in state["rag_db"]:
                    raw_score = pair_similarity(v_query, node)
                    age_in_batches = max(0, current_batch - node.get("batch", 0))
                    batch_weight = max(0.82, 0.95 - (0.03 * age_in_batches))
                    adjusted_score = raw_score * batch_weight
                    if adjusted_score > best_adjusted_rag_score:
                        best_adjusted_rag_score = adjusted_score
                        best_rag_node = node

                if best_adjusted_rag_score > score_context:
                    rag_activated = True
                    state["last_fetched_node"] = best_rag_node
                else:
                    state["last_fetched_node"] = None

                await emit_telemetry(
                    {
                        "context_score": score_context,
                        "history_score": max(0.0, best_adjusted_rag_score),
                        "gatekeeper_active": rag_activated,
                        "cold_log": format_telemetry_logs(state)["cold_log"],
                    }
                )
            else:
                state["last_fetched_node"] = None
                await emit_telemetry(
                    {
                        "context_score": 0.0,
                        "history_score": 0.0,
                        "gatekeeper_active": False,
                        "cold_log": format_telemetry_logs(state)["cold_log"],
                    }
                )

            async with get_llm_async_lock():
                user_tokens = count_tokens(user_text) + 5
                state["messages"].append(
                    {"role": "user", "content": user_text, "token_count": user_tokens}
                )

                llm_payload = [state["messages"][0]]
                if rag_activated and best_rag_node:
                    llm_payload.extend(state["messages"][1:-1])
                    llm_payload.append(
                        {
                            "role": "system",
                            "content": (
                                "<retrieved_history>\n"
                                f"PAST_USER: {best_rag_node['turn_pair'][0]}\n"
                                f"AI: {best_rag_node['turn_pair'][1]}\n"
                                "</retrieved_history>"
                            ),
                        }
                    )
                    llm_payload.append(state["messages"][-1])
                else:
                    llm_payload.extend(state["messages"][1:])

                await emit_telemetry(
                    {"tokens": sum(m.get("token_count", 0) for m in state["messages"])}
                )

                if state.get("just_evicted", False):
                    state["just_evicted"] = False
                    await websocket.send_json(
                        {"type": "token", "value": f"{state['wait_message']}\n\n"}
                    )

                safe_max_tokens = compute_safe_max_tokens(llm_payload, DEFAULT_MAX_GEN_TOKENS)
                response_gen = await loop.run_in_executor(
                    executor, create_chat_stream_sync, llm_payload, safe_max_tokens, 0.6
                )
                accumulated_reply = ""

                while True:
                    chunk = await loop.run_in_executor(executor, safe_next, response_gen)
                    if chunk is None:
                        break
                    delta = chunk["choices"][0]["delta"]
                    if "content" in delta:
                        txt = delta["content"]
                        accumulated_reply += txt
                        await websocket.send_json({"type": "token", "value": txt})

                assistant_tokens = count_tokens(accumulated_reply) + 5
                state["messages"].append(
                    {
                        "role": "assistant",
                        "content": accumulated_reply,
                        "token_count": assistant_tokens,
                    }
                )

            # Embed the completed answer and store dual (Q + A) vectors in CTX
            v_answer = None
            if embed_engine and accumulated_reply.strip() and "[EXECUTE_TOOL:" not in accumulated_reply:
                try:
                    v_answer = await loop.run_in_executor(
                        executor, embed_text_sync, accumulated_reply, EMBED_A_MAX_CHARS
                    )
                except Exception as e:
                    print(f"[WARN] Failed to embed assistant reply: {e}")

            if v_query or v_answer:
                state["vector_pool"].append(
                    {
                        "text": user_text,
                        "answer_text": accumulated_reply,
                        "vector": v_query or [],
                        "answer_vector": v_answer or [],
                        "type": "chat",
                        "base_token_count": user_tokens + assistant_tokens,
                    }
                )

            # ==================================================================
            # TRI-PATH TOOL EXECUTION (CASE-SENSITIVE SUFFIX CONTRACT)
            # ==================================================================
            tool_match = re.search(
                r"\[EXECUTE_TOOL:\s*([a-zA-Z0-9_-]+)\]", accumulated_reply
            ) or re.search(r"\[EXECUTE_TOOL:\s*([a-zA-Z0-9_-]+)\]", user_text)

            if tool_match:
                tool_name = tool_match.group(1)
                tool_script = os.path.join(TOOLS_DIR, tool_name, "app.py")

                if os.path.exists(tool_script):
                    print(f"[SYSTEM] Launching tool: {tool_name}")
                    await websocket.send_json({"type": "status", "value": f"executing_{tool_name}"})

                    is_live_tool = tool_name.endswith("_LIVE")
                    is_analysis_tool = tool_name.endswith("_ANALYSIS")

                    # PATHWAY 3: LIVE MODE (*_LIVE)
                    if is_live_tool:
                        await websocket.send_json(
                            {
                                "type": "token",
                                "value": (
                                    f"\n\n[{tool_name}] Launching in Live Mode. "
                                    "Close the tool when finished to return here.\n"
                                ),
                            }
                        )

                        def run_live():
                            subprocess.run([sys.executable, tool_script], check=False)

                        await loop.run_in_executor(executor, run_live)
                        await websocket.send_json(
                            {
                                "type": "token",
                                "value": f"\nWelcome back! '{tool_name}' has closed.\n",
                            }
                        )

                    # PATHWAY 2: ANALYSIS MODE (*_ANALYSIS)
                    elif is_analysis_tool:
                        await websocket.send_json(
                            {
                                "type": "token",
                                "value": f"\n\n[{tool_name}] Running analysis and reading results...\n\n",
                            }
                        )

                        def run_analysis():
                            res = subprocess.run(
                                [sys.executable, tool_script],
                                capture_output=True,
                                text=True,
                                encoding="utf-8",
                                errors="replace",
                                check=False,
                            )
                            return res.stdout.strip()

                        raw_tool_output = await loop.run_in_executor(executor, run_analysis)
                        if not raw_tool_output:
                            raw_tool_output = "No output was returned by the analysis tool."

                        safe_tool_output = truncate_to_llm_tokens(
                            raw_tool_output, ANALYSIS_OUTPUT_MAX_TOKENS
                        )
                        tool_msg = (
                            f"[SYSTEM DATA FROM TOOL '{tool_name}']:\n{safe_tool_output}\n\n"
                            "[ANALYSIS INSTRUCTION]:\n"
                            "Interpret the report above in clean plain text: summarize the key status, "
                            "highlight any differences or changes, focus on any warnings or issues, "
                            "and connect your response to the user's request."
                        )
                        tool_msg_tokens = count_tokens(tool_msg) + 5

                        # Evict older turns if appending tool_msg would crowd N_CTX
                        projected_tokens = (
                            sum(m.get("token_count", 0) for m in state["messages"])
                            + tool_msg_tokens
                        )
                        if projected_tokens > N_CTX - 320:
                            await evict_if_needed(
                                state,
                                loop,
                                trigger_tokens=max(
                                    EVICT_TARGET_TOKENS, N_CTX - tool_msg_tokens - 400
                                ),
                                target_tokens=EVICT_TARGET_TOKENS,
                            )

                        state["messages"].append(
                            {"role": "user", "content": tool_msg, "token_count": tool_msg_tokens}
                        )

                        await websocket.send_json(
                            {"type": "status", "value": "generating_analysis_feedback"}
                        )

                        async with get_llm_async_lock():
                            safe_fb_tokens = compute_safe_max_tokens(
                                state["messages"], DEFAULT_MAX_GEN_TOKENS
                            )
                            fb_gen = await loop.run_in_executor(
                                executor,
                                create_chat_stream_sync,
                                state["messages"],
                                safe_fb_tokens,
                                0.6,
                            )
                            fb_reply = ""
                            while True:
                                chunk = await loop.run_in_executor(executor, safe_next, fb_gen)
                                if chunk is None:
                                    break
                                delta = chunk["choices"][0]["delta"]
                                if "content" in delta:
                                    txt = delta["content"]
                                    fb_reply += txt
                                    await websocket.send_json({"type": "token", "value": txt})

                            state["messages"].append(
                                {
                                    "role": "assistant",
                                    "content": fb_reply,
                                    "token_count": count_tokens(fb_reply) + 5,
                                }
                            )

                    # PATHWAY 1: LAUNCH MODE (Default)
                    else:
                        await websocket.send_json(
                            {
                                "type": "token",
                                "value": (
                                    f"\n\n[{tool_name}] Launching tool. "
                                    "Close it when finished to return here.\n"
                                ),
                            }
                        )

                        def run_launch():
                            subprocess.run([sys.executable, tool_script], check=False)

                        await loop.run_in_executor(executor, run_launch)

                        # Reload characters.json in case character_builder modified it
                        load_characters_db()
                        await send_character_sync(state["character"])
                        await websocket.send_json(
                            {
                                "type": "token",
                                "value": f"\nWelcome back! '{tool_name}' has closed.\n",
                            }
                        )
                else:
                    await websocket.send_json(
                        {
                            "type": "token",
                            "value": f"\n\n[TOOL NOT FOUND] Expected script at tools/{tool_name}/app.py\n",
                        }
                    )

            # Bounded 3K -> ~1.5K eviction
            await evict_if_needed(state, loop)
            await emit_telemetry(format_telemetry_logs(state))
            await websocket.send_json({"type": "done"})

    except WebSocketDisconnect:
        active_sessions.pop(session_id, None)
        if current_active_session_id == session_id:
            current_active_ws = None
            current_active_session_id = None


if __name__ == "__main__":
    config = uvicorn.Config(
        app,
        host="127.0.0.1",
        port=8000,
        timeout_graceful_shutdown=5,
        log_level="info",
    )
    uvicorn_server = uvicorn.Server(config)
    uvicorn_server.run()