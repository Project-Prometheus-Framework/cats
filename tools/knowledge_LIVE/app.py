import asyncio
import io
import json
import os
import re
import threading
import urllib.error
import urllib.request
import webbrowser
from contextlib import asynccontextmanager
from typing import List, Optional, Tuple

import numpy as np
import uvicorn
from fastapi import FastAPI, File, Form, HTTPException, UploadFile, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse
from pydantic import BaseModel

try:
    from pypdf import PdfReader
except ImportError:
    PdfReader = None

try:
    from docx import Document
except ImportError:
    Document = None

# ==============================================================================
# 1. PATHS & MAIN APP API CONFIGURATION
# ==============================================================================
TOOL_DIR = os.path.dirname(os.path.abspath(__file__))
BASE_DIR = os.path.abspath(os.path.join(TOOL_DIR, "..", ".."))

MAIN_PORT = int(os.environ.get("CATS_PORT", 8000))
MAIN_APP_URL = os.environ.get("CATS_MAIN_URL", f"http://127.0.0.1:{MAIN_PORT}").rstrip("/")
HOST = "127.0.0.1"
PORT = int(os.environ.get("CATS_KLIVE_PORT", 5050))

DOCS_DIR = os.path.join(TOOL_DIR, "documents")
DB_JSONL = os.path.join(TOOL_DIR, "knowledge_db.jsonl")
DB_VECTORS = os.path.join(TOOL_DIR, "knowledge_vectors.npy")

TEXT_EXTENSIONS = {".txt", ".md", ".csv", ".json"}
ALLOWED_EXTENSIONS = TEXT_EXTENSIONS | {".pdf", ".docx"}

os.makedirs(DOCS_DIR, exist_ok=True)

DB_LOCK = threading.Lock()
uvicorn_server: Optional[uvicorn.Server] = None

session_state = {
    "character": "Default",
    "eviction_batch": 0,
    "messages": [],
    "vector_pool": [],
    "rag_db": [],
    "tokens": 0,
}


@asynccontextmanager
async def lifespan(app: FastAPI):
    async def launch_browser():
        await asyncio.sleep(0.8)
        url = f"http://{HOST}:{PORT}/"
        print(f"[SYSTEM] Knowledge LIVE online at {url}")
        try:
            webbrowser.open(url)
        except Exception as e:
            print(f"[WARN] Auto-open browser skipped: {e}")

    asyncio.create_task(launch_browser())
    yield


app = FastAPI(title="C.A.T.S. — Knowledge LIVE", lifespan=lifespan)

app.add_middleware(
    CORSMiddleware,
    allow_origin_regex=r"^https?://(127\.0\.0\.1|localhost)(:\d+)?$",
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ==============================================================================
# 2. MAIN APP API CLIENT BRIDGES (PATHWAY 3)
# ==============================================================================
def cosine_similarity(v1, v2) -> float:
    if v1 is None or v2 is None or len(v1) == 0 or len(v2) == 0 or len(v1) != len(v2):
        return 0.0
    a = np.asarray(v1, dtype=np.float32)
    b = np.asarray(v2, dtype=np.float32)
    norm_a = float(np.linalg.norm(a))
    norm_b = float(np.linalg.norm(b))
    if norm_a == 0.0 or norm_b == 0.0:
        return 0.0
    return float(np.dot(a, b) / (norm_a * norm_b))


def pair_similarity(query_vec: np.ndarray, item: dict) -> float:
    """Computes max similarity across both Question and Answer vectors (matching main app.py)."""
    q_score = cosine_similarity(query_vec, item.get("vector") or [])
    a_score = cosine_similarity(query_vec, item.get("answer_vector") or [])
    return max(q_score, a_score)


def _extract_http_error(err: urllib.error.HTTPError) -> str:
    try:
        body = err.read().decode("utf-8", errors="ignore")
        parsed = json.loads(body)
        return parsed.get("detail") or parsed.get("error") or body
    except Exception:
        return str(err)


def fetch_embedding_from_main(text: str) -> List[float]:
    url = f"{MAIN_APP_URL}/api/embeddings"
    data = json.dumps({"text": text}).encode("utf-8")
    req = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=20) as response:
            res_json = json.loads(response.read().decode("utf-8"))
            if "embedding" in res_json and res_json["embedding"]:
                return res_json["embedding"]
            raise RuntimeError(res_json.get("detail") or "Empty embedding returned by Main App.")
    except urllib.error.HTTPError as e:
        raise RuntimeError(f"Main App embedding error (HTTP {e.code}): {_extract_http_error(e)}")
    except Exception as e:
        raise RuntimeError(f"Main App embedding service unreachable: {e}")


def fetch_embeddings_batch_from_main(texts: List[str], max_batch: int = 50) -> List[List[float]]:
    if not texts:
        return []

    url = f"{MAIN_APP_URL}/api/embeddings"
    all_embeddings: List[List[float]] = []

    for i in range(0, len(texts), max_batch):
        batch = texts[i : i + max_batch]
        data = json.dumps({"texts": batch}).encode("utf-8")
        req = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(req, timeout=90) as response:
                res_json = json.loads(response.read().decode("utf-8"))
                embeddings = res_json.get("embeddings")
                if not embeddings or len(embeddings) != len(batch):
                    raise RuntimeError("Main App returned an incomplete embedding batch.")
                all_embeddings.extend(embeddings)
        except urllib.error.HTTPError as e:
            raise RuntimeError(f"Main App embedding error (HTTP {e.code}): {_extract_http_error(e)}")
        except Exception as e:
            raise RuntimeError(f"Main App batch embedding failed at chunk {i}: {e}")

    return all_embeddings


async def stream_rag_chat_from_main(query_text: str, rag_context: str):
    url = f"{MAIN_APP_URL}/api/tool/rag_chat"
    payload = json.dumps({"text": query_text, "rag_context": rag_context}).encode("utf-8")
    loop = asyncio.get_running_loop()

    def _request_stream():
        req = urllib.request.Request(url, data=payload, headers={"Content-Type": "application/json"})
        return urllib.request.urlopen(req, timeout=180)

    response = None
    try:
        response = await loop.run_in_executor(None, _request_stream)
        while True:
            line = await loop.run_in_executor(None, response.readline)
            if not line:
                break

            line_str = line.decode("utf-8", errors="ignore").strip()
            if line_str.startswith("data: "):
                data_val = line_str[6:]
                if data_val == "[DONE]":
                    break
                try:
                    token = json.loads(data_val)
                    if isinstance(token, str):
                        yield token
                except json.JSONDecodeError:
                    continue
    except urllib.error.HTTPError as e:
        yield f"\n[Main App Error (HTTP {e.code}): {_extract_http_error(e)}]"
    except Exception as e:
        print(f"[ERROR] Failed streaming from Main App LLM: {e}")
        yield f"\n[Error connecting to Main App LLM: {e}]"
    finally:
        if response is not None:
            try:
                response.close()
            except Exception:
                pass


def fetch_session_state_from_main() -> Optional[dict]:
    url = f"{MAIN_APP_URL}/api/session/state"
    try:
        req = urllib.request.Request(url, method="GET")
        with urllib.request.urlopen(req, timeout=10) as response:
            return json.loads(response.read().decode("utf-8"))
    except Exception as e:
        print(f"[WARN] Could not fetch session state from Main App: {e}")
        return None


# ==============================================================================
# 3. CHUNKING, EXTRACTION, DB ACCESS & TELEMETRY
# ==============================================================================
def chunk_text_multilingual(text: str, max_chars: int = 800, overlap_segments: int = 2) -> List[str]:
    """
    Splits text across paragraph breaks, ASCII punctuation (.!?), and CJK punctuation (。！？),
    and hard-wraps any oversized segment (e.g., code blocks or long bullet lists) to stay safely
    under the main app's 480-token embedder ceiling.
    """
    cleaned = (text or "").replace("\r\n", "\n").strip()
    if not cleaned:
        return []

    raw_segments = []
    for para in re.split(r"\n{2,}", cleaned):
        para = para.strip()
        if not para:
            continue
        parts = re.split(r"(?<=[.!?])\s+|(?<=[。！？])", para)
        for part in parts:
            part = part.strip()
            if not part:
                continue
            if len(part) <= max_chars:
                raw_segments.append(part)
            else:
                for start in range(0, len(part), max_chars):
                    sub = part[start : start + max_chars].strip()
                    if sub:
                        raw_segments.append(sub)

    chunks: List[str] = []
    current_segments: List[str] = []
    current_len = 0

    for seg in raw_segments:
        if current_segments and (current_len + len(seg) + 1) > max_chars:
            chunks.append(" ".join(current_segments))
            if overlap_segments > 0 and len(current_segments) > overlap_segments:
                current_segments = current_segments[-overlap_segments:]
            else:
                current_segments = []
            current_len = sum(len(s) for s in current_segments)

        current_segments.append(seg)
        current_len += len(seg) + 1

    if current_segments:
        chunks.append(" ".join(current_segments))

    return chunks


def extract_text_from_pdf(file_bytes: bytes) -> str:
    if PdfReader is None:
        raise HTTPException(
            status_code=500,
            detail="PDF support requires 'pypdf'. Install it via: pip install pypdf",
        )
    try:
        reader = PdfReader(io.BytesIO(file_bytes))
        return "\n\n".join(page.extract_text() for page in reader.pages if page.extract_text())
    except Exception as e:
        print(f"[ERROR] PDF extraction failed: {e}")
        return ""


def extract_text_from_docx(file_bytes: bytes) -> str:
    if Document is None:
        raise HTTPException(
            status_code=500,
            detail="DOCX support requires 'python-docx'. Install it via: pip install python-docx",
        )
    try:
        doc = Document(io.BytesIO(file_bytes))
        parts: List[str] = [p.text.strip() for p in doc.paragraphs if p.text and p.text.strip()]
        for table in doc.tables:
            for row in table.rows:
                row_cells = [cell.text.strip() for cell in row.cells if cell.text and cell.text.strip()]
                if row_cells:
                    parts.append(" | ".join(row_cells))
        return "\n\n".join(parts)
    except Exception as e:
        print(f"[ERROR] DOCX extraction failed: {e}")
        return ""


def load_database() -> Tuple[List[dict], Optional[np.ndarray]]:
    records: List[dict] = []
    if os.path.exists(DB_JSONL):
        with open(DB_JSONL, "r", encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                try:
                    rec = json.loads(line)
                    if isinstance(rec, dict):
                        records.append(rec)
                except json.JSONDecodeError:
                    continue

    vectors = None
    if os.path.exists(DB_VECTORS):
        try:
            loaded = np.load(DB_VECTORS)
            if loaded.ndim == 2 and loaded.shape[0] == len(records):
                vectors = loaded
            elif len(records) > 0:
                print(
                    f"[WARN] Vector store row mismatch ({loaded.shape} vs {len(records)} records). "
                    "Ignoring stale vectors until re-indexed."
                )
        except Exception as e:
            print(f"[WARN] Could not load vector store: {e}")

    return records, vectors


def save_database(records: List[dict], vectors: Optional[np.ndarray]) -> None:
    tmp_jsonl = f"{DB_JSONL}.tmp"
    with open(tmp_jsonl, "w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    os.replace(tmp_jsonl, DB_JSONL)

    if vectors is not None and len(records) > 0:
        tmp_vec = f"{DB_VECTORS}.tmp"
        with open(tmp_vec, "wb") as vf:
            np.save(vf, vectors.astype(np.float32))
        os.replace(tmp_vec, DB_VECTORS)
    elif os.path.exists(DB_VECTORS):
        os.remove(DB_VECTORS)


def safe_doc_file_in_docs_dir(rel_or_abs_path: str) -> Optional[str]:
    if not rel_or_abs_path:
        return None
    resolved = os.path.abspath(
        rel_or_abs_path
        if os.path.isabs(rel_or_abs_path)
        else os.path.join(TOOL_DIR, rel_or_abs_path)
    )
    docs_root = os.path.abspath(DOCS_DIR)
    try:
        if os.path.commonpath([docs_root, resolved]) != docs_root:
            return None
    except ValueError:
        return None
    return resolved


def upsert_document_chunks(
    doc_name: str,
    saved_path: str,
    category: str,
    tag_list: List[str],
    chunks: List[str],
    new_vecs: List[List[float]],
) -> None:
    """Replaces any existing chunks for `doc_name` and validates embedding dimensions."""
    new_vecs_np = np.array(new_vecs, dtype=np.float32)
    if new_vecs_np.ndim != 2 or new_vecs_np.shape[0] != len(chunks):
        raise HTTPException(status_code=500, detail="Invalid embedding matrix shape returned.")

    with DB_LOCK:
        existing_records, existing_vectors = load_database()

        keep_records = []
        keep_indices = []
        for idx, rec in enumerate(existing_records):
            if rec.get("doc_name") != doc_name:
                keep_records.append(rec)
                keep_indices.append(idx)

        kept_vectors = None
        if existing_vectors is not None and len(keep_indices) > 0:
            kept_vectors = existing_vectors[keep_indices]
            if kept_vectors.shape[1] != new_vecs_np.shape[1]:
                raise HTTPException(
                    status_code=409,
                    detail=(
                        f"Embedding dimension mismatch: existing document index uses "
                        f"{kept_vectors.shape[1]}-dim vectors, but the active model produced "
                        f"{new_vecs_np.shape[1]}-dim vectors. Delete existing documents before "
                        "indexing with a different embedding model."
                    ),
                )
        elif existing_vectors is None and len(keep_records) > 0:
            # Drop orphaned metadata rows that lack vectors so indices stay aligned
            keep_records = []

        safe_prefix = re.sub(r"[^\w\-_\. ]", "_", os.path.basename(saved_path)).strip() or "doc"
        rel_doc_path = os.path.relpath(saved_path, TOOL_DIR).replace("\\", "/")
        new_records = [
            {
                "chunk_id": f"{safe_prefix}_c{idx:03d}",
                "doc_name": doc_name,
                "doc_path": rel_doc_path,
                "category": category,
                "tags": tag_list,
                "chunk_index": idx,
                "total_chunks": len(chunks),
                "is_active": True,
                "text": chunk,
            }
            for idx, chunk in enumerate(chunks)
        ]

        combined_records = keep_records + new_records
        combined_vectors = (
            np.vstack([kept_vectors, new_vecs_np]) if kept_vectors is not None else new_vecs_np
        )
        save_database(combined_records, combined_vectors)


def format_telemetry_logs(state: dict, fetched_hst_nodes: Optional[List[dict]] = None) -> dict:
    ram_items = []
    for item in state.get("vector_pool", []):
        tag = item.get("type", "core")
        clean_txt = str(item.get("text", "")).replace("\n", " ")[:66]
        ram_items.append(f"• [{tag}] {clean_txt}...")
    ram_log = "\n".join(ram_items) if ram_items else "Context stack clear."

    fetched_pairs = set()
    if fetched_hst_nodes:
        for node in fetched_hst_nodes:
            pair = node.get("turn_pair") or ["", ""]
            if len(pair) >= 2:
                fetched_pairs.add((pair[0], pair[1]))

    cold_items = []
    for node in state.get("rag_db", []):
        pair = node.get("turn_pair") or ["", ""]
        q_raw = str(pair[0]) if len(pair) > 0 else ""
        a_raw = str(pair[1]) if len(pair) > 1 else ""
        q_clean = q_raw.replace("\n", " ")[:33]
        a_clean = a_raw.replace("\n", " ")[:33]
        if (q_raw, a_raw) in fetched_pairs:
            tag = "[FETCHED]"
        else:
            tag = "[FAQ]" if node.get("batch", 1) == 0 else "[ARCHIVED]"
        cold_items.append(f"• {tag} Q: {q_clean}... A: {a_clean}...")
    cold_log = "\n".join(cold_items) if cold_items else "History storage empty."

    return {
        "tokens": state.get("tokens", 0),
        "character": state.get("character", "Default"),
        "ram_log": ram_log,
        "cold_log": cold_log,
    }


class RegisterDocPayload(BaseModel):
    doc_name: str
    category: str = "General"
    tags: str = ""
    content: str = ""


class ToggleDocPayload(BaseModel):
    is_active: bool


# ==============================================================================
# 4. REST API ENDPOINTS
# ==============================================================================
@app.get("/")
async def get_index():
    index_path = os.path.join(TOOL_DIR, "index.html")
    if os.path.exists(index_path):
        with open(index_path, "r", encoding="utf-8") as f:
            return HTMLResponse(f.read())
    return HTMLResponse("<h3>index.html not found</h3>", status_code=404)


@app.post("/api/shutdown")
async def shutdown():
    print("[SYSTEM] Exit signal received. Closing Knowledge LIVE gracefully...")

    async def _graceful_exit():
        await asyncio.sleep(0.35)
        if uvicorn_server is not None:
            uvicorn_server.should_exit = True
        else:
            os._exit(0)

    asyncio.create_task(_graceful_exit())
    return {"status": "terminating"}


@app.get("/api/documents")
async def list_documents():
    with DB_LOCK:
        records, _ = load_database()
    docs = {}
    for r in records:
        d_name = r.get("doc_name", "Unknown")
        if d_name not in docs:
            docs[d_name] = {
                "doc_name": d_name,
                "category": r.get("category", "General"),
                "tags": r.get("tags", []),
                "chunk_count": 0,
                "is_active": r.get("is_active", True),
            }
        docs[d_name]["chunk_count"] += 1
    return list(docs.values())


@app.post("/api/register")
async def register_document_endpoint(payload: RegisterDocPayload):
    doc_name = os.path.basename(payload.doc_name.strip().replace("\\", "/"))
    if not doc_name:
        raise HTTPException(status_code=400, detail="Document name cannot be empty.")

    raw_text = payload.content.strip()
    if not raw_text:
        raise HTTPException(status_code=400, detail="Document content cannot be empty.")

    tag_list = [t.strip() for t in payload.tags.split(",") if t.strip()]
    base_name, ext = os.path.splitext(doc_name)
    safe_base = re.sub(r"[^\w\-_\. ]", "_", base_name).strip() or "document"
    ext = ext if ext else ".txt"
    saved_path = os.path.join(DOCS_DIR, f"{safe_base}{ext}")

    chunks = chunk_text_multilingual(raw_text)
    if not chunks:
        raise HTTPException(status_code=400, detail="No text chunks could be produced.")

    loop = asyncio.get_running_loop()
    try:
        new_vecs = await loop.run_in_executor(None, fetch_embeddings_batch_from_main, chunks)
    except RuntimeError as e:
        raise HTTPException(status_code=503, detail=str(e))

    with open(saved_path, "w", encoding="utf-8") as f:
        f.write(raw_text)

    upsert_document_chunks(doc_name, saved_path, payload.category, tag_list, chunks, new_vecs)
    return {"status": "success", "chunks_indexed": len(chunks), "doc_name": doc_name}


@app.post("/api/register-file")
async def register_file_endpoint(
    file: UploadFile = File(...),
    category: str = Form("General"),
    tags: str = Form(""),
):
    raw_name = (file.filename or "document.txt").replace("\\", "/")
    orig_name = os.path.basename(raw_name).strip() or "document.txt"
    _, ext = os.path.splitext(orig_name)
    ext_lower = ext.lower()

    if ext_lower not in ALLOWED_EXTENSIONS:
        raise HTTPException(
            status_code=400,
            detail=(
                f"Unsupported file format '{ext_lower}'. "
                f"Allowed: {', '.join(sorted(ALLOWED_EXTENSIONS))}."
            ),
        )

    file_bytes = await file.read()
    if ext_lower == ".pdf":
        raw_text = extract_text_from_pdf(file_bytes)
    elif ext_lower == ".docx":
        raw_text = extract_text_from_docx(file_bytes)
    else:
        raw_text = file_bytes.decode("utf-8", errors="ignore")

    if not raw_text.strip():
        raise HTTPException(
            status_code=400, detail=f"Could not extract readable text from '{orig_name}'."
        )

    chunks = chunk_text_multilingual(raw_text)
    if not chunks:
        raise HTTPException(status_code=400, detail="No text chunks could be produced.")

    loop = asyncio.get_running_loop()
    try:
        new_vecs = await loop.run_in_executor(None, fetch_embeddings_batch_from_main, chunks)
    except RuntimeError as e:
        raise HTTPException(status_code=503, detail=str(e))

    base_name, _ = os.path.splitext(orig_name)
    safe_base = re.sub(r"[^\w\-_\. ]", "_", base_name).strip() or "document"
    saved_path = os.path.join(DOCS_DIR, f"{safe_base}{ext_lower}")

    with open(saved_path, "wb") as f:
        f.write(file_bytes)

    tag_list = [t.strip() for t in tags.split(",") if t.strip()]
    upsert_document_chunks(orig_name, saved_path, category, tag_list, chunks, new_vecs)
    return {"status": "success", "chunks_indexed": len(chunks), "doc_name": orig_name}


@app.patch("/api/documents/{doc_name:path}/toggle")
async def toggle_document_status(doc_name: str, payload: ToggleDocPayload):
    with DB_LOCK:
        records, vectors = load_database()
        if not records:
            raise HTTPException(status_code=404, detail="No database records found.")

        updated = False
        for r in records:
            if r.get("doc_name") == doc_name:
                r["is_active"] = payload.is_active
                updated = True

        if not updated:
            raise HTTPException(status_code=404, detail=f"Document '{doc_name}' not found.")

        save_database(records, vectors)
    return {"status": "success", "doc_name": doc_name, "is_active": payload.is_active}


@app.delete("/api/documents/{doc_name:path}")
async def delete_document_endpoint(doc_name: str):
    with DB_LOCK:
        records, vectors = load_database()
        if not records:
            raise HTTPException(status_code=404, detail="No database records found.")

        keep_records = []
        keep_indices = []
        candidate_files = set()
        still_referenced = set()

        for idx, r in enumerate(records):
            doc_path = r.get("doc_path", "")
            safe_path = safe_doc_file_in_docs_dir(doc_path) if doc_path else None
            if r.get("doc_name") == doc_name:
                if safe_path:
                    candidate_files.add(safe_path)
            else:
                keep_records.append(r)
                keep_indices.append(idx)
                if safe_path:
                    still_referenced.add(safe_path)

        if len(keep_records) == len(records):
            raise HTTPException(status_code=404, detail=f"Document '{doc_name}' not found.")

        updated_vectors = (
            vectors[keep_indices]
            if (vectors is not None and len(keep_indices) > 0)
            else None
        )
        save_database(keep_records, updated_vectors)

    for file_path in candidate_files - still_referenced:
        if os.path.exists(file_path):
            try:
                os.remove(file_path)
            except Exception:
                pass

    return {
        "status": "success",
        "doc_name": doc_name,
        "chunks_removed": len(records) - len(keep_records),
    }


# ==============================================================================
# 5. WEBSOCKET ENGINE (UNIFIED 3-WAY RAG GATEKEEPER)
# ==============================================================================
@app.websocket("/ws")
async def websocket_endpoint(websocket: WebSocket):
    await websocket.accept()
    loop = asyncio.get_running_loop()

    init_state = await loop.run_in_executor(None, fetch_session_state_from_main)
    if init_state:
        session_state.update(init_state)

    await websocket.send_json({"type": "telemetry", **format_telemetry_logs(session_state)})

    try:
        while True:
            payload = await websocket.receive_json()
            p_type = payload.get("type")

            if p_type == "sync":
                fresh = await loop.run_in_executor(None, fetch_session_state_from_main)
                if fresh:
                    session_state.update(fresh)
                await websocket.send_json(
                    {"type": "telemetry", **format_telemetry_logs(session_state)}
                )
                continue

            if p_type != "query":
                continue

            query_text = str(payload.get("text", "")).strip()
            rag_enabled = bool(payload.get("rag_enabled", True))
            if not query_text:
                continue

            await websocket.send_json({"type": "status", "value": "evaluating"})

            current_state = await loop.run_in_executor(None, fetch_session_state_from_main)
            if current_state:
                session_state.update(current_state)

            with DB_LOCK:
                records, vectors = load_database()

            unified_scores = []
            q_vec_np: Optional[np.ndarray] = None
            embed_error: Optional[str] = None

            if rag_enabled:
                try:
                    raw_q_vec = await loop.run_in_executor(None, fetch_embedding_from_main, query_text)
                    q_vec_np = np.asarray(raw_q_vec, dtype=np.float32)
                except RuntimeError as e:
                    embed_error = str(e)
                    print(f"[WARN] Query embedding skipped: {embed_error}")

            if rag_enabled and q_vec_np is not None and q_vec_np.size > 0:
                # 1. Active Documents (DOC) — vectorized cosine scoring
                if vectors is not None and len(records) > 0:
                    if vectors.ndim == 2 and vectors.shape[1] == q_vec_np.shape[0]:
                        q_norm = float(np.linalg.norm(q_vec_np))
                        if q_norm > 0.0:
                            doc_norms = np.linalg.norm(vectors, axis=1)
                            valid_mask = doc_norms > 0.0
                            scores = np.zeros(len(records), dtype=np.float32)
                            scores[valid_mask] = (
                                vectors[valid_mask] @ q_vec_np
                            ) / (doc_norms[valid_mask] * q_norm)
                            for idx, record in enumerate(records):
                                if record.get("is_active", True):
                                    unified_scores.append((float(scores[idx]), "document", record))
                    else:
                        embed_error = (
                            f"Document vector dimension mismatch ({vectors.shape[1]} vs {q_vec_np.shape[0]}). "
                            "Re-index documents with the active embedding model."
                        )
                        print(f"[WARN] {embed_error}")

                # 2. History QA (HST) with dual Q+A vectors and batch-age decay
                current_batch = session_state.get("eviction_batch", 0)
                for node in session_state.get("rag_db", []):
                    raw_score = pair_similarity(q_vec_np, node)
                    age_in_batches = max(0, current_batch - node.get("batch", 0))
                    batch_weight = max(0.82, 0.95 - (0.03 * age_in_batches))
                    adjusted_score = raw_score * batch_weight
                    unified_scores.append((adjusted_score, "history_qa", node))

                # 3. Context QA (CTX) with dual Q+A vectors
                for item in session_state.get("vector_pool", []):
                    score = pair_similarity(q_vec_np, item)
                    unified_scores.append((score, "context_qa", item))

            unified_scores.sort(key=lambda x: x[0], reverse=True)
            top_3_matches = [m for m in unified_scores[:3] if m[0] > 0.35]

            rag_context_str = ""
            active_chunks = []
            fetched_hst_nodes = []

            for score, match_type, data in top_3_matches:
                if match_type == "document":
                    rag_context_str += (
                        f"\n<retrieved_document>[{data['doc_name']}]: {data['text']}</retrieved_document>"
                    )
                    active_chunks.append(
                        {
                            "type": "DOC",
                            "source": data["doc_name"],
                            "score": round(score, 2),
                            "text": data["text"],
                        }
                    )
                elif match_type == "history_qa":
                    pair = data.get("turn_pair") or ["", ""]
                    if len(pair) < 2:
                        continue
                    fetched_hst_nodes.append(data)
                    rag_context_str += (
                        f"\n<retrieved_history>PAST_USER: {pair[0]}\n"
                        f"AI: {pair[1]}</retrieved_history>"
                    )
                    active_chunks.append(
                        {
                            "type": "HST",
                            "source": "FAQ" if data.get("batch", 1) == 0 else "Past Interaction",
                            "score": round(score, 2),
                            "text": f"Q: {pair[0]} | A: {pair[1]}",
                        }
                    )
                elif match_type == "context_qa":
                    active_chunks.append(
                        {
                            "type": "CTX",
                            "source": "Core Memory" if data.get("type") == "core" else "Recent Context",
                            "score": round(score, 2),
                            "text": data.get("text", ""),
                        }
                    )

            doc_count = sum(1 for m in top_3_matches if m[1] == "document")
            hst_count = sum(1 for m in top_3_matches if m[1] == "history_qa")
            ctx_count = sum(1 for m in top_3_matches if m[1] == "context_qa")

            await websocket.send_json(
                {
                    "type": "telemetry",
                    **format_telemetry_logs(session_state, fetched_hst_nodes),
                    "ctx_count": ctx_count,
                    "hst_count": hst_count,
                    "doc_count": doc_count,
                    "active_chunks": active_chunks,
                    "embed_error": embed_error,
                }
            )

            await websocket.send_json({"type": "status", "value": "thinking"})

            async for token_chunk in stream_rag_chat_from_main(query_text, rag_context_str):
                await websocket.send_json({"type": "token", "value": token_chunk})
                await asyncio.sleep(0.001)

            final_state = await loop.run_in_executor(None, fetch_session_state_from_main)
            if final_state:
                session_state.update(final_state)

            await websocket.send_json(
                {
                    "type": "telemetry",
                    **format_telemetry_logs(session_state, fetched_hst_nodes),
                    "ctx_count": ctx_count,
                    "hst_count": hst_count,
                    "doc_count": doc_count,
                    "active_chunks": active_chunks,
                    "embed_error": embed_error,
                }
            )
            await websocket.send_json({"type": "done"})

    except WebSocketDisconnect:
        pass


if __name__ == "__main__":
    print(f"[SYSTEM] Starting Knowledge LIVE on http://{HOST}:{PORT}/ (Main App: {MAIN_APP_URL})")
    config = uvicorn.Config(app, host=HOST, port=PORT, log_level="warning")
    uvicorn_server = uvicorn.Server(config)
    uvicorn_server.run()
