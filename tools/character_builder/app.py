import asyncio
import json
import os
import re
import webbrowser
from contextlib import asynccontextmanager
from typing import Any, Dict, List, Optional

import uvicorn
from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.responses import FileResponse, JSONResponse

# ==============================================================================
# 1. PATHS & CONFIGURATION
# ==============================================================================
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT_DIR = os.path.abspath(os.path.join(BASE_DIR, "..", ".."))
CHARACTERS_DIR = os.path.join(ROOT_DIR, "characters")
DATA_FILE = os.path.join(CHARACTERS_DIR, "characters.json")
MODELS_DIR = os.path.join(ROOT_DIR, "models")
ADAPTERS_DIR = os.path.join(MODELS_DIR, "adapters")
HTML_FILE = os.path.join(BASE_DIR, "index.html")

DEFAULT_WAIT_MESSAGE = "Organizing older conversation turns into history memory..."
PORT = int(os.environ.get("CATS_BUILDER_PORT", 8001))

uvicorn_server: Optional[uvicorn.Server] = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    os.makedirs(MODELS_DIR, exist_ok=True)
    os.makedirs(ADAPTERS_DIR, exist_ok=True)
    os.makedirs(CHARACTERS_DIR, exist_ok=True)

    async def launch_browser():
        await asyncio.sleep(1.0)
        url = f"http://127.0.0.1:{PORT}/"
        print(f"[SYSTEM] Character Builder online at {url}")
        try:
            webbrowser.open(url)
        except Exception as e:
            print(f"[WARN] Auto-open browser skipped: {e}")

    asyncio.create_task(launch_browser())
    yield


app = FastAPI(title="C.A.T.S. Character Builder", lifespan=lifespan)


# ==============================================================================
# 2. HELPERS
# ==============================================================================
def load_flat_characters() -> Dict[str, Any]:
    if not os.path.exists(DATA_FILE):
        return {}
    with open(DATA_FILE, "r", encoding="utf-8") as f:
        data = json.load(f)
    if isinstance(data, dict) and "characters" in data and isinstance(data["characters"], dict):
        return data["characters"]
    return data if isinstance(data, dict) else {}


def save_flat_characters(flat_data: Dict[str, Any]) -> None:
    os.makedirs(CHARACTERS_DIR, exist_ok=True)
    tmp_file = f"{DATA_FILE}.tmp"
    with open(tmp_file, "w", encoding="utf-8") as f:
        json.dump(flat_data, f, indent=4, ensure_ascii=False)
    os.replace(tmp_file, DATA_FILE)


def safe_resolve_in_root(raw_path: str) -> Optional[str]:
    if not raw_path or not raw_path.strip():
        return None
    clean = raw_path.strip()
    resolved = os.path.abspath(
        clean if os.path.isabs(clean) else os.path.join(ROOT_DIR, clean)
    )
    try:
        if os.path.commonpath([ROOT_DIR, resolved]) != ROOT_DIR:
            return None
    except ValueError:
        # Cross-drive path on Windows (e.g. D:\... when ROOT_DIR is on C:\...)
        return None
    return resolved


def slugify_name(name: str) -> str:
    slug = re.sub(r"[^a-zA-Z0-9]+", "_", name.strip()).strip("_").lower()
    return slug or "tutor"


def scan_folder_by_ext(folder: str, ext: str, exclude_names=(), exclude_suffixes=()) -> List[str]:
    """Rule-free folder scan by file extension."""
    found: List[str] = []
    if not os.path.isdir(folder):
        return found
    for fname in sorted(os.listdir(folder)):
        full_path = os.path.join(folder, fname)
        low = fname.lower()
        if not os.path.isfile(full_path) or not low.endswith(ext):
            continue
        if low in exclude_names or any(low.endswith(suf) for suf in exclude_suffixes):
            continue
        rel_path = "./" + os.path.relpath(full_path, start=ROOT_DIR).replace("\\", "/")
        found.append(rel_path)
    return found


def scan_local_assets() -> Dict[str, List[str]]:
    """
    Folder-based discovery:
    - models/*.gguf           -> base_model
    - models/adapters/*.gguf  -> adapter_path
    - characters/*.json       -> knowledge_path (excluding characters.json, *.cats.json, *.vec_cache.*)
    """
    return {
        "models": scan_folder_by_ext(MODELS_DIR, ".gguf"),
        "adapters": scan_folder_by_ext(ADAPTERS_DIR, ".gguf"),
        "knowledge_files": scan_folder_by_ext(
            CHARACTERS_DIR,
            ".json",
            exclude_names=("characters.json",),
            exclude_suffixes=(".cats.json", ".vec_cache.json", ".vec_cache.pkl"),
        ),
    }


def find_local_file_by_name(target: str, candidates: List[str]) -> Optional[str]:
    if not target or not target.strip():
        return None
    target_base = os.path.basename(target.strip().replace("\\", "/")).lower()
    for rel_path in candidates:
        if os.path.basename(rel_path).lower() == target_base:
            return rel_path
    return None


def inspect_knowledge_file(raw_path: str) -> Dict[str, Any]:
    if not raw_path or not raw_path.strip():
        return {"status": "empty", "count": 0, "message": "No external FAQ file linked."}

    resolved = safe_resolve_in_root(raw_path)
    if not resolved:
        return {"status": "error", "count": 0, "message": "Path must stay inside the C.A.T.S. folder."}
    if not os.path.exists(resolved):
        return {"status": "missing", "count": 0, "message": "File not found on disk."}

    try:
        with open(resolved, "r", encoding="utf-8") as f:
            data = json.load(f)
        if not isinstance(data, list):
            return {"status": "error", "count": 0, "message": "Invalid format: expected a JSON array."}
        valid_pairs = [
            item
            for item in data
            if isinstance(item, dict)
            and str(item.get("question", "")).strip()
            and str(item.get("answer", "")).strip()
        ]
        return {
            "status": "valid",
            "count": len(valid_pairs),
            "message": f"Valid: {len(valid_pairs)} Q&A pair{'s' if len(valid_pairs) != 1 else ''}",
        }
    except Exception as e:
        return {"status": "error", "count": 0, "message": f"Invalid JSON: {e}"}


# ==============================================================================
# 3. CORE CRUD & ASSET ROUTES
# ==============================================================================
@app.get("/")
async def index():
    if not os.path.exists(HTML_FILE):
        raise HTTPException(status_code=404, detail="index.html not found.")
    return FileResponse(HTML_FILE)


@app.get("/api/characters")
async def get_characters():
    try:
        return {"characters": load_flat_characters()}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/api/characters")
async def save_characters(request: Request):
    try:
        payload = await request.json()
        flat_data = payload.get("characters", payload) if isinstance(payload, dict) else None
        if not isinstance(flat_data, dict):
            raise HTTPException(status_code=400, detail="Payload must contain a JSON object of tutors.")
        save_flat_characters(flat_data)
        return {"status": "success"}
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/api/assets")
async def get_assets():
    local = scan_local_assets()
    models = set(local["models"])
    adapters = set(local["adapters"])
    knowledge_files = set(local["knowledge_files"])

    # Include paths already used by existing characters so tutors can reuse them
    try:
        chars = load_flat_characters()
        for cfg in chars.values():
            if not isinstance(cfg, dict):
                continue
            if cfg.get("base_model"):
                models.add(cfg["base_model"])
            if cfg.get("adapter_path"):
                adapters.add(cfg["adapter_path"])
            if cfg.get("knowledge_path"):
                k_val = cfg["knowledge_path"]
                if not k_val.lower().endswith((".vec_cache.json", ".vec_cache.pkl")):
                    knowledge_files.add(k_val)
    except Exception as e:
        print(f"[WARN] Failed to read existing characters.json: {e}")

    return {
        "models": sorted(models),
        "adapters": sorted(adapters),
        "knowledge_files": sorted(knowledge_files),
    }


@app.get("/api/validate_knowledge")
async def validate_knowledge(path: str = Query("")):
    return inspect_knowledge_file(path)


# ==============================================================================
# 4. CARTRIDGE (.cats.json) EXPORT & IMPORT ROUTES
# ==============================================================================
@app.get("/api/export/{char_name:path}")
async def export_cartridge(char_name: str):
    chars = load_flat_characters()
    if char_name not in chars:
        raise HTTPException(status_code=404, detail=f"Tutor '{char_name}' not found.")

    cfg = chars[char_name]
    if not isinstance(cfg, dict):
        raise HTTPException(status_code=400, detail="Invalid tutor entry.")

    portable_config: Dict[str, Any] = {
        "base_model": os.path.basename(cfg.get("base_model", "").replace("\\", "/"))
        if cfg.get("base_model")
        else "",
        "adapter_path": os.path.basename(cfg.get("adapter_path", "").replace("\\", "/"))
        if cfg.get("adapter_path")
        else "",
        "wait_message": cfg.get("wait_message") or DEFAULT_WAIT_MESSAGE,
        "system_prompt": cfg.get("system_prompt", ""),
    }

    domain_knowledge: List[Dict[str, str]] = []
    k_path = cfg.get("knowledge_path", "").strip()
    if k_path:
        resolved = safe_resolve_in_root(k_path)
        if resolved and os.path.exists(resolved):
            try:
                with open(resolved, "r", encoding="utf-8") as f:
                    raw_faq = json.load(f)
                if isinstance(raw_faq, list):
                    for item in raw_faq:
                        if isinstance(item, dict):
                            q = str(item.get("question", "")).strip()
                            a = str(item.get("answer", "")).strip()
                            if q and a:
                                domain_knowledge.append({"question": q, "answer": a})
            except Exception as e:
                print(f"[WARN] Skipped unreadable knowledge_path during export: {e}")

    cartridge = {
        "schema_version": "1.0",
        "character_name": char_name,
        "author": "",
        "description": "",
        "config": portable_config,
        "domain_knowledge": domain_knowledge,
    }

    filename = f"{slugify_name(char_name)}.cats.json"
    return JSONResponse(
        content=cartridge,
        headers={"Content-Disposition": f'attachment; filename="{filename}"'},
    )


@app.post("/api/import/preview")
async def preview_import_cartridge(request: Request):
    """Validates a .cats.json cartridge and runs a local preflight asset check."""
    try:
        cartridge = await request.json()
    except Exception:
        raise HTTPException(status_code=400, detail="Invalid JSON file.")

    if not isinstance(cartridge, dict):
        raise HTTPException(status_code=400, detail="Cartridge root must be a JSON object.")

    char_name = str(cartridge.get("character_name", "")).strip()
    cfg = cartridge.get("config")
    if not char_name or not isinstance(cfg, dict):
        raise HTTPException(
            status_code=400,
            detail="Invalid .cats.json format: missing 'character_name' or 'config'.",
        )

    local = scan_local_assets()
    existing_chars = load_flat_characters()

    req_base = str(cfg.get("base_model", "")).strip()
    req_adapter = str(cfg.get("adapter_path", "")).strip()
    req_voice = str(cfg.get("voice", "")).strip()

    matched_base = find_local_file_by_name(req_base, local["models"])
    matched_adapter = find_local_file_by_name(req_adapter, local["adapters"])

    base_status = "default" if not req_base else ("found" if matched_base else "missing")
    adapter_status = "none" if not req_adapter else ("found" if matched_adapter else "missing")

    raw_faq = cartridge.get("domain_knowledge", [])
    valid_faq_count = 0
    if isinstance(raw_faq, list):
        valid_faq_count = sum(
            1
            for item in raw_faq
            if isinstance(item, dict)
            and str(item.get("question", "")).strip()
            and str(item.get("answer", "")).strip()
        )

    warnings: List[str] = []
    if base_status == "missing":
        warnings.append(
            f"Base model '{os.path.basename(req_base)}' is not in models/. "
            "Map it to an installed model below or use your local default."
        )
    if adapter_status == "missing":
        warnings.append(
            f"Optional LoRA adapter '{os.path.basename(req_adapter)}' is not in models/adapters/ and will be skipped."
        )
    if req_voice:
        warnings.append(
            f"Voice asset '{os.path.basename(req_voice)}' is ignored in text-only v1."
        )

    return {
        "character_name": char_name,
        "author": str(cartridge.get("author", "")).strip(),
        "description": str(cartridge.get("description", "")).strip(),
        "name_exists": char_name in existing_chars,
        "faq_count": valid_faq_count,
        "base_model": {
            "requested": os.path.basename(req_base) if req_base else "",
            "status": base_status,
            "matched_path": matched_base or "",
        },
        "adapter_path": {
            "requested": os.path.basename(req_adapter) if req_adapter else "",
            "status": adapter_status,
            "matched_path": matched_adapter or "",
        },
        "available_models": local["models"],
        "warnings": warnings,
    }


@app.post("/api/import/commit")
async def commit_import_cartridge(request: Request):
    """Unpacks domain_knowledge into characters/ and saves the tutor to characters.json."""
    try:
        payload = await request.json()
    except Exception:
        raise HTTPException(status_code=400, detail="Invalid JSON payload.")

    cartridge = payload.get("cartridge")
    target_name = str(payload.get("target_name", "")).strip()
    resolved_base_model = str(payload.get("resolved_base_model", "")).strip()
    use_matched_adapter = bool(payload.get("use_matched_adapter", True))

    if not isinstance(cartridge, dict) or not isinstance(cartridge.get("config"), dict):
        raise HTTPException(status_code=400, detail="Missing cartridge payload.")
    if not target_name:
        raise HTTPException(status_code=400, detail="Tutor name cannot be empty.")

    cfg = cartridge["config"]
    local = scan_local_assets()

    adapter_final = ""
    if use_matched_adapter and cfg.get("adapter_path"):
        adapter_final = find_local_file_by_name(str(cfg["adapter_path"]), local["adapters"]) or ""

    knowledge_rel_path = ""
    raw_faq = cartridge.get("domain_knowledge", [])
    clean_faq: List[Dict[str, str]] = []
    if isinstance(raw_faq, list):
        for item in raw_faq:
            if isinstance(item, dict):
                q = str(item.get("question", "")).strip()
                a = str(item.get("answer", "")).strip()
                if q and a:
                    clean_faq.append({"question": q, "answer": a})

    if clean_faq:
        os.makedirs(CHARACTERS_DIR, exist_ok=True)
        faq_filename = f"{slugify_name(target_name)}_domain_knowledge.json"
        faq_full_path = os.path.join(CHARACTERS_DIR, faq_filename)
        with open(faq_full_path, "w", encoding="utf-8") as f:
            json.dump(clean_faq, f, indent=4, ensure_ascii=False)
        knowledge_rel_path = f"./characters/{faq_filename}"

    new_entry = {
        "base_model": resolved_base_model,
        "adapter_path": adapter_final,
        "knowledge_path": knowledge_rel_path,
        "wait_message": str(cfg.get("wait_message") or DEFAULT_WAIT_MESSAGE).strip()
        or DEFAULT_WAIT_MESSAGE,
        "system_prompt": str(cfg.get("system_prompt", "")),
    }

    chars = load_flat_characters()
    chars[target_name] = new_entry
    save_flat_characters(chars)

    return {
        "status": "success",
        "character_name": target_name,
        "knowledge_path": knowledge_rel_path,
        "faq_count": len(clean_faq),
    }


@app.post("/api/shutdown")
async def shutdown_server():
    """Gracefully shuts down Uvicorn so control returns cleanly to the main C.A.T.S. app."""
    async def _stop():
        await asyncio.sleep(0.3)
        if uvicorn_server is not None:
            uvicorn_server.should_exit = True

    asyncio.create_task(_stop())
    return {"status": "shutdown_initiated"}


if __name__ == "__main__":
    print(f"[SYSTEM] Targeting characters database: {DATA_FILE}")
    print(f"[SYSTEM] Scanning models: {MODELS_DIR} | adapters: {ADAPTERS_DIR}")
    config = uvicorn.Config(app, host="127.0.0.1", port=PORT, log_level="warning")
    uvicorn_server = uvicorn.Server(config)
    uvicorn_server.run()
