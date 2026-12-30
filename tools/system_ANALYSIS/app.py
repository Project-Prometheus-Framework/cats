import json
import os
import platform
import re
import sys
from datetime import datetime
from typing import Any, Dict, List, Optional, Tuple

# Ensure clean UTF-8 output when captured by main app.py on Windows/macOS/Linux
if hasattr(sys.stdout, "reconfigure"):
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

# ==============================================================================
# 1. PATHS & CONFIGURATION
# ==============================================================================
TOOL_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT_DIR = os.path.abspath(os.path.join(TOOL_DIR, "..", ".."))

MODELS_DIR = os.path.join(ROOT_DIR, "models")
EMBED_DIR = os.path.join(MODELS_DIR, "embedding")
ADAPTERS_DIR = os.path.join(MODELS_DIR, "adapters")
CHARACTERS_DIR = os.path.join(ROOT_DIR, "characters")
CHARACTERS_DB = os.path.join(CHARACTERS_DIR, "characters.json")
TOOLS_DIR = os.path.join(ROOT_DIR, "tools")
KNOWLEDGE_LIVE_DB = os.path.join(TOOLS_DIR, "knowledge_LIVE", "knowledge_db.jsonl")
HISTORY_FILE = os.path.join(TOOL_DIR, "scan_history.json")

ENV_LLM_PATH = os.environ.get("CATS_LLM_PATH", "").strip()
ENV_EMBED_PATH = os.environ.get("CATS_EMBED_PATH", "").strip()

MAX_HISTORY_SNAPSHOTS = 20


# ==============================================================================
# 2. WORKSPACE SCANNERS
# ==============================================================================
def format_size(num_bytes: int) -> str:
    gb = num_bytes / (1024 ** 3)
    if gb >= 0.1:
        return f"{gb:.2f} GB"
    mb = num_bytes / (1024 ** 2)
    if mb >= 0.1:
        return f"{mb:.1f} MB"
    kb = num_bytes / 1024
    return f"{kb:.1f} KB"


def resolve_path(raw_path: Optional[str]) -> Optional[str]:
    if not raw_path or not str(raw_path).strip():
        return None
    clean = str(raw_path).strip()
    if not os.path.isabs(clean):
        return os.path.abspath(os.path.join(ROOT_DIR, clean))
    return clean


def get_configured_threads(cpu_cores: int) -> int:
    default_threads = max(1, cpu_cores // 2)
    raw = os.environ.get("CATS_THREADS", "").strip()
    if not raw:
        return default_threads
    try:
        return max(1, int(raw))
    except ValueError:
        return default_threads


def scan_gguf_folder(folder: str, env_override: str = "") -> Dict[str, int]:
    """Returns {filename: size_bytes} for .gguf files directly inside `folder` (plus optional env override)."""
    found: Dict[str, int] = {}
    if os.path.isdir(folder):
        for fname in sorted(os.listdir(folder)):
            full_path = os.path.join(folder, fname)
            if os.path.isfile(full_path) and fname.lower().endswith(".gguf"):
                try:
                    found[fname] = os.path.getsize(full_path)
                except OSError:
                    found[fname] = 0

    if env_override and os.path.isfile(env_override):
        env_name = f"{os.path.basename(env_override)} (env)"
        if os.path.basename(env_override) not in found:
            try:
                found[env_name] = os.path.getsize(env_override)
            except OSError:
                found[env_name] = 0

    return found


def count_core_memory_pairs(sys_prompt: str) -> int:
    """Matches main app.py's punctuation-safe <core_memory> parser."""
    if not sys_prompt:
        return 0
    start_idx = sys_prompt.rfind("<core_memory>")
    end_idx = sys_prompt.rfind("</core_memory>")
    if start_idx == -1 or end_idx == -1 or end_idx <= start_idx:
        return 0

    inner = sys_prompt[start_idx + len("<core_memory>") : end_idx].strip()
    blocks = re.split(r"PAST_USER:\s*", inner, flags=re.IGNORECASE)
    count = 0
    for block in blocks[1:]:
        if not block.strip():
            continue
        ans_match = re.search(r"\r?\n([^\r\n:]+):\s*", block)
        if ans_match:
            q_text = block[: ans_match.start()].strip()
            if q_text:
                count += 1
        else:
            count += 1
    return count


def count_faq_pairs(knowledge_path: str) -> Tuple[int, Optional[str]]:
    """Returns (valid_pair_count, error_message_or_none)."""
    resolved = resolve_path(knowledge_path)
    if not resolved or not os.path.exists(resolved):
        return 0, f"missing FAQ file '{knowledge_path}'"
    try:
        with open(resolved, "r", encoding="utf-8") as f:
            data = json.load(f)
        if not isinstance(data, list):
            return 0, f"invalid FAQ JSON format in '{knowledge_path}' (expected array)"
        valid = sum(
            1
            for item in data
            if isinstance(item, dict)
            and str(item.get("question", "")).strip()
            and str(item.get("answer", "")).strip()
        )
        return valid, None
    except Exception as e:
        return 0, f"unreadable FAQ file '{knowledge_path}': {e}"


def scan_tutors() -> Tuple[Dict[str, Dict[str, Any]], List[str]]:
    tutors: Dict[str, Dict[str, Any]] = {}
    warnings: List[str] = []

    if not os.path.exists(CHARACTERS_DB):
        warnings.append("characters/characters.json does not exist yet.")
        return tutors, warnings

    try:
        with open(CHARACTERS_DB, "r", encoding="utf-8") as f:
            raw = json.load(f)
        if isinstance(raw, dict) and "characters" in raw and isinstance(raw["characters"], dict):
            raw = raw["characters"]
        if not isinstance(raw, dict):
            warnings.append("characters/characters.json is not a valid JSON object.")
            return tutors, warnings
    except Exception as e:
        warnings.append(f"Could not parse characters/characters.json: {e}")
        return tutors, warnings

    for name, cfg in sorted(raw.items()):
        if not isinstance(cfg, dict):
            continue

        core_pairs = count_core_memory_pairs(str(cfg.get("system_prompt", "")))
        faq_count = 0

        base_ref = str(cfg.get("base_model", "")).strip()
        if base_ref:
            resolved_base = resolve_path(base_ref)
            if not resolved_base or not os.path.exists(resolved_base):
                warnings.append(f"Tutor '{name}' points to missing base_model '{base_ref}'.")

        adapter_ref = str(cfg.get("adapter_path", "")).strip()
        if adapter_ref:
            resolved_adapter = resolve_path(adapter_ref)
            if not resolved_adapter or not os.path.exists(resolved_adapter):
                warnings.append(f"Tutor '{name}' points to missing adapter_path '{adapter_ref}'.")

        k_ref = str(cfg.get("knowledge_path", "")).strip()
        if k_ref:
            faq_count, faq_err = count_faq_pairs(k_ref)
            if faq_err:
                warnings.append(f"Tutor '{name}' has {faq_err}.")

        tutors[name] = {
            "core_memory_pairs": core_pairs,
            "faq_pairs": faq_count,
            "base_model": os.path.basename(base_ref.replace("\\", "/")) if base_ref else "default",
            "adapter": os.path.basename(adapter_ref.replace("\\", "/")) if adapter_ref else "none",
        }

    return tutors, warnings


def scan_tools() -> Dict[str, str]:
    """Returns {tool_name: pathway_label} for all tools/*/app.py."""
    found: Dict[str, str] = {}
    if not os.path.isdir(TOOLS_DIR):
        return found
    for entry in sorted(os.listdir(TOOLS_DIR)):
        script = os.path.join(TOOLS_DIR, entry, "app.py")
        if os.path.isfile(script):
            if entry.endswith("_LIVE"):
                found[entry] = "LIVE"
            elif entry.endswith("_ANALYSIS"):
                found[entry] = "ANALYSIS"
            else:
                found[entry] = "LAUNCH"
    return found


def scan_knowledge_live() -> Tuple[Dict[str, int], Optional[str]]:
    """Counts indexed documents, active documents, and total chunks in knowledge_LIVE."""
    if not os.path.exists(KNOWLEDGE_LIVE_DB):
        return {"doc_count": 0, "active_doc_count": 0, "chunk_count": 0}, None

    docs: Dict[str, bool] = {}
    chunks = 0
    bad_lines = 0
    try:
        with open(KNOWLEDGE_LIVE_DB, "r", encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                try:
                    rec = json.loads(line)
                    if not isinstance(rec, dict):
                        bad_lines += 1
                        continue
                    chunks += 1
                    d_name = str(rec.get("doc_name", "Unknown"))
                    docs[d_name] = bool(rec.get("is_active", True))
                except json.JSONDecodeError:
                    bad_lines += 1
    except Exception as e:
        return (
            {"doc_count": 0, "active_doc_count": 0, "chunk_count": 0},
            f"Could not read knowledge_LIVE index: {e}",
        )

    active_count = sum(1 for is_act in docs.values() if is_act)
    warn = (
        f"knowledge_LIVE index has {bad_lines} malformed line(s) in knowledge_db.jsonl."
        if bad_lines > 0
        else None
    )
    return (
        {
            "doc_count": len(docs),
            "active_doc_count": active_count,
            "chunk_count": chunks,
        },
        warn,
    )


def collect_snapshot(scan_number: int) -> Dict[str, Any]:
    chat_models = scan_gguf_folder(MODELS_DIR, env_override=ENV_LLM_PATH)
    embed_models = scan_gguf_folder(EMBED_DIR, env_override=ENV_EMBED_PATH)
    adapters = scan_gguf_folder(ADAPTERS_DIR)
    tutors, tutor_warnings = scan_tutors()
    tools = scan_tools()
    klive, klive_warning = scan_knowledge_live()

    warnings: List[str] = []
    if not chat_models:
        warnings.append("No chat .gguf model found in models/.")
    if not embed_models:
        warnings.append("No embedding .gguf model found in models/embedding/ (RAG & FAQs disabled).")
    if klive_warning:
        warnings.append(klive_warning)
    warnings.extend(tutor_warnings)

    cpu_cores = os.cpu_count() or 4
    configured_threads = get_configured_threads(cpu_cores)

    return {
        "scan_number": scan_number,
        "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M"),
        "host": {
            "os": platform.system(),
            "cpu_cores": cpu_cores,
            "threads": configured_threads,
        },
        "chat_models": chat_models,
        "embed_models": embed_models,
        "adapters": adapters,
        "tutors": tutors,
        "tools": tools,
        "knowledge_live": klive,
        "warnings": warnings,
    }


# ==============================================================================
# 3. HISTORY PERSISTENCE & DETERMINISTIC DELTA COMPARISON
# ==============================================================================
def load_history() -> Dict[str, Any]:
    if not os.path.exists(HISTORY_FILE):
        return {"scan_count": 0, "snapshots": []}
    try:
        with open(HISTORY_FILE, "r", encoding="utf-8") as f:
            data = json.load(f)
        if isinstance(data, dict) and isinstance(data.get("snapshots"), list):
            return data
    except Exception:
        pass
    return {"scan_count": 0, "snapshots": []}


def save_history(history: Dict[str, Any]) -> None:
    history["snapshots"] = history["snapshots"][-MAX_HISTORY_SNAPSHOTS:]
    tmp_file = f"{HISTORY_FILE}.tmp"
    try:
        with open(tmp_file, "w", encoding="utf-8") as f:
            json.dump(history, f, indent=2, ensure_ascii=False)
        os.replace(tmp_file, HISTORY_FILE)
    except Exception as e:
        print(f"[WARN] Could not save scan history: {e}", file=sys.stderr)


def compute_changes(prev: Dict[str, Any], curr: Dict[str, Any]) -> List[str]:
    changes: List[str] = []

    # 1. Chat models
    prev_chat = set(prev.get("chat_models", {}).keys())
    curr_chat = set(curr.get("chat_models", {}).keys())
    for m in sorted(curr_chat - prev_chat):
        changes.append(f"[ADDED] Chat model: {m} ({format_size(curr['chat_models'][m])})")
    for m in sorted(prev_chat - curr_chat):
        changes.append(f"[REMOVED] Chat model: {m}")

    # 2. Embedding models
    prev_emb = set(prev.get("embed_models", {}).keys())
    curr_emb = set(curr.get("embed_models", {}).keys())
    if not prev_emb and curr_emb:
        for m in sorted(curr_emb):
            changes.append(f"[RESOLVED] Embedding model installed: {m} (RAG & FAQs enabled)")
    elif prev_emb and not curr_emb:
        for m in sorted(prev_emb):
            changes.append(f"[WARNING] Embedding model removed: {m} (RAG & FAQs now disabled)")
    else:
        for m in sorted(curr_emb - prev_emb):
            changes.append(f"[ADDED] Embedding model: {m}")
        for m in sorted(prev_emb - curr_emb):
            changes.append(f"[REMOVED] Embedding model: {m}")

    # 3. LoRA adapters
    prev_adp = set(prev.get("adapters", {}).keys())
    curr_adp = set(curr.get("adapters", {}).keys())
    for a in sorted(curr_adp - prev_adp):
        changes.append(f"[ADDED] LoRA adapter: {a}")
    for a in sorted(prev_adp - curr_adp):
        changes.append(f"[REMOVED] LoRA adapter: {a}")

    # 4. Tutors
    prev_tutors = prev.get("tutors", {})
    curr_tutors = curr.get("tutors", {})
    for t in sorted(set(curr_tutors.keys()) - set(prev_tutors.keys())):
        info = curr_tutors[t]
        changes.append(
            f"[ADDED] Tutor: {t} (core_memory: {info['core_memory_pairs']} pairs, FAQs: {info['faq_pairs']})"
        )
    for t in sorted(set(prev_tutors.keys()) - set(curr_tutors.keys())):
        changes.append(f"[REMOVED] Tutor: {t}")
    for t in sorted(set(curr_tutors.keys()) & set(prev_tutors.keys())):
        p_info, c_info = prev_tutors[t], curr_tutors[t]
        diffs = []
        if p_info.get("core_memory_pairs") != c_info.get("core_memory_pairs"):
            diffs.append(f"core_memory {p_info.get('core_memory_pairs')} -> {c_info.get('core_memory_pairs')}")
        if p_info.get("faq_pairs") != c_info.get("faq_pairs"):
            diffs.append(f"FAQs {p_info.get('faq_pairs')} -> {c_info.get('faq_pairs')}")
        if p_info.get("base_model") != c_info.get("base_model"):
            diffs.append(f"base_model {p_info.get('base_model')} -> {c_info.get('base_model')}")
        if p_info.get("adapter", "none") != c_info.get("adapter", "none"):
            diffs.append(f"adapter {p_info.get('adapter', 'none')} -> {c_info.get('adapter', 'none')}")
        if diffs:
            changes.append(f"[UPDATED] Tutor '{t}': {', '.join(diffs)}")

    # 5. Knowledge LIVE index
    p_kl = prev.get("knowledge_live", {})
    c_kl = curr.get("knowledge_live", {})
    doc_delta = c_kl.get("doc_count", 0) - p_kl.get("doc_count", 0)
    active_delta = c_kl.get("active_doc_count", 0) - p_kl.get("active_doc_count", 0)
    chunk_delta = c_kl.get("chunk_count", 0) - p_kl.get("chunk_count", 0)
    if doc_delta != 0 or active_delta != 0 or chunk_delta != 0:
        d_sign = "+" if doc_delta > 0 else ""
        a_sign = "+" if active_delta > 0 else ""
        c_sign = "+" if chunk_delta > 0 else ""
        changes.append(
            f"[UPDATED] Knowledge LIVE index: {d_sign}{doc_delta} docs, {a_sign}{active_delta} active, "
            f"{c_sign}{chunk_delta} chunks (now {c_kl.get('doc_count', 0)} docs / "
            f"{c_kl.get('active_doc_count', 0)} active / {c_kl.get('chunk_count', 0)} chunks)"
        )

    # 6. Tools
    prev_tools = set(prev.get("tools", {}).keys())
    curr_tools = set(curr.get("tools", {}).keys())
    for tool in sorted(curr_tools - prev_tools):
        changes.append(f"[ADDED] Tool: {tool} [{curr['tools'][tool]}]")
    for tool in sorted(prev_tools - curr_tools):
        changes.append(f"[REMOVED] Tool: {tool}")

    # 7. Other warnings resolved / newly introduced
    prev_warns = set(prev.get("warnings", []))
    curr_warns = set(curr.get("warnings", []))
    for w in sorted(prev_warns - curr_warns):
        if "embedding" not in w.lower():
            changes.append(f"[RESOLVED] {w}")
    for w in sorted(curr_warns - prev_warns):
        if "embedding" not in w.lower():
            changes.append(f"[NEW WARNING] {w}")

    return changes


# ==============================================================================
# 4. REPORT FORMATTING
# ==============================================================================
def format_report(curr: Dict[str, Any], prev: Optional[Dict[str, Any]]) -> str:
    lines: List[str] = ["=== C.A.T.S. SYSTEM ANALYSIS ==="]

    if prev is None:
        lines.append(f"Scan: #{curr['scan_number']} (Initial Baseline) | Time: {curr['timestamp']}")
    else:
        lines.append(
            f"Scan: #{curr['scan_number']} | Previous: #{prev['scan_number']} ({prev['timestamp']}) "
            f"| Time: {curr['timestamp']}"
        )

    host = curr["host"]
    lines.append(
        f"Host: {host['os']} | CPU Cores: {host['cpu_cores']} | Configured Threads: {host['threads']}"
    )
    lines.append("")

    if prev is not None:
        changes = compute_changes(prev, curr)
        lines.append(f"CHANGES SINCE SCAN #{prev['scan_number']}:")
        if changes:
            for ch in changes:
                lines.append(f"- {ch}")
        else:
            lines.append("- No workspace changes detected since the last scan.")
        lines.append("")

    lines.append("CURRENT STATUS:")

    chat_models = curr["chat_models"]
    if chat_models:
        chat_str = ", ".join(f"{m} ({format_size(sz)})" for m, sz in chat_models.items())
    else:
        chat_str = "MISSING"
    lines.append(f"- Chat Models ({len(chat_models)}): {chat_str}")

    embed_models = curr["embed_models"]
    if embed_models:
        emb_str = ", ".join(f"{m} ({format_size(sz)})" for m, sz in embed_models.items())
    else:
        emb_str = "MISSING (RAG, FAQs, and Knowledge LIVE disabled)"
    lines.append(f"- Embedding Model: {emb_str}")

    adapters = curr["adapters"]
    adp_str = ", ".join(adapters.keys()) if adapters else "None"
    lines.append(f"- LoRA Adapters ({len(adapters)}): {adp_str}")

    tutors = curr["tutors"]
    if tutors:
        tutor_str = ", ".join(
            f"{name} ({info['core_memory_pairs']} core, {info['faq_pairs']} FAQ)"
            for name, info in tutors.items()
        )
    else:
        tutor_str = "None"
    lines.append(f"- Tutors ({len(tutors)}): {tutor_str}")

    kl = curr["knowledge_live"]
    lines.append(
        f"- Knowledge LIVE Index: {kl['doc_count']} docs ({kl['active_doc_count']} active, {kl['chunk_count']} chunks)"
    )

    tools = curr["tools"]
    tool_str = ", ".join(f"{t} [{mode}]" for t, mode in tools.items()) if tools else "None"
    lines.append(f"- Tools ({len(tools)}): {tool_str}")

    lines.append("")
    warnings = curr["warnings"]
    lines.append(f"WARNINGS ({len(warnings)}):")
    if warnings:
        for w in warnings:
            lines.append(f"- [ACTION NEEDED] {w}")
    else:
        lines.append("- All systems healthy.")

    return "\n".join(lines)


def main():
    history = load_history()
    prev_snapshot = history["snapshots"][-1] if history["snapshots"] else None
    next_scan_num = int(history.get("scan_count", len(history["snapshots"]))) + 1

    curr_snapshot = collect_snapshot(next_scan_num)

    history["scan_count"] = next_scan_num
    history["snapshots"].append(curr_snapshot)
    save_history(history)

    print(format_report(curr_snapshot, prev_snapshot))


if __name__ == "__main__":
    main()
