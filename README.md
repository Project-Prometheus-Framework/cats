# C.A.T.S. (Character AI Tutor System)

**C.A.T.S.** is the local, interactive AI tutor harness under the **Project Prometheus Framework**. It runs quantized GGUF models 100% offline on consumer CPUs via `llama.cpp`, combining curated tutor personas, bounded context-window memory with selective History RAG, shareable `.cats.json` tutor cartridges, and plug-in tools.

Instead of chatting with a raw model, C.A.T.S. loads a structured tutor profile—uniting a base GGUF model, optional LoRA adapter, pinned `<core_memory>`, optional domain FAQ knowledge, and a local web workspace (`http://127.0.0.1:8000/`) with live memory telemetry.

---

## Architecture & Execution Modes

C.A.T.S. pairs a **bounded CPU memory engine** with a **tri-path tool execution contract**:

1. **Bounded Context & Selective Gatekeeper (`CTX` vs. `HST`):** Every session runs inside a 4,096-token window (`N_CTX = 4096`). When active chat crosses 3,000 tokens, older user/assistant turns are evicted from active Context (`CTX`) into History (`HST`) down to ~1,500 tokens while the system prompt and `<core_memory>` remain pinned. On each turn, dual question-and-answer embeddings (`EMBED_N_CTX = 512`) compare active `CTX` against archived turns and Batch-0 FAQ pairs in `HST` (with recency weighting), injecting `<retrieved_history>` only when `HST` outscores `CTX`.
2. **Tri-Path Tool Execution (`[EXECUTE_TOOL: <name>]`):** Tutors trigger plug-in tools under `tools/<name>/app.py` using a case-sensitive suffix contract:
   * **Launch Mode (default, e.g., `character_builder`):** Launches a standalone local tool subprocess, waits for exit, reloads `characters/characters.json`, and returns control to chat.
   * **Analysis Mode (`*_ANALYSIS`, e.g., `system_ANALYSIS`):** Runs a diagnostic script, captures its `stdout` (safely bounded to 1,200 tokens), injects the report into context, and streams a plain-text interpretation.
   * **Live Mode (`*_LIVE`, e.g., `knowledge_LIVE`):** Launches an interactive local tool that shares the active LLM, embedding engine, and session history over C.A.T.S.'s localhost REST bridges.

### Built-In Tools (`tools/`)

| Tool | Pathway | Function |
| :--- | :--- | :--- |
| `character_builder` | Launch | Visual studio (`127.0.0.1:8001`) for creating, editing, deleting, exporting, and importing `.cats.json` tutor cartridges with folder rescanning, FAQ validation, and import preflight checks. |
| `system_ANALYSIS` | Analysis | Workspace diagnostic scanner that inspects models, tutors, tools, and Knowledge LIVE indexes, reporting current status, warnings, and changes since the previous scan. |
| `knowledge_LIVE` | Live | Interactive document study and 3-way RAG workspace (`127.0.0.1:5050`) for indexing `.pdf`, `.docx`, `.txt`, `.md`, `.csv`, and `.json` files and querying them alongside active tutor memory. |

---

## Repository Structure

```text
cats/
├── .gitignore
├── LICENSE
├── NOTICE
├── TRADEMARKS.md
├── README.md
├── requirements.txt
├── app.py
├── index.html
├── characters/
│   └── dogs_tutor.cats.json       # Sample shareable cartridge (D.O.G.S. Tutor + 21 FAQs)
└── tools/
    ├── character_builder/
    │   ├── app.py
    │   └── index.html
    ├── system_ANALYSIS/
    │   └── app.py
    └── knowledge_LIVE/
        ├── app.py
        └── index.html
```

**Auto-created on first run:** You do not need to create the model or database directories manually. When `python app.py` starts, C.A.T.S. automatically creates:
* `models/`, `models/embedding/`, and `models/adapters/` (gitignored) for local `.gguf` weights
* `characters/characters.json` pre-populated with the built-in starter **Cats Tutor**
* Runtime sidecar caches and tool state (`*.vec_cache.json`, `tools/system_ANALYSIS/scan_history.json`, and `tools/knowledge_LIVE/documents/`, `knowledge_db.jsonl`, `knowledge_vectors.npy`) as needed

---

## Installation

### 1. Create an Environment (Python 3.11+ recommended)

```bash
git clone [https://github.com/Project-Prometheus-Framework/cats.git](https://github.com/Project-Prometheus-Framework/cats.git)
cd cats

# Using Conda:
conda create -n cats-core python=3.11 -y
conda activate cats-core

# Or using venv:
# python -m venv .venv
# source .venv/bin/activate   # Windows: .venv\Scripts\activate
```

### 2. Install Dependencies

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

> **No C++ compiler on Windows:** If `llama-cpp-python` tries to build from source, install a pre-built CPU wheel first and then re-run `requirements.txt`:
> ```bash
> pip install llama-cpp-python --prefer-binary --extra-index-url [https://abetlen.github.io/llama-cpp-python/whl/cpu](https://abetlen.github.io/llama-cpp-python/whl/cpu)
> pip install -r requirements.txt
> ```

### 3. Place Local GGUF Models

Model weights are **not** bundled with this repository. Run `python app.py` once to auto-generate the `models/` folders (or create them manually), then place your local quantized `.gguf` files in:

* **Chat LLM (`models/`):** Drop one or more instruction-tuned `.gguf` models (e.g., `gemma-4-E2B-it-Q4_K_M.gguf` or `gemma-4-E4B-it-Q4_K_M.gguf`). If a tutor leaves `base_model` empty, C.A.T.S. automatically loads the first `.gguf` found in `models/`.
* **Embedding Model (`models/embedding/`):** Drop one embedding `.gguf` model (e.g., `bge-m3-Q4_K_M.gguf` or `multilingual-e5-small`). Required for History RAG, imported FAQs, and `knowledge_LIVE`.
* **LoRA Adapters (`models/adapters/`, optional):** Drop compatible `.gguf` LoRA adapters and assign them per tutor in Character Builder.

---

## Windows Troubleshooting (`llama-cpp-python` DLL Error)

If importing `llama_cpp` fails on Windows (seen up through `llama-cpp-python` `0.3.38`, upstream Issue `#1993`) with:

```text
RuntimeError: Failed to load shared library '...\llama_cpp\lib\llama.dll': Could not find module '...' (or one of its dependencies).
```

Open:

```text
<your-env>\Lib\site-packages\llama_cpp\_ctypes_extensions.py
```

Inside `load_shared_library`, comment out the `winmode` line:

```python
if sys.platform == "win32":
    # cdll_args["winmode"] = ctypes.RTLD_GLOBAL
```

Verify the fix with:

```bash
python -c "import llama_cpp; print(llama_cpp.__version__)"
```

If the error still persists after commenting out that line, verify that the **Microsoft Visual C++ Redistributable 2015–2022 (x64)** is installed and that you did not install a CUDA wheel on a CPU-only machine.

---

## Configuration

C.A.T.S. auto-discovers models from `models/` and `models/embedding/` by default, or you can override runtime settings via environment variables:

| Environment Variable | Default | Purpose |
| :--- | :--- | :--- |
| `CATS_LLM_PATH` | First `.gguf` in `models/` | Explicit path to the fallback chat LLM `.gguf` |
| `CATS_EMBED_PATH` | First `.gguf` in `models/embedding/` | Explicit path to the embedding `.gguf` |
| `CATS_THREADS` | Half of logical CPU cores | CPU thread count for LLM and embedding inference |
| `CATS_BUILDER_PORT` | `8001` | Local port for `character_builder` |
| `CATS_KLIVE_PORT` | `5050` | Local port for `knowledge_LIVE` |

Core memory constants in `app.py`: `N_CTX = 4096`, `EVICT_TRIGGER_TOKENS = 3000`, `EVICT_TARGET_TOKENS = 1500`, and `EMBED_N_CTX = 512`.

---

## Usage

### Launch the Web Workspace

```bash
python app.py
```

C.A.T.S. starts on `http://127.0.0.1:8000/` and automatically opens your default browser.

* **Tutoring Tab:** Chat with the active tutor (starts with the auto-created **Cats Tutor** on first launch). Use the top-right power button to gracefully release local models and shut down the server.
* **Monitoring Tab:** Switch tutor profiles, monitor the 4,096-token gauge (with an orange marker at the 3,000-token eviction threshold), inspect live `CTX` vs. `HST` gatekeeper scores, toggle History RAG on or off, and view the active Context and History stacks in real time.

### Launching Tools from Chat

Ask your tutor in plain language whenever you are ready to launch a tool:

* `"Open the character builder."` -> launches `character_builder`
* `"Run a system analysis scan."` -> executes `system_ANALYSIS` and streams an interpretation
* `"Open knowledge LIVE."` -> launches `knowledge_LIVE`

### Sharing & Importing Tutors with `.cats.json` Cartridges

C.A.T.S. supports portable single-file tutor cartridges (`.cats.json`) that bundle a tutor's configuration, system prompt, `<core_memory>`, and optional `domain_knowledge` FAQ pairs. A ready-to-import sample cartridge for **Dogs Tutor** is included at `characters/dogs_tutor.cats.json`:

1. Ask **Cats Tutor** to **open the character builder**.
2. Click **Import .cats.json** and select `characters/dogs_tutor.cats.json` (or any shared `.cats.json` file).
3. Review the preflight check to map the tutor to your local GGUF model and click **Unpack & Import Tutor**—bundled FAQs are unpacked into `characters/` and the tutor is saved to `characters/characters.json`.
4. Click **Return to Chat (Shutdown)** and switch to **Dogs Tutor** in the **Monitoring** tab.
5. To share your own tutor, click **Export .cats.json** in Character Builder.

### Live Tool REST Bridges (`127.0.0.1:8000`)

Tools running in Live Mode (`*_LIVE`) share the running C.A.T.S. engines through localhost-only endpoints:

| Endpoint | Method | Purpose |
| :--- | :--- | :--- |
| `/api/session/state` | `GET` | Returns the active tutor name, messages, token count, `vector_pool`, and `rag_db`. |
| `/api/embeddings` | `POST` | Computes embeddings (`{"text": "..."}` or `{"texts": [...]}`) using the loaded embedding model. |
| `/api/tool/rag_chat` | `POST` | Streams an SSE tutor reply (`{"text": "...", "rag_context": "..."}`) and syncs the turn back into C.A.T.S. telemetry and eviction. |
| `/api/shutdown` | `POST` | Gracefully closes WebSockets, unloads models, and stops the server. |

---

## Adding Custom Tools

1. Create a folder under `tools/` whose name reflects its execution pathway:
   * `tools/<name>/app.py` for **Launch Mode** (standalone GUI/CLI tool)
   * `tools/<name>_ANALYSIS/app.py` for **Analysis Mode** (prints a diagnostic report to `stdout` for the tutor to interpret)
   * `tools/<name>_LIVE/app.py` for **Live Mode** (interactive tool calling C.A.T.S.'s localhost REST bridges)
2. In Character Builder (or `characters/characters.json`), add `[EXECUTE_TOOL: <tool_folder_name>]` to the tutor's `TOOL EXECUTION RULES` and include one example Q&A pair in `<core_memory>`.

---

## Known Limitations

* **CPU-only execution by design:** `app.py` disables Vulkan/OneAPI GPU offloading (`n_gpu_layers=0`) to guarantee predictable, zero-VRAM operation across consumer laptops.
* **Missing embedding model:** Standard chat works without an embedding model, but History RAG, imported FAQ knowledge, and `knowledge_LIVE` remain disabled until one `.gguf` embedder is placed in `models/embedding/`.
* **Token budgets:** Active conversation is bounded to 4,096 tokens (`3,000 -> ~1,500` eviction), and individual embedded questions/answers are clamped within the 512-token embedding window.
* **Embedding model changes in `knowledge_LIVE`:** If you switch to an embedding model with a different vector dimension, delete and re-index existing documents in `knowledge_LIVE`.
* **Privacy hygiene:** `characters/characters.json`, linked FAQ `.json` files, `*.vec_cache.json` caches, `tools/system_ANALYSIS/scan_history.json`, and `tools/knowledge_LIVE/` indexed files store local tutor data and documents—review or clear personal data before sharing a workspace.

---

## License & Brand Notice

- **Code & Documentation:** Licensed under the [Apache License 2.0](LICENSE).
- **Attribution:** See [NOTICE](NOTICE) for required redistribution notices.
- **Names & Logos:** *Project Prometheus Framework*, *C.A.T.S.*, *D.O.G.S.*, and all official logos are reserved by FJ and are not covered by the Apache-2.0 grant. See [TRADEMARKS.md](TRADEMARKS.md) for usage guidelines.
