<p align="center">
  <img src="brand.png" alt="Mordenkainen.ai logo" width="96" height="96">
</p>

<h1 align="center">Mordenkainen.ai</h1>

<p align="center">
  <strong>Local-first, spoiler-safe AI campaign assistant &amp; interactive character sheet manager for D&amp;D 5e tables.</strong>
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.11+-3776AB?logo=python&logoColor=white" alt="Python 3.11+">
  <img src="https://img.shields.io/badge/LLM-Ollama%20(Local%20%7C%20Colab)-000000?logo=ollama&logoColor=white" alt="Ollama">
  <img src="https://img.shields.io/badge/Search-SQLite%20FTS5%20%2B%20PDF%20Vision-003B57?logo=sqlite&logoColor=white" alt="SQLite FTS5">
  <img src="https://img.shields.io/badge/UI-IT%20%7C%20EN%20·%20Mobile%20%26%20Desktop-EFC783" alt="IT / EN Mobile & Desktop">
</p>

---

Run **Mordenkainen.ai** on your PC and open it from every phone, tablet, or laptop at the table over your local network. It combines **SQLite FTS5** retrieval, **multimodal PDF page vision** for tricky rulebook tables, **per-campaign anti-spoiler isolation** between Players and the Dungeon Master, and **live-synced interactive D&D 5e character sheets**—with zero cloud lock-in and zero external web scraping.

## Key Features

### Multi-Campaign & Player / Master Isolation
- **Multiple campaigns** in a single installation, each with its own **Player PIN** and **Master PIN**, party roster, house rules, session journal, and custom documents.
- **Strict server-side anti-spoiler boundary**: base rulebooks (`manuals/`) are shared across campaigns, while campaign files are split into `public/` (shared) and `dm/` (Master-only). Secret DM documents are filtered at the SQL query and tool path-resolution level—neither players nor the player-facing AI can see or cite them.
- **Read-only Master overview**: the Dungeon Master can inspect every party character sheet (HP, AC, passive perception, spell slots, full sheet pages) without risking accidental edits.

### Spoiler-Free Campaign Notes & Instant Search
- **Per-session campaign journal** editable directly from the browser (Markdown/plain text with optimistic version locking).
- **Instant FTS5 re-indexing**: saved session notes are immediately searchable by the AI so players can ask *"Who was the baker murdered in Vallaki?"* without any risk of campaign module spoilers.
- **Instant client-side search bar**: filter sessions live by title, number, date, or keywords (accent-insensitive multi-word search) with highlighted excerpt previews directly on collapsed cards.

### Interactive Character Sheets (Keyboard + AI)
- **Live-rendered 3-page D&D 5e (2014) PDF sheet**: supply a blank 3-page character sheet template (`documents/templates/character-sheet.pdf`) to render crisp, auto-fitted pages (*Character*, *Background*, *Spells*), supporting both English and Italian ability/skill names.
- **Direct keyboard editing on the sheet**: click **Edit on sheet** to type directly into every box across all three pages—ability scores with live-computed modifiers and saving throws, clickable proficiency dots, death save toggles, coins, equipment, attacks, spell slots, spell lists, and prepared/ritual markers—then save with **Save changes** or `Ctrl+S`.
- **Natural-language sheet assistant**: ask questions about your sheet, click **Long rest**, or describe gameplay events (*"I took 12 damage"*, *"I used a level-2 spell slot"*, *"I spent a hit die and rolled 5"*, *"I bought 20 arrows for 1 gp"*). The server computes D&D 5e rules deterministically, explains the math conversationally, and previews changes before saving.
- **Immediate AI sync**: every manual or chat edit is persisted straight into SQLite JSON and reflected immediately in both sheet chat and campaign chat.

### Grounded RAG, Local Tools & PDF Vision
- **Zero-internet local agentic tools**: the assistant can autonomously call `search_manuals`, `read_page_text`, and `inspect_page_image` across base manuals, session notes, and permitted campaign documents.
- **Automatic PDF-page vision for tables**: OCR frequently misaligns multi-column equipment/weapon price tables. When a table hit is detected, the server automatically attaches a high-resolution JPEG render of the original PDF page so multimodal models read rows and columns directly from the page artwork.
- **Clean citations & math formatting**: answers cite exact sources and PDF page numbers (`[1]`, `[2]`, …) with clickable source previews and stripped LaTeX noise.

### Mobile-First UX & Live Multi-Device Sync
- **Clean top bar & Notion-style hamburger drawer**: centered logo, full-width sheets and chat, and clear visual hierarchy with collapsible toggles (*Mode*, *Chatbot*, *Notes*, *Master console*, *Character sheets*, and Master-only *AI model*).
- **Mobile bottom quick bar** (`≤ 768px`): one-thumb switching between *Chatbot*, *Notes*, *Sheet* (remembers your last opened character), and *Menu*.
- **Live multi-device sync**: edits made on a PC or phone propagate automatically to other open devices every 2 seconds (and instantly on tab focus/wake) without overwriting in-progress local edits.
- **Bilingual UI (`IT | EN`)**: instant Italian/English switching inside the menu.
- **Master-only AI Model Switcher**: switch live between local Ollama models and a remote GPU (e.g., Google Colab) without restarting the server, with configurable context window and thinking level.

---

## Architecture

```mermaid
flowchart LR
    B["Browser (PC / Phone / Tablet)"] <-->|"HTTP + Bearer HMAC Session"| S["app.py (Python HTTP Server)"]
    S <-->|"FTS5 + JSON Sheets + Sessions"| DB[("campaign.sqlite3")]
    S <-->|"PDF Pages & Vision Renders"| DOCS["documents/ (manuals + campaigns)"]
    S <-->|"Chat, Tools & Vision API"| OLLAMA["Ollama (Local or Colab GPU)"]
```

---

## Quick Start

### Prerequisites
- [Miniforge](https://github.com/conda-forge/miniforge) (or Conda) with Python 3.11+
- [Ollama](https://ollama.com/download) installed locally (or a remote Ollama endpoint via Colab)

### Install & Run

In PowerShell from the repository root:

```powershell
conda env create -f environment.yml
conda activate mordenkainen-ai
Copy-Item .env.example .env
ollama pull qwen3.5:9b
python app.py
```

Open [http://127.0.0.1:8765](http://127.0.0.1:8765) and sign in with the **Player PIN** or **Master PIN** printed in the server console.

### Playing on Phone / Tablet over LAN

Start the server bound to all interfaces:

```powershell
python app.py --host 0.0.0.0
```

Find your PC's local IPv4 address (`ipconfig`) and open `http://<your-pc-ip>:8765/` on phones/tablets connected to the same Wi-Fi network.

> [!NOTE]
> Use `http://` (not `https://`), ensure Windows Firewall allows your Conda `python.exe` on Private networks, and on iOS make sure *Local Network* access is enabled for your browser. Keep the app on a trusted private network.

---

## Adding Rulebooks, Templates & Campaign Files

The repository ships with empty document folders and ignores all personal files (`*.sqlite3`, `.env`, `documents/**`) via `.gitignore`. Add only files you are authorized to use.

| Local Path | Purpose |
| --- | --- |
| `documents/manuals/` | Shared base D&D PDF rulebooks available across all campaigns. |
| `documents/ocr/` | Generated per-page PaddleOCR checkpoints for shared base manuals. |
| `documents/templates/character-sheet.pdf` | Optional blank 3-page D&D 5e (2014) character sheet PDF used for live rendering & interactive editing. |
| `documents/campaigns/<slug>/public/` | Campaign-specific public documents (`.md`, `.txt`, `.pdf`) visible to Players and Master (also uploadable from Master Console). |
| `documents/campaigns/<slug>/dm/` | Secret Master-only documents (`.md`, `.txt`, `.pdf`), strictly hidden from Players and player AI queries. |
| `documents/campaigns/<slug>/ocr/` | Optional PaddleOCR checkpoints for scanned campaign PDFs (`python ocr.py --campaign <slug>`). |

### Indexing PDF Manuals (Optional OCR)

You can manage campaigns, notes, and character sheets immediately without manuals. To index PDF rulebooks for RAG search:

```powershell
python -m pip install -r requirements-ocr.txt
python ocr.py
python app.py --index
```

- Set `OCR_LANGUAGE` in `.env` (e.g., `it` for Italian manuals, `en` for English).
- OCR runs locally, detects page layout and HTML tables, and resumes cleanly from checkpoints.
- Test a single page first with `python ocr.py --manual "ManualName" --page 10`.
- For scanned campaign PDFs, run `python ocr.py --campaign <slug>` and click **Re-index documents** in the Master Console. (Text-selectable campaign PDFs uploaded via the Master Console are indexed automatically with PyMuPDF without requiring OCR.)

---

## Optional: Run Larger Models on Google Colab (24 GB GPU)

If your local GPU is limited (e.g., 8 GB VRAM) and you want to run larger multimodal models such as `qwen4:35b-a3b-q4_K_M`, `qwen3.5:27b`, or `gemma4:26b` while keeping your database, PDFs, and LAN web app on your PC:

1. Upload [`colab_ollama.ipynb`](colab_ollama.ipynb) to Google Colab and select **Runtime → Change runtime type → L4 GPU** (or T4/A100).
2. Choose a model and run all cells—Colab starts Ollama and opens a temporary Cloudflare tunnel (`https://xxxx.trycloudflare.com`).
3. Either start `app.py` with the printed command:
   ```powershell
   python app.py --host 0.0.0.0 --ollama-url https://xxxx.trycloudflare.com --model qwen4:35b-a3b-q4_K_M --context 16384 --think low
   ```
   **Or** sign in as **Master**, open **AI model** in the menu, switch to **Colab / Remote**, paste the tunnel URL, pick your model, and click **Apply model** live without restarting.
4. When your session finishes, click **Runtime → Disconnect and delete runtime** on Colab to stop compute usage.

---

## Configuration

### Environment Variables (`.env`)

| Variable | Default | Description |
| --- | --- | --- |
| `DND_ACCESS_CODE` | Generated on first run | Initial Player PIN for the default campaign. |
| `DND_DM_CODE` | Generated on first run | Initial Master PIN for the default campaign. |
| `DND_MODEL` | `qwen3.5:9b` | Default Ollama model name. |
| `DND_CONTEXT` | `8192` | Context window (`num_ctx`) sent to Ollama. |
| `DND_THINK` | `low` | Reasoning level (`off`, `low`, `medium`, `high`, `on`). |
| `OLLAMA_URL` | `http://127.0.0.1:11434` | Ollama server URL (also accepts `DND_OLLAMA_URL`). |
| `OLLAMA_API_KEY` | *(empty)* | Optional bearer token for authenticated Ollama endpoints. |
| `OCR_LANGUAGE` | `en` | PaddleOCR language code (e.g., `en`, `it`). |

### CLI Flags (`app.py`)

| Flag | Description |
| --- | --- |
| `--host <addr>` | Bind address (default `127.0.0.1`; use `0.0.0.0` for LAN access). |
| `--port <port>` | HTTP port (default `8765`). |
| `--index` | Build/rebuild the SQLite FTS5 manual and spell index from OCR checkpoints and exit. |
| `--ollama-url <url>` | Override Ollama endpoint URL for this run. |
| `--model <name>` | Override active model name for this run. |
| `--context <int>` | Override `num_ctx` context length. |
| `--think <level>` | Override thinking level (`off`, `low`, `medium`, `high`, `on`). |

---

## Project Structure

```text
Mordenkainen.ai/
├── app.py                  # HTTP server, auth/RBAC, SQLite FTS5 RAG, agentic tools, sheet engine
├── index.html              # Single-file SPA (mobile/desktop UI, interactive sheet overlay, IT/EN)
├── character_fields.py     # Canonical D&D 5e sheet field schema & defaults
├── sheet_renderer.py       # PyMuPDF 3-page sheet & blank template renderer
├── spell_index.py          # Structured spell extractor & normalizer for rulebook OCR
├── ocr.py                  # Local PaddleOCR pipeline for manuals and campaign PDFs
├── settings.py             # Minimal .env loader
├── colab_ollama.ipynb      # Google Colab notebook for running Ollama + Cloudflare tunnel
├── brand.png               # App icon & header logo
├── environment.yml         # Conda environment definition
├── requirements-ocr.txt    # Optional PaddleOCR dependencies
└── .env.example            # Example environment configuration
```

---

## Privacy & Disclaimer

- By default, all inference, search indexing, PDFs, notes, and character sheets stay **100% local** on your machine. When using a remote `OLLAMA_URL` (such as Colab), only prompts and retrieved excerpts needed to answer the query are sent to that endpoint.
- Back up `campaign.sqlite3` and your `documents/` directory before moving your setup to another machine.
- *Mordenkainen.ai is an independent fan project and is not affiliated with or endorsed by Wizards of the Coast.*
