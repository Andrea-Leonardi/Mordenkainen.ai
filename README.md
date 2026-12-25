# Mordenkainen.ai

A local-first campaign assistant for D&D tables. Run it on a Windows PC, open it from a phone or tablet, and use one shared view of the campaign. Ollama runs the language model on your machine, while SQLite stores the search index and live character sheets.

## What you can do

- **Multi-campaign & Player / Master separation.** Create multiple campaigns, each with its own Player PIN and Master PIN, character sheets, house rules, and custom documents. Base rulebooks remain shared across campaigns.
- **Per-session campaign notes (spoiler-free).** Players and the DM can edit session-by-session journal entries directly from the web UI; saved notes are indexed immediately so the assistant remembers campaign history without spoilers.
- **Master Console & strict anti-spoiler isolation.** Upload `.md`, `.txt`, or `.pdf` files into `public/` (shared) or `dm/` (Master-only). Secret DM files are filtered at the SQL/tool layer so players and the player assistant can never access them. The Master also views all party sheets in read-only mode.
- **Ask campaign questions.** Search your own PDFs, session notes, and house rules with local agentic tools (`search_manuals`, `read_page_text`, `inspect_page_image`) and automatic PDF-page vision for tables when OCR rows are misaligned.
- **Manage character sheets.** Create a sheet, edit fields directly, ask questions about your character, trigger a one-click **Long rest**, or update HP/damage/healing/spell slots/hit dice/inventory in natural language with conversational explanations before saving. Open sheets refresh as other players update them.
- **IT / EN interface & live model switcher.** Switch between Italian and English instantly, resize the sidebar, and switch live between local Ollama models and remote Colab GPUs without restarting the server.
- **Use a familiar sheet layout.** Supply a compatible blank, three-page D&D 5e (2014) character sheet PDF to render live values on its artwork. The built-in form works immediately without a template.

## Quick start

Install [Miniforge](https://github.com/conda-forge/miniforge) or another Conda distribution and [Ollama](https://ollama.com/download). In PowerShell, from the repository root:

```powershell
conda env create -f environment.yml
conda activate mordenkainen-ai
Copy-Item .env.example .env
ollama pull qwen3.5:9b
python app.py
```

Open [http://127.0.0.1:8765](http://127.0.0.1:8765) and enter the access code shown in the server console. Add a character from the sidebar and try **“Set my armor class to 14”** in its chat. Review and confirm the proposed change.

For a shared session on a trusted LAN, run `python app.py --host 0.0.0.0` and open `http://<host-ip>:8765` from devices on the same network. Set `DND_ACCESS_CODE` in `.env` to choose a stable code. This version uses shared access with edit rights. Keep it on your private network.

## Add your own documents

| Local path | What goes there |
| --- | --- |
| `documents/manuals/` | Shared base PDF rulebooks across all campaigns. |
| `documents/campaigns/<slug>/public/` | Campaign-specific public documents (`.md`, `.txt`, `.pdf`) visible to players and the Master. |
| `documents/campaigns/<slug>/dm/` | Secret Master-only documents (`.md`, `.txt`, `.pdf`), strictly hidden from players and player AI queries. |
| `documents/campaigns/<slug>/ocr/` | Optional PaddleOCR checkpoints for scanned campaign PDFs (`python ocr.py --campaign <slug>`). |
| `documents/templates/character-sheet.pdf` | Optional blank, three-page D&D 5e (2014) template matching the implemented coordinate map. |
| `documents/ocr/` | Generated per-page OCR checkpoints for shared base manuals. |

Add only files you are authorized to use. The repository ships with empty document folders and contains no manuals, character PDFs, campaign database, or credentials.

The app can manage sheets before you add manuals. To enable PDF search, install the optional OCR dependencies and run:

```powershell
python -m pip install -r requirements-ocr.txt
python ocr.py
python app.py --index
```

The first OCR run downloads PaddleOCR models. Set `OCR_LANGUAGE` in `.env` to match your manuals. OCR runs locally, detects page layout and tables, and can resume from saved checkpoints. To try one page first, use `python ocr.py --manual "Example Handbook" --page 10`, where the manual argument is the PDF filename without its extension. If you replace a PDF or change OCR language, clear its corresponding checkpoint folder before rerunning OCR. Rebuilding the index preserves character sheets and extracts complete spell entries where the OCR identifies an entry boundary. Inspect the PDF when a scan makes a modifier or dice expression ambiguous.

## Configuration

| Variable | Default | Purpose |
| --- | --- | --- |
| `DND_ACCESS_CODE` | Generated at startup | Initial Player PIN for the default campaign (each campaign stores its own Player and Master PINs). |
| `DND_DM_CODE` | Generated at startup | Initial Master PIN for the default campaign. |
| `DND_MODEL` | `qwen3.5:9b` | Model available on your Ollama server. |
| `DND_CONTEXT` | `8192` | Maximum context configured for inference. |
| `DND_THINK` | `low` | Reasoning effort (`off`, `low`, `medium`, `high`, `on`). |
| `OLLAMA_URL` | `http://127.0.0.1:11434` | Ollama server URL (also accepts `DND_OLLAMA_URL` or `--ollama-url`). |
| `OLLAMA_API_KEY` | Empty | Optional bearer token for an authenticated Ollama-compatible endpoint. |
| `OCR_LANGUAGE` | `en` | PaddleOCR recognition language. |

You can also override connection settings per session via CLI flags:

```powershell
python app.py --host 0.0.0.0 --ollama-url https://xxxx.trycloudflare.com --model qwen4:35b-a3b-q4_K_M --context 16384 --think low
```

## Optional: run larger models on Google Colab

To run larger multimodal models (such as `qwen4:35b-a3b-q4_K_M`, `qwen3.5:27b`, or `gemma4:26b`) on a 24 GB Colab GPU while keeping your campaign database, manuals, and LAN web app on your PC:

1. Upload `colab_ollama.ipynb` to Google Colab and choose **Runtime → Change runtime type → L4 GPU**.
2. Pick a model and click **Runtime → Run all**.
3. Copy the printed `python app.py --host 0.0.0.0 --ollama-url ...` command into your terminal.
4. When your session ends, click **Runtime → Disconnect and delete runtime** on Colab.

The default setup keeps inference and campaign data local. A remote `OLLAMA_URL` sends prompts and relevant campaign excerpts to that endpoint. Back up `campaign.sqlite3` and your document folder before moving the campaign to another machine.

## How it works

The browser talks to a Python server. The server retrieves PDF passages using SQLite FTS5, combines them with relevant character data and house rules, and sends that context to Ollama. Sheet edits use structured final field values, which the server validates and previews before saving. Concurrent changes to the same sheet require a fresh proposal.

Mordenkainen.ai is an independent fan project and is not affiliated with Wizards of the Coast.
