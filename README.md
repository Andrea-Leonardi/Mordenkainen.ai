# Mordenkainen.ai

A local-first campaign assistant for D&D tables. Run it on a Windows PC, open it from a phone or tablet, and use one shared view of the campaign. Ollama runs the language model on your machine, while SQLite stores the search index and live character sheets.

## What you can do

- **Ask campaign questions.** Search your own PDFs, consult house rules and character sheets, and inspect the retrieved passages with their PDF page numbers.
- **Manage character sheets.** Create a sheet, edit its fields directly, or ask the local model to change it in natural language. The app shows the proposed differences before saving. Open sheets refresh as other players update them.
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
| `documents/manuals/` | The campaign’s PDF manuals, using the editions and rulebooks your table has chosen. |
| `documents/house_rules.md` | House rules and GM rulings. Applicable house rules take priority. |
| `documents/templates/character-sheet.pdf` | Optional blank, three-page D&D 5e (2014) template matching the implemented coordinate map. |
| `documents/ocr/` | Generated per-page OCR checkpoints. |

Add only files you are authorized to use. The repository ships with empty document folders and contains no manuals, character PDFs, campaign database, or credentials.

The app can manage sheets before you add manuals. To enable PDF search, install the optional OCR dependencies and run:

```powershell
python -m pip install -r requirements-ocr.txt
python ocr.py
python app.py --index
```

The first OCR run downloads PaddleOCR models. Set `OCR_LANGUAGE` in `.env` to match your manuals. OCR runs locally, detects page layout and tables, and can resume from saved checkpoints. To try one page first, use `python ocr.py --manual "Example Handbook" --page 10`, where the manual argument is the PDF filename without its extension. If you replace a PDF or change OCR language, clear its corresponding checkpoint folder before rerunning OCR. Rebuilding the index preserves character sheets. Inspect the PDF when a scan makes a modifier or dice expression ambiguous.

## Voice messages

Install the optional transcription dependency inside the Conda environment:

```powershell
python -m pip install -r requirements-voice.txt
```

The microphone records on localhost or HTTPS after the browser grants access.
On plain HTTP over Wi-Fi, the same button opens an audio-file picker. The server
transcribes audio locally with Faster Whisper and places the text in the composer
for review. The first transcription downloads the multilingual `base` model.
Use `WHISPER_MODEL` in `.env` to select a different local model.

## Configuration

| Variable | Default | Purpose |
| --- | --- | --- |
| `DND_ACCESS_CODE` | Generated at startup | Shared web-app access code. |
| `DND_MODEL` | `qwen3.5:9b` | Model available on your Ollama server. |
| `DND_CONTEXT` | `8192` | Maximum context configured for inference. |
| `OLLAMA_URL` | `http://127.0.0.1:11434` | Ollama server URL. |
| `OLLAMA_API_KEY` | Empty | Optional bearer token for an authenticated Ollama-compatible endpoint. |
| `OCR_LANGUAGE` | `en` | PaddleOCR recognition language. |

The default setup keeps inference and campaign data local. A remote `OLLAMA_URL` sends prompts and relevant campaign excerpts to that endpoint. Back up `campaign.sqlite3` and your document folder before moving the campaign to another machine.

## How it works

The browser talks to a Python server. The server retrieves PDF passages using SQLite FTS5, combines them with relevant character data and house rules, and sends that context to Ollama. Sheet edits use structured final field values, which the server validates and previews before saving. Concurrent changes to the same sheet require a fresh proposal.

Mordenkainen.ai is an independent fan project and is not affiliated with Wizards of the Coast.
