"""Four-stage local RAG engine for Mordenkainen.ai:
1. Section-aware Parent-Document chunking (OCR blocks, PDF layout fonts, Markdown)
2. Contextual Retrieval headers ([Source · Section])
3. Hybrid Search (SQLite FTS5 BM25 + ONNX multilingual dense embeddings + RRF)
4. Cross-Encoder Reranking (ONNX multilingual cross-encoder)
"""

import hashlib
import html
import os
import re
import threading
import time
from pathlib import Path

import numpy as np

os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")

EMBED_REPO = os.environ.get("DND_EMBED_REPO", "Xenova/multilingual-e5-small")
EMBED_ONNX_FILE = os.environ.get("DND_EMBED_ONNX", "onnx/model_int8.onnx")
RERANK_REPO = os.environ.get("DND_RERANK_REPO", "jinaai/jina-reranker-v2-base-multilingual")
RERANK_ONNX_FILE = os.environ.get("DND_RERANK_ONNX", "onnx/model_int8.onnx")
EMBED_DIM = 384

_MODEL_CACHE_DIR = Path(os.environ.get("DND_RAG_CACHE", "")) if os.environ.get("DND_RAG_CACHE") else None

RAG_SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS rag_parents (
    id INTEGER PRIMARY KEY,
    scope TEXT NOT NULL,
    campaign_id INTEGER NOT NULL DEFAULT 0,
    visibility TEXT NOT NULL,
    source TEXT NOT NULL,
    page INTEGER NOT NULL DEFAULT 0,
    end_page INTEGER NOT NULL DEFAULT 0,
    section TEXT NOT NULL DEFAULT '',
    body TEXT NOT NULL,
    has_table INTEGER NOT NULL DEFAULT 0
);
CREATE INDEX IF NOT EXISTS idx_rag_parents_lookup
    ON rag_parents(scope, campaign_id, visibility, source, page);

CREATE TABLE IF NOT EXISTS rag_chunks (
    id INTEGER PRIMARY KEY,
    parent_id INTEGER NOT NULL,
    scope TEXT NOT NULL,
    campaign_id INTEGER NOT NULL DEFAULT 0,
    visibility TEXT NOT NULL,
    source TEXT NOT NULL,
    page INTEGER NOT NULL DEFAULT 0,
    section TEXT NOT NULL DEFAULT '',
    context_text TEXT NOT NULL,
    body TEXT NOT NULL,
    has_table INTEGER NOT NULL DEFAULT 0,
    body_hash TEXT NOT NULL DEFAULT '',
    embedding BLOB
);
CREATE INDEX IF NOT EXISTS idx_rag_chunks_lookup
    ON rag_chunks(scope, campaign_id, visibility, source);
CREATE INDEX IF NOT EXISTS idx_rag_chunks_parent
    ON rag_chunks(parent_id);

CREATE VIRTUAL TABLE IF NOT EXISTS rag_chunks_fts USING fts5(
    section,
    context_text,
    body,
    content='rag_chunks',
    content_rowid='id',
    tokenize='unicode61'
);

CREATE TABLE IF NOT EXISTS rag_embed_cache (
    body_hash TEXT PRIMARY KEY,
    embedding BLOB NOT NULL
);
"""


def init_rag_schema(db):
    db.executescript(RAG_SCHEMA_SQL)


def has_html_table(text):
    low = (text or "").lower()
    return "<table" in low or "<td>" in low or "<tr>" in low


def looks_like_text_table(lines):
    nonempty = [l.strip() for l in (lines or []) if l and l.strip()]
    if len(nonempty) < 5:
        return False
    avg_len = sum(len(l) for l in nonempty) / len(nonempty)
    digit_ratio = sum(1 for l in nonempty if re.search(r"\d", l)) / len(nonempty)
    period_ratio = sum(1 for l in nonempty if l.endswith(".")) / len(nonempty)
    joined = " ".join(nonempty).lower()
    has_tbl_hdr = bool(re.search(
        r"\b(?:d100|d20|d12|d10|d8|d6|d4|liv\.\s*medio|grado\s+di\s+sfida|creatura\s+gs|"
        r"oggetto\s+costo|arma\s+costo|armatura\s+costo|area\s+capitolo|tiro\s+risultato)\b",
        joined,
    ))
    if avg_len <= 34 and digit_ratio >= 0.45 and period_ratio <= 0.18:
        return True
    if has_tbl_hdr and digit_ratio >= 0.30 and avg_len <= 55:
        return True
    return False


def clean_passage_text(text):
    if not text:
        return ""
    if not has_html_table(text) and "<" not in text:
        return re.sub(r"[ \t]+", " ", text).strip()
    cleaned = re.sub(r"</t[dh]>\s*<t[dh][^>]*>", " | ", text, flags=re.IGNORECASE)
    cleaned = re.sub(r"</tr>\s*", "\n", cleaned, flags=re.IGNORECASE)
    cleaned = re.sub(r"<[^>]+>", " ", cleaned)
    cleaned = html.unescape(cleaned)
    lines = [re.sub(r"\s+", " ", line).strip(" |") for line in cleaned.splitlines()]
    return "\n".join(line for line in lines if line)


def clean_source_label(source_name):
    stem = Path(source_name).stem if "." in source_name else source_name
    stem = re.sub(r"(?<=[a-z])(?=[A-Z])", " ", stem)
    return stem.replace("_", " ").strip() or source_name


def hash_text(text):
    return hashlib.sha1(text.encode("utf-8", errors="ignore")).hexdigest()


def format_context_header(source, section="", page=0):
    parts = [clean_source_label(source)]
    sec = re.sub(r"\s+", " ", (section or "")).strip()
    if sec and sec.casefold() != parts[0].casefold():
        parts.append(sec[:120])
    if page and page > 0:
        parts.append(f"p.{page}")
    return "[" + " · ".join(parts) + "]"


def split_words_chunks(text, target_words=115, overlap_words=24):
    clean = re.sub(r"\s+", " ", (text or "")).strip()
    if not clean:
        return []
    words = clean.split()
    if len(words) <= target_words + 20:
        return [clean]
    step = max(30, target_words - overlap_words)
    chunks = []
    start = 0
    while start < len(words):
        end = min(len(words), start + target_words)
        chunk = " ".join(words[start:end]).strip()
        if chunk:
            chunks.append(chunk)
        if end >= len(words):
            break
        start += step
    return chunks


# ---------------------------------------------------------------------------
# 1. Section-Aware & Parent-Document Chunkers
# ---------------------------------------------------------------------------

_OCR_SKIP_LABELS = {"header", "footer", "number", "image"}
_OCR_TITLE_LABELS = {"doc_title", "paragraph_title"}


def _clean_heading(text):
    text = re.sub(r"\s+", " ", clean_passage_text(text)).strip(" :-•·|")
    return text[:140]


def _looks_like_pdf_heading(text, font_size, median_size, is_bold):
    t = re.sub(r"\s+", " ", text).strip()
    if not t or len(t) < 3 or len(t) > 75:
        return False
    if re.fullmatch(r"[\d\W]+", t):
        return False
    # Ignore page footers ("APPENDICE D | ...")
    if "|" in t and len(t) > 16 and t.isupper():
        return False
    # Recognize D&D room/area headings like "K63. CANTINA", "K62. SALA DELLA SERVITÙ", "37. CANCELLO"
    t_head = re.sub(r"\s*[-—_=]{3,}.*$", "", t).strip()
    if re.match(r"^[A-Z]{0,2}\d{1,3}[a-z]?\.\s+[A-ZÀ-ÖØ-Þ]", t_head):
        rest = re.sub(r"^[A-Z]{0,2}\d{1,3}[a-z]?\.\s+", "", t_head)
        if "." not in rest and len(rest.split()) <= 8:
            alpha_r = [c for c in rest if c.isalpha()]
            if alpha_r and sum(1 for c in alpha_r if c.isupper()) / len(alpha_r) >= 0.7:
                return True
    # Ignore inline stat/paragraph-lead lines ("Sfida 10 (5.900 PE)", "Per amore di Strahd. I Poteri...")
    if re.search(r"\.\s+[A-ZÀ-ÖØ-Þa-zà-öø-ÿ]", t):
        return False
    if re.match(r"^(?:sfida|velocità|sensi|lingue|linguaggi|azioni|abilità|tiri salvezza|classe armatura|punti ferita|for|des|cos|int|sag|car)\b", t, re.IGNORECASE) and len(t) <= 30:
        return False
    alpha = [c for c in t if c.isalpha()]
    if len(alpha) < 3:
        return False
    upper_ratio = sum(1 for c in alpha if c.isupper()) / len(alpha)
    words = t.split()
    if font_size >= median_size * 1.28 and len(words) <= 10:
        return True
    if upper_ratio >= 0.85 and len(words) <= 8 and not t.endswith((".", ",", ";", ":")):
        return True
    return False


def build_ocr_manual_sections(source_name, ocr_pages):
    """Build parent sections & child chunks from OCR JSON blocks (with doc_title / paragraph_title)."""
    parents = []
    active_doc_title = ""
    current_section = ""
    buf_blocks = []
    buf_page_start = 0
    buf_page_end = 0
    buf_has_table = False
    buf_chars = 0

    def flush():
        nonlocal buf_blocks, buf_page_start, buf_page_end, buf_has_table, buf_chars
        if not buf_blocks:
            return
        raw_body = "\n".join(buf_blocks).strip()
        if raw_body:
            sec_title = current_section or active_doc_title
            parents.append({
                "source": source_name,
                "page": buf_page_start,
                "end_page": buf_page_end,
                "section": sec_title,
                "body": raw_body,
                "has_table": int(buf_has_table or has_html_table(raw_body)),
            })
        buf_blocks = []
        buf_page_start = 0
        buf_page_end = 0
        buf_has_table = False
        buf_chars = 0

    for page_num, blocks in ocr_pages:
        for block in blocks:
            label = str(block.get("label") or "text").strip().lower()
            raw_text = (block.get("text") or "").strip()
            if not raw_text or label in _OCR_SKIP_LABELS:
                continue
            is_table = label == "table" or has_html_table(raw_text)
            if label in _OCR_TITLE_LABELS:
                heading = _clean_heading(raw_text)
                if not heading:
                    continue
                if label == "doc_title":
                    flush()
                    active_doc_title = heading
                    current_section = heading
                    buf_page_start = page_num
                    buf_page_end = page_num
                    buf_blocks.append(heading)
                    buf_chars = len(heading)
                else:
                    # Paragraph title starts a clean new parent section
                    flush()
                    current_section = heading
                    buf_page_start = page_num
                    buf_page_end = page_num
                    buf_blocks.append(heading)
                    buf_chars = len(heading)
                continue

            if is_table:
                # Keep tables as dedicated parent entries under the active section
                if buf_blocks and not buf_has_table and buf_chars > 280:
                    flush()
                if not buf_page_start:
                    buf_page_start = page_num
                buf_page_end = page_num
                buf_has_table = True
                buf_blocks.append(raw_text)
                buf_chars += len(raw_text)
                flush()
                continue

            cleaned_block = re.sub(r"\s+", " ", raw_text).strip()
            if not cleaned_block:
                continue
            # Flush if parent section is getting large or spans too many pages
            if buf_blocks and (buf_chars + len(cleaned_block) > 2200 or (buf_page_start and page_num - buf_page_start >= 2)):
                flush()
            if not buf_page_start:
                buf_page_start = page_num
            buf_page_end = page_num
            buf_blocks.append(cleaned_block)
            buf_chars += len(cleaned_block)
    flush()
    return parents


def build_pdf_layout_sections(source_name, pdf_path):
    """Extract section-aware parent documents from a text-layer PDF using PyMuPDF font/layout cues."""
    import pymupdf

    parents = []
    active_section = ""
    with pymupdf.open(pdf_path) as document:
        for page in document:
            page_num = page.number + 1
            page_dict = page.get_text("dict")
            lines_info = []
            sizes = []
            for block in page_dict.get("blocks") or []:
                if block.get("type") != 0:
                    continue
                for line in block.get("lines") or []:
                    spans = line.get("spans") or []
                    text = "".join(s.get("text", "") for s in spans).strip()
                    if not text:
                        continue
                    max_sz = max((float(s.get("size", 10.0)) for s in spans), default=10.0)
                    is_bold = any(int(s.get("flags", 0)) & 16 for s in spans)
                    lines_info.append((text, max_sz, is_bold))
                    if len(text) >= 15:
                        sizes.append(max_sz)

            if not lines_info:
                continue
            median_sz = float(np.median(sizes)) if sizes else 11.0
            cur_lines = []
            cur_chars = 0

            def flush_page_sec():
                nonlocal cur_lines, cur_chars
                if not cur_lines:
                    return
                body = re.sub(r"\s+", " ", " ".join(cur_lines)).strip()
                if body:
                    is_tbl = int(has_html_table(body) or looks_like_text_table(cur_lines))
                    parents.append({
                        "source": source_name,
                        "page": page_num,
                        "end_page": page_num,
                        "section": active_section,
                        "body": body,
                        "has_table": is_tbl,
                    })
                cur_lines = []
                cur_chars = 0

            for text, sz, is_bold in lines_info:
                # Fix common OCR spaced-caps headers like "L A TENDA DI MADAM EVA" -> keep readable
                norm_line = re.sub(r"\b([A-ZÀ-ÖØ-Þ])\s+([A-ZÀ-ÖØ-Þ])\b", r"\1\2", text)
                if _looks_like_pdf_heading(norm_line, sz, median_sz, is_bold):
                    # Merge consecutive heading lines if current buffer is tiny and has only a heading
                    if cur_lines and cur_chars > 140:
                        flush_page_sec()
                    heading = _clean_heading(norm_line)
                    if heading:
                        active_section = heading
                    cur_lines.append(norm_line)
                    cur_chars += len(norm_line)
                    continue
                if cur_lines and cur_chars + len(text) > 2200:
                    flush_page_sec()
                cur_lines.append(text)
                cur_chars += len(text)
            flush_page_sec()
    return parents


def build_markdown_sections(source_name, raw_text, page=0):
    """Split Markdown / plain text into heading-aware parent sections."""
    parents = []
    cur_heading = ""
    cur_lines = []
    cur_chars = 0

    def flush():
        nonlocal cur_lines, cur_chars
        body = "\n".join(cur_lines).strip()
        if body:
            parents.append({
                "source": source_name,
                "page": page,
                "end_page": page,
                "section": cur_heading,
                "body": body,
                "has_table": int(has_html_table(body)),
            })
        cur_lines = []
        cur_chars = 0

    for line in (raw_text or "").splitlines():
        m = re.match(r"^\s*#{1,4}\s+(.+?)\s*$", line)
        if m:
            if cur_lines and cur_chars > 100:
                flush()
            cur_heading = _clean_heading(m.group(1))
            cur_lines.append(line.strip())
            cur_chars += len(line)
            continue
        if cur_lines and cur_chars + len(line) > 2200:
            flush()
        if line.strip() or cur_lines:
            cur_lines.append(line)
            cur_chars += len(line)
    flush()
    return parents


def expand_parents_to_chunks(parents):
    """Convert parent sections into contextual child chunks ready for FTS5 + dense embedding."""
    out = []
    for p in parents:
        body_clean = clean_passage_text(p["body"])
        if not body_clean:
            continue
        header = format_context_header(p["source"], p.get("section", ""), p.get("page", 0))
        if p.get("has_table"):
            # Keep tables in larger slices so row/column context stays intact
            pieces = split_words_chunks(body_clean, target_words=220, overlap_words=35)
        else:
            pieces = split_words_chunks(body_clean, target_words=115, overlap_words=24)
        chunks = []
        for piece in pieces:
            ctx_text = f"{header} {piece}"
            chunks.append({
                "section": p.get("section", ""),
                "body": piece,
                "context_text": ctx_text,
                "has_table": int(p.get("has_table", 0)),
                "body_hash": hash_text(ctx_text),
            })
        if chunks:
            out.append((p, chunks))
    return out


# ---------------------------------------------------------------------------
# 2. ONNX Multilingual Embedder & Cross-Encoder Reranker (CPU / zero PyTorch)
# ---------------------------------------------------------------------------

def _pick_ort_threads():
    cpus = os.cpu_count() or 4
    # Cap intra-op threads to avoid Windows thread-sync overhead on 32-thread CPUs
    return min(12, max(2, cpus // 2))


def _download_hf_file(repo_id, filename, local_only=False):
    from huggingface_hub import hf_hub_download

    kwargs = {"repo_id": repo_id, "filename": filename, "local_files_only": local_only}
    if _MODEL_CACHE_DIR:
        kwargs["cache_dir"] = str(_MODEL_CACHE_DIR)
    return hf_hub_download(**kwargs)


class OnnxMultilingualEmbedder:
    def __init__(self, repo_id=EMBED_REPO, onnx_file=EMBED_ONNX_FILE):
        self.repo_id = repo_id
        self.onnx_file = onnx_file
        self._lock = threading.Lock()
        self._session = None
        self._tokenizer = None
        self._input_names = set()
        self._failed = False

    def load(self, allow_download=True):
        if self._session is not None:
            return True
        if self._failed:
            return False
        with self._lock:
            if self._session is not None:
                return True
            if self._failed:
                return False
            try:
                import onnxruntime as ort
                from tokenizers import Tokenizer

                try:
                    tok_path = _download_hf_file(self.repo_id, "tokenizer.json", local_only=True)
                    model_path = _download_hf_file(self.repo_id, self.onnx_file, local_only=True)
                except Exception:
                    if not allow_download:
                        self._failed = True
                        return False
                    print(f"[rag] downloading embedder {self.repo_id} ({self.onnx_file})...", flush=True)
                    tok_path = _download_hf_file(self.repo_id, "tokenizer.json", local_only=False)
                    model_path = _download_hf_file(self.repo_id, self.onnx_file, local_only=False)

                tok = Tokenizer.from_file(tok_path)
                tok.enable_truncation(max_length=384)
                tok.enable_padding(pad_id=1, pad_token="<pad>")

                opts = ort.SessionOptions()
                opts.intra_op_num_threads = _pick_ort_threads()
                opts.inter_op_num_threads = 1
                opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
                sess = ort.InferenceSession(model_path, sess_options=opts, providers=["CPUExecutionProvider"])
                self._input_names = {inp.name for inp in sess.get_inputs()}
                self._tokenizer = tok
                self._session = sess
                print(f"[rag] embedder ready: {self.repo_id} ({self.onnx_file})", flush=True)
                return True
            except Exception as error:
                print(f"[rag] embedder unavailable ({error}); falling back to FTS5 only.", flush=True)
                self._failed = True
                return False

    def encode(self, texts, prefix="passage: ", batch_size=64, allow_download=True):
        if not texts:
            return np.zeros((0, EMBED_DIM), dtype=np.float32)
        if not self.load(allow_download=allow_download):
            return None
        prefixed = [f"{prefix}{t}" for t in texts]
        vectors = []
        with self._lock:
            for start in range(0, len(prefixed), batch_size):
                batch = prefixed[start:start + batch_size]
                encs = self._tokenizer.encode_batch(batch)
                input_ids = np.array([e.ids for e in encs], dtype=np.int64)
                attn_mask = np.array([e.attention_mask for e in encs], dtype=np.int64)
                feeds = {"input_ids": input_ids, "attention_mask": attn_mask}
                if "token_type_ids" in self._input_names:
                    feeds["token_type_ids"] = np.zeros_like(input_ids, dtype=np.int64)
                outputs = self._session.run(None, feeds)
                token_emb = outputs[0].astype(np.float32)
                # Mean pooling over attention mask
                mask = attn_mask[:, :, None].astype(np.float32)
                summed = (token_emb * mask).sum(axis=1)
                counts = np.clip(mask.sum(axis=1), 1e-9, None)
                pooled = summed / counts
                norms = np.linalg.norm(pooled, axis=1, keepdims=True)
                pooled = pooled / np.clip(norms, 1e-12, None)
                vectors.append(pooled)
        return np.vstack(vectors) if vectors else np.zeros((0, EMBED_DIM), dtype=np.float32)


class OnnxCrossEncoderReranker:
    def __init__(self, repo_id=RERANK_REPO, onnx_file=RERANK_ONNX_FILE):
        self.repo_id = repo_id
        self.onnx_file = onnx_file
        self._lock = threading.Lock()
        self._session = None
        self._tokenizer = None
        self._input_names = set()
        self._failed = False

    def load(self, allow_download=True):
        if self._session is not None:
            return True
        if self._failed:
            return False
        with self._lock:
            if self._session is not None:
                return True
            if self._failed:
                return False
            try:
                import onnxruntime as ort
                from tokenizers import Tokenizer

                try:
                    tok_path = _download_hf_file(self.repo_id, "tokenizer.json", local_only=True)
                    model_path = _download_hf_file(self.repo_id, self.onnx_file, local_only=True)
                except Exception:
                    if not allow_download:
                        self._failed = True
                        return False
                    print(f"[rag] downloading reranker {self.repo_id} ({self.onnx_file})...", flush=True)
                    tok_path = _download_hf_file(self.repo_id, "tokenizer.json", local_only=False)
                    model_path = _download_hf_file(self.repo_id, self.onnx_file, local_only=False)

                tok = Tokenizer.from_file(tok_path)
                tok.enable_truncation(max_length=320)
                tok.enable_padding(pad_id=1, pad_token="<pad>")

                opts = ort.SessionOptions()
                opts.intra_op_num_threads = _pick_ort_threads()
                opts.inter_op_num_threads = 1
                opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
                sess = ort.InferenceSession(model_path, sess_options=opts, providers=["CPUExecutionProvider"])
                self._input_names = {inp.name for inp in sess.get_inputs()}
                self._tokenizer = tok
                self._session = sess
                print(f"[rag] reranker ready: {self.repo_id} ({self.onnx_file})", flush=True)
                return True
            except Exception as error:
                print(f"[rag] reranker unavailable ({error}); skipping cross-encoder stage.", flush=True)
                self._failed = True
                return False

    def score(self, query, documents, batch_size=12, allow_download=True):
        if not documents:
            return []
        if not self.load(allow_download=allow_download):
            return None
        pairs = [(query, doc[:1100]) for doc in documents]
        scores = []
        with self._lock:
            for start in range(0, len(pairs), batch_size):
                batch = pairs[start:start + batch_size]
                encs = self._tokenizer.encode_batch(batch)
                input_ids = np.array([e.ids for e in encs], dtype=np.int64)
                attn_mask = np.array([e.attention_mask for e in encs], dtype=np.int64)
                feeds = {"input_ids": input_ids, "attention_mask": attn_mask}
                if "token_type_ids" in self._input_names:
                    feeds["token_type_ids"] = np.zeros_like(input_ids, dtype=np.int64)
                outputs = self._session.run(None, feeds)
                logits = np.asarray(outputs[0], dtype=np.float32).reshape(-1)
                probs = 1.0 / (1.0 + np.exp(-np.clip(logits, -30.0, 30.0)))
                scores.extend(float(p) for p in probs)
        return scores


EMBEDDER = OnnxMultilingualEmbedder()
RERANKER = OnnxCrossEncoderReranker()


def warmup(allow_download=False):
    """Pre-load cached ONNX models so the first user query has zero cold-start delay."""
    e_ok = EMBEDDER.load(allow_download=allow_download)
    r_ok = RERANKER.load(allow_download=allow_download)
    return e_ok, r_ok


# ---------------------------------------------------------------------------
# 3. SQLite Indexing with Embedding Cache + In-Memory Vector Index
# ---------------------------------------------------------------------------

class VectorCache:
    def __init__(self):
        self._lock = threading.Lock()
        self._signature = None
        self.chunk_ids = np.zeros((0,), dtype=np.int64)
        self.parent_ids = np.zeros((0,), dtype=np.int64)
        self.scopes = np.zeros((0,), dtype=object)
        self.campaign_ids = np.zeros((0,), dtype=np.int64)
        self.visibilities = np.zeros((0,), dtype=object)
        self.sources = np.zeros((0,), dtype=object)
        self.has_tables = np.zeros((0,), dtype=np.int8)
        self.matrix = np.zeros((0, EMBED_DIM), dtype=np.float32)

    def invalidate(self):
        with self._lock:
            self._signature = None

    def ensure_loaded(self, db):
        sig_row = db.execute(
            "SELECT count(*), coalesce(max(id), 0), count(embedding) FROM rag_chunks"
        ).fetchone()
        sig = (sig_row[0], sig_row[1], sig_row[2])
        if sig == self._signature:
            return
        with self._lock:
            if sig == self._signature:
                return
            rows = db.execute("""
                SELECT id, parent_id, scope, campaign_id, visibility, source, has_table, embedding
                FROM rag_chunks
                WHERE embedding IS NOT NULL
                ORDER BY id
            """).fetchall()
            if not rows:
                self.chunk_ids = np.zeros((0,), dtype=np.int64)
                self.parent_ids = np.zeros((0,), dtype=np.int64)
                self.scopes = np.zeros((0,), dtype=object)
                self.campaign_ids = np.zeros((0,), dtype=np.int64)
                self.visibilities = np.zeros((0,), dtype=object)
                self.sources = np.zeros((0,), dtype=object)
                self.has_tables = np.zeros((0,), dtype=np.int8)
                self.matrix = np.zeros((0, EMBED_DIM), dtype=np.float32)
                self._signature = sig
                return
            n = len(rows)
            cids = np.empty(n, dtype=np.int64)
            pids = np.empty(n, dtype=np.int64)
            scopes = np.empty(n, dtype=object)
            camp_ids = np.empty(n, dtype=np.int64)
            vis = np.empty(n, dtype=object)
            srcs = np.empty(n, dtype=object)
            tbls = np.empty(n, dtype=np.int8)
            mat = np.empty((n, EMBED_DIM), dtype=np.float32)
            valid = 0
            for r in rows:
                blob = r["embedding"]
                if not blob or len(blob) != EMBED_DIM * 2:
                    continue
                cids[valid] = r["id"]
                pids[valid] = r["parent_id"]
                scopes[valid] = r["scope"]
                camp_ids[valid] = r["campaign_id"]
                vis[valid] = r["visibility"]
                srcs[valid] = r["source"]
                tbls[valid] = r["has_table"]
                mat[valid] = np.frombuffer(blob, dtype=np.float16).astype(np.float32)
                valid += 1
            self.chunk_ids = cids[:valid]
            self.parent_ids = pids[:valid]
            self.scopes = scopes[:valid]
            self.campaign_ids = camp_ids[:valid]
            self.visibilities = vis[:valid]
            self.sources = srcs[:valid]
            self.has_tables = tbls[:valid]
            self.matrix = mat[:valid]
            self._signature = sig


VECTOR_CACHE = VectorCache()


def _delete_scope_rows(db, scope, campaign_id=0, visibility=None):
    where = "scope = ? AND campaign_id = ?"
    params = [scope, campaign_id]
    if visibility is not None:
        where += " AND visibility = ?"
        params.append(visibility)
    # Remove from FTS5 index first (external content table)
    old_chunks = db.execute(
        f"SELECT id, section, context_text, body FROM rag_chunks WHERE {where}",
        params,
    ).fetchall()
    if old_chunks:
        db.executemany(
            "INSERT INTO rag_chunks_fts(rag_chunks_fts, rowid, section, context_text, body) VALUES('delete', ?, ?, ?, ?)",
            [(r["id"], r["section"], r["context_text"], r["body"]) for r in old_chunks],
        )
    db.execute(f"DELETE FROM rag_chunks WHERE {where}", params)
    db.execute(f"DELETE FROM rag_parents WHERE {where}", params)


def _embed_missing_chunks(db, chunk_rows, compute_embeddings=True, allow_download=True):
    """Look up cached embeddings by body_hash and compute any missing ones in batches."""
    if not chunk_rows:
        return {}
    hashes = list({c["body_hash"] for c in chunk_rows})
    found = {}
    for i in range(0, len(hashes), 500):
        batch = hashes[i:i + 500]
        qmarks = ",".join("?" for _ in batch)
        for row in db.execute(f"SELECT body_hash, embedding FROM rag_embed_cache WHERE body_hash IN ({qmarks})", batch):
            found[row["body_hash"]] = row["embedding"]
    if not compute_embeddings:
        return found
    missing_map = {}
    for c in chunk_rows:
        h = c["body_hash"]
        if h not in found and h not in missing_map:
            missing_map[h] = c["context_text"]
    if not missing_map:
        return found
    m_hashes = list(missing_map.keys())
    m_texts = [missing_map[h] for h in m_hashes]
    t0 = time.perf_counter()
    vecs = EMBEDDER.encode(m_texts, prefix="passage: ", batch_size=64, allow_download=allow_download)
    if vecs is None:
        return found
    new_pairs = []
    for h, vec in zip(m_hashes, vecs):
        blob = vec.astype(np.float16).tobytes()
        found[h] = blob
        new_pairs.append((h, blob))
    db.executemany("INSERT OR REPLACE INTO rag_embed_cache(body_hash, embedding) VALUES (?, ?)", new_pairs)
    elapsed = time.perf_counter() - t0
    if len(new_pairs) >= 20:
        print(f"[rag] embedded {len(new_pairs)} chunks in {elapsed:.1f}s ({len(new_pairs)/max(elapsed, 0.01):.0f} chunks/s)", flush=True)
    return found


def index_rag_sections(db, parent_list, scope, campaign_id=0, visibility="manual",
                       replace_existing=True, compute_embeddings=True, allow_download=True):
    """Store parent sections + contextual child chunks + FTS5 + float16 embeddings in SQLite."""
    init_rag_schema(db)
    if replace_existing:
        _delete_scope_rows(db, scope, campaign_id=campaign_id, visibility=visibility)
    expanded = expand_parents_to_chunks(parent_list)
    all_chunks = [c for _, chunks in expanded for c in chunks]
    emb_map = _embed_missing_chunks(db, all_chunks, compute_embeddings=compute_embeddings, allow_download=allow_download)

    parent_count = 0
    chunk_count = 0
    for parent, chunks in expanded:
        cur = db.execute("""
            INSERT INTO rag_parents(scope, campaign_id, visibility, source, page, end_page, section, body, has_table)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
        """, (
            scope, campaign_id, visibility, parent["source"],
            int(parent.get("page", 0)), int(parent.get("end_page", parent.get("page", 0))),
            parent.get("section", ""), clean_passage_text(parent["body"]),
            int(parent.get("has_table", 0)),
        ))
        pid = cur.lastrowid
        parent_count += 1
        for c in chunks:
            cur_c = db.execute("""
                INSERT INTO rag_chunks(parent_id, scope, campaign_id, visibility, source, page, section, context_text, body, has_table, body_hash, embedding)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """, (
                pid, scope, campaign_id, visibility, parent["source"], int(parent.get("page", 0)),
                c["section"], c["context_text"], c["body"], c["has_table"], c["body_hash"],
                emb_map.get(c["body_hash"]),
            ))
            cid = cur_c.lastrowid
            db.execute(
                "INSERT INTO rag_chunks_fts(rowid, section, context_text, body) VALUES (?, ?, ?, ?)",
                (cid, c["section"], c["context_text"], c["body"]),
            )
            chunk_count += 1
    VECTOR_CACHE.invalidate()
    return {"parents": parent_count, "chunks": chunk_count}


# ---------------------------------------------------------------------------
# 4. Hybrid Search (BM25 + Dense + RRF) + Cross-Encoder Reranking
# ---------------------------------------------------------------------------

def _focused_excerpt(body, keywords, max_len=1050):
    """Return an excerpt of body centered around the best keyword match (keeping table header if present)."""
    if len(body) <= max_len:
        return body
    low = body.casefold()
    first_line_end = body.find("\n")
    lead = body[:first_line_end + 1] if 0 < first_line_end <= 120 else ""
    best_pos = -1
    for kw in keywords:
        if len(kw) < 3:
            continue
        pos = low.find(kw)
        if pos != -1 and (best_pos == -1 or pos < best_pos):
            best_pos = pos
    if best_pos == -1 or best_pos < max_len // 2:
        return body[:max_len]
    avail = max_len - len(lead)
    start = max(len(lead), best_pos - avail // 3)
    end = min(len(body), start + avail)
    return lead + body[start:end]


def hybrid_retrieve(
    db,
    question,
    fts_and_query,
    fts_or_query,
    *,
    entity_fts_query=None,
    title_terms=None,
    campaign_id=None,
    role="player",
    scope="all",
    manual_name=None,
    campaign_doc_name=None,
    only_tables=False,
    wants_table=False,
    limit=6,
    use_reranker=True,
):
    """Run 4-stage retrieval: FTS5 BM25 + Dense vector search -> RRF -> Parent lookup -> Cross-Encoder rerank."""
    init_rag_schema(db)
    total_chunks = db.execute("SELECT count(*) FROM rag_chunks").fetchone()[0]
    if total_chunks == 0:
        return None  # Signal caller to use legacy fallback

    # Build strict RBAC + scope filters
    allowed_clauses = []
    allowed_params = []
    include_manuals = (scope in ("all", "manuals")) and not campaign_doc_name
    include_campaign = bool(campaign_id) and (scope in ("all", "campaign")) and not manual_name

    if include_manuals:
        if manual_name:
            allowed_clauses.append("(c.scope = 'manual' AND c.source = ?)")
            allowed_params.append(manual_name)
        else:
            allowed_clauses.append("(c.scope = 'manual')")

    if include_campaign:
        allowed_vis = ("notes", "public", "dm") if role == "dm" else ("notes", "public")
        if campaign_doc_name:
            doc_vis = ("public", "dm") if role == "dm" else ("public",)
            vq = ",".join("?" for _ in doc_vis)
            allowed_clauses.append(f"(c.scope = 'campaign' AND c.campaign_id = ? AND c.visibility IN ({vq}) AND c.source = ?)")
            allowed_params.extend([campaign_id, *doc_vis, campaign_doc_name])
        else:
            vq = ",".join("?" for _ in allowed_vis)
            allowed_clauses.append(f"(c.scope = 'campaign' AND c.campaign_id = ? AND c.visibility IN ({vq}))")
            allowed_params.extend([campaign_id, *allowed_vis])

    if not allowed_clauses:
        return []

    access_sql = "(" + " OR ".join(allowed_clauses) + ")"
    table_sql = " AND c.has_table = 1" if only_tables else ""

    # --- Stage A: Lexical FTS5 BM25 on contextual chunks + Section Title & Area Code exact boost ---
    bm25_ranks = {}  # parent_id -> best 1-based rank
    bm25_exact_parents = set()
    title_candidate_pids = []
    code_candidate_pids = []
    table_candidate_pids = []
    best_chunk_body = {}  # parent_id -> best matching child chunk body
    rank_pos = 0
    # Detect specific D&D room/area codes like K63, W12, S15, N4, E4
    area_codes = [
        tok.casefold() for tok in re.findall(r"[^\W_]+", question)
        if re.fullmatch(r"[A-Za-z]{1,2}\d{1,3}[A-Za-z]?", tok)
    ]
    for code in area_codes[:4]:
        try:
            c_rows = db.execute(f"""
                SELECT c.parent_id, c.section, c.body
                FROM rag_chunks_fts f
                JOIN rag_chunks c ON c.id = f.rowid
                WHERE rag_chunks_fts MATCH ? AND {access_sql}
                ORDER BY CASE
                    WHEN lower(c.section) LIKE ? OR lower(c.body) LIKE ? THEN 0
                    ELSE 1
                END, bm25(rag_chunks_fts, 3.0, 1.5, 1.0)
                LIMIT 8
            """, (f'"{code}"', *allowed_params, code + "%", code + ".%")).fetchall()
            for r in c_rows:
                pid = r["parent_id"]
                if pid not in code_candidate_pids:
                    code_candidate_pids.append(pid)
                if pid not in best_chunk_body:
                    best_chunk_body[pid] = r["body"]
        except Exception:
            pass
    if title_terms and not only_tables:
        for term in title_terms[:6]:
            t_low = term.casefold()
            try:
                sec_rows = db.execute(f"""
                    SELECT DISTINCT c.parent_id
                    FROM rag_chunks c
                    WHERE (lower(c.section) = ? OR lower(c.section) LIKE ? OR lower(c.section) LIKE ?)
                      AND {access_sql}
                    LIMIT 4
                """, (t_low, t_low + " %", "% " + t_low + "%", *allowed_params)).fetchall()
                for r in sec_rows:
                    pid = r["parent_id"]
                    if pid not in title_candidate_pids:
                        title_candidate_pids.append(pid)
            except Exception:
                pass
    if wants_table and not only_tables and entity_fts_query:
        try:
            t_rows = db.execute(f"""
                SELECT c.parent_id, c.body
                FROM rag_chunks_fts f
                JOIN rag_chunks c ON c.id = f.rowid
                WHERE rag_chunks_fts MATCH ? AND {access_sql} AND c.has_table = 1
                ORDER BY bm25(rag_chunks_fts, 3.0, 1.5, 1.0)
                LIMIT 8
            """, (entity_fts_query, *allowed_params)).fetchall()
            for r in t_rows:
                pid = r["parent_id"]
                if pid not in table_candidate_pids:
                    table_candidate_pids.append(pid)
                if pid not in best_chunk_body:
                    best_chunk_body[pid] = r["body"]
        except Exception:
            pass
    for is_exact, fts_q in ((True, fts_and_query), (False, fts_or_query)):
        if not fts_q:
            continue
        try:
            rows = db.execute(f"""
                SELECT c.id, c.parent_id, c.has_table, c.body
                FROM rag_chunks_fts f
                JOIN rag_chunks c ON c.id = f.rowid
                WHERE rag_chunks_fts MATCH ? AND {access_sql}{table_sql}
                ORDER BY bm25(rag_chunks_fts, 3.0, 1.5, 1.0)
                LIMIT 35
            """, (fts_q, *allowed_params)).fetchall()
        except Exception:
            rows = []
        for r in rows:
            pid = r["parent_id"]
            if is_exact:
                bm25_exact_parents.add(pid)
            if pid not in bm25_ranks:
                rank_pos += 1
                bm25_ranks[pid] = rank_pos
            if pid not in best_chunk_body:
                best_chunk_body[pid] = r["body"]

    # --- Stage B: Dense Semantic Vector Search (ONNX multilingual-e5-small) ---
    vec_ranks = {}  # parent_id -> best 1-based rank
    vec_scores = {}  # parent_id -> best cosine similarity
    VECTOR_CACHE.ensure_loaded(db)
    if len(VECTOR_CACHE.chunk_ids) > 0:
        q_vec = EMBEDDER.encode([question], prefix="query: ", batch_size=1, allow_download=False)
        if q_vec is not None and len(q_vec) == 1:
            mask = np.zeros(len(VECTOR_CACHE.chunk_ids), dtype=bool)
            if include_manuals:
                m_mask = VECTOR_CACHE.scopes == "manual"
                if manual_name:
                    m_mask &= (VECTOR_CACHE.sources == manual_name)
                mask |= m_mask
            if include_campaign:
                c_mask = (VECTOR_CACHE.scopes == "campaign") & (VECTOR_CACHE.campaign_ids == campaign_id)
                if campaign_doc_name:
                    v_ok = (VECTOR_CACHE.visibilities == "public") | (VECTOR_CACHE.visibilities == "dm") if role == "dm" else (VECTOR_CACHE.visibilities == "public")
                    c_mask &= v_ok & (VECTOR_CACHE.sources == campaign_doc_name)
                else:
                    if role == "dm":
                        v_ok = (VECTOR_CACHE.visibilities == "notes") | (VECTOR_CACHE.visibilities == "public") | (VECTOR_CACHE.visibilities == "dm")
                    else:
                        v_ok = (VECTOR_CACHE.visibilities == "notes") | (VECTOR_CACHE.visibilities == "public")
                    c_mask &= v_ok
                mask |= c_mask
            if only_tables:
                mask &= (VECTOR_CACHE.has_tables == 1)

            idxs = np.flatnonzero(mask)
            if len(idxs) > 0:
                sims = VECTOR_CACHE.matrix[idxs] @ q_vec[0]
                top_k = min(60, len(idxs))
                if len(idxs) > top_k:
                    part = np.argpartition(sims, -top_k)[-top_k:]
                    order = part[np.argsort(sims[part])[::-1]]
                else:
                    order = np.argsort(sims)[::-1]
                v_rank = 0
                for local_i in order:
                    global_i = idxs[local_i]
                    pid = int(VECTOR_CACHE.parent_ids[global_i])
                    sc = float(sims[local_i])
                    if pid not in vec_ranks:
                        v_rank += 1
                        vec_ranks[pid] = v_rank
                        vec_scores[pid] = sc

    # --- Stage C: Reciprocal Rank Fusion (RRF) ---
    candidate_pids = set(bm25_ranks) | set(vec_ranks) | set(table_candidate_pids) | set(title_candidate_pids) | set(code_candidate_pids)
    if not candidate_pids:
        return []

    rrf_k = 50.0
    rrf_scores = {}
    for pid in candidate_pids:
        s = 0.0
        if pid in bm25_ranks:
            s += 1.0 / (rrf_k + bm25_ranks[pid])
        if pid in vec_ranks:
            s += 1.25 / (rrf_k + vec_ranks[pid])
        if pid in bm25_exact_parents:
            s += 0.005
        if pid in title_candidate_pids:
            s += 0.015
        if pid in code_candidate_pids:
            s += 0.025
        if pid in table_candidate_pids:
            s += 0.014
        rrf_scores[pid] = s

    # Take top 14 fused parents (guaranteeing top area-code, title & table candidates) for Cross-Encoder reranking
    top_pids = []
    for pid in code_candidate_pids[:4]:
        if pid not in top_pids:
            top_pids.append(pid)
    for pid in title_candidate_pids[:3]:
        if pid not in top_pids:
            top_pids.append(pid)
    if wants_table and table_candidate_pids:
        for pid in table_candidate_pids[:4]:
            if pid not in top_pids:
                top_pids.append(pid)
    for pid in sorted(candidate_pids, key=lambda pid: rrf_scores[pid], reverse=True):
        if pid not in top_pids:
            top_pids.append(pid)
        if len(top_pids) >= 14:
            break
    qmarks = ",".join("?" for _ in top_pids)
    parent_rows = {
        r["id"]: dict(r)
        for r in db.execute(f"SELECT * FROM rag_parents WHERE id IN ({qmarks})", top_pids).fetchall()
    }
    candidates = [parent_rows[pid] for pid in top_pids if pid in parent_rows]
    if not candidates:
        return []

    # Extra safety: if role == dm and scope == all, guarantee at least 2 DM/campaign candidates enter reranking when present
    if role == "dm" and include_campaign and not campaign_doc_name:
        dm_in_pool = sum(1 for c in candidates if c["scope"] == "campaign")
        if dm_in_pool < 2:
            extra_pids = [
                pid for pid in sorted(candidate_pids, key=lambda p: rrf_scores[p], reverse=True)
                if pid not in parent_rows
            ][:30]
            if extra_pids:
                qm2 = ",".join("?" for _ in extra_pids)
                for r in db.execute(
                    f"SELECT * FROM rag_parents WHERE id IN ({qm2}) AND scope = 'campaign' LIMIT 3",
                    extra_pids,
                ).fetchall():
                    candidates.append(dict(r))

    # --- Stage D: Cross-Encoder Reranking (jina-reranker-v2-base-multilingual) ---
    ce_scores = None
    focus_kws = area_codes + [w.casefold() for w in (title_terms or [])] + [
        w for w in re.findall(r"[^\W_]+", question.casefold()) if len(w) >= 4
    ]
    if use_reranker and len(candidates) > 1:
        doc_texts = []
        for c in candidates:
            pid = c["id"]
            excerpt = _focused_excerpt(c["body"], focus_kws, max_len=1050)
            doc_texts.append(f"{format_context_header(c['source'], c['section'], c['page'])}\n{excerpt}")
        ce_scores = RERANKER.score(question, doc_texts, batch_size=14, allow_download=False)

    scored = []
    for idx, c in enumerate(candidates):
        pid = c["id"]
        rrf_s = rrf_scores.get(pid, 0.0)
        ce_s = ce_scores[idx] if ce_scores is not None else None
        table_boost = 0.14 if (wants_table and c["has_table"] and pid in table_candidate_pids) else (0.05 if (wants_table and c["has_table"]) else 0.0)
        title_boost = 0.09 if pid in title_candidate_pids else 0.0
        is_primary_code = bool(area_codes) and any(
            c["section"].casefold().startswith(code) or c["body"].casefold().lstrip().startswith(code + ".")
            for code in area_codes
        )
        code_boost = 0.32 if is_primary_code else (0.06 if pid in code_candidate_pids else 0.0)
        final_score = (ce_s + 0.05 * (rrf_s * 50.0) + table_boost + title_boost + code_boost) if ce_s is not None else (rrf_s + (0.01 if (table_boost or title_boost or code_boost) else 0.0))
        scored.append((final_score, ce_s, c))
    scored.sort(key=lambda item: item[0], reverse=True)

    results = []
    seen_pages = set()
    for final_score, ce_s, c in scored:
        # Allow up to 2 sections from the same page only if they have distinct section titles
        page_sec_key = (c["visibility"], c["source"], c["page"], c["section"], c["body"][:80])
        if page_sec_key in seen_pages:
            continue
        seen_pages.add(page_sec_key)
        prefix = "[DM] " if c["visibility"] == "dm" else ""
        header = format_context_header(c["source"], c["section"], c["page"])
        body_display = c["body"]
        if c["section"] and not body_display.casefold().startswith(c["section"].casefold()[:20]):
            body_display = f"{c['section']}\n{body_display}"
        item = {
            "source": prefix + c["source"],
            "raw_source": c["source"],
            "page": c["page"],
            "body": body_display,
            "has_table": bool(c["has_table"]),
            "visibility": c["visibility"],
            "section": c["section"],
            "context_header": header,
            "expanded": True,
            "score": round(final_score, 4),
        }
        if c["end_page"] and c["end_page"] > c["page"]:
            item["end_page"] = c["end_page"]
        if ce_s is not None:
            item["rerank_score"] = round(ce_s, 4)
        results.append(item)
        if len(results) == limit:
            break
    return results
