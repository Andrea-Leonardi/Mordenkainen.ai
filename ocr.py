"""Run Italian layout OCR and keep one checkpoint per PDF page."""
import argparse
import json
from pathlib import Path

import numpy as np
import pymupdf
from paddleocr import PPStructureV3
from settings import load_env
import os

ROOT = Path(__file__).resolve().parent
load_env(ROOT / ".env")
DOCUMENTS = ROOT / "documents" / "manuals"
OUTPUT = ROOT / "documents" / "ocr"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--campaign", help="Process PDFs inside documents/campaigns/<slug>/{public,dm}/ instead of base manuals")
    parser.add_argument("--manual", help="Only process a PDF with this filename stem")
    parser.add_argument("--page", type=int, help="Process one 1-based PDF page")
    args = parser.parse_args()
    if args.campaign:
        camp_root = ROOT / "documents" / "campaigns" / args.campaign
        pdf_paths = sorted(list((camp_root / "public").glob("*.pdf")) + list((camp_root / "dm").glob("*.pdf")))
        output_root = camp_root / "ocr"
    else:
        pdf_paths = sorted(DOCUMENTS.glob("*.pdf"))
        output_root = OUTPUT
    jobs = []
    for path in pdf_paths:
        if args.manual and path.stem != args.manual:
            continue
        with pymupdf.open(path) as document:
            if args.page is not None and not 1 <= args.page <= len(document):
                parser.error(f"Page out of range for {path.name}")
            pages = [args.page] if args.page is not None else range(1, len(document) + 1)
            jobs.extend((path, n) for n in pages if not (output_root / path.stem / f"{n:04}.json").exists())

    if not jobs:
        print("No pages to process.", flush=True)
        return
    print(f"{len(jobs)} pages pending. Loading OCR models.", flush=True)
    pipeline = PPStructureV3(
        lang=os.getenv("OCR_LANGUAGE", "en"),
        ocr_version="PP-OCRv5",
        device="cpu",
        cpu_threads=4,
        text_det_limit_side_len=1536,
        text_det_limit_type="max",
        use_doc_orientation_classify=False,
        use_doc_unwarping=False,
        use_textline_orientation=False,
        use_formula_recognition=False,
        use_chart_recognition=False,
    )
    failed = []
    paths = dict.fromkeys(path for path, _ in jobs)
    for path in paths:
        destination = output_root / path.stem
        destination.mkdir(parents=True, exist_ok=True)
        with pymupdf.open(path) as document:
            for job_path, number in jobs:
                if job_path != path:
                    continue
                page = document[number - 1]
                zoom = min(220 / 72, 2400 / max(page.rect.width, page.rect.height))
                pix = page.get_pixmap(matrix=pymupdf.Matrix(zoom, zoom), colorspace=pymupdf.csRGB, alpha=False)
                rgb = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.height, pix.width, 3)
                bgr = np.ascontiguousarray(rgb[:, :, ::-1])
                try:
                    result = next(iter(pipeline.predict(bgr)))
                except RuntimeError as error:
                    location = f"{path.name}, page {number}"
                    print(f"OCR retry needed for {location}: {error}", flush=True)
                    failed.append(location)
                    continue
                payload = result.json["res"]
                blocks = [
                    {"label": block["block_label"], "text": block["block_content"]}
                    for block in payload["parsing_res_list"]
                    if block["block_content"].strip()
                ]
                target = destination / f"{number:04}.json"
                temporary = target.with_suffix(".tmp")
                temporary.write_text(json.dumps(blocks, ensure_ascii=False), encoding="utf-8")
                temporary.replace(target)
                print(f"{path.name} · page {number}/{len(document)} · {len(blocks)} blocks", flush=True)

    if failed:
        raise SystemExit("Pages to retry: " + "; ".join(failed))


if __name__ == "__main__":
    main()
