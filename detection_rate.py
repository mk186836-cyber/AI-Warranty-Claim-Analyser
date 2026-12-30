"""Measure OCR field detection rate on a folder of invoices (no ground truth needed).

Run from your project root:
    python detection_rate.py --folder data/kaggle_invoices --limit 30

Options:
    --folder   folder with invoice images/PDFs (searched recursively)
    --limit    how many files to test (default 30; Kaggle images are large, so OCR is slow)
    --out      where to save the report (default reports_kaggle)

"Detected" means the field was extracted and is not empty / "Not Detected".
This shows how often the parser finds each field. It does not check correctness.
"""

from __future__ import annotations

import argparse
import csv
import random
import re
import sys
import time
from pathlib import Path

EXTS = {".jpg", ".jpeg", ".png", ".pdf"}
FIELDS = [
    "invoice_number",
    "purchase_date",
    "invoice_date",
    "product_name",
    "serial_number",
    "customer_name",
    "seller_details",
]


def _import_extractor():
    try:
        from ocr_engine import extract_document_text  # type: ignore
        return extract_document_text
    except ImportError:
        pass
    for candidate in Path(".").rglob("ocr_engine.py"):
        if any(p in {"venv", ".venv", "site-packages"} for p in candidate.parts):
            continue
        sys.path.insert(0, str(candidate.parent.resolve()))
        from ocr_engine import extract_document_text  # type: ignore
        return extract_document_text
    raise SystemExit("ocr_engine.py not found. Run this script from your project root.")


def is_detected(field: str, value: str) -> bool:
    value = (value or "").strip()
    if not value or value in {"Not Detected", "Needs Verification", "N/A", "Unknown"}:
        return False
    if field in {"purchase_date", "invoice_date"}:
        return bool(re.fullmatch(r"\d{4}-\d{2}-\d{2}", value))
    return True


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--folder", default="data/kaggle_invoices")
    parser.add_argument("--limit", type=int, default=30)
    parser.add_argument("--out", default="reports_kaggle")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    folder = Path(args.folder)
    if not folder.exists():
        raise SystemExit(f"Folder not found: {folder}")

    files = sorted(p for p in folder.rglob("*") if p.suffix.lower() in EXTS)
    if not files:
        raise SystemExit(f"No invoice images/PDFs found in {folder}")
    random.Random(args.seed).shuffle(files)
    files = files[: args.limit]
    print(f"Testing {len(files)} file(s) from {folder} ...\n")

    extract_document_text = _import_extractor()

    rows: list[dict[str, str]] = []
    hits = {f: 0 for f in FIELDS}
    processed = 0
    failed = 0
    start = time.time()

    for i, path in enumerate(files, 1):
        try:
            result = extract_document_text(path.name, path.read_bytes())
        except Exception as exc:  # never crash the whole run on one file
            print(f"[{i}/{len(files)}] {path.name}: ERROR {exc}")
            failed += 1
            continue

        if not result.success:
            print(f"[{i}/{len(files)}] {path.name}: FAILED ({result.error_message})")
            failed += 1
            continue

        meta = result.to_metadata_dict()
        processed += 1
        row = {"file": path.name}
        found = 0
        for f in FIELDS:
            val = meta.get(f, "")
            ok = is_detected(f, val)
            hits[f] += int(ok)
            found += int(ok)
            row[f] = val if ok else ""
        rows.append(row)
        print(f"[{i}/{len(files)}] {path.name}: {found}/{len(FIELDS)} fields detected")

    if not processed:
        raise SystemExit("No file could be processed.")

    print(f"\n=== Detection rate ({processed} processed, {failed} failed, {time.time() - start:.0f}s) ===")
    summary = {}
    for f in FIELDS:
        pct = 100 * hits[f] / processed
        summary[f] = pct
        print(f"{f:<16} {hits[f]}/{processed}  ({pct:.1f}%)")
    avg = sum(summary.values()) / len(summary)
    print(f"\nAVERAGE DETECTION RATE: {avg:.1f}%")

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    with open(out_dir / "detection_rate.csv", "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=["file"] + FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    with open(out_dir / "detection_summary.csv", "w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        writer.writerow(["field", "detected", "processed", "percent"])
        for f in FIELDS:
            writer.writerow([f, hits[f], processed, f"{summary[f]:.1f}"])
    print(f"\nReports saved in {out_dir}/")


if __name__ == "__main__":
    main()
