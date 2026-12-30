"""Measure OCR extraction accuracy against data/ground_truth.json.

Run from your project root (after generate_sample_invoices.py):
    python evaluate_ocr.py

Optional:
    python evaluate_ocr.py --invoices data/sample_invoices --truth data/ground_truth.json

Outputs a per-field accuracy table and saves reports/ocr_accuracy_report.json + .csv
"""

from __future__ import annotations

import argparse
import csv
import json
import re
import sys
from pathlib import Path


def _import_extractor():
    """Import extract_document_text from ocr_engine.py wherever it lives in the project."""
    try:
        from ocr_engine import extract_document_text  # type: ignore
        return extract_document_text
    except ImportError:
        pass
    for candidate in Path(".").rglob("ocr_engine.py"):
        if any(part in {"venv", ".venv", "site-packages", "node_modules"} for part in candidate.parts):
            continue
        sys.path.insert(0, str(candidate.parent.resolve()))
        from ocr_engine import extract_document_text  # type: ignore
        print(f"Using ocr_engine from: {candidate}")
        return extract_document_text
    raise SystemExit("ocr_engine.py not found. Run this script from your project root.")


def norm(value: str) -> str:
    """Lowercase and keep only letters/digits for forgiving comparison."""
    return re.sub(r"[^a-z0-9]", "", (value or "").lower())


def match(field: str, expected: str, extracted: dict[str, str]) -> tuple[bool, str]:
    """Return (is_match, extracted_value_used) for one field."""
    if field == "seller_name":
        got = extracted.get("seller_details", "")
        return norm(expected) in norm(got), got
    if field == "purchase_date":
        got = extracted.get("purchase_date", "")
        return got.strip() == expected, got
    got = extracted.get(field, "")
    if field in {"product_name", "customer_name"}:
        e, g = norm(expected), norm(got)
        return bool(g) and (e == g or e in g or g in e), got
    return norm(got) == norm(expected), got


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--invoices", default="data/sample_invoices")
    parser.add_argument("--truth", default="data/ground_truth.json")
    parser.add_argument("--out", default="reports")
    args = parser.parse_args()

    extract_document_text = _import_extractor()

    invoices_dir = Path(args.invoices)
    truth = json.loads(Path(args.truth).read_text(encoding="utf-8"))

    rows: list[dict[str, str]] = []
    field_hits: dict[str, int] = {}
    field_total: dict[str, int] = {}

    for filename, expected in truth.items():
        path = invoices_dir / filename
        if not path.exists():
            print(f"[SKIP] {filename} not found")
            continue

        result = extract_document_text(filename, path.read_bytes())
        if not result.success:
            print(f"[FAIL] {filename}: {result.error_message}")
        extracted = result.to_metadata_dict() if result.success else {}

        file_hits = 0
        for field, exp_val in expected.items():
            ok, got = match(field, exp_val, extracted)
            field_total[field] = field_total.get(field, 0) + 1
            field_hits[field] = field_hits.get(field, 0) + int(ok)
            file_hits += int(ok)
            rows.append(
                {
                    "file": filename,
                    "field": field,
                    "expected": exp_val,
                    "extracted": got,
                    "correct": "YES" if ok else "NO",
                }
            )
        print(f"{filename:<18} {file_hits}/{len(expected)} fields correct")

    if not field_total:
        raise SystemExit("No invoices evaluated. Check --invoices and --truth paths.")

    total_hits = sum(field_hits.values())
    total = sum(field_total.values())

    print("\n=== Accuracy per field ===")
    per_field = {}
    for field in field_total:
        pct = 100 * field_hits[field] / field_total[field]
        per_field[field] = round(pct, 1)
        print(f"{field:<16} {field_hits[field]}/{field_total[field]}  ({pct:.1f}%)")
    overall = 100 * total_hits / total
    print(f"\nOVERALL ACCURACY: {total_hits}/{total} = {overall:.1f}%")

    print("\n=== Mismatches ===")
    for row in rows:
        if row["correct"] == "NO":
            print(f"{row['file']} | {row['field']} | expected: {row['expected']!r} | got: {row['extracted']!r}")

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "ocr_accuracy_report.json").write_text(
        json.dumps({"overall_accuracy_percent": round(overall, 1), "per_field_percent": per_field, "details": rows}, indent=2),
        encoding="utf-8",
    )
    with open(out_dir / "ocr_accuracy_report.csv", "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=["file", "field", "expected", "extracted", "correct"])
        writer.writeheader()
        writer.writerows(rows)
    print(f"\nReports saved in {out_dir}/")


if __name__ == "__main__":
    main()
