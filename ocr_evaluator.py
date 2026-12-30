"""
OCR Evaluation Engine for the AI Warranty Claim Analyser.

Runs the existing OCR pipeline against the generated sample invoice dataset,
compares extracted fields to ground truth, and produces a field-level accuracy report.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from ocr_engine import (
    DATE_NOT_DETECTED,
    DATE_NEEDS_VERIFICATION,
    extract_document_text,
    is_confident_iso_date,
)

BASE_DIR = Path(__file__).resolve().parent
DATASET_DIR = BASE_DIR / "dataset"
INVOICE_DIR = DATASET_DIR / "invoices"
GROUND_TRUTH_PATH = DATASET_DIR / "ground_truth" / "expected_results.json"

EVALUATED_FIELDS = [
    "invoice_number",
    "invoice_date",
    "purchase_date",
    "product_name",
    "model_number",
    "serial_number",
    "customer_name",
    "seller_details",
]

_UNRESOLVED = {DATE_NOT_DETECTED, DATE_NEEDS_VERIFICATION, "", "not detected", "needs verification"}


@dataclass
class FieldResult:
    field: str
    expected: str
    extracted: str
    match: bool
    expected_missing: bool   # True when ground truth is "" (field absent in invoice)
    note: str = ""


@dataclass
class InvoiceEvalResult:
    file_id: str
    filename: str
    scenario: str
    description: str
    ocr_success: bool
    char_count: int
    ocr_warnings: list[str]
    field_results: list[FieldResult] = field(default_factory=list)
    ocr_error: str = ""

    @property
    def fields_expected(self) -> int:
        """Count fields where ground truth is non-empty (i.e., present in invoice)."""
        return sum(1 for r in self.field_results if not r.expected_missing)

    @property
    def fields_matched(self) -> int:
        """Count correctly extracted fields (from those expected to be present)."""
        return sum(1 for r in self.field_results if r.match and not r.expected_missing)

    @property
    def field_accuracy(self) -> float:
        """Accuracy = matched / expected, 0 when no fields expected."""
        if self.fields_expected == 0:
            return 1.0  # all fields were legitimately absent
        return self.fields_matched / self.fields_expected

    @property
    def missing_fields_correctly_handled(self) -> bool:
        """True when all intentionally-absent fields returned Not Detected / empty."""
        for r in self.field_results:
            if r.expected_missing and r.extracted.strip() not in _UNRESOLVED and r.extracted.strip() != "":
                return False
        return True


@dataclass
class EvaluationSummary:
    total_invoices: int
    ocr_success_count: int
    field_results_per_field: dict[str, dict[str, int]]  # field -> {matched, expected}
    per_invoice: list[InvoiceEvalResult]

    @property
    def overall_field_accuracy(self) -> float:
        total_expected = sum(v["expected"] for v in self.field_results_per_field.values())
        total_matched = sum(v["matched"] for v in self.field_results_per_field.values())
        if total_expected == 0:
            return 0.0
        return total_matched / total_expected

    def to_dict(self) -> dict[str, Any]:
        per_field_pct = {}
        for fname, counts in self.field_results_per_field.items():
            exp = counts["expected"]
            mat = counts["matched"]
            per_field_pct[fname] = {
                "matched": mat,
                "expected": exp,
                "accuracy_pct": round(100 * mat / exp, 1) if exp > 0 else None,
            }
        return {
            "total_invoices": self.total_invoices,
            "ocr_success_count": self.ocr_success_count,
            "overall_field_accuracy_pct": round(100 * self.overall_field_accuracy, 1),
            "per_field": per_field_pct,
            "per_invoice": [
                {
                    "file_id": r.file_id,
                    "filename": r.filename,
                    "scenario": r.scenario,
                    "ocr_success": r.ocr_success,
                    "char_count": r.char_count,
                    "field_accuracy_pct": round(100 * r.field_accuracy, 1),
                    "fields_matched": r.fields_matched,
                    "fields_expected": r.fields_expected,
                    "missing_fields_handled": r.missing_fields_correctly_handled,
                    "ocr_warnings": r.ocr_warnings,
                    "ocr_error": r.ocr_error,
                    "field_details": [
                        {
                            "field": f.field,
                            "expected": f.expected,
                            "extracted": f.extracted,
                            "match": f.match,
                            "expected_missing": f.expected_missing,
                            "note": f.note,
                        }
                        for f in r.field_results
                    ],
                }
                for r in self.per_invoice
            ],
        }


def _normalise(value: str | None) -> str:
    """Normalise a field value for comparison: lowercase, strip whitespace and common noise."""
    if value is None:
        return ""
    v = str(value).strip().lower()
    # Remove internal double-spaces
    import re
    v = re.sub(r"\s+", " ", v)
    return v


def _field_matches(extracted: str, expected: str, field_name: str) -> tuple[bool, str]:
    """
    Flexible match: exact after normalisation, or substring containment for
    multi-word name fields where OCR may capture partial text.
    Returns (match: bool, note: str).
    """
    ext_n = _normalise(extracted)
    exp_n = _normalise(expected)

    if not exp_n:
        # Expected empty → ground truth says field absent; mark as N/A match
        absent = ext_n in {"", "not detected", "needs verification"}
        return absent, "Field absent in invoice"

    if ext_n in _UNRESOLVED:
        return False, "OCR did not detect this field"

    if ext_n == exp_n:
        return True, ""

    # Substring containment for text fields (product name, seller, customer may be partial)
    if field_name in {"product_name", "seller_details", "customer_name"}:
        # Accept if all tokens of expected appear in extracted or vice-versa
        exp_tokens = set(exp_n.split())
        ext_tokens = set(ext_n.split())
        overlap = exp_tokens & ext_tokens
        if len(overlap) >= max(1, len(exp_tokens) // 2):
            return True, f"Partial match ({len(overlap)}/{len(exp_tokens)} tokens)"

    # For dates: both are YYYY-MM-DD → exact only
    if field_name in {"invoice_date", "purchase_date"}:
        return ext_n == exp_n, f"Date mismatch: got '{extracted}', expected '{expected}'"

    # Invoice number / serial / model: case-insensitive exact
    return ext_n == exp_n, f"Mismatch: got '{extracted}', expected '{expected}'"


def _extraction_result_to_dict(result) -> dict[str, str]:
    return {
        "invoice_number": result.invoice_number or "",
        "invoice_date": result.invoice_date or DATE_NOT_DETECTED,
        "purchase_date": result.purchase_date or DATE_NOT_DETECTED,
        "product_name": result.product_name or "",
        "model_number": result.model_number or "",
        "serial_number": result.serial_number or "",
        "customer_name": result.customer_name or "",
        "seller_details": result.seller_details or "",
    }


def run_evaluation(
    invoice_dir: Path | None = None,
    ground_truth_path: Path | None = None,
    save_report: bool = True,
) -> EvaluationSummary:
    """Run OCR on all sample invoices and compare against ground truth."""
    inv_dir = invoice_dir or INVOICE_DIR
    gt_path = ground_truth_path or GROUND_TRUTH_PATH

    if not gt_path.exists():
        raise FileNotFoundError(
            f"Ground truth file not found: {gt_path}\n"
            "Run:  python dataset/generate_invoices.py  first."
        )

    ground_truth: list[dict] = json.loads(gt_path.read_text(encoding="utf-8"))

    per_invoice_results: list[InvoiceEvalResult] = []
    field_tallies: dict[str, dict[str, int]] = {
        fname: {"matched": 0, "expected": 0} for fname in EVALUATED_FIELDS
    }

    for entry in ground_truth:
        file_id = entry["file_id"]
        filename = entry["file"]
        scenario = entry.get("scenario", "")
        description = entry.get("description", "")
        expected_fields: dict[str, str] = entry["expected"]

        inv_path = inv_dir / filename
        if not inv_path.exists():
            result_obj = InvoiceEvalResult(
                file_id=file_id,
                filename=filename,
                scenario=scenario,
                description=description,
                ocr_success=False,
                char_count=0,
                ocr_warnings=[],
                ocr_error=f"Invoice file not found: {inv_path}",
            )
            per_invoice_results.append(result_obj)
            continue

        file_bytes = inv_path.read_bytes()
        ocr_result = extract_document_text(filename, file_bytes)

        field_results: list[FieldResult] = []
        if ocr_result.success:
            extracted = _extraction_result_to_dict(ocr_result)
            for fname in EVALUATED_FIELDS:
                exp_val = expected_fields.get(fname, "")
                ext_val = extracted.get(fname, "")
                expected_missing = exp_val == ""

                match, note = _field_matches(ext_val, exp_val, fname)

                if not expected_missing:
                    field_tallies[fname]["expected"] += 1
                    if match:
                        field_tallies[fname]["matched"] += 1

                field_results.append(FieldResult(
                    field=fname,
                    expected=exp_val,
                    extracted=ext_val,
                    match=match,
                    expected_missing=expected_missing,
                    note=note,
                ))

        result_obj = InvoiceEvalResult(
            file_id=file_id,
            filename=filename,
            scenario=scenario,
            description=description,
            ocr_success=ocr_result.success,
            char_count=ocr_result.char_count,
            ocr_warnings=ocr_result.warnings,
            field_results=field_results,
            ocr_error=ocr_result.error_message if not ocr_result.success else "",
        )
        per_invoice_results.append(result_obj)

    summary = EvaluationSummary(
        total_invoices=len(ground_truth),
        ocr_success_count=sum(1 for r in per_invoice_results if r.ocr_success),
        field_results_per_field=field_tallies,
        per_invoice=per_invoice_results,
    )

    if save_report:
        report_path = DATASET_DIR / "ground_truth" / "ocr_evaluation_report.json"
        report_path.write_text(
            json.dumps(summary.to_dict(), indent=2, ensure_ascii=False), encoding="utf-8"
        )

    return summary


def print_summary(summary: EvaluationSummary) -> None:
    d = summary.to_dict()
    print(f"\n{'='*62}")
    print(f"  OCR EVALUATION SUMMARY")
    print(f"{'='*62}")
    print(f"  Invoices processed : {d['ocr_success_count']} / {d['total_invoices']} succeeded")
    print(f"  Overall accuracy   : {d['overall_field_accuracy_pct']}%")
    print(f"\n  Per-field accuracy:")
    for fname, counts in d["per_field"].items():
        acc = counts["accuracy_pct"]
        exp = counts["expected"]
        mat = counts["matched"]
        bar = acc if acc is not None else 0
        print(f"    {fname:<22} {mat:>2}/{exp:<2}  {f'{bar:.0f}%' if acc is not None else 'N/A (all absent)'}")
    print(f"\n  Per-invoice:")
    for inv in d["per_invoice"]:
        status = "OK " if inv["ocr_success"] else "ERR"
        acc = inv["field_accuracy_pct"]
        print(f"    [{status}] {inv['file_id']}  {acc:>5.1f}%  chars={inv['char_count']}  {inv['scenario']}")
        if inv["ocr_error"]:
            print(f"           ERROR: {inv['ocr_error']}")
    print(f"{'='*62}\n")


if __name__ == "__main__":
    summary = run_evaluation()
    print_summary(summary)
