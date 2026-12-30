"""SQLite persistence layer for the AI Warranty Claim Analyser."""

from __future__ import annotations

import json
import os
import sqlite3
import uuid
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator

BASE_DIR = Path(__file__).resolve().parent
DEFAULT_DB_PATH = BASE_DIR / "warranty_claims.db"


def get_db_path() -> Path:
    """Return the configured SQLite database file path."""
    env_path = os.getenv("DATABASE_PATH", "").strip()
    if env_path:
        path = Path(env_path)
        if not path.is_absolute():
            path = BASE_DIR / path
        return path
    return DEFAULT_DB_PATH


@contextmanager
def get_connection(db_path: Path | None = None) -> Iterator[sqlite3.Connection]:
    """Yield a SQLite connection with row_factory and foreign keys enabled."""
    target_path = db_path or get_db_path()
    target_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(target_path), check_same_thread=False)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON;")
    try:
        yield conn
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


def init_db(db_path: Path | None = None) -> None:
    """Create database tables and indexes if they do not exist, and migrate existing DBs."""
    with get_connection(db_path) as conn:
        conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS claims (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                claim_reference TEXT NOT NULL UNIQUE,
                customer_name TEXT NOT NULL,
                email TEXT NOT NULL,
                phone TEXT NOT NULL,
                product_name TEXT NOT NULL,
                product_category TEXT NOT NULL,
                serial_number TEXT NOT NULL,
                purchase_date TEXT NOT NULL,
                warranty_duration_months INTEGER NOT NULL,
                warranty_expiry_date TEXT NOT NULL,
                claim_date TEXT NOT NULL,
                problem_description TEXT NOT NULL,
                invoice_filename TEXT,
                invoice_path TEXT,
                extracted_text TEXT,
                extracted_invoice_number TEXT,
                extracted_purchase_date TEXT,
                extracted_product_details TEXT,
                warranty_status TEXT NOT NULL,
                is_warranty_valid INTEGER NOT NULL DEFAULT 0,
                risk_score INTEGER NOT NULL DEFAULT 0,
                risk_level TEXT NOT NULL,
                recommendation TEXT NOT NULL,
                rule_findings_json TEXT NOT NULL DEFAULT '[]',
                ai_findings_json TEXT NOT NULL DEFAULT '{}',
                ai_used INTEGER NOT NULL DEFAULT 0,
                missing_documents_json TEXT NOT NULL DEFAULT '[]',
                explanation TEXT NOT NULL,
                status TEXT NOT NULL DEFAULT 'Pending',
                admin_notes TEXT DEFAULT '',
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS claim_history (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                claim_id INTEGER NOT NULL,
                previous_status TEXT,
                new_status TEXT NOT NULL,
                changed_by TEXT NOT NULL DEFAULT 'System',
                notes TEXT DEFAULT '',
                created_at TEXT NOT NULL,
                FOREIGN KEY (claim_id) REFERENCES claims (id) ON DELETE CASCADE
            );

            CREATE INDEX IF NOT EXISTS idx_claims_status ON claims (status);
            CREATE INDEX IF NOT EXISTS idx_claims_serial ON claims (serial_number);
            CREATE INDEX IF NOT EXISTS idx_claims_email ON claims (email);
            CREATE INDEX IF NOT EXISTS idx_claims_invoice ON claims (extracted_invoice_number);
            CREATE INDEX IF NOT EXISTS idx_claims_created_at ON claims (created_at DESC);
            """
        )
        # Migrate: add new extracted metadata columns to existing databases that don't have them yet.
        existing_cols = {row[1] for row in conn.execute("PRAGMA table_info(claims)").fetchall()}
        new_cols = [
            ("extracted_invoice_date", "TEXT DEFAULT ''"),
            ("extracted_product_name", "TEXT DEFAULT ''"),
            ("extracted_model_number", "TEXT DEFAULT ''"),
            ("extracted_serial_number", "TEXT DEFAULT ''"),
            ("extracted_customer_name", "TEXT DEFAULT ''"),
            ("extracted_seller_details", "TEXT DEFAULT ''"),
        ]
        for col_name, col_def in new_cols:
            if col_name not in existing_cols:
                conn.execute(f"ALTER TABLE claims ADD COLUMN {col_name} {col_def}")


def generate_claim_reference() -> str:
    """Generate a human-readable unique claim reference."""
    date_part = datetime.now(timezone.utc).strftime("%Y%m%d")
    suffix = uuid.uuid4().hex[:6].upper()
    return f"CLM-{date_part}-{suffix}"


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")


def _row_to_dict(row: sqlite3.Row | None) -> dict[str, Any] | None:
    if row is None:
        return None
    data = dict(row)
    for json_field, default in (
        ("rule_findings_json", []),
        ("ai_findings_json", {}),
        ("missing_documents_json", []),
    ):
        raw_val = data.get(json_field)
        parsed_key = json_field.replace("_json", "")
        if isinstance(raw_val, str) and raw_val.strip():
            try:
                data[parsed_key] = json.loads(raw_val)
            except json.JSONDecodeError:
                data[parsed_key] = default
        else:
            data[parsed_key] = default
    data["is_warranty_valid"] = bool(data.get("is_warranty_valid", 0))
    data["ai_used"] = bool(data.get("ai_used", 0))
    return data


def create_claim(claim_data: dict[str, Any], db_path: Path | None = None) -> tuple[int, str]:
    """Persist a new warranty claim and create an initial audit log entry."""
    init_db(db_path)
    now = _utc_now_iso()
    claim_ref = claim_data.get("claim_reference") or generate_claim_reference()
    initial_status = claim_data.get("status", "Pending")

    with get_connection(db_path) as conn:
        cursor = conn.execute(
            """
            INSERT INTO claims (
                claim_reference, customer_name, email, phone,
                product_name, product_category, serial_number,
                purchase_date, warranty_duration_months, warranty_expiry_date, claim_date,
                problem_description, invoice_filename, invoice_path,
                extracted_text, extracted_invoice_number, extracted_purchase_date,
                extracted_product_details,
                extracted_invoice_date, extracted_product_name, extracted_model_number,
                extracted_serial_number, extracted_customer_name, extracted_seller_details,
                warranty_status, is_warranty_valid,
                risk_score, risk_level, recommendation,
                rule_findings_json, ai_findings_json, ai_used,
                missing_documents_json, explanation, status, admin_notes,
                created_at, updated_at
            ) VALUES (
                ?, ?, ?, ?,
                ?, ?, ?,
                ?, ?, ?, ?,
                ?, ?, ?,
                ?, ?, ?,
                ?,
                ?, ?, ?,
                ?, ?, ?,
                ?, ?,
                ?, ?, ?,
                ?, ?, ?,
                ?, ?, ?, ?,
                ?, ?
            )
            """,
            (
                claim_ref,
                claim_data["customer_name"].strip(),
                claim_data["email"].strip(),
                claim_data["phone"].strip(),
                claim_data["product_name"].strip(),
                claim_data["product_category"].strip(),
                claim_data["serial_number"].strip(),
                claim_data["purchase_date"],
                int(claim_data["warranty_duration_months"]),
                claim_data["warranty_expiry_date"],
                claim_data["claim_date"],
                claim_data["problem_description"].strip(),
                claim_data.get("invoice_filename", ""),
                claim_data.get("invoice_path", ""),
                claim_data.get("extracted_text", ""),
                claim_data.get("extracted_invoice_number", ""),
                claim_data.get("extracted_purchase_date", ""),
                claim_data.get("extracted_product_details", ""),
                claim_data.get("extracted_invoice_date", ""),
                claim_data.get("extracted_product_name", ""),
                claim_data.get("extracted_model_number", ""),
                claim_data.get("extracted_serial_number", ""),
                claim_data.get("extracted_customer_name", ""),
                claim_data.get("extracted_seller_details", ""),
                claim_data["warranty_status"],
                1 if claim_data.get("is_warranty_valid") else 0,
                int(claim_data.get("risk_score", 0)),
                claim_data["risk_level"],
                claim_data["recommendation"],
                json.dumps(claim_data.get("rule_findings", [])),
                json.dumps(claim_data.get("ai_findings", {})),
                1 if claim_data.get("ai_used") else 0,
                json.dumps(claim_data.get("missing_documents", [])),
                claim_data["explanation"],
                initial_status,
                claim_data.get("admin_notes", ""),
                now,
                now,
            ),
        )
        claim_id = int(cursor.lastrowid)
        conn.execute(
            """
            INSERT INTO claim_history (claim_id, previous_status, new_status, changed_by, notes, created_at)
            VALUES (?, ?, ?, ?, ?, ?)
            """,
            (
                claim_id,
                None,
                initial_status,
                "Customer Portal",
                f"Claim submitted. Advisory recommendation: {claim_data['recommendation']} (Risk {claim_data.get('risk_score', 0)}/100).",
                now,
            ),
        )
    return claim_id, claim_ref


def get_claim_by_id(claim_id: int, db_path: Path | None = None) -> dict[str, Any] | None:
    """Fetch a single claim by primary key."""
    init_db(db_path)
    with get_connection(db_path) as conn:
        row = conn.execute("SELECT * FROM claims WHERE id = ?", (claim_id,)).fetchone()
    return _row_to_dict(row)


def get_all_claims(
    status_filter: str | None = None,
    risk_filter: str | None = None,
    search_query: str | None = None,
    limit: int | None = None,
    db_path: Path | None = None,
) -> list[dict[str, Any]]:
    """Query claims with optional status, risk level, and text search filters."""
    init_db(db_path)
    query = "SELECT * FROM claims WHERE 1=1"
    params: list[Any] = []

    if status_filter and status_filter != "All":
        query += " AND status = ?"
        params.append(status_filter)

    if risk_filter and risk_filter != "All":
        query += " AND risk_level = ?"
        params.append(risk_filter)

    if search_query and search_query.strip():
        term = f"%{search_query.strip()}%"
        query += (
            " AND (claim_reference LIKE ? OR customer_name LIKE ? OR email LIKE ? "
            "OR product_name LIKE ? OR serial_number LIKE ? OR extracted_invoice_number LIKE ?)"
        )
        params.extend([term] * 6)

    query += " ORDER BY id DESC"
    if limit is not None and limit > 0:
        query += " LIMIT ?"
        params.append(int(limit))

    with get_connection(db_path) as conn:
        rows = conn.execute(query, params).fetchall()
    return [_row_to_dict(r) for r in rows if r is not None]


def update_claim_status(
    claim_id: int,
    new_status: str,
    admin_notes: str = "",
    changed_by: str = "Admin Reviewer",
    db_path: Path | None = None,
) -> bool:
    """Update a claim's review status and record the change in claim_history."""
    init_db(db_path)
    existing = get_claim_by_id(claim_id, db_path)
    if not existing:
        return False

    now = _utc_now_iso()
    prev_status = existing["status"]
    with get_connection(db_path) as conn:
        conn.execute(
            """
            UPDATE claims
            SET status = ?, admin_notes = ?, updated_at = ?
            WHERE id = ?
            """,
            (new_status, admin_notes.strip(), now, claim_id),
        )
        conn.execute(
            """
            INSERT INTO claim_history (claim_id, previous_status, new_status, changed_by, notes, created_at)
            VALUES (?, ?, ?, ?, ?, ?)
            """,
            (
                claim_id,
                prev_status,
                new_status,
                changed_by,
                admin_notes.strip() or f"Status updated from {prev_status} to {new_status}.",
                now,
            ),
        )
    return True


def get_claim_history(claim_id: int, db_path: Path | None = None) -> list[dict[str, Any]]:
    """Return chronological audit history for a specific claim."""
    init_db(db_path)
    with get_connection(db_path) as conn:
        rows = conn.execute(
            "SELECT * FROM claim_history WHERE claim_id = ? ORDER BY id DESC",
            (claim_id,),
        ).fetchall()
    return [dict(r) for r in rows]


def get_dashboard_stats(db_path: Path | None = None) -> dict[str, int]:
    """Return aggregate counts for the executive dashboard."""
    init_db(db_path)
    with get_connection(db_path) as conn:
        row = conn.execute(
            """
            SELECT
                COUNT(*) AS total_claims,
                SUM(CASE WHEN status = 'Approved' THEN 1 ELSE 0 END) AS approved_claims,
                SUM(CASE WHEN status = 'Rejected' THEN 1 ELSE 0 END) AS rejected_claims,
                SUM(CASE WHEN status = 'Pending' THEN 1 ELSE 0 END) AS pending_claims,
                SUM(CASE WHEN status = 'Manual Review' THEN 1 ELSE 0 END) AS manual_review_claims
            FROM claims
            """
        ).fetchone()
    if not row:
        return {
            "total_claims": 0,
            "approved_claims": 0,
            "rejected_claims": 0,
            "pending_claims": 0,
            "manual_review_claims": 0,
        }
    return {
        "total_claims": int(row["total_claims"] or 0),
        "approved_claims": int(row["approved_claims"] or 0),
        "rejected_claims": int(row["rejected_claims"] or 0),
        "pending_claims": int(row["pending_claims"] or 0),
        "manual_review_claims": int(row["manual_review_claims"] or 0),
    }


def find_potential_duplicates(
    serial_number: str,
    email: str,
    product_name: str,
    invoice_number: str = "",
    db_path: Path | None = None,
) -> list[dict[str, Any]]:
    """Find existing claims sharing serial number, invoice number, or email+product."""
    init_db(db_path)
    serial_clean = serial_number.strip().lower()
    email_clean = email.strip().lower()
    product_clean = product_name.strip().lower()
    invoice_clean = invoice_number.strip().lower()

    conditions: list[str] = []
    params: list[str] = []

    if serial_clean and serial_clean not in {"na", "n/a", "none", "unknown"}:
        conditions.append("LOWER(TRIM(serial_number)) = ?")
        params.append(serial_clean)

    if email_clean and product_clean:
        conditions.append("(LOWER(TRIM(email)) = ? AND LOWER(TRIM(product_name)) = ?)")
        params.extend([email_clean, product_clean])

    if invoice_clean and invoice_clean not in {
        "na",
        "n/a",
        "none",
        "unknown",
        "not detected",
        "needs verification",
    }:
        conditions.append("LOWER(TRIM(extracted_invoice_number)) = ?")
        params.append(invoice_clean)

    if not conditions:
        return []

    sql = f"SELECT * FROM claims WHERE {' OR '.join(conditions)} ORDER BY id DESC LIMIT 10"
    with get_connection(db_path) as conn:
        rows = conn.execute(sql, params).fetchall()
    return [_row_to_dict(r) for r in rows if r is not None]
