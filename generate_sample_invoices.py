"""Generate 10 fictional sample invoices (PDF/JPG/PNG) and a ground_truth.json.

Run from your project root:
    pip install reportlab pillow
    python generate_sample_invoices.py

Output:
    data/sample_invoices/invoice_01.pdf ... invoice_10.(pdf|jpg|png)
    data/ground_truth.json
"""

from __future__ import annotations

import json
from pathlib import Path

from PIL import Image, ImageDraw, ImageFilter, ImageFont
from reportlab.lib.pagesizes import A4
from reportlab.pdfgen import canvas

OUT_DIR = Path("data/sample_invoices")
GROUND_TRUTH_PATH = Path("data/ground_truth.json")

# All data below is fictional.
INVOICES = [
    {
        "file": "invoice_01.pdf",
        "seller": "TechMart Electronics",
        "address": "12 MG Road, Bengaluru, Karnataka 560001",
        "gstin": "29ABCDE1234F1Z5",
        "invoice_number": "INV-2026-0101",
        "date_label": "Invoice Date",
        "date_text": "15/03/2026",
        "date_iso": "2026-03-15",
        "customer": "Rahul Sharma",
        "product": "Samsung Galaxy M34 5G",
        "model": "SM-M346B",
        "serial": "R58T123ABCD",
        "amount": "18999",
    },
    {
        "file": "invoice_02.pdf",
        "seller": "Digital Plaza",
        "address": "45 Connaught Place, New Delhi 110001",
        "gstin": "07PQRSX5678L1Z2",
        "invoice_number": "INV-2026-0102",
        "date_label": "Date of Purchase",
        "date_text": "2026-01-22",
        "date_iso": "2026-01-22",
        "customer": "Priya Verma",
        "product": "Apple iPhone 14",
        "model": "MPUR3HN",
        "serial": "FK7X92LM41Q",
        "amount": "62900",
    },
    {
        "file": "invoice_03.pdf",
        "seller": "Sharma Home Appliances",
        "address": "88 Sector 17, Chandigarh 160017",
        "gstin": "04LMNOP9012Q1Z8",
        "invoice_number": "BILL-45821",
        "date_label": "Purchase Date",
        "date_text": "12 March 2026",
        "date_iso": "2026-03-12",
        "customer": "Amit Kumar",
        "product": "LG 260L Double Door Refrigerator",
        "model": "GL-S292RDSX",
        "serial": "LG260RF778431",
        "amount": "27490",
    },
    {
        "file": "invoice_04.pdf",
        "seller": "Gupta Mobile Zone",
        "address": "21 Civil Lines, Rohtak, Haryana 124001",
        "gstin": "06GHIJK3456M1Z1",
        "invoice_number": "INV-7731",
        "date_label": "Invoice Date",
        "date_text": "05-02-2026",
        "date_iso": "2026-02-05",
        "customer": "Sneha Gupta",
        "product": "OnePlus Nord CE 3",
        "model": "CPH2569",
        "serial": "OP3CE55021987",
        "amount": "24999",
    },
    {
        "file": "invoice_05.pdf",
        "seller": "Bright Computers",
        "address": "9 Nehru Place, New Delhi 110019",
        "gstin": "07UVWXY7890R1Z4",
        "invoice_number": "INV-2026-0105",
        "date_label": "Date of Purchase",
        "date_text": "28/12/2025",
        "date_iso": "2025-12-28",
        "customer": "Vikas Singh",
        "product": "HP Pavilion 15 Laptop",
        "model": "15-EG2004TU",
        "serial": "5CD3141K9Z",
        "amount": "54990",
    },
    {
        "file": "invoice_06.pdf",
        "seller": "CoolAir Services",
        "address": "5 Station Road, Jaipur, Rajasthan 302006",
        "gstin": "08ABCPQ2468S1Z9",
        "invoice_number": "CA-20260606",
        "date_label": "Invoice Date",
        "date_text": "June 6, 2026",
        "date_iso": "2026-06-06",
        "customer": "Neha Joshi",
        "product": "Voltas 1.5 Ton Split AC",
        "model": "183V-CZT",
        "serial": "VLT15AC662910",
        "amount": "33990",
    },
    {
        "file": "invoice_07.png",
        "seller": "Metro Electronics",
        "address": "77 Park Street, Kolkata 700016",
        "gstin": "19DEFGH1357T1Z6",
        "invoice_number": "INV-2026-0107",
        "date_label": "Invoice Date",
        "date_text": "10/04/2026",
        "date_iso": "2026-04-10",
        "customer": "Arjun Mehta",
        "product": "Sony Bravia 43 inch LED TV",
        "model": "KD-43X75L",
        "serial": "SN4375L009812",
        "amount": "41990",
    },
    {
        "file": "invoice_08.jpg",
        "seller": "Smart Gadgets Hub",
        "address": "33 FC Road, Pune, Maharashtra 411004",
        "gstin": "27JKLMN2468U1Z3",
        "invoice_number": "SGH-88120",
        "date_label": "Date of Purchase",
        "date_text": "2026-05-18",
        "date_iso": "2026-05-18",
        "customer": "Kavita Desai",
        "product": "Boat Airdopes 141",
        "model": "AD141",
        "serial": "BT141X5520731",
        "amount": "1299",
    },
    {
        "file": "invoice_09.png",
        "seller": "Kumar Brothers Traders",
        "address": "14 Gandhi Market, Hisar, Haryana 125001",
        "gstin": "06OPQRS9753V1Z7",
        "invoice_number": "INV-2026-0109",
        "date_label": "Purchase Date",
        "date_text": "20/02/2026",
        "date_iso": "2026-02-20",
        "customer": "Manoj Kumar",
        "product": "Bajaj Mixer Grinder 750W",
        "model": "GX-8",
        "serial": "BJ750MG310456",
        "amount": "3499",
    },
    {
        "file": "invoice_10.jpg",
        "seller": "Urban Appliances",
        "address": "62 Residency Road, Hyderabad 500003",
        "gstin": "36TUVWX8642Y1Z0",
        "invoice_number": "UA-2026-1010",
        "date_label": "Invoice Date",
        "date_text": "01 Nov 2026",
        "date_iso": "2026-11-01",
        "customer": "Deepak Reddy",
        "product": "IFB 7 Kg Front Load Washing Machine",
        "model": "SENATOR-SXS",
        "serial": "IFB7FL905512",
        "amount": "32490",
    },
]


def build_lines(inv: dict) -> list[str]:
    """Return the invoice as plain text lines (same layout for PDF and image)."""
    return [
        inv["seller"],
        inv["address"],
        f"GSTIN: {inv['gstin']}",
        "TAX INVOICE",
        "",
        f"Invoice No: {inv['invoice_number']}",
        f"{inv['date_label']}: {inv['date_text']}",
        f"Customer Name: {inv['customer']}",
        "",
        f"Sold By: {inv['seller']}",
        inv["address"],
        "",
        f"Product Name: {inv['product']}",
        f"Model No: {inv['model']}",
        f"Serial No: {inv['serial']}",
        "Qty: 1",
        f"Total Amount: Rs. {inv['amount']}",
        "",
        "Warranty: 1 Year",
        "Thank you for shopping with us!",
    ]


def write_pdf(path: Path, lines: list[str]) -> None:
    c = canvas.Canvas(str(path), pagesize=A4)
    _, height = A4
    y = height - 60
    for line in lines:
        is_title = line == "TAX INVOICE"
        c.setFont("Helvetica-Bold" if is_title else "Helvetica", 16 if is_title else 12)
        if line:
            c.drawString(50, y, line)
        y -= 24
    c.save()


def _load_font(size: int) -> ImageFont.ImageFont:
    for name in ("DejaVuSans.ttf", "arial.ttf", "Arial.ttf", "LiberationSans-Regular.ttf"):
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            continue
    return ImageFont.load_default(size)


def write_image(path: Path, lines: list[str], blur: bool = False) -> None:
    width, height = 1240, 1100
    img = Image.new("RGB", (width, height), "white")
    draw = ImageDraw.Draw(img)
    font = _load_font(30)
    y = 50
    for line in lines:
        if line:
            draw.text((60, y), line, fill="black", font=font)
        y += 48
    if blur:
        img = img.filter(ImageFilter.GaussianBlur(radius=0.7))
    if path.suffix.lower() == ".jpg":
        img.save(path, "JPEG", quality=85)
    else:
        img.save(path, "PNG")


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    GROUND_TRUTH_PATH.parent.mkdir(parents=True, exist_ok=True)

    ground_truth: dict[str, dict[str, str]] = {}
    for inv in INVOICES:
        path = OUT_DIR / inv["file"]
        lines = build_lines(inv)
        suffix = path.suffix.lower()
        if suffix == ".pdf":
            write_pdf(path, lines)
        else:
            # invoice_08 is slightly blurred to mimic a real phone photo.
            write_image(path, lines, blur=(inv["file"] == "invoice_08.jpg"))

        ground_truth[inv["file"]] = {
            "invoice_number": inv["invoice_number"],
            "purchase_date": inv["date_iso"],
            "product_name": inv["product"],
            "model_number": inv["model"],
            "serial_number": inv["serial"],
            "customer_name": inv["customer"],
            "seller_name": inv["seller"],
        }

    GROUND_TRUTH_PATH.write_text(json.dumps(ground_truth, indent=2), encoding="utf-8")
    print(f"Created {len(INVOICES)} invoices in {OUT_DIR}/")
    print(f"Ground truth saved to {GROUND_TRUTH_PATH}")


if __name__ == "__main__":
    main()
