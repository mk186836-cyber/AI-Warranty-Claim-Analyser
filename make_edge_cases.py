"""Create edge-case test images (blurry, rotated, missing fields) from sample invoices.

Run from your project root, AFTER generate_sample_invoices.py:
    python make_edge_cases.py

Output (in data/edge_cases/):
    blurry_invoice.jpg      - heavily blurred phone-photo style
    tilted_invoice.jpg      - slightly rotated and darkened
    missing_fields.png      - serial number and seller lines removed
    not_an_invoice.png      - random text, no invoice fields
"""

from __future__ import annotations

from pathlib import Path

from PIL import Image, ImageDraw, ImageEnhance, ImageFilter, ImageFont

SRC = Path("data/sample_invoices")
OUT = Path("data/edge_cases")


def _font(size: int):
    for name in ("DejaVuSans.ttf", "arial.ttf", "Arial.ttf", "LiberationSans-Regular.ttf"):
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            continue
    return ImageFont.load_default(size)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)

    base = Image.open(SRC / "invoice_07.png").convert("RGB")

    # 1. Blurry
    blurry = base.filter(ImageFilter.GaussianBlur(radius=2.2))
    blurry.save(OUT / "blurry_invoice.jpg", "JPEG", quality=60)

    # 2. Tilted + darker, like a phone photo
    tilted = base.rotate(3, expand=True, fillcolor=(235, 235, 235))
    tilted = ImageEnhance.Brightness(tilted).enhance(0.8)
    tilted.save(OUT / "tilted_invoice.jpg", "JPEG", quality=75)

    # 3. Missing fields (no serial number, no seller)
    lines = [
        "TAX INVOICE",
        "Invoice No: INV-2026-0999",
        "Invoice Date: 10/04/2026",
        "Customer Name: Test Customer",
        "Product Name: Sony Bravia 43 inch LED TV",
        "Qty: 1",
        "Total Amount: Rs. 41990",
    ]
    img = Image.new("RGB", (1240, 700), "white")
    draw = ImageDraw.Draw(img)
    font = _font(30)
    y = 50
    for line in lines:
        draw.text((60, y), line, fill="black", font=font)
        y += 55
    img.save(OUT / "missing_fields.png", "PNG")

    # 4. Not an invoice at all
    img2 = Image.new("RGB", (1240, 400), "white")
    draw2 = ImageDraw.Draw(img2)
    draw2.text((60, 60), "Hello, this is just a random note.", fill="black", font=font)
    draw2.text((60, 130), "Meeting at 5 PM tomorrow.", fill="black", font=font)
    img2.save(OUT / "not_an_invoice.png", "PNG")

    print(f"Edge-case files created in {OUT}/")
    for f in sorted(OUT.iterdir()):
        print(" -", f.name)


if __name__ == "__main__":
    main()
