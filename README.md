# AI Warranty Claim Analyser

A Streamlit web application that validates warranty claims. It reads purchase invoices (PDF, JPG, PNG) with OCR, auto-fills claim details, checks warranty validity, scores claim risk, and generates a PDF assessment report. A human reviewer makes the final decision.

## Features

- **Invoice upload and OCR**: PDF text extraction (PyPDF) and image OCR (Tesseract) for JPG/PNG invoices.
- **Automatic field extraction**: invoice number, purchase date, product name, model, serial number, customer name and seller details.
- **Form auto-fill**: customer name, product, serial number and purchase date are filled from the invoice. The user can verify and edit them.
- **Warranty validation**: calculates expiry date and checks whether the claim falls inside the warranty period.
- **Risk analysis**: rule-based risk score (0-100) with Low / Medium / High level, advisory recommendation and an explanation for each finding.
- **Duplicate detection**: flags repeated serial numbers, emails and invoice numbers from earlier claims.
- **Missing document checklist**: shows which proofs are provided or missing.
- **Claim history and admin panel**: search, filter, audit trail, and status updates (Pending / Approved / Rejected / Manual Review).
- **PDF assessment report**: downloadable report for every claim.
- **Optional Gemini AI insights**: off by default. The app runs fully locally with the rule engine.

## Tech Stack

Python, Streamlit, Tesseract OCR (pytesseract), Pillow, PyPDF, SQLite, ReportLab, Pandas, Pytest.

## Project Structure

```
app.py                       Streamlit UI
analyzer.py                  Warranty validation and risk rule engine
ocr_engine.py                PDF/image text extraction and invoice field parsing
database.py                  SQLite storage, claim history, duplicate checks
report_generator.py          PDF report generation
generate_sample_invoices.py  Creates 10 fictional invoices + ground_truth.json
evaluate_ocr.py              Measures OCR extraction accuracy
make_edge_cases.py           Creates blurry / tilted / incomplete test images
data/                        Sample invoices, edge cases, ground truth
reports/                     Accuracy report and generated PDF reports
uploads/                     Uploaded invoices
```

## Setup and Run

1. Install [Tesseract OCR](https://github.com/UB-Mannheim/tesseract/wiki). On Windows the default path `C:\Program Files\Tesseract-OCR\tesseract.exe` is detected automatically. Otherwise set `TESSERACT_CMD` in a `.env` file.
2. Create and activate a virtual environment, then install dependencies:
   ```
   python -m pip install -r requirements.txt
   ```
3. Start the app:
   ```
   python -m streamlit run app.py
   ```
4. Open `http://localhost:8501` in your browser.

Optional: add `GEMINI_API_KEY=your_key` to `.env` to enable Gemini AI insights.

## How to Use

1. Open **Submit & Analyse Claim** and upload an invoice.
2. Check the detected invoice details. Customer, product, serial number and purchase date are filled automatically.
3. Enter email, phone number and the problem description.
4. Click **Analyse & Submit Warranty Claim** to see the warranty status, risk score, recommendation and checklist, then download the PDF report.
5. Use **Admin & Claims Review** to inspect claims and record the final decision.

## Testing

```
python -m pytest
26 automated tests (tests/test_core.py) pass.
```

### OCR accuracy evaluation

```
python generate_sample_invoices.py
python evaluate_ocr.py
```

The evaluation compares extracted values with `data/ground_truth.json` for 10 fictional invoices (6 PDF, 2 PNG, 2 JPG) and saves results to `reports/ocr_accuracy_report.json` and `.csv`.

| Field | Accuracy |
|---|---|
| Invoice number | 10/10 (100%) |
| Purchase date | 10/10 (100%) |
| Product name | 10/10 (100%) |
| Model number | 10/10 (100%) |
| Serial number | 10/10 (100%) |
| Customer name | 10/10 (100%) |
| Seller name | 10/10 (100%) |
| **Overall** | **70/70 (100%)** |

Edge cases (blurry, tilted, missing fields, non-invoice image) can be created with `python make_edge_cases.py` and uploaded to check that the app handles them without crashing.

## Team Member Details
S.NO.       Name of Members        SIC ID                     Email ID                            Role                      Skills
 1          Mandeep Kaur           SIC202608864               mk186836@gmail.com                  Team Leader               Python
 2          Karishma               SIC202608871               karishmasingla270@gmail.com         Data Lead                 Python
 3          Kiran                  SIC202608851               kvashist704@gmail.com               Model Builder             Python
 4          Palak                  SIC202608774               palakmittal636@gmail.com            Research and Testing      Python
 5          Tarun                  SIC202607646               tarunbirla@gmail.com                Presentation and Demo     HTML and CSS
 
## Limitations

- The 100% result is on clean, synthetic invoices with a consistent layout. Real invoices with unusual layouts, stamps, handwriting or low-quality photos will give lower accuracy.
- Scanned PDFs with no text layer are not OCR-processed. Upload a JPG/PNG instead.
- Blurry or tilted photos can produce missing or incorrect fields. The app shows warnings and lets the user correct values before submitting.
- The risk score and recommendation are advisory. A human reviewer makes the final decision.
- Invoice date formats are interpreted day-first (DD/MM/YYYY) when ambiguous.
- The rule engine uses keyword matching and does not understand negation (e.g. "no physical damage" is still flagged).

## Screenshots

Add your screenshots to a `screenshots/` folder and link them here:

- Dashboard: `screenshots/dashboard.png`
- Claim submission with auto-filled form: `screenshots/claim_form.png`
- Analysis results: `screenshots/analysis.png`
- Admin panel: `screenshots/admin.png`
- PDF report: `screenshots/pdf_report.png`
- OCR accuracy report: `screenshots/accuracy.png`

## Disclaimer

All sample invoices, names and data in this project are fictional and used only for testing.

### Public dataset test (Kaggle)
Dataset: High Quality Invoice Images for OCR (Osama Hosam Abdellatif, Kaggle).
We ran the OCR parser on 15 random invoices (detection rate, not correctness):
seller details 73.3%, invoice number 60.0%, purchase date 6.7%, invoice date 6.7%,
product name 6.7%, serial number 0%, customer name 0% (average 21.9%).
The parser is built for warranty invoices with labels such as "Serial No" and "Purchase Date".
These generic business invoices use different labels and layouts, and usually have no serial number,
so detection is much lower. Supporting more invoice layouts is listed as future work.

## Future Scope
- Support more invoice layouts and train a layout-aware model.
- Better reading of blurry photos.
- Optional Gemini AI for smarter claim checks.
