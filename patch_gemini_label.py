"""Change the Gemini labels in app.py to 'Future Use'.

Run from the project root (same folder as app.py):
    python patch_gemini_label.py

A backup is saved as app.py.bak before anything is changed.
"""

from pathlib import Path
import shutil

APP = Path("app.py")
if not APP.exists():
    raise SystemExit("app.py not found. Run this from your project folder.")

REPLACEMENTS = [
    ("'Optional (Off)'", "'Future Use'"),
    ("'Not Configured \u2014 Rule Engine Only'", "'Future Use'"),
    ("AI-Generated Findings (Optional Gemini)", "AI-Generated Findings (Future Use)"),
]

text = APP.read_text(encoding="utf-8")
shutil.copy(APP, "app.py.bak")

changed = 0
for old, new in REPLACEMENTS:
    count = text.count(old)
    if count:
        text = text.replace(old, new)
        changed += count
        print(f"OK   {old}  ->  {new}  ({count}x)")
    else:
        print(f"SKIP {old}  (not found, maybe already changed)")

APP.write_text(text, encoding="utf-8")
print(f"\nDone. {changed} change(s) made. Backup: app.py.bak")
print("Now refresh the browser (F5) or restart: python -m streamlit run app.py")
