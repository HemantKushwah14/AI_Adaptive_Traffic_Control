"""Compile AdaptiveTrafficRL_Complete_Summary.html to PDF using headless Chrome or Edge."""
import os
import shutil
import subprocess
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
OUTPUT_DIR = PROJECT_ROOT / "outputs"
HTML_PATH = OUTPUT_DIR / "AdaptiveTrafficRL_Complete_Summary.html"
PDF_ROOT_PATH = PROJECT_ROOT / "AdaptiveTrafficRL_Complete_Summary.pdf"
PDF_OUTPUT_PATH = OUTPUT_DIR / "AdaptiveTrafficRL_Complete_Summary.pdf"

def main():
    if not HTML_PATH.exists():
        print(f"Error: {HTML_PATH} does not exist.")
        return 1

    candidates = [
        r"C:\Program Files\Google\Chrome\Application\chrome.exe",
        r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
        r"C:\Program Files\Microsoft\Edge\Application\msedge.exe",
    ]
    browser = None
    for c in candidates:
        if Path(c).exists():
            browser = c
            break

    if not browser:
        print("Error: Chrome/Edge not found.")
        return 1

    print(f"Using browser: {browser}")
    user_data_dir = OUTPUT_DIR / "chrome_pdf_tmp"
    user_data_dir.mkdir(parents=True, exist_ok=True)

    cmd = [
        browser,
        "--headless=new",
        "--disable-gpu",
        "--no-sandbox",
        f"--user-data-dir={user_data_dir}",
        "--no-pdf-header-footer",
        f"--print-to-pdf={PDF_ROOT_PATH}",
        f"file:///{HTML_PATH.as_posix()}",
    ]

    print("Compiling PDF...")
    res = subprocess.run(cmd, capture_output=True, text=True, timeout=60)
    print("Return code:", res.returncode)
    if res.stderr:
        print("Stderr snippet:", res.stderr.strip()[:300])

    if PDF_ROOT_PATH.exists():
        size_kb = PDF_ROOT_PATH.stat().st_size / 1024
        print(f"SUCCESS: Generated {PDF_ROOT_PATH} ({size_kb:.1f} KB)")
        shutil.copy2(PDF_ROOT_PATH, PDF_OUTPUT_PATH)
        print(f"Copied to {PDF_OUTPUT_PATH}")
        return 0
    else:
        print("Error: PDF output not found.")
        return 1

if __name__ == "__main__":
    sys.exit(main())
