"""README.md를 A4 PDF 보고서로 변환한다.

사용법:  python src/readme_to_pdf.py
출력:    report/report.pdf  (중간 파일 report/report.html)
필요:    pip install markdown, Microsoft Edge(또는 Chrome)
"""
import re
import subprocess
from pathlib import Path

import markdown

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "report"
BROWSERS = [r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
            r"C:\Program Files\Microsoft\Edge\Application\msedge.exe",
            r"C:\Program Files\Google\Chrome\Application\chrome.exe"]

CSS = """
@page { size: A4; margin: 18mm 17mm 18mm 17mm; }
body { font-family: "Malgun Gothic", sans-serif; font-size: 10.2pt; line-height: 1.62; color: #191919; }
h1 { font-size: 19pt; line-height: 1.3; border-bottom: 2.5px solid #191919; padding-bottom: 6px; margin: 0 0 14px; }
h2 { font-size: 15pt; border-bottom: 1px solid #bbb; padding-bottom: 4px; margin: 26px 0 10px; break-after: avoid; }
h3 { font-size: 12pt; margin: 18px 0 6px; break-after: avoid; }
p { margin: 0 0 8px; text-align: justify; }
ul, ol { margin: 0 0 8px; padding-left: 22px; }
li { margin-bottom: 3px; }
img { display: block; max-width: 100%; max-height: 105mm; margin: 8px auto 10px; break-inside: avoid; }
table { border-collapse: collapse; width: 100%; margin: 6px 0 12px; font-size: 9pt; break-inside: avoid; }
th, td { border-bottom: 1px solid #ddd; padding: 4px 6px; text-align: left; vertical-align: top; }
th { border-bottom: 2px solid #191919; background: #f4f4f2; }
code { font-family: Consolas, monospace; font-size: 8.8pt; background: #f2f2f2; padding: 0 3px; border-radius: 2px; }
pre { background: #f4f4f4; padding: 8px 10px; border-radius: 4px; font-size: 8.2pt; line-height: 1.45;
      white-space: pre-wrap; word-break: break-all; break-inside: avoid; }
pre code { background: none; padding: 0; font-size: inherit; }
hr { border: none; border-top: 1px solid #ccc; margin: 18px 0; }
a { color: #1a5fb4; text-decoration: none; }
"""


LIST = re.compile(r"^\s*(?:[-*]|\d+\.)\s")


def fix_lists(md):
    """python-markdown은 문단 바로 다음 줄의 목록을 목록으로 인식하지 않아(GitHub는 인식), 사이에 빈 줄을 넣는다."""
    out, in_code = [], False
    for line in md.splitlines():
        if line.startswith("```"):
            in_code = not in_code
        prev = out[-1] if out else ""
        if (not in_code and LIST.match(line) and prev.strip() and not LIST.match(prev)
                and not prev.startswith(("|", "#", ">", "  "))):
            out.append("")
        out.append(line)
    return "\n".join(out)


def main():
    OUT.mkdir(exist_ok=True)
    body = markdown.markdown(fix_lists((ROOT / "README.md").read_text(encoding="utf-8")),
                             extensions=["tables", "fenced_code", "sane_lists"])
    html = (f'<!DOCTYPE html><html lang="ko"><head><meta charset="utf-8"><base href="../">'
            f"<title>보고서</title><style>{CSS}</style></head><body>{body}</body></html>")
    src = OUT / "report.html"
    src.write_text(html, encoding="utf-8")
    browser = next(b for b in BROWSERS if Path(b).exists())
    pdf = OUT / "report.pdf"
    subprocess.run([browser, "--headless=new", "--disable-gpu", "--no-pdf-header-footer",
                    f"--user-data-dir={OUT / '.browser'}", f"--print-to-pdf={pdf}", src.as_uri()],
                   check=True, timeout=180)
    print("saved", pdf, round(pdf.stat().st_size / 1e6, 1), "MB")


if __name__ == "__main__":
    main()
