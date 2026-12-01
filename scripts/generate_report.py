"""
Reads output/comparison_results.json (written by compare_outputs.py) and
generates output/comparison_report.html, showing the prompt on top and the
base model output next to the fine-tuned model output for each test case.

Run with:
    python scripts/generate_report.py
"""
import html
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RESULTS_FILE = ROOT / "output" / "comparison_results.json"
OUT_FILE = ROOT / "output" / "comparison_report.html"

CSS = """
body { font-family: -apple-system, Segoe UI, Roboto, sans-serif; margin: 40px auto; max-width: 1100px; color: #1a1a1a; }
h1 { font-size: 22px; }
.case { border: 1px solid #ddd; border-radius: 8px; margin-bottom: 28px; overflow: hidden; }
.prompt { background: #f5f5f5; padding: 14px 18px; font-weight: 600; border-bottom: 1px solid #ddd; }
.prompt span { font-weight: 400; color: #555; font-size: 13px; display: block; margin-top: 4px; }
.columns { display: grid; grid-template-columns: 1fr 1fr; }
.col { padding: 16px 18px; white-space: pre-wrap; font-size: 14px; line-height: 1.5; }
.col.base { border-right: 1px solid #ddd; background: #fffdf7; }
.col.finetuned { background: #f5fbf7; }
.label { font-size: 12px; font-weight: 700; text-transform: uppercase; letter-spacing: 0.04em;
         color: #888; margin-bottom: 8px; }
"""


def main():
    if not RESULTS_FILE.exists():
        raise RuntimeError(f"No results file at {RESULTS_FILE}. Run compare_outputs.py first.")

    results = json.loads(RESULTS_FILE.read_text(encoding="utf-8"))

    blocks = []
    for item in results:
        blocks.append(f"""
        <div class="case">
          <div class="prompt">
            {html.escape(item['id'])}
            <span>{html.escape(item['prompt'])}</span>
          </div>
          <div class="columns">
            <div class="col base">
              <div class="label">Base model</div>
              {html.escape(item['base_output'])}
            </div>
            <div class="col finetuned">
              <div class="label">Fine-tuned model</div>
              {html.escape(item['finetuned_output'])}
            </div>
          </div>
        </div>
        """)

    page = f"""<!DOCTYPE html>
<html>
<head>
<meta charset="utf-8">
<title>Base vs fine-tuned comparison</title>
<style>{CSS}</style>
</head>
<body>
<h1>Base model vs IAF/NATO fine-tuned model</h1>
<p>{len(results)} test prompts, generated with greedy decoding, same prompt run on both models.</p>
{''.join(blocks)}
</body>
</html>
"""

    OUT_FILE.parent.mkdir(parents=True, exist_ok=True)
    OUT_FILE.write_text(page, encoding="utf-8")
    print(f"Wrote {OUT_FILE}")


if __name__ == "__main__":
    main()
