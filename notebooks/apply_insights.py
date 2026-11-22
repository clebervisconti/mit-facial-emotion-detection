#!/usr/bin/env python3
"""Fill observation cells from models/report.json and store the same prose for the app."""

import json
from pathlib import Path

import nbformat

from narrative import build_narrative

ROOT = Path(__file__).resolve().parents[1]
NOTEBOOK = ROOT / "notebooks" / "Facial_Emotion_Detection_Solution.ipynb"
REPORT = ROOT / "models" / "report.json"


def main():
    report = json.loads(REPORT.read_text())
    if report.get("smoke"):
        raise SystemExit("report.json is from a smoke run. Refusing to write graded commentary from it.")
    narrative = build_narrative(report)
    report["narrative"] = narrative
    REPORT.write_text(json.dumps(report, indent=2))

    notebook = nbformat.read(NOTEBOOK, as_version=4)
    filled = 0
    for cell in notebook.cells:
        insight_id = cell.get("metadata", {}).get("insight_id")
        if not insight_id:
            continue
        if insight_id not in narrative:
            raise KeyError(insight_id)
        text = narrative[insight_id].strip() + "\n"
        cell.source = text
        filled += 1
    if filled != 10:
        raise SystemExit(f"Expected 10 insight cells, updated {filled}.")
    nbformat.write(notebook, NOTEBOOK)
    print(f"Filled {filled} cells and wrote narrative into {REPORT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
