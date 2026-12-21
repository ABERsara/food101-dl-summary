"""Smoke test for the run-3 pilot notebook (SMOKE=1: synthetic data, random weights, 1 epoch).

Checks that the notebook runs end-to-end and writes every file the next step needs.
It never checks model quality.
"""

import json
from pathlib import Path

import nbformat
from nbclient import NotebookClient

ROOT = Path(__file__).resolve().parents[1]
NOTEBOOK = ROOT / "notebooks" / "pilot_clean_train.ipynb"
OUT = ROOT / "outputs" / "smoke_pilot"


def test_pilot_runs_in_smoke_mode(monkeypatch):
    monkeypatch.setenv("SMOKE", "1")
    monkeypatch.setenv("MPLBACKEND", "Agg")
    nb = nbformat.read(NOTEBOOK, as_version=4)
    NotebookClient(
        nb,
        timeout=1800,
        kernel_name="python3",
        resources={"metadata": {"path": str(NOTEBOOK.parent)}},
    ).execute()

    for name in ("pilot_splits.csv", "oof_probs.csv", "color_stats.csv", "review_candidates.csv",
                 "color_candidates.csv", "pilot_summary.json"):
        assert (OUT / name).exists(), name
    for name in ("color_stats_hist.png", "color_review.png"):
        assert (OUT / "figures" / name).exists(), name

    summary = json.loads((OUT / "pilot_summary.json").read_text())
    assert summary["smoke"] is True
    assert set(summary["pilot"]) == {"b0_288_strong", "b2_288_strong", "b0_288_old"}
    assert summary["color_candidates"] >= 1  # the planted magenta image
    # the Test set must never be loaded by the pilot
    src = NOTEBOOK.read_text()
    assert 'split="test"' not in src and 'load_meta("test")' not in src
