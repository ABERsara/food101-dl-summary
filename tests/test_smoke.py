"""Smoke test: execute the project notebook end-to-end with SMOKE=1.

SMOKE mode uses a tiny synthetic dataset with deliberate dirt (corrupted file, duplicate,
grayscale, flat and too-small images), random weights and one epoch. It checks that the code
runs and that every output from SPEC section 8 is produced -- never model quality.
"""

import json
from pathlib import Path

import nbformat
from nbclient import NotebookClient

ROOT = Path(__file__).resolve().parents[1]
NOTEBOOK = ROOT / "notebooks" / "food101_dl_summary.ipynb"
OUT = ROOT / "outputs" / "smoke"
FIGURES = [
    "class_distribution_before_after.png",
    "dirty_examples.png",
    "eda_image_stats.png",
    "cleaning_summary.png",
    "learning_curves_stage1.png",
    "learning_curves_stage2.png",
    "learning_curves_stage3.png",
    "learning_curves_stage4.png",
    "learning_curves_all.png",
    "confusion_matrix_stage4.png",
    "ablation_barplot.png",
    "error_analysis.png",
    "per_class_f1.png",
]


def test_notebook_runs_in_smoke_mode(monkeypatch):
    """Run the notebook under SMOKE=1 (the kernel inherits SMOKE from env)."""
    monkeypatch.setenv("SMOKE", "1")
    monkeypatch.setenv("MPLBACKEND", "Agg")
    nb = nbformat.read(NOTEBOOK, as_version=4)
    NotebookClient(
        nb,
        timeout=1800,
        kernel_name="python3",
        resources={"metadata": {"path": str(NOTEBOOK.parent)}},
    ).execute()

    for name in ("results.json", "cleaning_report.csv", "splits.csv"):
        assert (OUT / name).exists(), name
    for name in FIGURES:
        assert (OUT / "figures" / name).exists(), name

    results = json.loads((OUT / "results.json").read_text())
    assert results["smoke"] is True
    assert [s["stage"] for s in results["stages"]] == [1, 2, 3, 4]
    issues = {r["issue"] for r in results["data"]["cleaning_counts"]}
    for expected in ("corrupted", "duplicate_exact_of_test", "outlier_flat_image"):
        assert expected in issues, expected
