"""Smoke test: execute the project notebook end-to-end with SMOKE=1.

In stage 0 (bootstrap) the notebook does not exist yet, so this test skips with a
clear message and keeps CI green. Stage 1 adds the notebook and the SMOKE path;
stage 4 extends this test to assert that every ``outputs/`` file from SPEC section 8
is produced.
"""

from pathlib import Path

import nbformat
import pytest
from nbclient import NotebookClient

NOTEBOOK = Path(__file__).resolve().parents[1] / "notebooks" / "food101_dl_summary.ipynb"


@pytest.mark.skipif(
    not NOTEBOOK.exists(),
    reason=f"Notebook {NOTEBOOK.name} not created yet (added in stage 1).",
)
def test_notebook_runs_in_smoke_mode(monkeypatch):
    """Run the notebook under SMOKE=1. The kernel subprocess inherits SMOKE from env."""
    monkeypatch.setenv("SMOKE", "1")
    nb = nbformat.read(NOTEBOOK, as_version=4)
    client = NotebookClient(
        nb,
        timeout=1800,
        kernel_name="python3",
        resources={"metadata": {"path": str(NOTEBOOK.parent)}},
    )
    client.execute()
