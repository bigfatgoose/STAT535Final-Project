"""Execute Phase 0 in a fresh project kernel; keep outputs in private reports."""

import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
os.environ["JUPYTER_DATA_DIR"] = str(ROOT / ".venv/share/jupyter")
os.environ["JUPYTER_RUNTIME_DIR"] = str(ROOT / ".jupyter/runtime")
os.environ["IPYTHONDIR"] = str(ROOT / ".ipython")
os.environ["MPLCONFIGDIR"] = str(ROOT / ".matplotlib")
for key in ["JUPYTER_RUNTIME_DIR", "IPYTHONDIR", "MPLCONFIGDIR"]:
    Path(os.environ[key]).mkdir(parents=True, exist_ok=True)

import nbformat
from nbclient import NotebookClient


def main():
    if Path(sys.prefix).resolve() != (ROOT / ".venv").resolve():
        raise RuntimeError("Run with .venv/bin/python")
    source = ROOT / "notebooks/00_project_initialization.ipynb"
    notebook = nbformat.read(source, as_version=4)
    nbformat.validate(notebook)
    client = NotebookClient(notebook, timeout=120, kernel_name="stat-final-project",
                            resources={"metadata": {"path": str(ROOT)}})
    client.execute()
    output = ROOT / "reports/phase0/00_project_initialization.executed.ipynb"
    nbformat.write(notebook, output)
    cells = [c for c in notebook.cells if c.cell_type == "code"]
    if any(c.execution_count is None for c in cells):
        raise RuntimeError("A code cell did not execute")
    result = {"status": "passed", "code_cells_executed": len(cells),
              "kernel": "stat-final-project", "source_notebook_kept_without_outputs": True}
    (ROOT / "reports/phase0/notebook_validation.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
