"""Run Experiment 1 in a fresh local kernel and check it reproduces the tables."""
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
os.environ["JUPYTER_DATA_DIR"] = str(ROOT/".venv/share/jupyter")
os.environ["JUPYTER_RUNTIME_DIR"] = str(ROOT/".jupyter/runtime")
os.environ["IPYTHONDIR"] = str(ROOT/".ipython")
os.environ["MPLCONFIGDIR"] = str(ROOT/".matplotlib")
for key in ["JUPYTER_RUNTIME_DIR","IPYTHONDIR","MPLCONFIGDIR"]:
    Path(os.environ[key]).mkdir(parents=True,exist_ok=True)
sys.path.insert(0,str(ROOT/"src"))
from tailrisk.audit import sha256
import nbformat
from nbclient import NotebookClient


def main():
    if Path(sys.prefix).resolve()!=(ROOT/".venv").resolve():
        raise RuntimeError("Use the project .venv")
    source = ROOT/"notebooks/01_data_cleaning_eda.ipynb"
    output = ROOT/"reports/experiment1"
    before = json.loads((output/"run_manifest.json").read_text())
    # Metadata timestamps may differ; numerical CSV/JSON and figures must not.
    stable_before = before["artifacts_sha256"]
    nb = nbformat.read(source,as_version=4)
    nbformat.validate(nb)
    if any(c.get("outputs") or c.get("execution_count") is not None for c in nb.cells if c.cell_type=="code"):
        raise RuntimeError("Source notebook must have no stored private outputs")
    client = NotebookClient(nb,timeout=180,kernel_name="stat-final-project",resources={"metadata":{"path":str(ROOT)}})
    client.execute()
    cells = [c for c in nb.cells if c.cell_type=="code"]
    if any(c.execution_count is None or any(o.output_type=="error" for o in c.outputs) for c in cells):
        raise RuntimeError("Notebook did not execute cleanly")
    after = json.loads((output/"run_manifest.json").read_text())
    if stable_before != after["artifacts_sha256"]:
        changed = [p for p in stable_before if stable_before[p]!=after["artifacts_sha256"].get(p)]
        raise RuntimeError(f"Notebook artifacts differ from command-line run: {changed}")
    validation = json.loads((output/"validation.json").read_text())
    if validation["status"]!="passed" or validation["run_manifest_sha256"]!=sha256(output/"run_manifest.json"):
        raise RuntimeError("Notebook did not independently validate its current run")
    executed = output/"01_data_cleaning_eda.executed.ipynb"
    nbformat.write(nb,executed)
    record = {"status":"passed","experiment":1,"code_cells_executed":len(cells),
              "kernel":"stat-final-project","source_notebook_sha256":sha256(source),
              "source_kept_without_outputs":True,"executed_copy_sha256":sha256(executed),
              "command_line_and_notebook_artifacts_identical":True,
              "run_manifest_sha256":sha256(output/"run_manifest.json"),"next_experiment_executed":False}
    (output/"notebook_validation.json").write_text(json.dumps(record,indent=2)+"\n")
    print(json.dumps(record,indent=2))


if __name__=="__main__":
    main()
