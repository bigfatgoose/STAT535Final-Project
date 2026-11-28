"""Run a fresh kernel and compare every E3a research artifact with the CLI."""
import json
import os
import sys
from pathlib import Path
import nbformat
from nbclient import NotebookClient
ROOT=Path(__file__).resolve().parents[1]
os.environ.setdefault('IPYTHONDIR',str(ROOT/'.ipython'))
sys.path.insert(0,str(ROOT/'src'))
from tailrisk.audit import sha256


def main():
    source=ROOT/'notebooks/03a_garch_copula_diagnostics.ipynb';out=ROOT/'reports/experiment3a'
    before=json.loads((out/'run_manifest.json').read_text())['artifacts_sha256']
    notebook=nbformat.read(source,as_version=4);nbformat.validate(notebook)
    cells=[c for c in notebook.cells if c.cell_type=='code']
    if any(c.outputs or c.execution_count is not None for c in cells):raise RuntimeError('Source notebook contains outputs')
    NotebookClient(notebook,timeout=300,kernel_name='stat-final-project',resources={'metadata':{'path':str(ROOT)}}).execute()
    if any(c.execution_count is None or any(o.output_type=='error' for o in c.outputs) for c in cells):raise RuntimeError('Incomplete notebook')
    after=json.loads((out/'run_manifest.json').read_text())['artifacts_sha256']
    if before!=after:raise RuntimeError('Artifact mismatch: '+str([p for p in before if before[p]!=after.get(p)]))
    validation=json.loads((out/'validation.json').read_text())
    if validation['status']!='passed' or validation['run_manifest_sha256']!=sha256(out/'run_manifest.json'):raise RuntimeError('Stale validation')
    executed=out/'03a_garch_copula_diagnostics.executed.ipynb';nbformat.write(notebook,executed)
    record={'status':'passed','experiment':'3a','code_cells_executed':len(cells),'kernel':'stat-final-project',
        'source_notebook_sha256':sha256(source),'source_kept_without_outputs':True,'executed_copy_sha256':sha256(executed),
        'command_line_and_notebook_artifacts_identical':True,'artifact_count':len(after),
        'run_manifest_sha256':sha256(out/'run_manifest.json'),'pareto_fitted':False,'drawdown_simulation_executed':False}
    (out/'notebook_validation.json').write_text(json.dumps(record,indent=2)+'\n');print(json.dumps(record,indent=2))


if __name__=='__main__':main()
