"""Execute E2 from a clean kernel and compare deterministic research artifacts."""
import json
import sys
from pathlib import Path
import nbformat
from nbclient import NotebookClient

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'src'))
from tailrisk.audit import sha256


def main():
    source = ROOT/'notebooks/02_marginals_and_copulas.ipynb'
    output = ROOT/'reports/experiment2'
    before = json.loads((output/'run_manifest.json').read_text())['artifacts_sha256']
    notebook = nbformat.read(source, as_version=4)
    nbformat.validate(notebook)
    code = [c for c in notebook.cells if c.cell_type == 'code']
    if any(c.outputs or c.execution_count is not None for c in code):
        raise RuntimeError('Source notebook must be output-free')
    NotebookClient(notebook, timeout=300, kernel_name='stat-final-project',
                   resources={'metadata': {'path': str(ROOT)}}).execute()
    if any(c.execution_count is None or any(o.output_type == 'error' for o in c.outputs) for c in code):
        raise RuntimeError('Notebook incomplete')
    after = json.loads((output/'run_manifest.json').read_text())['artifacts_sha256']
    if before != after:
        raise RuntimeError('Notebook and CLI artifacts differ: '+str([p for p in before if before[p] != after.get(p)]))
    validation = json.loads((output/'validation.json').read_text())
    if validation['status'] != 'passed' or validation['run_manifest_sha256'] != sha256(output/'run_manifest.json'):
        raise RuntimeError('Validation not bound to current run')
    executed = output/'02_marginals_and_copulas.executed.ipynb'
    nbformat.write(notebook, executed)
    record = {'status': 'passed', 'experiment': 2, 'code_cells_executed': len(code),
              'kernel': 'stat-final-project', 'source_notebook_sha256': sha256(source),
              'source_kept_without_outputs': True, 'executed_copy_sha256': sha256(executed),
              'command_line_and_notebook_artifacts_identical': True,
              'artifact_count': len(after), 'run_manifest_sha256': sha256(output/'run_manifest.json'),
              'next_experiment_executed': False}
    (output/'notebook_validation.json').write_text(json.dumps(record, indent=2)+'\n')
    print(json.dumps(record, indent=2))


if __name__ == '__main__':
    main()
