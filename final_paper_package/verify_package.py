from pathlib import Path
import json,csv,hashlib
p=Path(__file__).resolve().parent
expected={}
for row in csv.reader((p/'MANIFEST.sha256').read_text().splitlines(),delimiter=' '):
 if row: expected[' '.join(row[2:])]=row[0]
assert expected and all(hashlib.sha256((p/k).read_bytes()).hexdigest()==v for k,v in expected.items())
r=[json.loads(x) for x in (p/'results/monte_carlo/paper_runs.jsonl').read_text().splitlines()]
assert len(r)==480 and set(x['method'] for x in r)=={'direct_mc','rev_mma_ss'}
print('Verified',len(expected),'files and',len(r),'paper runs')
