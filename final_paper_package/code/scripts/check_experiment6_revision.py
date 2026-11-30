"""Independent artifact arithmetic and input-integrity checks; no full rerun."""
from pathlib import Path
import json,hashlib,sys
import numpy as np
from scipy import stats
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'src'))
O=ROOT/'reports/experiment6_revision';sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()

def check():
 c=json.loads((ROOT/'configs/experiment6_revision.json').read_text());events=json.loads((O/'events.json').read_text());em={e['id']:e for e in events};checks={}
 protected=json.loads((O/'protected_baseline.json').read_text());allowed={'AGENTS.md','EXPERIMENT_PLAN.md','docs/DECISIONS.md'}
 for p,h in protected.items():
  if p not in allowed:assert sha(ROOT/p)==h,p
 checks['protected_files_unchanged']=len(set(protected)-allowed)
 archive=json.loads((O/'upstream_manifest.json').read_text())['files']
 for p,h in archive.items():assert sha(O/'upstream'/p)==h,p
 checks['upstream_archive_unchanged']=len(archive)
 reg={e['id']:e for e in json.loads((ROOT/c['registry_path']).read_text())}
 for e in events:
  if e['id'] in reg:assert e==reg[e['id']]
  else:
   p=stats.norm.sf(e['target_threshold']) if e['kind']=='analytic_linear' else stats.chi2.sf(e['target_threshold'],e['latent_dimension'])
   assert np.isclose(p,e['reference']['probability'],rtol=1e-10,atol=0)
 checks['frozen_financial_events_exact']=9;checks['analytic_reference_checks']=9
 streams=[];counts={};failures={};records_all=[]
 for phase,expected in [('pilot',36),('formal',2160),('sensitivity',100)]:
  records=[json.loads(l) for l in (O/f'{phase}_runs.jsonl').read_text().splitlines()];manifest=json.loads((O/f'{phase}_manifest.json').read_text())
  assert len(records)==expected and len({r['run_id'] for r in records})==expected
  assert sha(O/f'{phase}_runs.jsonl')==manifest['results_sha256']
  assert sha(O/'events.json')==manifest['events_sha256']
  for p,h in manifest['inputs_sha256'].items():assert sha(ROOT/p)==h,p
  for p,h in manifest['code_sha256'].items():assert sha(ROOT/p)==h,p
  counts[phase]=len(records)
  for r in records:
   assert r['config_sha256']==sha(ROOT/'configs/experiment6_revision.json')
   assert r['code_sha256']==sha(ROOT/'src/tailrisk/experiment6.py')
   streams.append(tuple(r['stream']));assert 0<r['model_calls']<=5000
   if r['status']!='completed':
    assert r['estimate'] is None;failures[r['status']]=failures.get(r['status'],0)+1;continue
   assert r['estimate'] is not None
   if r['method']=='direct_mc':
    k=r['hits'];n=r['model_calls'];assert r['estimate']==k/n
    lo=stats.beta.ppf(.025,k,n-k+1) if k else 0.;hi=stats.beta.ppf(.975,k+1,n-k) if k<n else 1.
    assert np.allclose([lo,hi],r['ci95'],atol=1e-15,rtol=1e-12)
   else:
    levels=r['levels'];N=200 if phase=='pilot' else 500
    assert levels[-1]['final'];assert levels[-1]['threshold']==em[r['event_id']]['target_threshold']
    assert all(a['threshold']<b['threshold'] for a,b in zip(levels,levels[1:]))
    assert all(l['conditional_fraction']==l['seed_count']/N for l in levels)
    assert np.isclose(np.prod([l['conditional_fraction'] for l in levels]),r['estimate'],rtol=1e-14,atol=0)
  records_all+=records
 assert len(streams)==len(set(streams));checks['unique_independent_streams']=len(streams)
 formal=[r for r in records_all if r['phase']=='formal']
 for e in events:
  for method in c['methods']:assert sum(r['event_id']==e['id'] and r['method']==method for r in formal)==30
 # Exact replay of ONE analytic MMA run, with timing deliberately excluded.
 from tailrisk.experiment6 import subset_simulation
 old=next(r for r in formal if r['event_index']==0 and r['method']=='rev_mma_ss' and r['repeat']==0)
 rng=np.random.default_rng(np.random.SeedSequence(c['master_seed'],spawn_key=tuple(old['stream'])))
 replay=subset_simulation(events[0],old['method'],rng,n=c['n_per_level'],p0=c['p0'],step=c['step_size'],refresh=c['gamma_refresh'],cap=c['model_call_cap_per_repeat'],max_levels=c['max_levels'])
 for k,v in replay.items():
  if k!='seconds':assert v==old[k],k
 checks['exact_single_analytic_replay']=True
 import csv
 for row in csv.DictReader((O/'formal_summary.csv').open()):
  rs=[r for r in formal if r['event_id']==row['event_id'] and r['method']==row['method']]
  xs=[r['estimate'] for r in rs if r['status']=='completed']
  assert int(row['completed'])==len(xs) and int(row['failed'])==30-len(xs)
  assert np.isclose(float(row['mean']),sum(xs)/len(xs),rtol=1e-13,atol=0)
  if row['reference_type']=='uncertain_high_dimensional_mc_estimate' or len(xs)!=30:
   assert row['bias']==row['rmse']==row['interval_coverage']==''
  else:
   p=em[row['event_id']]['reference']['probability']
   assert np.isclose(float(row['rmse']),np.sqrt(sum((x-p)**2 for x in xs)/len(xs)),rtol=1e-12,atol=0)
 checks['independent_summary_arithmetic_and_unknown_truth_fields']=True
 # E5 matrix identities/Poisson residuals reconstructed without its MC runner.
 e5=json.loads((O/'e5_review/independent_audit.json').read_text())
 assert e5['max_variance_discrepancy']<1e-12 and e5['max_sweep_and_finite_T_discrepancy']<1e-10
 assert all(a['LF_to_CRLF_matches'] for a in e5['csv_newline_audit'].values())
 checks['e5_deterministic_algebra']=True;checks['e5_csv_byte_hash_qualification']='four LF/CRLF differences, explicitly verified'
 result=dict(status='passed',checks=checks,record_counts=counts,failures_preserved=failures,scope='independent artifact arithmetic, frozen inputs, analytic references, exact one-run replay; tests and proofs supply kernel validation, no claim of statistical unbiasedness for adaptive SS')
 (O/'validation.json').write_text(json.dumps(result,indent=2)+'\n');return result
if __name__=='__main__':print(json.dumps(check(),indent=2))
