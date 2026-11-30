"""Execute the authorized revision; checkpoint complete outer repetitions.

No old experiment runner is imported or run. No parameter is refitted.
"""
from pathlib import Path
import argparse,json,hashlib,time,sys,platform,importlib.metadata
import numpy as np
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'src'))
from tailrisk.experiment6 import make_events,subset_simulation,direct_mc
OUT=ROOT/'reports/experiment6_revision';CFG=ROOT/'configs/experiment6_revision.json'
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
C=json.loads(CFG.read_text());config_hash=sha(CFG)
ALLOWED={'AGENTS.md','EXPERIMENT_PLAN.md','docs/DECISIONS.md'}
def protect():
 for p,h in json.loads((OUT/'protected_baseline.json').read_text()).items():
  if p not in ALLOWED:assert sha(ROOT/p)==h,p
 for p,h in json.loads((OUT/'upstream_manifest.json').read_text())['files'].items():assert sha(OUT/'upstream'/p)==h,p

def run_phase(phase):
 protect();started=time.perf_counter();events=make_events(json.loads((ROOT/C['registry_path']).read_text()),C)
 event_path=OUT/'events.json'
 if event_path.exists():assert json.loads(event_path.read_text())==events
 else:event_path.write_text(json.dumps(events,indent=2)+'\n')
 code_hash=sha(ROOT/'src/tailrisk/experiment6.py');log=OUT/(phase+'_runs.jsonl');records=[]
 if log.exists():
  records=[json.loads(s) for s in log.read_text().splitlines()]
  assert all(r['config_sha256']==config_hash and r['code_sha256']==code_hash for r in records),'Do not resume with changed definitions'
 done={r['run_id'] for r in records};phase_id={'pilot':0,'formal':1,'sensitivity':2}[phase]
 if phase=='pilot':chosen=[(i,e) for i,e in enumerate(events) if e['id'] in ['analytic_linear_d20_p0.0001','portfolio_w0.5_p0.0001','path_H63_mdd_0.2']];R=C['pilot_replications'];n=C['pilot_n_per_level'];steps=[C['step_size']]
 elif phase=='sensitivity':chosen=[(0,events[0])];R=C['sensitivity_replications'];n=C['n_per_level'];steps=C['sensitivity_steps']
 else:chosen=list(enumerate(events));R=C['formal_replications'];n=C['n_per_level'];steps=[C['step_size']]
 for ei,event in chosen:
  for mi,method in enumerate(C['methods']):
   for si,step in enumerate(steps):
    if method=='direct_mc' and si>0:continue
    completed=[]
    for rep in range(R):
     key=f'{phase}:{ei}:{mi}:{si}:{rep}'
     if key in done:continue
     stream=[6,phase_id,ei,mi,si,rep];rng=np.random.default_rng(np.random.SeedSequence(C['master_seed'],spawn_key=tuple(stream)))
     cap=C['model_call_cap_per_repeat']
     if method=='direct_mc':result=direct_mc(event,rng,cap)
     else:result=subset_simulation(event,method,rng,n=n,p0=C['p0'],step=step,refresh=C['gamma_refresh'],cap=cap,max_levels=C['max_levels'])
     result.update(run_id=key,phase=phase,event_id=event['id'],event_index=ei,repeat=rep,step_size=step if method!='direct_mc' else None,stream=stream,config_sha256=config_hash,code_sha256=code_hash,reference_type=event['reference']['reference_type'])
     with log.open('a') as f:f.write(json.dumps(result,allow_nan=False)+'\n')
     records.append(result);done.add(key);completed.append(result)
    group=[r for r in records if r['event_id']==event['id'] and r['method']==method and (method=='direct_mc' or r['step_size']==step)]
    valid=[r for r in group if r['status']=='completed'];mean=np.mean([r['estimate'] for r in valid]) if valid else float('nan')
    print(phase,event['id'],method,'step',step,'completed',len(valid),'/',len(group),'mean',f'{mean:.5g}','calls',round(np.mean([r['model_calls'] for r in group])),'seconds',round(sum(r['seconds'] for r in group),2),flush=True)
 protect()
 inputs={p:sha(ROOT/p) for p in [C['registry_path'],'reports/experiment4/run_manifest.json','reports/experiment3b/initial_state.json','reports/experiment3a/fits.json','src/tailrisk/experiment4.py','src/tailrisk/paths.py']}
 manifest=dict(phase=phase,configuration=C,config_sha256=config_hash,code_sha256={'src/tailrisk/experiment6.py':code_hash,'scripts/run_experiment6_revision.py':sha(Path(__file__))},inputs_sha256=inputs,results_sha256=sha(log),events_sha256=sha(event_path),records=len(records),phase_elapsed_this_invocation_seconds=time.perf_counter()-started,sum_run_seconds=sum(r['seconds'] for r in records),python=sys.version,platform=platform.platform(),packages={p:importlib.metadata.version(p) for p in ['numpy','scipy','pandas','matplotlib','nbformat','nbclient']},old_experiments_rerun=False)
 (OUT/(phase+'_manifest.json')).write_text(json.dumps(manifest,indent=2)+'\n')
if __name__=='__main__':
 ap=argparse.ArgumentParser();ap.add_argument('--phase',choices=['pilot','formal','sensitivity'],required=True);run_phase(ap.parse_args().phase)
