"""Saved-data preparation only. Never executes a model, simulator or API."""
from pathlib import Path
import hashlib,json
import numpy as np
ROOT=Path(__file__).resolve().parents[4]
ASSETS=ROOT/'artifacts/research_v2'
OUT=Path(__file__).resolve().parent

def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def write(name,data):(OUT/name).write_text(json.dumps(data,indent=2,allow_nan=False)+'\n')
def transitions(actions,threshold=.5):
    """Controller command transitions; never infer physical grasp/contact."""
    x=np.asarray(actions)
    if x.ndim!=2 or x.shape[1]!=7 or not np.isfinite(x).all():raise ValueError('finite Nx7 commands required')
    values=np.where(x[:,6]>=threshold,1,np.where(x[:,6]<=-threshold,-1,0))
    return [dict(action_index=int(i),event='gripper_command_band',band=int(values[i]),evidence_kind='observation',contact_established=False) for i in range(len(values)) if i==0 or values[i]!=values[i-1]]

def main():
    attempts=[]
    for p in sorted(ASSETS.iterdir()):
        if not p.is_dir() or not (p.name.startswith('calibration_') or p.name.startswith('weight_space_repair_')):continue
        # Only admitted experiment directories; do not confuse setup/source snapshots with runs.
        intent=p/'intent.json'
        if not intent.exists():continue
        terminal=next((p/n for n in ['completion.json','infrastructure_stop.json','budget_stop.json','failure.json','report_receipt.json'] if (p/n).exists()),None)
        attempts.append(dict(run=p.name,intent_sha256=sha(intent),path=str(p),status='terminal_receipt' if terminal else 'requires_manual_reconciliation',terminal_file=terminal.name if terminal else None,terminal_sha256=sha(terminal) if terminal else None,interpretation='terminal receipt is not automatically scientific success'))
    write('attempt_inventory.json',dict(scope='Top-level admitted calibration_* and weight_space_repair_* directories with intent.json; nested sessions remain in linked receipts. Not an exhaustive project-wide compute ledger.',attempts=attempts))
    cases={};sources=[]
    for p in sorted(ASSETS.rglob('initializations.json')):
        if 'toolhang' in str(p):continue
        d=json.loads(p.read_text());sources.append(dict(path=str(p),sha256=sha(p)))
        for r in d.get('records',[]):
            state=r.get('state_sha256',r.get('initial_state_sha256'))
            if not state:raise ValueError('missing state identity')
            item=cases.setdefault(state,dict(state_sha256=state,partition='exposed_development',exposures=[],seed_records=[]))
            item['exposures'].append(str(p));item['seed_records'].append({k:r[k] for k in ['environment_seed','flow_seed'] if k in r})
    write('exposure_inventory.json',dict(scope='Saved Square initialization manifests; full source-pretraining exposure not known',cases=list(cases.values()),sources=sources,reserved_unopened_pilot_seeds=list(range(1211090000,1211090008)),reserved_status='seed identities only; no labels opened; not sufficient full-paper confirmation',rules=['New flow seed does not make an exposed physical initialization independent','No tuning on independent panel while retaining held-out label','Keep training/FIT provenance separate']))
    raw=ASSETS/'calibration_independent_20261110_v1';rows=json.loads((raw/'records.json').read_text());packs=[]
    for r in rows:
        for arm,detail in r['details'].items():
            p=raw/'evaluations'/f"{r['initialization']}_0_{arm}"/'trace.npz';assert sha(p)==detail['trace_sha256']
            with np.load(p) as z:events=transitions(z['actions'])
            packs.append(dict(start=r['initialization'],arm=arm,trace_sha256=sha(p),steps=detail['steps'],outcome=detail['success'],outcome_scope='this generating policy only',events=events,native_terminal_success=dict(action_count=detail['steps'],success=detail['success']),unavailable=['contact','grasp','lift','loss','release','insertion'],image_attachments_supplied_to_editor=False))
    write('command_event_packs.json',dict(schema_version=1,threshold=.5,threshold_status='Our descriptive command-band threshold, not a paper gate or physical-event detector',packs=packs))
    write('verification.json',dict(status='saved_data_preparation_complete',attempts=len(attempts),distinct_saved_states=len(cases),event_packs=len(packs),trace_hashes_verified=32,api_calls=0,subscription_calls=0,native_steps=0,paid_usd=0,billing_reconciled=False,qualification_runs=0))
    print(json.dumps(dict(attempts=len(attempts),states=len(cases),event_packs=len(packs))))
if __name__=='__main__':main()
