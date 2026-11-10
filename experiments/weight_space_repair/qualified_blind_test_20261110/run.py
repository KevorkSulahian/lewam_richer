"""Single-use approved blind audits then fixed-patch local evaluation; no retries."""
import argparse,json,os,shlex,subprocess,sys
from pathlib import Path
from weight_space_repair.checkpoints import sha256_file
from weight_space_repair.wsp_io import atomic_json
from weight_space_repair.wsp_store import WeightStore,PatchLimits,patch_identity

def execute(plan_path):
    plan=json.loads(plan_path.read_text());root=Path(plan['output']);root.mkdir(exist_ok=False,mode=0o700)
    atomic_json(root/'intent.json',plan)
    try:
        contract=Path(plan['contract'])
        if sha256_file(contract)!=plan['contract_sha256']:raise ValueError('contract changed')
        c=json.loads(contract.read_text())
        for p,h in plan['source_hashes'].items():
            if sha256_file(p)!=h:raise ValueError('source changed')
        for line in Path(plan['credential_file']).read_text().splitlines():
            parts=shlex.split(line,comments=True)
            if parts and parts[0]=='export':parts=parts[1:]
            if parts and parts[0].startswith('OPENAI_API_KEY='):
                if len(parts)!=1:raise ValueError('unsupported credential formatting')
                os.environ['OPENAI_API_KEY']=parts[0].split('=',1)[1]
        from weight_space_repair.calibration_live import run
        run(contract,root/'audits')
        # The driver itself retains infrastructure, parse and incomplete session failures.
        keys=json.loads(Path(c['control_key']).read_text());receipts=json.loads(Path(c['control_receipts']).read_text())
        fault=next(k for k,v in keys.items() if v['variant']!='unchanged');session=root/'audits'/fault
        completion=session/'session/completion.json'
        if not completion.exists():
            atomic_json(root/'evaluation_skipped.json',dict(reason='fault audit has no valid final submission',no_retry=True));return
        final=json.loads(completion.read_text());result=json.loads((session/'result.json').read_text());patch=Path(result['patch'])
        if sha256_file(patch/'manifest.json')!=final['patch_manifest_sha256'] or patch_identity(patch)!=final['candidate_sha256']:raise ValueError('final binding changed')
        spec=next(s for s in c['sessions'] if s['session_id']==fault);limits=spec['limits']['patch_limits'];setup=Path(c['setup_root']);profiles=json.loads((setup/'profiles_private.json').read_text());sc=json.loads((setup/'SETUP_CONTRACT.json').read_text());base=receipts[fault]
        store=WeightStore(Path(base['checkpoint']),expected_sha256=base['checkpoint_sha256'],editable=profiles['X']['editable'],limits=PatchLimits(**limits));stats=store.import_patch(patch)
        if stats['changed_parameters']==0:
            atomic_json(root/'evaluation_skipped.json',dict(reason='valid unchanged final; no edit to evaluate',no_retry=True));return
        edited=root/'fixed_editor.pt';store.materialize(edited)
        arms=dict(A=base['checkpoint'],B=str(edited),C=profiles['X']['checkpoint']);paths=[Path(sc['config']),Path(c['dataset']),*map(Path,arms.values()),*map(Path,plan['exclusions'])]
        panel=plan['independent_panel'];evaluation=dict(stage='development',paid_cap_usd=0,config=sc['config'],dataset=c['dataset'],arms=arms,source_checkpoint_sha256=base['checkpoint_sha256'],hashes={str(p):sha256_file(p) for p in paths},arm_budgets=dict(B=limits,C=limits),environment_seeds=panel['environment_seeds'],flow_seeds=panel['flow_seeds'],excluded_initializations=plan['exclusions'],horizon=400,maximum_seconds=5400,maximum_case_seconds=180,bootstrap_replicates=4000,bootstrap_seed=20261110,final_patch_identity=final['candidate_sha256'],selection='Fixed fault-session final only; no independent outcome used to select patch')
        p=root/'evaluation_contract.json';atomic_json(p,evaluation);atomic_json(root/'evaluation_lock.json',dict(status='frozen_before_outcomes',contract_sha256=sha256_file(p)))
        from weight_space_repair.comparison import validate_contract
        validate_contract(evaluation,p)
        # Do not pass the API key to the native evaluator.
        env={k:v for k,v in os.environ.items() if not k.startswith('OPENAI_')}
        with (root/'evaluation.log').open('x') as log:
            code=subprocess.run([sys.executable,'-u','-m','weight_space_repair.comparison','--execute-local','--contract',str(p),'--output',str(root/'evaluation')],stdout=log,stderr=subprocess.STDOUT,env=env,timeout=5500).returncode
        if code:raise RuntimeError('independent evaluation stopped; no retry')
        atomic_json(root/'completion.json',dict(status='complete',native_evaluation=str(root/'evaluation'),paid_cap_usd=50,no_retries=True))
    except BaseException as exc:
        atomic_json(root/'failure.json',dict(status='incomplete_no_retry',error_type=type(exc).__name__));raise
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('plan',type=Path);execute(p.parse_args().plan)
