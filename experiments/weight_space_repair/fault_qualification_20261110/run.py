"""Explicit local-only qualification grid. Never retries or invokes an LLM."""
import argparse,json,subprocess,sys,time
from pathlib import Path
import numpy as np
from weight_space_repair.checkpoints import sha256_file
from weight_space_repair.wsp_io import atomic_json

def analyze(job):
    rows=json.loads((Path(job['output'])/'records.json').read_text())
    groups={}
    for r in rows:groups.setdefault(r['initialization'],[]).append(r)
    results=[]
    for arm,amount in [('B',.25),('C',1.0)]:
        differences=np.array([np.mean([int(r['outcomes'][arm])-int(r['outcomes']['A']) for r in g]) for g in groups.values()])
        # Exact cluster sign-flip reference distribution, not independent-flow McNemar.
        signs=2*((np.arange(2**len(differences))[:,None]>>np.arange(len(differences)))&1)-1
        p=float(np.mean((signs*differences).mean(1)<=differences.mean()+1e-12))
        rng=np.random.default_rng(20261110);boot=differences[rng.integers(0,len(differences),(20000,len(differences)))].mean(1)
        results.append(dict(source=job['source'],arm=arm,amount=amount,clean_successes=sum(r['outcomes']['A'] for r in rows),perturbed_successes=sum(r['outcomes'][arm] for r in rows),paired_episodes=len(rows),independent_starts=len(groups),difference=float(differences.mean()),interval95=np.quantile(boot,[.025,.975]).tolist(),simultaneous_interval98_75=np.quantile(boot,[.00625,.99375]).tolist(),cluster_signflip_p=p,cluster_differences=differences.tolist()))
    return results

def execute(preparation):
    c=json.loads((preparation/'plan.json').read_text())
    if c['status']!='authorized_frozen' or c['paid_cap_usd']!=0 or c['llm_calls']!=0:raise ValueError('local-only frozen scope required')
    output=Path(c['output']);output.mkdir(exist_ok=False)
    atomic_json(output/'intent.json',c);start=time.monotonic();all_results=[]
    try:
        for p,h in c['source_hashes'].items():
            if sha256_file(p)!=h:raise ValueError('source changed')
        for job in c['jobs']:
            p=Path(job['contract'])
            if sha256_file(p)!=job['contract_sha256']:raise ValueError('contract changed')
            left=c['maximum_seconds']-(time.monotonic()-start)
            if left<=0:raise TimeoutError('total wall-time cap')
            print(json.dumps(dict(source=job['source'],status='starting')),flush=True)
            with (output/f"{job['source']}.log").open('x') as log:
                result=subprocess.run([sys.executable,'-u','-m','weight_space_repair.comparison','--execute-local','--contract',str(p),'--output',job['output']],stdout=log,stderr=subprocess.STDOUT,timeout=min(left,5500))
            if result.returncode:raise RuntimeError('native comparison failed; no retry')
            all_results.extend(analyze(job));atomic_json(output/'partial_analysis.json',all_results)
        # Holm correction across exactly four predeclared source/amount contrasts.
        ordered=sorted(range(4),key=lambda i:all_results[i]['cluster_signflip_p']);running=0
        for rank,i in enumerate(ordered):
            running=max(running,(4-rank)*all_results[i]['cluster_signflip_p']);all_results[i]['holm_p']=min(1.,running)
        for r in all_results:r['qualified']=bool(r['difference']<=-.125 and r['simultaneous_interval98_75'][1]<0 and r['holm_p']<=.05)
        # Same independently factory-generated starts are required across checkpoints.
        starts=[json.loads((Path(j['output'])/'initializations.json').read_text())['records'] for j in c['jobs']]
        for x,y in zip(*starts):
            if any(x[k]!=y[k] for k in ['state_sha256','rgb_sha256','xml_sha256']):raise ValueError('cross-source initialization mismatch')
        atomic_json(output/'results.json',all_results)
        atomic_json(output/'completion.json',dict(status='complete',seconds=time.monotonic()-start,results_sha256=sha256_file(output/'results.json'),api_calls=0,paid_usd=0,selection='No automatic promotion; retain all four contrasts'))
        print(json.dumps(all_results,indent=2),flush=True)
    except BaseException as exc:
        atomic_json(output/'failure.json',dict(status='incomplete_no_retry',error=f'{type(exc).__name__}: {exc}'));raise
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('preparation',type=Path);execute(p.parse_args().preparation)
