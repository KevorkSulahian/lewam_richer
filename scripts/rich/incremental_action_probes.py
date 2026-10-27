"""Run incremental probes from a saved cache, excluding audit before calculations."""
from pathlib import Path
import argparse,json,sys,time
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
import numpy as np
from lewam.rich_supervision.provenance import file_sha256
from lewam.rich_supervision.research_program import cache_identity
from lewam.rich_supervision.incremental_probes import evaluate_incremental
from scripts.rich.research_program import write_new


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--cache',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    a.output.mkdir(parents=True,exist_ok=False)
    m=json.loads((a.cache/'corrective_action_manifest.json').read_text());split=json.loads((a.cache/m['split']).read_text())
    assert file_sha256(a.cache/m['arrays'])==m['arrays_sha256']
    assert file_sha256(a.cache/m['split'])==m['split_file_sha256']
    write_new(a.output/'contract.json',dict(scope='fit/development only; no audit evaluation',
        source_manifest_sha256=file_sha256(a.cache/'corrective_action_manifest.json'),
        source_arrays_sha256=m['arrays_sha256'], split_sha256=split['sha256'],
        features=list(m['features']), objectives=['absolute','residual'],ridge_alphas=[1,10,100],
        mlp=dict(hidden=64,epochs=200,seed=7,lr=.01), selection='minimum episode-mean development MSE',
        normalization='fit only; common absolute-action target scale for all comparisons',
        sources={str(f):file_sha256(ROOT/f) for f in ['lewam/rich_supervision/incremental_probes.py','scripts/rich/incremental_action_probes.py','lewam/rich_supervision/research_probes.py']}))
    with np.load(a.cache/m['arrays'],allow_pickle=False) as z:
        ep=z['episode_ids'];keep=np.isin(ep,split['partitions']['fit']+split['partitions']['development'])
        episodes=ep[keep];parts=np.where(np.isin(episodes,split['partitions']['fit']),'fit','development')
        features={k:z[k][keep] for k in m['features']}
        for k,meta in m['features'].items():
            assert meta['cache_key']==cache_identity(meta) and meta['split_sha256']==split['sha256']
        target,previous,valid=(z[k][keep] for k in ['targets','previous_targets','valid'])
        assert len(set(zip(episodes,z['case_ids'][keep],z['steps'][keep])))==len(episodes)
    tick=time.monotonic(); result=evaluate_incremental(features,target,previous,valid,episodes,parts)
    result['seconds']=time.monotonic()-tick
    write_new(a.output/'results.json',result)
    print(json.dumps({k:v for k,v in result.items() if k not in ['results','persistence']}))

if __name__=='__main__': main()
