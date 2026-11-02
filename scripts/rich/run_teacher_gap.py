"""Single-use bounded offline extraction, development selection, then evaluation."""
import os,sys,json,time
from pathlib import Path
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
import numpy as np
from lewam.rich_supervision.provenance import file_sha256 as sha
from lewam.rich_supervision.teacher_gap import *
BASE=ROOT/'experiments/rich_supervision/research_v2';ART=ROOT.parent/'artifacts/research_v2'
OUT=ART/'teacher_gap_execution_v1';CONTRACT=BASE/'TEACHER_GAP_CONTRACT.json'

def write(name,value):
    p=OUT/name
    with p.open('x') as f:json.dump(value,f,indent=2,allow_nan=False);f.write('\n')
def status(value):
    p=OUT/'status.tmp';p.write_text(json.dumps(dict(value,wall=time.time()),indent=2)+'\n');os.replace(p,OUT/'status.json')

def main():
    OUT.mkdir(exist_ok=False);tick=time.monotonic()
    try:
        c=json.loads(CONTRACT.read_text())
        for p,h in c['source_hashes'].items():assert sha(ROOT/p)==h,p
        for p,h in c['input_hashes'].items():assert sha(ROOT.parent/p)==h,p
        split=json.loads((BASE/'teacher_observability_results/next_diagnostic_split.json').read_text())
        partition={ep:k for k in ('fit','development','evaluation') for ep in split[k]}
        assert len(partition)==45
        write('authorization.json',dict(contract_sha256=sha(CONTRACT),scope=c['authorization'],paid_jobs=0))
        import torch
        from lewam.rich_supervision.source_encoder_lock import build_arm,assert_encoder_equal
        from lewam.train.utils import _IMG_MEAN,_IMG_STD
        torch.set_num_threads(4);torch.set_num_interop_threads(4);torch.manual_seed(7)
        torch.use_deterministic_algorithms(True);torch.backends.cudnn.benchmark=False
        torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
        assets=ART/'information_cache_inputs_v1';cfg=json.loads((assets/'lewam_config.json').read_text())
        source=torch.load(assets/'lewam_best.pt',map_location='cpu',weights_only=True)
        model,_=build_arm(cfg,source,'original_rich');model.eval().requires_grad_(False)
        encoder=model.native.encoder
        mean=np.array(cfg['action_mean']);std=np.array(cfg['action_std'])
        receipt=json.loads((BASE/'paired_collection_full_results/summary.json').read_text())
        short=[];long=[];physical=[];memory=[];targets=[];persist=[];metadata=[];memory_keys=set()
        for ei,ep in enumerate(sorted(partition)):
            if time.monotonic()-tick>1800:raise TimeoutError('Extraction limit; no retry')
            case=ART/('paired_collection_full_v1' if ep in ('demo_118','demo_120') else 'paired_collection_full_v2')/ep
            for name in ('paired_rows.json','state_history.json','trace.npz'):
                assert sha(case/name)==receipt['files'][str(case/name)],case/name
            rows=json.loads((case/'paired_rows.json').read_text());hist=json.loads((case/'state_history.json').read_text())
            with np.load(case/'trace.npz',allow_pickle=False) as z:
                images=z['pixels'];actions=z['actions'];states=z['states']
            # Only needed current/past frames, never future terminal image.
            needed=sorted({t for r in rows for t in range(max(0,r['trajectory_step']-8),r['trajectory_step']+1)})
            features=np.zeros((len(actions),64),np.float32)
            with torch.inference_mode():
                for start in range(0,len(needed),32):
                    if time.monotonic()-tick>1800:raise TimeoutError('Extraction limit; no retry')
                    ids=needed[start:start+32]
                    x=torch.from_numpy(images[ids,11:213,11:213].copy()).permute(0,3,1,2).cuda().float()/255
                    feat=encoder.features((x-_IMG_MEAN.cuda())/_IMG_STD.cuda()).cpu().numpy()
                    assert feat.shape==(len(ids),64);features[ids]=feat
            for r in rows:
                t=r['trajectory_step'];assert t>=1
                assert r['teacher_executed'] and not r['student_executed']
                np.testing.assert_array_equal(np.asarray(r['teacher_action'],np.float32),actions[t])
                s,l=observable_vectors(features,actions,t,mean,std)
                short.append(s);long.append(l);physical.append(states[t,1:]) # discard simulator clock
                memory.append(memory_vector(r['teacher_memory_before']));memory_keys.update(r['teacher_memory_before'])
                targets.append((actions[t]-mean)/std);persist.append((actions[t-1]-mean)/std)
                h=hist[t];state_bin='ungrasped' if not h['grasp'] else ('grasped_raised' if h['height_above_settled']>=.04 else 'grasped_low')
                metadata.append(dict(episode=ep,step=t,partition=partition[ep],phase=r['teacher_memory_before']['phase'],physical_bin=state_bin))
            assert_encoder_equal(model,source)
            status(dict(status='extracting',episodes_done=ei+1,episodes_total=45,rows=len(metadata)))
        assert len(metadata)==5208
        arrays=dict(short=np.array(short),long=np.array(long),physical=np.array(physical),memory=np.array(memory),target=np.array(targets),persistence=np.array(persist))
        assert all(np.isfinite(v).all() for v in arrays.values())
        np.savez_compressed(OUT/'features.npz',**arrays);write('metadata.json',metadata)
        extraction_seconds=time.monotonic()-tick;write('extraction.json',dict(seconds=extraction_seconds,rows=5208,feature_dimensions={k:v.shape[1] for k,v in arrays.items()},source_encoder_unchanged=True,memory_keys=sorted(memory_keys),physical_state_excludes_time=True,policy_updates=0,simulator_actions=0))
        del model,encoder;torch.cuda.empty_cache()
        tick=time.monotonic()
        eps=np.array([r['episode'] for r in metadata]);parts=np.array([r['partition'] for r in metadata])
        fit=parts=='fit';dev=parts=='development';ev=parts=='evaluation'
        y=arrays['target'];width=arrays['physical'].shape[1]+arrays['memory'].shape[1]
        def design(obs,state=False,mem=False):
            return np.concatenate([arrays[obs],arrays['physical'] if state else np.zeros_like(arrays['physical']),arrays['memory'] if mem else np.zeros_like(arrays['memory'])],axis=1)
        predictions={};candidates={};selected={};models={}
        def select(name,x):
            values=[]
            for alpha in (.01,1.,100.):
                if time.monotonic()-tick>1200:raise TimeoutError('Readout limit; no retry')
                m=fit_ridge(x[fit],y[fit],eps[fit],alpha)
                pred=predict(m,x[dev]);_,score=episode_scores(pred,y[dev],eps[dev])
                values.append(dict(alpha=alpha,development_episode_mse=score));models[(name,alpha)]=m
            best=min(values,key=lambda r:(r['development_episode_mse'],r['alpha']))
            candidates[name]=values;selected[name]=best
            status(dict(status='selecting_on_development',arm=name,selected=best))
        for obs in ('short','long'):select(obs,design(obs))
        winner=min(('short','long'),key=lambda k:(selected[k]['development_episode_mse'],k))
        for name,state,mem in [('observable',False,False),('physical',True,False),('memory',False,True),('both',True,True)]:
            if name=='observable':candidates[name]=candidates[winner];selected[name]=selected[winner];models[(name,selected[name]['alpha'])]=models[(winner,selected[winner]['alpha'])]
            else:select(name,design(winner,state,mem))
        # Immutable selection before first evaluation-label score.
        write('selection.json',dict(observable_winner=winner,candidates=candidates,selected=selected,evaluation_scored=False,contract_sha256=sha(CONTRACT)))
        scores={};per_episode={};details={};saved_models={}
        for name in ('short','long','observable','physical','memory','both'):
            obs=name if name in ('short','long') else winner
            x=design(obs,name in ('physical','both'),name in ('memory','both'))
            m=models[(name,selected[name]['alpha'])]
            pred=predict(m,x[ev]);predictions[name]=pred
            for key,v in m.items():saved_models[name+'_'+key]=v
            per_episode[name],scores[name]=episode_scores(pred,y[ev],eps[ev])
            details[name]=dict(dimension_mse=np.mean(list(per_episode[name].values()),axis=0).tolist(),strata={})
            for key in ('phase','physical_bin'):
                groups=np.array([r[key] for r in metadata])[ev];dd={}
                for group in sorted(set(groups)):
                    take=groups==group;_,metric=episode_scores(pred[take],y[ev][take],eps[ev][take]);dd[group]=dict(rows=int(take.sum()),episodes=len(set(eps[ev][take])),episode_mse=metric)
                details[name]['strata'][key]=dd
        predictions['persistence']=arrays['persistence'][ev]
        per_episode['persistence'],scores['persistence']=episode_scores(predictions['persistence'],y[ev],eps[ev])
        comparisons={}
        for base,arm in [('observable','physical'),('observable','memory'),('observable','both'),('physical','both'),('memory','both'),('short','long'),('persistence','observable')]:
            comparisons[arm+'_vs_'+base]=comparison(per_episode[base],per_episode[arm],sorted(set(eps[ev])))
        coverage={p:{key:dict(__import__('collections').Counter(r[key] for r in metadata if r['partition']==p)) for key in ('phase','physical_bin','episode')} for p in ('fit','development','evaluation')}
        unsupported={key:sorted(set(coverage['evaluation'][key])-set(coverage['fit'][key])) for key in ('phase','physical_bin')}
        np.savez_compressed(OUT/'evaluation_predictions.npz',**predictions,target=y[ev],episodes=eps[ev])
        np.savez_compressed(OUT/'readout_parameters.npz',**saved_models)
        result=dict(status='complete',contract_sha256=sha(CONTRACT),observable_winner=winner,selected=selected,scores=scores,comparisons=comparisons,per_episode=per_episode,details=details,coverage=coverage,evaluation_categories_absent_from_fit=unsupported,extraction_seconds=extraction_seconds,readout_seconds=time.monotonic()-tick,paid_jobs=0,policy_updates=0,simulator_actions=0)
        write('results.json',result);status(dict(status='complete',scores=scores,comparisons=comparisons))
    except BaseException as exc:
        write('failure.json',dict(error=f'{type(exc).__name__}: {exc}',no_retry=True));status(dict(status='stopped_incomplete',error=str(exc)));raise
if __name__=='__main__':main()
