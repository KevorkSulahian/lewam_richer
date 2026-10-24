"""Select on development only; lock endpoints before any confirmation rollout."""
from pathlib import Path
import argparse,json,sys
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
from lewam.rich_supervision.rss_study import output_root,RUN_ID
from lewam.rich_supervision.rss_fitting import *
from lewam.rich_supervision.rss_design import select_development
from lewam.rich_supervision.provenance import atomic_json,file_sha256,utc_now
from lewam.rich_supervision.square_corrections import SOURCE_SHA,CONFIG_SHA


def select(root):
    scores={w:{p:{} for p in DURATIONS} for w in (1,5)}
    receipts=[]
    for weight in (1,5):
        for passes in DURATIONS:
            for arm in 'ABCD':
                key=fit_key(arm,7,weight if arm in 'CD' else 0);wins=0;count=0
                for noise in DEVELOPMENT_NOISE:
                    path=root/'evaluations'/f'development_{key}_p{passes}_n{noise}'/'outcome.json'
                    result=json.loads(path.read_text());assert result['status']=='passed' and result['partition']=='development'
                    wins+=result['successes'];count+=result['episodes'];receipts.append((str(path.relative_to(root)),file_sha256(path)))
                assert count==60;scores[weight][passes][arm]=wins/count
    return select_development(scores),scores,dict(receipts)


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--storage',type=Path,required=True)
    p.add_argument('--selection-only',action='store_true');a=p.parse_args();root=output_root(a.storage)
    selected,scores,receipts=select(root)
    renderer=root/'evaluation-repair-v1/native-renderer-v1'
    assert json.loads((renderer/'summary.json').read_text())['status']=='passed'
    record=dict(status='selected_on_development_only',selected=selected,scores=scores,development_receipts=receipts,created_at=utc_now())
    destination=root/'development_selection.json'
    if destination.exists():assert json.loads(destination.read_text())['selected']==selected
    else:atomic_json(destination,record)
    if a.selection_only:print(json.dumps(selected),flush=True);return
    assert not (root/'final_lock.json').exists(),'Never replace a confirmation lock'
    assert not list((root/'evaluations').glob('confirmation_*')),'Confirmation outcomes already exist'
    models={'frozen':dict(passes=0,checkpoint_sha256=SOURCE_SHA,config_sha256=CONFIG_SHA)}
    for seed in FIT_SEEDS:
        for arm in ARMS:
            weight=selected['preservation_weight'] if arm in ('C','D') else 0
            key=fit_key(arm,seed,weight);summary=json.loads((root/'fits'/key/'summary.json').read_text())
            assert summary['status']=='passed' and summary['source_sha256']==SOURCE_SHA
            passes=selected['passes'];path=a.storage/'checkpoints'/('rss_'+RUN_ID)/key/f'pass_{passes}.pt'
            sha=file_sha256(path);assert summary['checkpoints'][str(passes)]==sha
            models[key]=dict(passes=passes,checkpoint_sha256=sha,config_sha256=CONFIG_SHA)
    atomic_json(root/'final_lock.json',dict(status='locked',created_at=utc_now(),selection=selected,
        evaluation_manifest_sha256=file_sha256(root/EVALUATION_DIR/'manifest.json'),
        renderer_backend='egl',renderer_manifest_sha256=file_sha256(renderer/'manifest.json'),renderer_validation_sha256=file_sha256(renderer/'summary.json'),
        human_completion_sha256=file_sha256(root/'human_review-v1/completion.json'),
        development_selection_sha256=file_sha256(destination),models=models,
        primary='D minus frozen, averaged over the three continuation seeds and two noises, paired by initialization',
        confidence='95% case-cluster bootstrap conditional on fitted policies; per-seed effects also reported',
        positive_target=dict(minimum_percentage_points=5,positive_in_each_fit_seed=True,paired_interval_lower_above_zero=True),
        native_budget=400,execute_actions=5,confirmation_noise=CONFIRMATION_NOISE,confirmation_outcomes_used=False))
    print(json.dumps(dict(status='locked',models=len(models),selection=selected)),flush=True)


if __name__=='__main__':main()
