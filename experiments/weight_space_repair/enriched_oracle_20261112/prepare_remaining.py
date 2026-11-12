"""Freeze restart amendment; preserve the original directory read-only."""
import json,shutil
from pathlib import Path
from weight_space_repair.checkpoints import sha256_file
from weight_space_repair.wsp_io import atomic_json
here=Path(__file__).resolve().parent;repo=here.parents[2];art=repo.parent/'artifacts/research_v2'
old=json.loads((here/'LOCAL_CONTRACT.json').read_text());recon=json.loads((here/'reconciliation.json').read_text());prior=Path(old['output'])
assert recon['known_completed_episodes']==34 and len(recon['untouched'])==93
assert sha256_file(prior/'baseline_rows.json')==recon['baseline_rows_sha256']
assert sha256_file(prior/'split_lock.json')==recon['split_lock_sha256']
paths={Path(p) for p in old['hashes']}
paths.update([here/'LOCAL_CONTRACT.json',here/'CONTINUATION.md',here/'reconciliation.json',here/'prepare_remaining.py',here/'run_remaining.py',here.parent/'weight_space_repair/enriched_oracle_continuation.py',prior/'baseline_rows.json',prior/'split_lock.json',prior/'progress.json',prior/'original_034/baseline/intent.json'])
for start in (prior/'starts').iterdir():paths.update(start/name for name in ['case.json','state.npy','model.xml'])
for row in json.loads((prior/'baseline_rows.json').read_text()):
 root=prior/f"{row['source']}_{row['index']:03d}"/'baseline'
 for name,h in row['baseline']['hashes'].items():assert sha256_file(root/name)==h;paths.add(root/name)
 paths.update([root/'intent.json',root/'outcome.json'])
c={k:old[k] for k in ['checkpoints','config','dataset','qualification','probe_fit_indices','probe_assessment_indices','partition','paid_cap_usd','api_calls','retries']}
c.update(status='authorized_local_frozen',execution_enabled=True,authorization='User repeated continue, then daemon recovery explicitly instructed continuation after server restart; documented untouched-only amendment, no retry or added starts.',
 prior_output=str(prior),output=str(art/'enriched_oracle_20261112_v2'),remaining_cases=recon['untouched'],unscored=[dict(source='original',index=34,status='unknown_not_retried')],
 maximum_episodes=189,maximum_actions=75600,maximum_seconds=21600,maximum_case_seconds=180,
 prior_completed_episodes=34,prior_known_actions=7920,unknown_episode_budget_debit=1,unknown_action_budget_debit=400,
 hashes={str(p):sha256_file(p) for p in sorted(paths)})
p=here/'CONTINUATION_CONTRACT.json'
if p.exists():raise FileExistsError(p)
archive=art/'enriched_oracle_20261112_v2_preparation';archive.mkdir(exist_ok=False)
for source in paths:
 if source.suffix=='.py' and source.is_relative_to(repo):
  target=archive/'source'/source.relative_to(repo);target.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(source,target)
atomic_json(p,c);atomic_json(archive/'contract.json',c)
print(json.dumps(dict(contract_sha256=sha256_file(p),untouched_baselines=93,unscored='original034',maximum_new_episodes=189)))
