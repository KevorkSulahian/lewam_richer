"""Pure split and helper-gate checks; never launches compute."""
PARTITIONS = {'H':64, 'C':128, 'D':32, 'V':16, 'T':64}


def registry(environment_base=813113000, flow_base=913113000):
    rows=[]
    for partition,size in PARTITIONS.items():
        for index in range(size):
            offset=len(rows)
            rows.append(dict(partition=partition,index=index,environment_seed=environment_base+offset,
                             flow_seed=flow_base+offset,horizon=400))
    validate_registry(rows)
    return rows


def validate_registry(rows, excluded_seeds=()):
    if len(rows)!=sum(PARTITIONS.values()):raise ValueError('partition size mismatch')
    for name,size in PARTITIONS.items():
        group=[r for r in rows if r['partition']==name]
        if sorted(r['index'] for r in group)!=list(range(size)):raise ValueError('partition indices differ')
    for key in ['environment_seed','flow_seed']:
        if len({r[key] for r in rows})!=len(rows):raise ValueError('duplicate seed across partitions')
    if set(excluded_seeds)&{r['environment_seed'] for r in rows}:raise ValueError('previously exposed seed')
    if any(r['horizon']!=400 for r in rows):raise ValueError('horizon differs')


def require_collection_partition(record):
    if record.get('partition')!='C':raise ValueError('only disjoint collection TRAIN is fitting-eligible')


def helper_gate(rows):
    """Engineering admission to bounded collection, not statistical confirmation."""
    if len(rows)!=64 or len({r['index'] for r in rows})!=64:raise ValueError('complete 64-start cohort required')
    repairs=[r['index'] for r in rows if not r['outcomes']['baseline']['success'] and r['outcomes']['candidate']['success']]
    regressions=[r['index'] for r in rows if r['outcomes']['baseline']['success'] and not r['outcomes']['candidate']['success']]
    specific=[r['index'] for r in rows if r['index'] in repairs and not r['outcomes']['release']['success']]
    preservation=[r['index'] for r in rows if r['outcomes']['baseline']['success'] and r['outcomes']['candidate']['trigger'] is not None]
    eligible_failures=[r['index'] for r in rows if not r['outcomes']['baseline']['success'] and r['outcomes']['candidate']['trigger'] is not None]
    passed=len(repairs)>=2 and not regressions and len(specific)>=1 and len(preservation)>=2
    status='admit_bounded_collection' if passed else 'negative_preservation' if regressions else 'insufficient_coverage' if len(eligible_failures)<2 or len(preservation)<2 else 'insufficient_benefit'
    return dict(status=status,collection_enabled=passed,repairs=repairs,regressions=regressions,specific_repairs=specific,triggered_preservation_cases=preservation,eligible_failures=eligible_failures)
