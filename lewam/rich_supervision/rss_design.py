"""Prospective model selection and descriptive correction-signal diagnostics.

These helpers do not modify the running source collection or its selection gate.
"""
from __future__ import annotations
import math


def select_development(scores):
    """Jointly choose preservation weight/duration under the frozen RSS protocol.

    Shape: coefficient -> complete ordinary passes -> A/B/C/D success rates.
    A/B are the same evaluated checkpoints across coefficient comparisons.
    The mean of all four arms determines the common endpoint; ties prefer fewer
    passes, then the smaller coefficient. Never call with confirmation scores.
    """
    if set(scores) != {1,5}:
        raise ValueError('Need both declared preservation coefficients')
    for weight, durations in scores.items():
        if set(durations) != {2,5,10}:
            raise ValueError('Need all declared training durations')
        for duration, arms in durations.items():
            if set(arms) != set('ABCD'):
                raise ValueError('Incomplete factorial comparison')
            if any(not isinstance(v,(int,float)) or not math.isfinite(v) or not 0<=v<=1 for v in arms.values()):
                raise ValueError('Finite development success rates required')
    for duration in (2,5,10):
        if any(scores[5][duration][arm] != scores[1][duration][arm] for arm in 'AB'):
            raise ValueError('Reused A/B checkpoint results must be identical')
    candidates=[(sum(arms.values())/4,duration,weight)
                for weight,durations in scores.items() for duration,arms in durations.items()]
    mean,duration,weight=max(candidates,key=lambda row:(row[0],-row[1],-row[2]))
    return dict(passes=duration,preservation_weight=weight,mean_development_success=mean,
        criterion='mean A/B/C/D development success',tie_rule='fewer passes, then smaller coefficient',
        confirmation_used=False)


def correction_signal(records, *, expected_cases=240, ordinary_starts=17180,
                      ordinary_batch=48, extra_batch=16, passes=10):
    """Describe opportunities for the intended treatment, including partial data.

    A shared initial controller phase is not proof of identical future actions.
    Exposure values are expectations under the planned uniform-trajectory sampler,
    NOT measured presentations. Overlapping windows are never independent demos.
    """
    if len({r['takeover_id'] for r in records})!=len(records):
        raise ValueError('Duplicate source case')
    if len(records)>expected_cases or any(r.get('partition')!='train' for r in records):
        raise ValueError('Invalid source scope')
    paired=[];selected=[];quadrants={'both_success':0,'progress_only':0,'reset_only':0,'both_fail':0}
    stable=0;different_phase=0
    for row in records:
        if not row['pair']:continue
        arms={r['arm']:r for r in row['pair']}
        if set(arms)!={'reset','progress'} or len(row['pair'])!=2:
            raise ValueError('Incomplete or duplicated pair')
        paired.append(row)
        stable+=bool(arms['progress']['stable_grasp_at_takeover'])
        different_phase+=arms['progress']['initial_controller_phase']!=arms['reset']['initial_controller_phase']
        left,right=bool(arms['reset']['qualified_success']),bool(arms['progress']['qualified_success'])
        quadrant='both_success' if left and right else 'reset_only' if left else 'progress_only' if right else 'both_fail'
        quadrants[quadrant]+=1
        if left and right and row['restoration_verified']:selected.append((row,arms))
    presentations=math.ceil(ordinary_starts/ordinary_batch)*extra_batch*passes
    exposure={}
    for arm in ('reset','progress'):
        counts=[max(0,arms[arm]['steps']-row['takeover_step']-4) for row,arms in selected]
        if any(n==0 for n in counts):raise ValueError('Successful source lacks a native future-state window')
        exposure[arm]=dict(eligible_overlapping_starts=sum(counts),
            expected_mean_presentations_per_start=presentations/sum(counts) if counts else None,
            expected_minimum_presentations_per_start=presentations/len(counts)/max(counts) if counts else None,
            expected_maximum_presentations_per_start=presentations/len(counts)/min(counts) if counts else None)
    return dict(completed_planned_cases=len(records),expected_planned_cases=expected_cases,
        snapshot_complete=len(records)==expected_cases,paired_unfinished_cases=len(paired),
        stable_grasp_takeovers=stable,different_initial_controller_phase=different_phase,
        shared_initial_controller_phase=len(paired)-different_phase,
        outcome_quadrants=quadrants,selected_paired_successes=len(selected),
        selected_distinct_initializations=len({r['episode_id'] for r,_ in selected}),
        modeled_supplementary_presentations=presentations,modeled_full_passes=passes,
        exposure_expectations=exposure,policy_success_improvement_established=False,
        limitations=['Partial snapshots are descriptive, not the final data-quality gate.',
            'Initial-phase differences do not measure full action disagreement.',
            'Window exposures are modeled; actual sampler coverage must be verified before fitting.',
            'Paired-success selection excludes outcomes where only one controller succeeds.'])
