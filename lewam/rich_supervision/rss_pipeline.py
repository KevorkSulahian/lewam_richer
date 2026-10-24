"""Declared job matrices and conservative resource reservations; no paid actions."""
from .rss_fitting import *
from .rss_study import resource_bound


def development_jobs():
    return [dict(arm=arm,seed=7,weight=weight,passes=10,key=fit_key(arm,7,weight))
        for arm in ARMS for weight in ((1,5) if arm in ('C','D') else (0,))]


def confirmation_jobs(selection):
    passes=selection['passes'];weight=selection['preservation_weight']
    if passes not in DURATIONS or weight not in (1,5):raise ValueError('Unrecognized development lock')
    return [dict(arm=arm,seed=seed,weight=weight if arm in ('C','D') else 0,passes=passes,
        key=fit_key(arm,seed,weight if arm in ('C','D') else 0)) for seed in (0,1) for arm in ARMS]


def development_reservation():
    return 8*resource_bound(4200,gpu=True)+9*resource_bound(1920,gpu=True,memory=16)+2*resource_bound(600,cpu=8,memory=16)+resource_bound(63240,cpu=1,memory=2)


def confirmation_reservation():
    return 12*resource_bound(4200,gpu=True)+19*resource_bound(1920,gpu=True,memory=16)+2*resource_bound(600,cpu=8,memory=16)+resource_bound(60000,cpu=1,memory=2)+resource_bound(50400,cpu=1,memory=2)
