from lewam.rich_supervision.rss_pipeline import *


def test_fixed_matrix_reuses_development_reference_and_keeps_stage_caps():
    jobs=development_jobs();assert len(jobs)==len({r['key'] for r in jobs})==8
    assert sum(r['arm']=='A' for r in jobs)==sum(r['arm']=='B' for r in jobs)==1
    other=confirmation_jobs(dict(passes=5,preservation_weight=5));assert len(other)==12
    assert {r['seed'] for r in other}=={0,1} and {r['passes'] for r in other}=={5}
    assert development_reservation()<60 and confirmation_reservation()<110
