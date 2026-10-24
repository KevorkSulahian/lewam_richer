import pytest
from lewam.rich_supervision.rss_study import (new_budget, reserve, diagnostic_gate,
    paired_source_gate, resource_bound, choose_duration)


def test_reservations_fail_closed_without_mutating_input():
    b = new_budget()
    a = reserve(b, "diagnostic-v1", "diagnostics", 4)
    assert not b["entries"]
    with pytest.raises(ValueError): reserve(a, "diagnostic-v1", "diagnostics", 4)
    with pytest.raises(ValueError): reserve(a, "too-large", "diagnostics", 27)
    with pytest.raises(ValueError): reserve(a, "nan", "diagnostics", float("nan"))
    assert resource_bound(1800, gpu=True) < 3


def test_incomplete_diagnostics_never_unlock_collection():
    assert not diagnostic_gate({})["passed"]
    receipt = {"checks": dict.fromkeys(("source_identity", "train_only", "sample_alignment",
        "routing", "native_parity", "finite_gradients", "parameter_updates", "tiny_memorization"), True)}
    assert diagnostic_gate(receipt)["passed"]
    receipt["checks"]["tiny_memorization"] = False
    assert diagnostic_gate(receipt)["failed_or_missing"] == ["tiny_memorization"]


def test_source_requires_diversity_pairs_and_train_provenance():
    rows = [dict(takeover_id=str(i), episode_id=str(i % 20), partition="train",
        reset_success=True, progress_success=True, restoration_verified=True) for i in range(30)]
    assert paired_source_gate(rows)["passed"]
    rows[-1]["progress_success"] = False
    assert not paired_source_gate(rows)["passed"]
    rows[-1]["partition"] = "validation"
    with pytest.raises(ValueError): paired_source_gate(rows)
    with pytest.raises(ValueError): paired_source_gate(rows[:1] * 2)


def test_common_checkpoint_rule_and_tie():
    scores = {p: dict.fromkeys("ABCD", .8) for p in (2, 5, 10)}
    assert choose_duration(scores) == 2
    scores[5]["B"] = .9
    assert choose_duration(scores) == 5
    del scores[10]["A"]
    with pytest.raises(ValueError): choose_duration(scores)


def test_progress_controller_does_not_open_a_verified_unseated_grasp():
    from lewam.rich_supervision.rss_corrections import initial_phase
    args = dict(grasp_history=[True]*3, nut_height=.91, settled_height=.83,
        centered=False, level=True, seated_height=False, native_success=False)
    assert initial_phase(**args) == 'secure_lift'
    args['nut_height'] = .95
    assert initial_phase(**args) == 'carry'
    args.update(centered=True, seated_height=True)
    assert initial_phase(**args) == 'release'
    args.update(centered=False, seated_height=False, grasp_history=[False, True, True])
    assert initial_phase(**args) == 'open_raise'


def test_blinded_assignments_and_review_binding():
    from lewam.rich_supervision.rss_review import make_assignments, validate_annotation, review_complete
    pairs=[dict(takeover_id=str(i),partition='train',takeover_step=80,
        reset_video=f'{i}_reset.mp4',progress_video=f'{i}_progress.mp4') for i in range(45)]
    public,private=make_assignments(pairs,seed=55)
    assert len(public['cases'])==40 and public['manifest_sha256']==private['manifest_sha256']
    import json
    assert 'reset' not in json.dumps(public) and 'progress_video' not in json.dumps(public)
    rows=[dict(case_id=r['case_id'],left='preserved',right='ambiguous',note='',
        manifest_sha256=public['manifest_sha256']) for r in public['cases']]
    assert review_complete(rows,public) and not review_complete(rows[:-1],public)
    assert not review_complete(rows[:-1]+rows[:1],public)
    rows[0]['manifest_sha256']='wrong'
    with pytest.raises(ValueError):validate_annotation(rows[0],public)


def test_review_http_save_revision_and_reject_wrong_manifest(tmp_path):
    import json, threading, urllib.request, urllib.error
    from http.server import ThreadingHTTPServer
    from scripts.rich.serve_rss_review import make_handler
    from lewam.rich_supervision.rss_review import make_assignments
    public,_=make_assignments([dict(takeover_id='x',partition='train',takeover_step=80,
        reset_video='r.mp4',progress_video='p.mp4')],seed=1,count=1)
    root=tmp_path/'public';root.mkdir();(root/'review.json').write_text(json.dumps(public))
    annotations=tmp_path/'annotations.json'
    server=ThreadingHTTPServer(('127.0.0.1',0),make_handler(root,annotations,port=0))
    thread=threading.Thread(target=server.serve_forever,daemon=True);thread.start()
    url=f'http://127.0.0.1:{server.server_port}/annotations'
    row=dict(case_id='pair_001',left='preserved',right='discarded',note='',manifest_sha256=public['manifest_sha256'])
    def send(r):
        return urllib.request.urlopen(urllib.request.Request(url,data=json.dumps(r).encode(),headers={'Content-Type':'application/json'}),timeout=2)
    try:
        with send(row) as r:assert json.load(r)['count']==1
        row['left']='ambiguous'
        with send(row) as r:assert json.load(r)['count']==1
        assert json.loads(annotations.read_text())[0]['left']=='ambiguous'
        row['manifest_sha256']='wrong'
        with pytest.raises(urllib.error.HTTPError) as error:send(row)
        assert error.value.code==400
        assert len(json.loads(annotations.read_text()))==1
    finally:
        server.shutdown();server.server_close();thread.join(timeout=2)
