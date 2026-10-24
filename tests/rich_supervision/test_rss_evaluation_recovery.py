import json
import pytest
from lewam.rich_supervision.rss_evaluation_recovery import archive_unscored_directory


def invocation(directory):
    directory.mkdir();(directory/'invocation.json').write_text(json.dumps(dict(case_id='development_frozen_p0_n8107001',partition='development',fit_key='frozen',passes=0)))


def test_unscored_invocation_is_preserved_byte_for_byte(tmp_path):
    source=tmp_path/'failed';target=tmp_path/'archive/failed';invocation(source)
    before=(source/'invocation.json').read_bytes()
    proof=archive_unscored_directory(source,target,'development_frozen_p0_n8107001')
    assert not source.exists() and (target/'invocation.json').read_bytes()==before
    assert proof['policy_actions']==proof['scored_outputs']==0


@pytest.mark.parametrize('extra',['trace.npz','video.mp4','records.json','noise_trace.json','outcome.json','unexpected'])
def test_any_potential_scored_or_ambiguous_evidence_prevents_reuse(tmp_path,extra):
    source=tmp_path/'failed';target=tmp_path/'archive';invocation(source);(source/extra).write_bytes(b'preserve me')
    with pytest.raises(AssertionError):archive_unscored_directory(source,target,'development_frozen_p0_n8107001')
    assert (source/extra).read_bytes()==b'preserve me' and not target.exists()


def test_wrong_case_and_existing_archive_prevent_reuse(tmp_path):
    source=tmp_path/'failed';target=tmp_path/'archive';invocation(source)
    with pytest.raises(AssertionError):archive_unscored_directory(source,target,'another_case')
    target.mkdir()
    with pytest.raises(AssertionError):archive_unscored_directory(source,target,'development_frozen_p0_n8107001')
    assert source.exists()


def renderer_fixture(tmp_path):
    from pathlib import Path
    from lewam.rich_supervision.rss_study import output_root
    from lewam.rich_supervision.provenance import file_sha256
    root=output_root(tmp_path);fresh=root/'fresh-evaluation-v2';native=root/'evaluation-repair-v1/native-renderer-v1'
    fresh.mkdir(parents=True);native.mkdir(parents=True)
    (fresh/'manifest.json').write_text('{}');(native/'manifest.json').write_text('{}')
    checkout=Path(__file__).resolve().parents[2]
    names=('scripts/rich/freeze_rss_native_renderer.py','lewam/rich_supervision/square_runtime.py','lewam/rich_supervision/rss_fitting.py')
    (native/'started.json').write_text(json.dumps(dict(provenance=dict(sources={n:file_sha256(checkout/n) for n in names}))))
    (native/'summary.json').write_text(json.dumps(dict(status='passed',cases=80,required_backend='egl',policy_inference_calls=0,optimizer_updates=0,
        evaluation_manifest_sha256=file_sha256(fresh/'manifest.json'),renderer_manifest_sha256=file_sha256(native/'manifest.json'))))
    return native


def test_renderer_gate_accepts_only_bound_native_backend(tmp_path,monkeypatch):
    from lewam.rich_supervision.rss_evaluation_recovery import require_renderer
    from lewam.rich_supervision.provenance import file_sha256
    native=renderer_fixture(tmp_path);monkeypatch.setenv('MUJOCO_GL','egl');monkeypatch.setenv('PYOPENGL_PLATFORM','egl')
    assert require_renderer(tmp_path)==file_sha256(native/'summary.json')
    monkeypatch.setenv('MUJOCO_GL','osmesa');monkeypatch.setenv('PYOPENGL_PLATFORM','osmesa')
    with pytest.raises(AssertionError):require_renderer(tmp_path)


def test_renderer_manifest_or_current_code_cannot_change_after_validation(tmp_path,monkeypatch):
    from lewam.rich_supervision.rss_evaluation_recovery import require_renderer
    native=renderer_fixture(tmp_path);monkeypatch.setenv('MUJOCO_GL','egl');monkeypatch.setenv('PYOPENGL_PLATFORM','egl')
    (native/'manifest.json').write_text('{"changed":true}')
    with pytest.raises(AssertionError):require_renderer(tmp_path)
    (native/'manifest.json').write_text('{}')
    started=json.loads((native/'started.json').read_text());started['provenance']['sources']['lewam/rich_supervision/square_runtime.py']='0'*64
    (native/'started.json').write_text(json.dumps(started))
    with pytest.raises(AssertionError):require_renderer(tmp_path)
