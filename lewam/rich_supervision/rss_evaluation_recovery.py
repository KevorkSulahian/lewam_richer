"""Fail-closed renderer gate and preservation of an unscored initialization failure."""
from pathlib import Path
import json,os
from .rss_study import output_root
from .rss_fitting import EVALUATION_DIR
from .provenance import file_sha256
REPAIR_DIR='evaluation-repair-v1'


def require_renderer(storage):
    root=output_root(storage);directory=root/REPAIR_DIR/'native-renderer-v1'
    result=json.loads((directory/'summary.json').read_text())
    assert result['status']=='passed' and result['cases']==80 and result['required_backend']=='egl'
    assert result['policy_inference_calls']==result['optimizer_updates']==0
    assert os.environ.get('MUJOCO_GL')==os.environ.get('PYOPENGL_PLATFORM')=='egl','Evaluation must use native reference renderer'
    assert result['evaluation_manifest_sha256']==file_sha256(root/EVALUATION_DIR/'manifest.json')
    assert result['renderer_manifest_sha256']==file_sha256(directory/'manifest.json')
    checked=json.loads((directory/'started.json').read_text())['provenance']['sources']
    checkout=Path(__file__).resolve().parents[2]
    for name in ('scripts/rich/freeze_rss_native_renderer.py','lewam/rich_supervision/square_runtime.py','lewam/rich_supervision/rss_fitting.py'):
        assert file_sha256(checkout/name)==checked[name],f'Stale renderer validation: {name}'
    return file_sha256(directory/'summary.json')


def archive_unscored_directory(directory,destination,expected_case):
    """Only an invocation-only failure may be moved. Any outcome/action evidence stops."""
    directory=Path(directory);destination=Path(destination)
    assert directory.is_dir() and not destination.exists()
    assert {p.name for p in directory.iterdir()}=={'invocation.json'},'Scored or ambiguous partial evaluation: do not retry'
    invocation=json.loads((directory/'invocation.json').read_text())
    assert invocation['case_id']==expected_case and invocation['partition']=='development'
    assert invocation['fit_key']=='frozen' and invocation['passes']==0
    original=file_sha256(directory/'invocation.json')
    destination.parent.mkdir(parents=True,exist_ok=True)
    directory.rename(destination)
    assert file_sha256(destination/'invocation.json')==original and not directory.exists()
    return dict(original_path=str(directory),preserved_path=str(destination),invocation_sha256=original,
        files=['invocation.json'],scored_outputs=0,policy_actions=0)
