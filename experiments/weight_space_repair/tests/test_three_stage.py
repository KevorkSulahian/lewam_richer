import numpy as np
import pytest
import torch
from types import SimpleNamespace
from weight_space_repair.causal_branch import loss_event, assert_prefix, flow_head_intervention
from weight_space_repair.target_compiler import compile_row


def test_post_action_loss_alignment_and_absent_event():
    f = np.zeros((12, 4), dtype=bool); f[3:8, 0] = True
    h = np.zeros(12); h[5:9] = .05
    assert loss_event(f, h)['loss_action'] == 8
    assert loss_event(f, h)['branch_action'] == 6
    assert loss_event(f, np.zeros(12)) is None
    f[7, 0] = False
    assert loss_event(f, h)['branch_action'] == 4


def test_prefix_rejects_history_noise_and_rgb_drift():
    ref = {k: np.zeros((6, 2)) for k in ['states','actions','rgb','z','pad','noise','chunk']}
    ref['rgb'] = np.zeros((7, 2)); ref['replan_step'] = np.arange(0, 12, 2)
    for key in ('states', 'actions', 'rgb', 'z', 'noise', 'chunk', 'pad'):
        changed = {k:v.copy() for k,v in ref.items()}; changed[key][0] = 1
        with pytest.raises(ValueError): assert_prefix(ref, changed, 4)
    assert_prefix(ref, ref, 4)


def test_hook_is_event_local_and_removed_after_error():
    model = SimpleNamespace(action_out=torch.nn.Sequential(torch.nn.Identity(), torch.nn.Linear(3, 7)))
    policy = SimpleNamespace(_step=np.array([0])); x = torch.ones(1, 3)
    before = model.action_out(x).detach()
    with pytest.raises(RuntimeError):
        with flow_head_intervention(model, policy, start=2, duration=2, coordinate=6, delta=1.):
            assert torch.equal(model.action_out(x), before)
            policy._step[0] = 2
            after = model.action_out(x)
            assert torch.equal(after[:,:6], before[:,:6])
            assert torch.allclose(after[:,6], before[:,6]+1)
            raise RuntimeError('cleanup')
    assert torch.equal(model.action_out(x), before)


def test_compiler_preserves_orthogonal_feature_and_rejects_exposed_targets():
    x = np.array([[1., 0.], [1., 1.], [1., -1.]])
    p = np.array([[0., 0.], [0., 1.], [0., -1.]])
    manifest = dict(partition='FIT', causal_status='qualified', target_provenance_sha256='a'*64)
    delta, receipt = compile_row(x, np.ones(3), p, ridge=1e-8, preservation_weight=1., manifest=manifest)
    assert np.allclose(delta, [1.,0.,0.], atol=1e-6)
    assert receipt['preservation_rms'] < 1e-6
    for field, value in [('partition','development'), ('causal_status','unmeasured')]:
        with pytest.raises(ValueError):
            compile_row(x,np.ones(3),p,ridge=.1,preservation_weight=1.,manifest={**manifest,field:value})


def _diagnosis_module():
    import importlib.util
    from pathlib import Path
    path=Path(__file__).parents[1]/'three_stage_20261110/diagnosis.py'
    spec=importlib.util.spec_from_file_location('stage_diagnosis',path)
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    return module


def test_diagnosis_separates_abstention_localization_and_healthy_alarm():
    module=_diagnosis_module()
    answer=dict(assessment='localized_anomaly',coordinates=[dict(tensor='action_out.1.bias',flat_index=0)],
                confidence=.7,evidence='unusual scalar; behavioral cause unverified',limitations='one instance')
    truth=dict(injected=True,tensor='action_out.1.bias',flat_index=0)
    assert module.score_answer(answer,truth)['top1_localized']
    assert module.score_answer(answer,dict(injected=False))['healthy_alarm']
    abstain={**answer,'assessment':'insufficient_evidence','coordinates':[]}
    assert module.score_answer(abstain,truth)['abstained']
    assert not module.score_answer(abstain,truth)['top1_localized']
    for invalid in [{**answer,'confidence':float('nan')},{**answer,'coordinates':answer['coordinates']*2},
                    {**abstain,'coordinates':answer['coordinates']}]:
        with pytest.raises(ValueError):module.validate_answer(invalid)


def test_diagnosis_cannot_run_with_unapproved_spend(tmp_path):
    import json
    module=_diagnosis_module()
    contract=tmp_path/'contract.json';contract.write_text(json.dumps(dict(proposed_paid_cap_usd=100)))
    auth=tmp_path/'auth.json';auth.write_text('{}')
    with pytest.raises(PermissionError):module.run(contract,auth)
    assert sorted(p.name for p in tmp_path.iterdir())==['auth.json','contract.json']


def test_compiled_checkpoint_exact_support_and_no_exposed_targets(tmp_path):
    import importlib.util,json
    from pathlib import Path
    from weight_space_repair.checkpoints import sha256_file
    path=Path(__file__).parents[1]/'three_stage_20261110/compile_candidate.py'
    spec=importlib.util.spec_from_file_location('compiler_candidate',path)
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    checkpoint=tmp_path/'source.pt'
    torch.save({'action_out.1.weight':torch.zeros(7,2),'action_out.1.bias':torch.zeros(7),
                'untouched':torch.tensor([42.])},checkpoint)
    bank=tmp_path/'bank.npz';np.savez(bank,features=np.array([[1.,0.],[1.,1.],[1.,-1.]]),
        target_delta=np.ones(3),preservation=np.array([[0.,0.],[0.,1.],[0.,-1.]]))
    provenance=tmp_path/'provenance.json';provenance.write_text(json.dumps(dict(status='qualified',partition='FIT',synthetic=True)))
    m=dict(status='authorized_frozen',partition='FIT',layer='action_out.1',row=6,
           ridge=1e-8,preservation_weight=1.,max_changed_entries=3,max_abs_delta=2.,max_l2_delta=2.)
    for key,p in [('checkpoint',checkpoint),('bank',bank),('target_provenance',provenance)]:
        m[key]=str(p);m[key+'_sha256']=sha256_file(p)
    manifest=tmp_path/'manifest.json';manifest.write_text(json.dumps(m))
    module.materialize(manifest,tmp_path/'compiled')
    result=torch.load(tmp_path/'compiled/candidate.pt',weights_only=True)
    assert torch.count_nonzero(result['action_out.1.weight'][:6])==0
    assert result['untouched'].item()==42
    assert abs(result['action_out.1.weight'][6,0].item()-1)<1e-6
    m['partition']='development';manifest.write_text(json.dumps(m))
    with pytest.raises(ValueError):module.materialize(manifest,tmp_path/'forbidden')
    assert not (tmp_path/'forbidden').exists()


def test_diagnosis_mock_session_records_abstention_without_patch(tmp_path, monkeypatch):
    import json
    from weight_space_repair import wsp_api,wsp_kernel
    from weight_space_repair.checkpoints import sha256_file
    module=_diagnosis_module()
    answer=dict(assessment='insufficient_evidence',coordinates=[],confidence=.2,
                evidence='No supported localization',limitations='Synthetic test only')
    class Kernel:
        submission=None
        def __init__(self,*a,**kw):pass
        def __enter__(self):return self
        def __exit__(self,*a):pass
        def start(self):pass
    class Transport:
        def __init__(self,*a,**kw):pass
        def complete(self,message,thread):
            return dict(response=dict(status='completed',model='gpt-6-astra',id='resp_synthetic',
                usage=dict(input_tokens=1,output_tokens=1),output=[dict(type='message',role='assistant',
                    phase='final_answer',content=[dict(type='output_text',text=json.dumps(answer))])]))
    monkeypatch.setattr(wsp_kernel,'PersistentKernel',Kernel)
    monkeypatch.setattr(wsp_api,'ResponsesTransport',Transport)
    monkeypatch.setenv('OPENAI_API_KEY','synthetic_not_a_real_key')
    registry=tmp_path/'registry.json';registry.write_text('{"cases":[]}')
    catalog=tmp_path/'catalog.json';catalog.write_text('{}')
    prompt=tmp_path/'prompt.txt';prompt.write_text('synthetic diagnosis')
    source=tmp_path/'source.pt';source.write_text('not loaded by mock')
    c=dict(proposed_paid_cap_usd=100,transport='openai_responses',output=str(tmp_path/'result'),
        exposure_registry=str(registry),catalog=str(catalog),episode_mapping={},
        python='unused',editable=['action_out.1.bias'],
        patch_limits=dict(max_changed_parameters=10,max_fraction=.1,max_abs_delta=1.,max_l2_delta=2.),
        sessions=[dict(id='network_000',checkpoint=str(source),prompt=str(prompt))],
        hashes={str(p):sha256_file(p) for p in [registry,catalog,prompt,source]})
    contract=tmp_path/'contract.json';contract.write_text(json.dumps(c))
    auth=tmp_path/'auth.json';auth.write_text(json.dumps(dict(status='authorized_frozen',paid_cap_usd=100,
        contract_sha256=sha256_file(contract),user_authorization='synthetic test; no real dispatch')))
    module.run(contract,auth)
    result=json.loads((tmp_path/'result/completion.json').read_text())
    assert result['status']=='complete' and result['repair_claim'] is False
    assert json.loads((tmp_path/'result/network_000/diagnosis.json').read_text())==answer
