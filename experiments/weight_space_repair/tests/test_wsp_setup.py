import json
from pathlib import Path
import sys

import pytest
import torch

from weight_space_repair.checkpoints import sha256_file
from weight_space_repair.wsp_store import WeightStore,PatchLimits,patch_identity
from weight_space_repair.wsp_directions import directional_edit,match_delta_norm,random_direction
from weight_space_repair.wsp_service import ForwardService
from weight_space_repair.wsp_controls import blind_plan,inject_state,localization_score


def store(tmp_path,limit=20):
    path=tmp_path/"source.pt"
    torch.save({"weight":torch.arange(6,dtype=torch.float32).reshape(2,3),"bias":torch.zeros(2),
                "encoder.weight":torch.ones(3),"mask":torch.tensor([True])},path)
    return WeightStore(path,expected_sha256=sha256_file(path),editable=["weight","bias"],
                       limits=PatchLimits(limit,1,10,100))


def test_store_all_reads_cloned_frozen_state_and_cumulative_limits(tmp_path):
    s=store(tmp_path,limit=1)
    s.load("encoder.weight").zero_()
    assert torch.equal(s.load_original("encoder.weight"),torch.ones(3))
    with pytest.raises(ValueError,match="read-only"):
        s.save_edit("encoder.weight",torch.zeros(3))
    s.save_edit("bias",torch.tensor([.5,0.]))
    value=s.load("weight");value[0,0]=1
    with pytest.raises(ValueError,match="cumulative"):
        s.save_edit("weight",value)
    assert s.edited()==["bias"]
    with pytest.raises(ValueError,match="non-finite"):
        s.save_edit("bias",torch.tensor([float('nan'),0.]))
    assert sha256_file(s.path)==s.sha256


def test_patch_roundtrip_rollback_and_noop(tmp_path):
    s=store(tmp_path)
    s.save_edit("bias",torch.tensor([.25,0.]))
    manifest=s.export(tmp_path/"patch")
    s.drop_edit("bias")
    s.import_patch(tmp_path/"patch")
    assert torch.equal(s.load("bias"),torch.tensor([.25,0.]))
    assert manifest["stats"]["changed_parameters"]==1
    s.materialize(tmp_path/"copy.pt")
    assert sha256_file(s.path)==s.sha256
    with pytest.raises(FileExistsError):
        s.materialize(tmp_path/"copy.pt")
    (tmp_path/"patch/patch.pt").write_bytes(b"broken")
    with pytest.raises(ValueError,match="payload hash"):
        s.import_patch(tmp_path/"patch")
    assert s.edited()==["bias"]
    s.drop_edit("bias");s.export(tmp_path/"noop");s.import_patch(tmp_path/"noop")
    assert s.edited()==[]


def test_direction_axes_dose_and_random_norm():
    w=torch.tensor([[1.,2.,3.],[4.,5.,6.]])
    u=torch.tensor([1.,0.])
    assert torch.equal(directional_edit(w,u,0,selected=[1]),w)
    removed=directional_edit(w,u,1,selected=[1])
    assert torch.equal(removed,torch.tensor([[1.,0.,3.],[4.,5.,6.]]))
    reverse=directional_edit(w,u,2,selected=[1])
    assert reverse[0,1]==-2
    input_edit=directional_edit(w,torch.tensor([0.,1.,0.]),1,space="input",selected=[1])
    assert torch.equal(input_edit,torch.tensor([[1.,2.,3.],[4.,0.,6.]]))
    random=directional_edit(w,random_direction(2,7),1,selected=[1])
    matched=match_delta_norm(w,removed,random)
    torch.testing.assert_close((matched-w).norm(),(removed-w).norm())
    with pytest.raises(ValueError):
        directional_edit(w,u,1,selected=[-1])
    with pytest.raises(ValueError):
        directional_edit(w,torch.zeros(2),1)


def test_blind_plan_and_fault_masks():
    public,key=blind_plan(["original","rich"],42)
    assert len(public)==6 and len(key)==6
    assert not any(word in json.dumps(public) for word in ("original","rich","bias_shift","head_suppression"))
    assert (public,key)==blind_plan(["original","rich"],42)
    source={"bias":torch.zeros(2),"weight":torch.ones(2,4)}
    changed,masks=inject_state(source,dict(variant="bias_shift",parameter="bias",index=[0],amount=.25))
    assert source["bias"].sum()==0 and changed["bias"][0]==.25
    score=localization_score(masks,masks)
    assert score["precision"]==score["recall"]==1
    unchanged,none=inject_state(source,dict(variant="unchanged"))
    assert not none and torch.equal(unchanged["weight"],source["weight"])


def test_forward_budgets_idempotency_failure_and_sealed_exclusion(tmp_path):
    calls=[]
    catalog={"p":dict(partition="practice",kind="snapshot"),"sealed":dict(partition="confirmation",kind="snapshot")}
    def backend(request):
        calls.append(request)
        return dict(measured="synthetic")
    request=dict(kind="snapshot",model="both",case_ids=["p"])
    disabled=ForwardService(tmp_path/"disabled",execution_enabled=False,case_catalog=catalog,
                            budgets={},backend=backend)
    with pytest.raises(PermissionError):
        disabled.dispatch("r0",request)
    assert not (tmp_path/"disabled").exists()
    service=ForwardService(tmp_path/"requests",execution_enabled=True,case_catalog=catalog,
                           budgets=dict(snapshot=2,rollout=0),backend=backend)
    assert service.dispatch("r1",request)==service.dispatch("r1",request)
    assert len(calls)==1
    service.candidate_identity=lambda:"different-patch"
    with pytest.raises(ValueError,match="different candidate"):
        service.dispatch("r1",request)
    service.candidate_identity=lambda:None
    with pytest.raises(ValueError,match="budget"):
        service.dispatch("r2",request)
    with pytest.raises(ValueError,match="non-practice"):
        service.dispatch("r3",{**request,"case_ids":["sealed"]})
    def broken(_):
        raise RuntimeError("synthetic backend failure")
    bad=ForwardService(tmp_path/"bad",execution_enabled=True,case_catalog=catalog,
                       budgets=dict(snapshot=4,rollout=0),backend=broken)
    with pytest.raises(RuntimeError,match="synthetic backend"):
        bad.dispatch("bad",request)
    with pytest.raises(RuntimeError,match="no automatic retry"):
        bad.dispatch("bad",request)


def test_attention_capture_is_observational_and_head_hook_removed():
    from lewam.models.lewam import MoTBlock
    from weight_space_repair.wsp_attention import capture_attention,suppress_action_head,attention_probabilities
    class Tiny(torch.nn.Module):
        def __init__(self):
            super().__init__();self.blocks=torch.nn.ModuleList([MoTBlock(8,2,False,False)])
    torch.manual_seed(4);model=Tiny().eval()
    value=torch.randn(1,4,8);mask=torch.zeros(1,1,4,4);mask[:,:,:,-1]=-torch.inf
    args=(value,mask,(2,slice(0,0),slice(2,4)),None,None)
    with torch.inference_mode():
        before=model.blocks[0](*args)
        with capture_attention(model,max_calls=1) as rows:
            after=model.blocks[0](*args)
        assert torch.equal(before,after) and len(rows)==1
        assert torch.count_nonzero(rows[0]["probabilities"][...,-1])==0
        torch.testing.assert_close(rows[0]["probabilities"].sum(-1),torch.ones(1,2,4))
        with suppress_action_head(model,0,0):
            assert not torch.equal(before,model.blocks[0](*args))
        assert torch.equal(before,model.blocks[0](*args))
    assert not model.blocks[0].out_action._forward_pre_hooks
    assert not model.blocks[0].qkv_state._forward_hooks
    with pytest.raises(ValueError):
        with capture_attention(model,max_calls=1):
            model.blocks[0](*args);model.blocks[0](*args)
    assert not model.blocks[0].qkv_action._forward_hooks


def test_persistent_kernel_isolated_and_stateful(tmp_path):
    from weight_space_repair.wsp_kernel import PersistentKernel,check_code
    import shutil
    if not shutil.which("bwrap"):
        pytest.skip("bubblewrap unavailable; no fallback")
    s=store(tmp_path)
    with PersistentKernel(s.path,tmp_path/"kernel",python=Path(sys.executable),expected_sha256=s.sha256,
            editable=["bias"],limits=s.limits,cell_timeout=45,memory_gib=8,code_runs=6) as kernel:
        result=kernel.run("x = load('bias')\nx[0] = 0.25\nsave_edit('bias', x)\nx.sum().item()")
        assert result["ok"],result
        assert "0.25" in result["output"]
        second=kernel.run("float(x.sum())")
        assert second["ok"] and "0.25" in second["output"]
        ready=json.loads((tmp_path/"kernel/ready.json").read_text())
        assert ready["network_interfaces"]==["lo"]
        assert ready["gradients_enabled"] is ready["original_writable"] is ready["host_auth_visible"] is False
        failed=kernel.run("save_edit('bias', torch.zeros(2))\n1/0")
        assert failed["ok"] is False
        assert "0.25" in kernel.run("float(load('bias')[0])")["output"]
        import numpy as np
        forward=tmp_path/"kernel/work/forward";forward.mkdir()
        np.savez(forward/"test.npz",values=np.array([3]))
        assert "[3]" in kernel.run("read_result('test.npz')['values'].tolist()")["output"]
        assert kernel.run("read_result('../bootstrap.json')")["ok"] is False
    assert sha256_file(s.path)==s.sha256
    s.import_patch(tmp_path/"kernel/work/submission_0001")
    assert s.load("bias")[0]==.25
    for code in ("import os", "torch.tensor(1.).backward()", "torch.optim.Adam([])","open('/etc/passwd')",
                 "from torch import enable_grad as e", "vars(torch)['enable_grad']()"):
        with pytest.raises(ValueError):
            check_code(code)


def test_direction_grid_prepares_controls_and_records_rejection(tmp_path):
    from weight_space_repair.wsp_candidates import build_grid
    s=store(tmp_path,limit=1)
    rows=build_grid(s,tmp_path/"grid",parameter="weight",direction=torch.ones(2),strengths=[0,1])
    assert [r["status"] for r in rows[:2]]==["prepared","prepared"]
    assert all(r["status"]=="rejected" for r in rows[2:])
    assert not s.edited() and sha256_file(s.path)==s.sha256


def test_reference_audit_accepts_only_exact_preturn_notice():
    from weight_space_repair.wsp_session import audit_turn,STARTUP_NOTICE,parse_action
    rows=[dict(type="thread.started",thread_id="00000000-0000-0000-0000-000000000001"),
          dict(type="item.completed",item=dict(type="error",message=STARTUP_NOTICE)),
          dict(type="turn.started"),dict(type="item.completed",item=dict(type="agent_message",text="reply")),
          dict(type="turn.completed",usage=dict(input_tokens=3,output_tokens=2))]
    stream=lambda: "\n".join(json.dumps(r) for r in rows)
    assert audit_turn(stream())["tool_free"]
    rows[1]["item"]["message"]="real model error"
    with pytest.raises(ValueError,match="genuine error"):
        audit_turn(stream())
    assert parse_action("```python\nx=1\n```")[0]=="python"
    with pytest.raises(ValueError):
        parse_action("```python\nx=1\n```\n```forward\n{}\n```")


def test_disabled_launcher_and_session_do_not_start_anything(tmp_path):
    from weight_space_repair.wsp_run import execute
    from weight_space_repair.wsp_session import run_session
    from weight_space_repair.wsp_store import patch_identity
    path=tmp_path/"setup.json"
    contract=dict(status="prepared_disabled",execution_enabled=False)
    path.write_text(json.dumps(contract))
    with pytest.raises(PermissionError):
        execute(path,tmp_path/"forbidden")
    with pytest.raises(PermissionError):
        run_session(contract,tmp_path/"forbidden",prompt="x",kernel=None,service=None,transport=None)
    assert not (tmp_path/"forbidden").exists()


def test_synthetic_reference_session_continues_uuid_and_requires_native_validation(tmp_path):
    import hashlib
    from weight_space_repair.wsp_session import run_session
    thread="00000000-0000-0000-0000-000000000001"
    class Transport:
        def __init__(self):
            self.index=0;self.threads=[]
        def complete(self,prompt,thread_id):
            self.threads.append(thread_id)
            replies=["```python\n# synthetic edit\nx=1\n```",
                     '```forward\n{"kind":"rollout","model":"both","case_ids":["p"]}\n```',
                     "Submitted synthetic patch; no real policy was evaluated."]
            text=replies[self.index];self.index+=1
            rows=[dict(type="thread.started",thread_id=thread),dict(type="turn.started"),
                dict(type="item.completed",item=dict(type="agent_message",text=text)),
                dict(type="turn.completed",usage=dict(input_tokens=3,output_tokens=2))]
            return dict(returncode=0,stdout="\n".join(json.dumps(r) for r in rows))
    class Kernel:
        submission=None
        def run(self,body):
            self.submission=tmp_path/"synthetic_patch";self.submission.mkdir()
            (self.submission/"manifest.json").write_text('{"base_sha256":"synthetic","tensors":{}}')
            return dict(ok=True,scope="synthetic test only")
    kernel=Kernel()
    service=ForwardService(tmp_path/"forward",execution_enabled=True,
        case_catalog=dict(p=dict(kind="rollout",partition="practice")),
        budgets=dict(snapshot=0,rollout=2),backend=lambda r:dict(synthetic=True),
        candidate_identity=lambda:patch_identity(kernel.submission) if kernel.submission else None)
    contract=dict(status="authorized_frozen",execution_enabled=True,paid_cap_usd=0,
        prompt_sha256=hashlib.sha256(b"synthetic task").hexdigest(),max_llm_turns=3,
        minimum_native_validation_episodes=1)
    transport=Transport()
    run_session(contract,tmp_path/"session",prompt="synthetic task",kernel=kernel,service=service,transport=transport)
    assert transport.threads==[None,thread,thread]
    done=json.loads((tmp_path/"session/completion.json").read_text())
    assert done["edited_policy_validation_episodes"]==1
    assert done["status"]=="submitted"
    with pytest.raises(FileExistsError):
        run_session(contract,tmp_path/"session",prompt="synthetic task",kernel=None,service=None,transport=None)


def test_submission_cannot_reuse_validation_of_a_different_patch(tmp_path):
    import hashlib
    from types import SimpleNamespace
    from weight_space_repair.wsp_session import run_session
    candidates=[]
    for i in (1,2):
        path=tmp_path/f"patch{i}";path.mkdir()
        (path/"manifest.json").write_text(json.dumps(dict(base_sha256="synthetic",tensors={
            "weight":dict(edited_sha256=str(i))})))
        candidates.append(path)
    current=[candidates[0]]
    service=ForwardService(tmp_path/"requests",execution_enabled=True,
        case_catalog=dict(p=dict(kind="rollout",partition="practice")),budgets=dict(snapshot=0,rollout=2),
        backend=lambda r:dict(synthetic=True),candidate_identity=lambda:patch_identity(current[0]))
    service.dispatch("r1",dict(kind="rollout",model="both",case_ids=["p"]))
    current[0]=candidates[1]
    class Transport:
        def complete(self,*_):
            rows=[dict(type="thread.started",thread_id="00000000-0000-0000-0000-000000000001"),
                dict(type="turn.started"),dict(type="item.completed",item=dict(type="agent_message",text="final")),
                dict(type="turn.completed",usage=dict(input_tokens=1,output_tokens=1))]
            return dict(returncode=0,stdout="\n".join(json.dumps(r) for r in rows))
    contract=dict(status="authorized_frozen",execution_enabled=True,paid_cap_usd=0,
        prompt_sha256=hashlib.sha256(b"task").hexdigest(),max_llm_turns=1,minimum_native_validation_episodes=1)
    with pytest.raises(ValueError,match="required native validation"):
        run_session(contract,tmp_path/"session",prompt="task",kernel=SimpleNamespace(submission=current[0]),
                    service=service,transport=Transport())


def test_transport_records_exact_command_and_rejects_instruction_drift(tmp_path,monkeypatch):
    import shutil
    from types import SimpleNamespace
    import weight_space_repair.wsp_session as module
    from weight_space_repair.llm_harness import HARNESS_DIR
    for source,target in (("codex_config.toml","config.toml"),("instructions_neutral.md","instructions_neutral.md")):
        shutil.copyfile(HARNESS_DIR/source,tmp_path/target)
    calls=[]
    monkeypatch.setattr(module.subprocess,"run",lambda *a,**k:SimpleNamespace(stdout="codex-cli synthetic-version"))
    def fake(prompt,**kwargs):
        calls.append(kwargs)
        return dict(returncode=0,stdout="synthetic",stderr="",seconds=0)
    monkeypatch.setattr(module,"run_proposer",fake)
    transport=module.CodexTransport(tmp_path)
    result=transport.complete("synthetic prompt","00000000-0000-0000-0000-000000000001")
    assert result["command"][:3]==["codex","exec","resume"]
    assert 'model_reasoning_effort="max"' in result["command"]
    assert "--ephemeral" not in result["command"] and result["instructions_sha256"]
    assert result["codex_version"]=="codex-cli synthetic-version" and len(calls)==1
    (tmp_path/"instructions_neutral.md").write_text("changed")
    with pytest.raises(ValueError,match="neutral instructions"):
        transport.complete("synthetic prompt")
    assert len(calls)==1
