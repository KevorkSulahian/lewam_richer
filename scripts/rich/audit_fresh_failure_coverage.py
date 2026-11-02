"""Read-only snapshot audit: no policy inference, training, or simulator actions."""
import os
os.environ.setdefault("MUJOCO_GL","egl")
import json,sys,time,hashlib
from pathlib import Path
from collections import Counter
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
import numpy as np
from lewam.rich_supervision.provenance import atomic_json,file_sha256
from lewam.rich_supervision.square_failure import classify,action_changes
from scripts.rich.audit_square_failures import restore_snapshot,decode_frame

ART=ROOT.parent/"artifacts/research_v2"
OUT=ART/"fresh_failure_coverage_v1"

def extract(runtime,states,initial_z):
    task=runtime.env.env;nut=task.nuts[task.nut_id]
    nid=task.obj_body_id[nut.name];pid=task.peg1_body_id
    site=task.robots[0].eef_site_id[task.robots[0].arms[0]]
    flags=[];height=[];near=[];features=[];stage=[]
    for state in states:
        restore_snapshot(task,state)
        data=task.sim.data
        n=data.body_xpos[nid].copy();p=data.body_xpos[pid].copy();e=data.site_xpos[site].copy()
        grasp=bool(task._check_grasp(task.robots[0].gripper,nut.contact_geoms))
        on=bool(task.on_peg(n,task.nut_id))
        retreat=bool(1-np.tanh(10*np.linalg.norm(e-n))<.6)
        success=bool(task._check_success())
        assert success==(on and retreat)
        h=n[2]-initial_z
        relative=data.body_xmat[pid].reshape(3,3).T@data.body_xmat[nid].reshape(3,3)
        tilt=np.degrees(np.arccos(np.clip(relative[2,2],-1,1)))
        angle=np.arctan2(relative[1,0],relative[0,0])
        yaw=np.degrees(abs((angle+np.pi/4)%(np.pi/2)-np.pi/4))
        flags.append([grasp,on,retreat,success]);height.append(h)
        near.append(abs(n[0]-p[0])<.03 and abs(n[1]-p[1])<.03)
        features.append(np.r_[n-p,e-n,tilt,yaw])
        stage.append("placed" if on else "raised" if h>=.04 else "grasped" if grasp else "ungrasped")
    return dict(flags=np.asarray(flags,bool),height=np.asarray(height),near=np.asarray(near,bool),
        geometry=np.asarray(features),stage=np.asarray(stage))

def main():
    import h5py
    from lewam.rich_supervision.square_runtime import SquareRuntime
    OUT.mkdir(exist_ok=False)
    started=time.monotonic()
    fresh=ART/"fresh_checkpoint_confirmation_v1"
    done=json.loads((fresh/"completion.json").read_text())
    assert file_sha256(fresh/"records.json")==done["records_sha256"]
    records=json.loads((fresh/"records.json").read_text())
    invpath=ART/"action_history_native_v1/inventory.json"
    inventory=json.loads(invpath.read_text())
    corrections=[r for r in inventory if r["source"]=="corrective"]
    assert len(corrections)==113
    write=lambda stage,**kw:atomic_json(OUT/"status.json",dict(stage=stage,seconds=time.monotonic()-started,**kw))
    atomic_json(OUT/"design.json",dict(
        source_script_sha256=file_sha256(__file__),fresh_records_sha256=file_sha256(fresh/"records.json"),
        inventory_sha256=file_sha256(invpath),
        population="All110failed rollouts plus48discordant successful comparators; action statistics all200pairs",
        labels="Existing square_failure.classify rules,4cm raise with2/6cm sensitivity",
        coverage="All7791fit correction action-start states; four native stage bins;8Dphysical context; max normalized coordinate distance",
        geometry_tolerances="3cm each nut-peg/eef-nut XYZ coordinate,15degrees tilt/symmetry-aware yaw;half/double sensitivity",
        query="20evenly spaced post-action states per failed rollout, separately terminal; per-rollout equal weight",
        gate="All recorded terminal success flags reproduced; video restoration medianRGBMAE<5,90%<8 on first6gains+first6losses,both arms",
        causal=False,policy_inference=0,simulator_actions=0,paid_jobs=0,
        key_limitation="Fresh candidate trained on ordinary data only; correction coverage cannot explain its treatment effect"))
    source=ROOT.parent/"artifacts/square/source/demo_v15.hdf5"
    rows=[];checks=[];paired=[];failure_queries=[];query_meta=[]
    groups={r["index"]:("gain" if r["candidate"]["success"] and not r["frozen"]["success"] else
        "loss" if r["frozen"]["success"] and not r["candidate"]["success"] else
        "both_success" if r["frozen"]["success"] else "both_fail") for r in records}
    selected_checks=set([i for g in ("gain","loss") for i in [j for j in groups if groups[j]==g][:6]])
    with h5py.File(source,"r") as h:
        runtime=SquareRuntime(json.loads(h["data"].attrs["env_args"]))
        runtime.step=lambda *a,**kw:(_ for _ in ()).throw(RuntimeError("Snapshot audit cannot execute actions"))
        try:
            for r in records:
                i=r["index"];group=groups[i]
                traces={}
                for arm in ("frozen","candidate"):
                    path=fresh/"evaluations"/f"{i:03d}_{arm}"/"trace.npz"
                    assert file_sha256(path)==r[arm]["trace_sha256"]
                    with np.load(path) as z:traces[arm]={k:z[k].copy() for k in z.files}
                n=min(100,len(traces["frozen"]["actions"]),len(traces["candidate"]["actions"]))
                paired.append(dict(index=i,group=group,steps=n,
                    frozen=action_changes(traces["frozen"]["actions"],2,n),
                    candidate=action_changes(traces["candidate"]["actions"],2,n)))
                if group=="both_success":continue
                state=np.load(fresh/"initializations"/f"{i:03d}.npy")
                xml=(fresh/"initializations"/f"{i:03d}.xml").read_text()
                runtime.reset(xml,state,seed=r["frozen"]["case"]["environment_seed"])
                task=runtime.env.env;initial_z=float(task.sim.data.body_xpos[task.obj_body_id["SquareNut"],2])
                for arm,t in traces.items():
                    runtime.reset(xml,state,seed=r[arm]["case"]["environment_seed"])
                    post=np.concatenate([t["states"][1:],t["final_state"][None]],axis=0)
                    f=extract(runtime,post,initial_z)
                    assert bool(f["flags"][:,3].any())==r[arm]["success"],(i,arm,"success mismatch")
                    assert bool(f["flags"][-1,3])==r[arm]["success"]
                    row=dict(index=i,arm=arm,group=group,success=r[arm]["success"],steps=len(post),
                        category=classify(f["flags"],f["height"],f["near"]),
                        sensitivity={str(cm):classify(f["flags"],f["height"],f["near"],lift=cm/100) for cm in (2,4,6)},
                        stages=dict(Counter(f["stage"])),max_raise_cm=float(f["height"].max()*100),
                        terminal_stage=str(f["stage"][-1]),terminal_geometry=f["geometry"][-1].tolist(),
                        final_on_peg=bool(f["flags"][-1,1]),final_grasp=bool(f["flags"][-1,0]))
                    rows.append(row)
                    path=OUT/"features"/f"{i:03d}_{arm}.npz";path.parent.mkdir(exist_ok=True)
                    np.savez_compressed(path,**f)
                    if not row["success"]:
                        take=np.linspace(0,len(post)-1,min(20,len(post)),dtype=int)
                        failure_queries.extend(f["geometry"][take])
                        query_meta.extend(dict(index=i,arm=arm,group=group,step=int(k),stage=str(f["stage"][k]),terminal=bool(k==len(post)-1)) for k in take)
                    if i in selected_checks:
                        video=fresh/"evaluations"/f"{i:03d}_{arm}"/"video.mp4"
                        assert file_sha256(video)==r[arm]["video_sha256"]
                        recorded=decode_frame(video,len(post))
                        restored=runtime.image()
                        checks.append(dict(index=i,arm=arm,mae=float(np.abs(recorded.astype(float)-restored).mean())))
                    write("failure_snapshots",completed_rollouts=len(rows),target=158)
            errors=np.array([r["mae"] for r in checks])
            assert len(checks)==24 and np.median(errors)<5 and np.mean(errors<8)>=.9,checks
            fit_features=[];fit_stages=[];fit_ids=[];fit_episodes=[];fit_rows=[]
            for k,r in enumerate(corrections):
                ep=r["episode_id"];demo=h["data"][ep]
                runtime.reset(demo.attrs["model_file"],demo["states"][0])
                initial_z=float(runtime.env.env.sim.data.body_xpos[runtime.env.env.obj_body_id["SquareNut"],2])
                path=ART/"information_cache_inputs_v1"/(r["case_id"]+".npz")
                assert file_sha256(path)==r["trace_sha256"]
                with np.load(path) as z:
                    start,end=r["first_start"],r["last_start_exclusive"]
                    assert end-start==r["starts"]
                    f=extract(runtime,z["states"][start:end],initial_z)
                fit_features.extend(f["geometry"]);fit_stages.extend(f["stage"])
                fit_ids.extend([r["case_id"]]*len(f["stage"]));fit_episodes.extend([ep]*len(f["stage"]))
                fit_rows.append(dict(case_id=r["case_id"],episode_id=ep,states=len(f["stage"]),stage_counts=dict(Counter(f["stage"]))))
                write("correction_snapshots",completed=k+1,total=113)
        finally:runtime.close()
    assert len(rows)==158 and sum(not r["success"] for r in rows)==110 and len(fit_features)==7791
    from scipy.spatial import cKDTree
    scale=np.array([.03]*6+[15.,15.])
    fit_features=np.asarray(fit_features);fit_stages=np.asarray(fit_stages)
    queries=np.asarray(failure_queries)
    match=[]
    for stage in ("ungrasped","grasped","raised","placed"):
        fit_take=np.flatnonzero(fit_stages==stage)
        assert len(fit_take)
        tree=cKDTree(fit_features[fit_take]/scale)
        qt=np.array([i for i,r in enumerate(query_meta) if r["stage"]==stage],int)
        if not len(qt):continue
        distance,neighbor=tree.query(queries[qt]/scale,p=np.inf)
        for q,d,j in zip(qt,distance,neighbor):
            ix=int(fit_take[j])
            match.append(dict(**query_meta[q],distance=float(d),nearest_fit_case=fit_ids[ix],
                nearest_fit_episode=fit_episodes[ix]))
    atomic_json(OUT/"rollouts.json",rows);atomic_json(OUT/"action_pairs.json",paired)
    atomic_json(OUT/"correction_rows.json",fit_rows);atomic_json(OUT/"coverage_matches.json",match)
    atomic_json(OUT/"render_checks.json",checks)
    np.savez_compressed(OUT/"correction_features.npz",geometry=fit_features,stage=fit_stages,
        case_ids=np.asarray(fit_ids),episode_ids=np.asarray(fit_episodes))
    atomic_json(OUT/"completion.json",dict(status="complete",rollouts=158,failed_rollouts=110,
        corrective_states=7791,render_checks=24,median_render_mae=float(np.median(errors)),
        fraction_render_mae_below8=float(np.mean(errors<8)),all_terminal_success_reproduced=True,
        hashes={p.name:file_sha256(p) for p in OUT.glob("*.json") if p.name!="status.json"},
        policy_inference=0,simulator_actions=0,paid_jobs=0,seconds=time.monotonic()-started))
    write("complete")

if __name__=="__main__":main()
