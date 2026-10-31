from lewam.rich_supervision.paired_collection_v2 import takeover_reason,handback_ready,collection_gate


def history():
    return [dict(grasp=True,success=False,distance=.2,previous_grip=1.,height_above_settled=.05) for _ in range(40)]


def test_commanded_release_suppresses_false_loss_and_stagnation():
    h=history();h[-1]['grasp']=False;h[-1]['previous_grip']=-1
    assert takeover_reason(h) is None
    h[-1]['previous_grip']=1
    assert takeover_reason(h)=='lost_stable_grasp'


def test_initial_open_hand_does_not_suppress_stagnation():
    h=history()
    for r in h:r.update(grasp=False,previous_grip=-1)
    assert takeover_reason(h)=='stagnation_heuristic'


def test_handback_requires_stable_lift_and_comparable_progress():
    h=history()
    assert handback_ready(h,entry_grasp=False,entry_distance=.01,teacher_steps=5)
    assert not handback_ready(h,entry_grasp=True,entry_distance=.21,teacher_steps=5)
    assert handback_ready(h,entry_grasp=True,entry_distance=.23,teacher_steps=5)
    h[-2]['grasp']=False
    assert not handback_ready(h,entry_grasp=False,entry_distance=.01,teacher_steps=5)


def test_handback_without_student_execution_cannot_pass():
    row=dict(teacher_steps=20,handbacks=1,student_steps_after_handback=0,success=True)
    assert not collection_gate([row,row])
    row['student_steps_after_handback']=1
    assert collection_gate([row,row])
