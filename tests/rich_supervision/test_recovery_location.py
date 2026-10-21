import numpy as np
import pytest
from lewam.rich_supervision.recovery_location import pass_order,check_coverage,action_windows


def test_ten_complete_passes_include_final_short_batch_and_every_source():
    count=131;seen=np.zeros(count,np.uint16);hashes=[]
    for epoch in range(10):
        order=pass_order(count,epoch);assert np.array_equal(order,pass_order(count,epoch))
        assert sorted(order.tolist())==list(range(count))
        for start in range(0,count,64):seen[order[start:start+64]]+=1
        assert check_coverage(seen,epoch+1)['total_presentations']==count*(epoch+1)
        hashes.append(order.tobytes())
    assert len(set(hashes))==10 and seen.min()==seen.max()==10
    seen[-1]-=1
    with pytest.raises(ValueError,match='Every eligible'):check_coverage(seen,10)


def test_windows_cannot_read_previous_episode_or_terminal_action():
    episodes=[dict(identity='ordinary',image_offset=0,frame_count=8),
              dict(identity='recovery_after_pulse',image_offset=8,frame_count=4)]
    w=action_windows(episodes)
    assert len(w['current'])==10
    assert w['history'][7].tolist()==[8,8] and w['history_pad'][7].tolist()==[True,False]
    assert w['action_rows'][7].min()>=8
    assert w['action_rows'][6].max()==6 and w['action_valid'][6].sum()==1
    assert w['action_rows'][-1].max()==10 and w['action_valid'][-1].sum()==1
