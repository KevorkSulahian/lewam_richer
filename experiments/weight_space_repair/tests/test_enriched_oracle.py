import pytest
from weight_space_repair.enriched_oracle import select_cases

def row(i,success,t=100,height=.05):
 return dict(source='original',index=i,baseline=dict(success=success,trigger=t),trigger_features=dict(peg_xy=.02,height=height))

def test_matching_is_split_locked_deterministic_and_without_replacement():
 rows=[row(0,False),row(1,False),row(2,True,t=105),row(3,True,t=120),row(32,False),row(33,True,t=100)]
 a=select_cases(rows);b=select_cases(list(reversed(rows)))
 assert a==b
 assert [(p['failure'],p['success']) for p in a['pairs']]==[(0,2),(1,3),(32,33)]
 assert len({(r['source'],r['index']) for r in a['selected']})==6

def test_cap_no_trigger_and_missing_controls_are_explicit():
 rows=[row(i,False) for i in range(6)]+[row(6,True,t=None)]
 s=select_cases(rows)
 assert len(s['selected'])==4 and all(p['success'] is None for p in s['pairs'])
 assert s['inventory'][0]['omitted_failures']==[4,5]
 with pytest.raises(ValueError):select_cases(rows+[rows[0]])
