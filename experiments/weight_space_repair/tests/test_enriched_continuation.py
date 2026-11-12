import json
import pytest
from weight_space_repair.enriched_oracle_continuation import remaining_schedule,run

def test_continuation_excludes_completed_and_ambiguous():
 prior=[dict(source='original',index=i) for i in range(34)]
 remaining=[dict(source=s,index=i) for s in ['original','rich'] for i in range(64) if s=='rich' or i>=35]
 keys=remaining_schedule(prior,remaining)
 assert len(keys)==93 and ('original',34) not in keys and ('rich',34) in keys
 for forbidden in [dict(source='original',index=0),dict(source='original',index=34)]:
  with pytest.raises(ValueError):remaining_schedule(prior,[forbidden,*remaining[1:]])
 with pytest.raises(ValueError):remaining_schedule(prior,remaining[:-1])

def test_disabled_continuation_cannot_launch(tmp_path):
 p=tmp_path/'contract.json';p.write_text(json.dumps(dict(status='prepared_disabled')))
 with pytest.raises(ValueError,match='scope'):run(p)
 assert list(tmp_path.iterdir())==[p]
