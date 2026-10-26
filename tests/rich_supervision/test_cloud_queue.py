from types import SimpleNamespace
import pytest
from lewam.rich_supervision.cloud_queue import claim_submission, require_detached_modal_run

class Ledger:
    def __init__(self):self.values={}
    def put(self,key,value,skip_if_exists=False):
        if skip_if_exists and key in self.values:return False
        self.values[key]=value;return True
    def get(self,key):return self.values.get(key)

def test_restart_reattaches_without_spawning_twice():
    ledger=Ledger();calls=[]
    def spawn():calls.append('submitted');return SimpleNamespace(object_id='fc-saved')
    first=claim_submission(ledger,'case',spawn,lambda:123,1800)
    second=claim_submission(ledger,'case',lambda:pytest.fail('duplicate ML call'),lambda:456,1800)
    assert first==second and first['call_id']=='fc-saved' and len(calls)==1

def test_ambiguous_submission_stops_instead_of_repeating():
    ledger=Ledger()
    def interrupted():raise RuntimeError('preemption during submission')
    with pytest.raises(RuntimeError,match='preemption'):claim_submission(ledger,'case',interrupted,lambda:123,1800)
    with pytest.raises(RuntimeError,match='Ambiguous'):claim_submission(ledger,'case',lambda:pytest.fail('duplicate'),lambda:456,1800)


def test_detached_submission_guard_accepts_only_explicit_detached_run():
    require_detached_modal_run(['run', '--detach', 'modal_job.py'])
    require_detached_modal_run(['run', '-d', 'modal_job.py'])
    for argv in ([], ['run', 'modal_job.py'], ['modal_job.py'], ['run', 'modal_job.py', '--detach']):
        with pytest.raises(RuntimeError, match='non-detached'):
            require_detached_modal_run(argv)
