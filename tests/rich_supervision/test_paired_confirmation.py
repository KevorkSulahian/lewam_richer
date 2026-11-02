import pytest
from lewam.rich_supervision.paired_confirmation import summarize_pairs

def test_identical_pairs_do_not_claim_improvement():
    r=summarize_pairs([0,1],[0,1],replicates=1000)
    assert r["exact_mcnemar_p"]==1 and r["paired_interval95"]==[0,0]
    assert not r["improvement_demonstrated"]

def test_exact_discordance_and_direction():
    r=summarize_pairs([False]*10,[True]*10,replicates=1000)
    assert r["gains"]==10 and r["losses"]==0
    assert r["exact_mcnemar_p"]==2/1024 and r["improvement_demonstrated"]
    reverse=summarize_pairs([True]*10,[False]*10,replicates=1000)
    assert reverse["difference"]==-1 and not reverse["improvement_demonstrated"]

def test_invalid_pairs_rejected():
    with pytest.raises(ValueError): summarize_pairs([],[])
    with pytest.raises(ValueError): summarize_pairs([True],[True,False])
