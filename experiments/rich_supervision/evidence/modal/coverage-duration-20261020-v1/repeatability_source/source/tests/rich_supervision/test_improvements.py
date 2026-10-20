import pytest
from lewam.rich_supervision.improvements import verify_candidate


def test_registry_rejects_unplanned_candidates_before_filesystem_access(tmp_path):
    with pytest.raises(ValueError,match='Unknown'): verify_candidate(tmp_path,'../arbitrary')
