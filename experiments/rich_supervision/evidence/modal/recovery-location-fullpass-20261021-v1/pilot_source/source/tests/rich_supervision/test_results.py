import pytest

from lewam.rich_supervision.results import training_epochs


def log_line(epoch):
    return f"[lewam] ep {epoch}/2 train[act=1 state=0.2 reg=2 zstd=0.5] val[act=0.8 state=0.1 reg=3 zstd=0.4] lr=1e-4  12.0s\n"


def test_complete_training_log_preserves_native_metrics():
    rows = training_epochs(log_line(1) + log_line(2) + "[lewam] DONE", expected=2)
    assert rows[-1]["validation_act"] == .8
    assert sum(row["seconds"] for row in rows) == 24


@pytest.mark.parametrize("text", [log_line(1) + "[lewam] DONE", log_line(1) * 2 + "[lewam] DONE",
    log_line(2) + log_line(1) + "[lewam] DONE", (log_line(1) + log_line(2)).replace("act=1", "act=nan") + "[lewam] DONE"])
def test_incomplete_or_invalid_training_log_is_not_reported_complete(text):
    with pytest.raises(ValueError):
        training_epochs(text, expected=2)
