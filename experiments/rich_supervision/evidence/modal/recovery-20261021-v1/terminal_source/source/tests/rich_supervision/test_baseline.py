"""Guard against silently shortening, resuming, or mislabeling the paper baseline."""

import pytest

from lewam.rich_supervision.baseline import archive_incomplete_evaluation, episode_successes, evaluation_command, require_complete, training_command, training_progress


def test_full_baseline_preserves_native_training_and_atomic_sync(tmp_path):
    command = training_command(tmp_path, "seed42-test")
    assert command[command.index("--config-name") + 1] == "tc"
    for value in ["train.epochs=120", "train.warmup_epochs=10", "train.steps_per_epoch=0",
                  "train.batch_size=64", "train.precision=fp32", "seed=42", "resume=false"]:
        assert value in command
    assert not any(arg.startswith("model.") for arg in command)
    assert f"ckpt_sync_dir={tmp_path / 'checkpoints/p_tc_seed42-test'}" in command
    assert "eval.num_eval=50" in evaluation_command("seed42-test")
    assert "policy=p_tc_seed42-test" in evaluation_command("seed42-test")


@pytest.mark.parametrize("text", ["train[act=nan]", "val[state=inf]", "val[reg=-inf]", "[lewam] COLLAPSE_KILL"])
def test_failed_scientific_run_stops_before_evaluation(text):
    with pytest.raises(ValueError):
        training_progress(text)


def test_truncated_successful_process_is_not_a_completed_baseline():
    progress = training_progress("[lewam] precision=fp32\n[lewam] ep 12/120  train[act=1.2] val[act=1.1] lr=1e-4  384.1s\n[lewam] DONE best_val=1.1")
    assert progress["last_epoch_logged"] == 12
    with pytest.raises(ValueError):
        require_complete(progress, checkpoint_epoch=11, collapse_marker=False)
    progress = training_progress("[lewam] ep 120/120 train[act=1] val[act=1] lr=1e-4  380.2s\n[lewam] DONE")
    require_complete(progress, checkpoint_epoch=119, collapse_marker=False)
    with pytest.raises(ValueError):
        require_complete(progress, checkpoint_epoch=118, collapse_marker=False)


def test_evaluation_recovery_preserves_partial_artifacts_and_rejects_results(tmp_path):
    original = tmp_path / "policy"
    original.mkdir()
    (original / "partial.mp4").write_bytes(b"fixture")
    archived = archive_incomplete_evaluation(original, "attempt-one")
    assert (archived / "partial.mp4").read_bytes() == b"fixture"
    assert not original.exists()
    original.mkdir()
    (original / "native_results.txt").write_text("needs review")
    with pytest.raises(FileExistsError):
        archive_incomplete_evaluation(original, "attempt-two")


def test_native_outcome_array_must_be_complete_and_boolean():
    text = "metrics: {'success_rate': 0.5, 'episode_successes': array([True,\nFalse])}"
    assert episode_successes(text, expected_count=2) == [True, False]
    with pytest.raises(ValueError):
        episode_successes(text)
    with pytest.raises(ValueError):
        episode_successes("{'episode_successes': array([True, 1])}", expected_count=2)
