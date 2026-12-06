import pytest

from tacdex.monitoring import TrainingMonitor


def test_disabled_monitor_does_not_create_events(tmp_path):
    with TrainingMonitor(tmp_path, {}) as monitor:
        monitor.batch("align_train", {"total": 1.})
        monitor.epoch("align_val", {"total": 2.}, 1)
    assert not (tmp_path / "tensorboard").exists()


def test_event_steps_nested_metrics_and_exception_flush(tmp_path):
    pytest.importorskip("tensorboard")
    from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

    with pytest.raises(RuntimeError, match="intentional"):
        with TrainingMonitor(tmp_path, {"tensorboard": True, "log_every_steps": 3}) as monitor:
            for step in range(1, 5):
                monitor.batch("align_train", {"total": float(step), "alignment": .5})
            monitor.epoch("align_train", {"total": 2., "reconstruction": 1.5}, 1)
            monitor.epoch("align_val", {"total": 3., "latent_std": {"real": .2, "sim": .3}}, 1)
            raise RuntimeError("intentional")
    train = EventAccumulator(str(tmp_path / "tensorboard/align_train")).Reload()
    val = EventAccumulator(str(tmp_path / "tensorboard/align_val")).Reload()
    assert [e.step for e in train.Scalars("batch/total")] == [1, 3]
    assert [e.value for e in train.Scalars("batch/total")] == [1., 3.]
    assert train.Scalars("epoch/total")[0].value == 2.
    assert val.Scalars("epoch/total")[0].value == 3.
    assert val.Scalars("epoch/latent_std/real")[0].value == pytest.approx(.2)


def test_invalid_log_interval_is_rejected(tmp_path):
    with pytest.raises(ValueError, match="positive"):
        TrainingMonitor(tmp_path, {"log_every_steps": 0})
