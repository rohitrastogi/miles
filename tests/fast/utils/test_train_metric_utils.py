import json
import os
from types import SimpleNamespace

import pytest

from miles.utils import train_metric_utils
from miles.utils.timer import Timer


@pytest.fixture(autouse=True)
def reset_timer():
    Timer().reset()
    yield
    Timer().reset()


def test_benchmark_output_is_disabled_by_default(tmp_path) -> None:
    path = tmp_path / "benchmark.json"
    args = _args(benchmark_output=None)

    _log_actor_step(args, rollout_id=0, seconds=1.0)

    assert not path.exists()


def test_only_primary_rank_writes_benchmark_output(tmp_path) -> None:
    path = tmp_path / "benchmark.json"
    args = _args(benchmark_output=str(path))

    _log_actor_step(args, rollout_id=0, seconds=1.0, is_primary_rank=False)

    assert not path.exists()


def test_benchmark_output_excludes_warmup_and_updates_atomically(tmp_path, monkeypatch) -> None:
    path = tmp_path / "nested" / "benchmark.json"
    args = _args(benchmark_output=str(path))
    replace_calls = []
    replace = os.replace

    def record_replace(source, destination):
        assert source.exists()
        replace_calls.append((source, destination))
        replace(source, destination)

    monkeypatch.setattr(train_metric_utils.os, "replace", record_replace)

    _log_actor_step(args, rollout_id=0, seconds=99.0)
    assert json.loads(path.read_text())["actor_step_seconds"] == []

    _log_actor_step(args, rollout_id=1, seconds=1.0)
    _log_actor_step(args, rollout_id=2, seconds=2.0)
    assert json.loads(path.read_text())["actor_step_seconds"] == [1.0, 2.0]

    for rollout_id in range(3, 6):
        _log_actor_step(args, rollout_id=rollout_id, seconds=float(rollout_id))

    assert json.loads(path.read_text()) == {
        "warmup_steps": 1,
        "actor_step_seconds": [1.0, 2.0, 3.0, 4.0, 5.0],
    }
    assert len(replace_calls) == 6
    assert not path.with_name(f".{path.name}.tmp").exists()


def _args(benchmark_output):
    return SimpleNamespace(
        benchmark_output=benchmark_output,
        start_rollout_id=0,
        wandb_always_use_train_step=False,
    )


def _log_actor_step(args, rollout_id, seconds, is_primary_rank=True):
    Timer().add("actor_train", seconds)
    train_metric_utils.log_perf_data_raw(
        rollout_id=rollout_id,
        args=args,
        is_primary_rank=is_primary_rank,
        compute_total_fwd_flops=None,
    )
