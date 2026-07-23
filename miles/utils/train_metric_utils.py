import json
import logging
import os
from argparse import Namespace
from collections.abc import Callable
from copy import deepcopy
from pathlib import Path

from miles.utils.metric_utils import compute_rollout_step
from miles.utils.timer import Timer
from miles.utils.tracking_utils import tracking

logger = logging.getLogger(__name__)


def log_perf_data_raw(
    rollout_id: int,
    args: Namespace,
    is_primary_rank: bool,
    compute_total_fwd_flops: Callable,
    extra_metrics: dict | None = None,
) -> None:
    timer_instance = Timer()
    log_dict_raw = deepcopy(timer_instance.log_dict())
    timer_instance.reset()

    if not is_primary_rank:
        return

    log_dict = {f"perf/{key}_time": val for key, val in log_dict_raw.items()}
    if extra_metrics:
        log_dict.update(extra_metrics)

    if ("perf/actor_train_time" in log_dict) and (compute_total_fwd_flops is not None):
        total_fwd_flops = compute_total_fwd_flops(seq_lens=timer_instance.seq_lens)

        if "perf/log_probs_time" in log_dict:
            log_dict["perf/log_probs_tflops"] = total_fwd_flops / log_dict["perf/log_probs_time"]

        if "perf/ref_log_probs_time" in log_dict:
            log_dict["perf/ref_log_probs_tflops"] = total_fwd_flops / log_dict["perf/ref_log_probs_time"]

        if log_dict["perf/actor_train_time"] > 0:
            log_dict["perf/actor_train_tflops"] = 3 * total_fwd_flops / log_dict["perf/actor_train_time"]
            log_dict["perf/actor_train_tok_per_s"] = sum(timer_instance.seq_lens) / log_dict["perf/actor_train_time"]

    if "perf/train_wait_time" in log_dict and "perf/train_time" in log_dict:
        total_time = log_dict["perf/train_wait_time"] + log_dict["perf/train_time"]
        if total_time > 0:
            log_dict["perf/step_time"] = total_time
            log_dict["perf/wait_time_ratio"] = log_dict["perf/train_wait_time"] / total_time

    if "perf/actor_train_time" in log_dict and "perf/step_time" in log_dict:
        _write_benchmark_step(
            args,
            rollout_id,
            actor_step_seconds=log_dict["perf/actor_train_time"],
            step_seconds=log_dict["perf/step_time"],
        )

    logger.info(f"perf {rollout_id}: {log_dict}")

    step = compute_rollout_step(args, rollout_id)
    log_dict["rollout/step"] = step
    tracking.log(args, log_dict, step_key="rollout/step")


def _write_benchmark_step(
    args: Namespace,
    rollout_id: int,
    *,
    actor_step_seconds: float,
    step_seconds: float,
) -> None:
    output = getattr(args, "benchmark_output", None)
    if output is None:
        return

    path = Path(output)
    start_rollout_id = getattr(args, "start_rollout_id", None) or 0
    result = {
        "warmup_steps": 1,
        "step_seconds": [],
        "actor_step_seconds": [],
    }
    if rollout_id != start_rollout_id:
        if path.exists():
            result = json.loads(path.read_text(encoding="utf-8"))
        result["step_seconds"].append(float(step_seconds))
        result["actor_step_seconds"].append(float(actor_step_seconds))

    _write_json_atomic(path, result)


def _write_json_atomic(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = path.with_name(f".{path.name}.tmp")
    with temporary_path.open("w", encoding="utf-8") as file:
        json.dump(value, file, indent=2)
        file.write("\n")
        file.flush()
        os.fsync(file.fileno())
    os.replace(temporary_path, path)
