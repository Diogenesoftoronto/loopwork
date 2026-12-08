"""E0 dead-fish lab: tiny looped decoder, synthetic System-1 tasks, controls, and scaling laws."""

from loopwork.lab.model import LoopedTransformer, LoopedTransformerConfig, ParamCounts
from loopwork.lab.tasks import ALL_TASKS, STANDARD_TASKS, TASK_SPECS, VOCAB_SIZE, TaskDataset, TaskSpec
from loopwork.lab.train import TrainConfig, TrainResult, run_experiment

__all__ = [
    "ALL_TASKS",
    "STANDARD_TASKS",
    "TASK_SPECS",
    "VOCAB_SIZE",
    "LoopedTransformer",
    "LoopedTransformerConfig",
    "ParamCounts",
    "TaskDataset",
    "TaskSpec",
    "TrainConfig",
    "TrainResult",
    "run_experiment",
]
