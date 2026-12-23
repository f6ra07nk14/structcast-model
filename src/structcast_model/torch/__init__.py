"""Torch Extensions for StructCast-Model."""

from typing import TYPE_CHECKING

__all__ = [
    "PARALLEL_STYLES",
    "CriteriaTracker",
    "DType",
    "DeviceLike",
    "DistributedDataParallelStrategy",
    "DistributedStrategy",
    "FullyShardedDataParallelStrategy",
    "FullyShardedTensorParallelStrategy",
    "SingleDeviceStrategy",
    "Tensor",
    "TensorParallelStrategy",
    "TorchBestCriterion",
    "TorchTracker",
    "TorchTrainer",
    "TrainingStateSaver",
    "autocast_inputs",
    "clip_gradients",
    "create_opt",
    "create_torch_inputs",
    "get_decays",
    "get_learning_rate",
    "get_named_parameters",
    "get_param_groups",
    "get_torch_device",
    "get_torch_device_type",
    "initial_distributed_env",
    "initial_model",
    "layers",
    "matched_shard_modules",
    "resolve_input_shapes",
    "restore_requires_grad",
    "restore_training_state",
    "set_lr_scale",
    "split_mixed_param_groups",
    "sync_gate",
]

if TYPE_CHECKING:
    from structcast_model.torch import layers
    from structcast_model.torch.distributed import (
        PARALLEL_STYLES,
        DistributedDataParallelStrategy,
        DistributedStrategy,
        FullyShardedDataParallelStrategy,
        FullyShardedTensorParallelStrategy,
        SingleDeviceStrategy,
        TensorParallelStrategy,
        clip_gradients,
        initial_distributed_env,
        matched_shard_modules,
        split_mixed_param_groups,
        sync_gate,
    )
    from structcast_model.torch.optimizers import (
        create_opt,
        get_decays,
        get_learning_rate,
        get_named_parameters,
        get_param_groups,
        restore_requires_grad,
        set_lr_scale,
    )
    from structcast_model.torch.trainer import (
        CriteriaTracker,
        TorchBestCriterion,
        TorchTracker,
        TorchTrainer,
        TrainingStateSaver,
        autocast_inputs,
        create_torch_inputs,
        initial_model,
        resolve_input_shapes,
        restore_training_state,
    )
    from structcast_model.torch.types import DeviceLike, DType, Tensor
    from structcast_model.torch.utils import get_torch_device, get_torch_device_type
else:
    import sys

    from structcast.utils.lazy_import import LazySelectedImporter

    import_structure = {
        "distributed": [
            "PARALLEL_STYLES",
            "DistributedDataParallelStrategy",
            "DistributedStrategy",
            "FullyShardedDataParallelStrategy",
            "FullyShardedTensorParallelStrategy",
            "SingleDeviceStrategy",
            "TensorParallelStrategy",
            "clip_gradients",
            "initial_distributed_env",
            "matched_shard_modules",
            "split_mixed_param_groups",
            "sync_gate",
        ],
        "layers": [],
        "optimizers": [
            "create_opt",
            "get_decays",
            "get_learning_rate",
            "get_named_parameters",
            "get_param_groups",
            "restore_requires_grad",
            "set_lr_scale",
        ],
        "trainer": [
            "CriteriaTracker",
            "TorchBestCriterion",
            "TorchTracker",
            "TorchTrainer",
            "TrainingStateSaver",
            "autocast_inputs",
            "create_torch_inputs",
            "initial_model",
            "resolve_input_shapes",
            "restore_training_state",
        ],
        "types": ["DType", "DeviceLike", "Tensor"],
        "utils": ["get_torch_device", "get_torch_device_type"],
    }
    sys.modules[__name__] = LazySelectedImporter(__name__, globals(), import_structure)
