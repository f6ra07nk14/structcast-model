"""PyTorch related commands for the StructCast Model CLI application."""

from collections import OrderedDict
from functools import partial
import gc
from inspect import signature
import os
from pathlib import Path
import random
from shutil import copyfile
import sys
from time import time
import traceback
from typing import TYPE_CHECKING, Annotated, Any, Literal

from structcast.utils.base import dump_yaml_to_string
from typer import Argument, Option, Typer

import structcast_model as scm
from structcast_model.checkpoints import loading
import structcast_model.commands.shared_args as scm_args
from structcast_model.commands.utils import (
    check_gpu_memory_fraction,
    dict_parser,
    get_module_outputs,
    instantiate_object,
    path_or_any_parser,
    reduce_dict,
)
import structcast_model.loggers as scm_loggers
import structcast_model.torch as scm_torch

if TYPE_CHECKING:
    import calflops
    import numpy as np
    import ptflops
    from structcast.core import instantiator

    from structcast_model.builders import torch as torch_builder
    from structcast_model.torch import checkpoints as torch_checkpoints
    import torch
else:
    from structcast.utils.lazy_import import LazyModuleImporter

    calflops = LazyModuleImporter("calflops")
    np = LazyModuleImporter("numpy")
    ptflops = LazyModuleImporter("ptflops")
    instantiator = LazyModuleImporter("structcast.core.instantiator")
    torch_builder = LazyModuleImporter("structcast_model.builders.torch")
    torch = LazyModuleImporter("torch")
    torch_checkpoints = LazyModuleImporter("structcast_model.torch.checkpoints")


app = Typer(no_args_is_help=True)
creator = Typer(no_args_is_help=True)
app.add_typer(creator, name="create", help="Commands for creating PyTorch models and learner classes.")

DEVICE_HELP = (
    'Computation device to use: "cpu", "cuda", or an indexed form such as "cuda:1". '
    'If not specified, "cuda" is used when available, otherwise "cpu"; an explicitly requested CUDA device '
    "falls back to CPU with a warning when CUDA is unavailable."
)

SHAPES_HELP = scm_args.shapes_help('"image: [3, 224, 224]"', "torch.zeros")
template_param = scm_args.template_param_option(
    'For example: --parameter "model: {input_size: 128, output_size: 10}" --parameter "optimizer: {lr: 0.001}"'
)
shapes = scm_args.shapes_option(
    SHAPES_HELP + " When omitted, the INPUT_SHAPES declared by the built model are used, and the run fails only when "
    "neither exists."
)
device = Option(None, "--device", "-d", help=DEVICE_HELP)
compile_pattern: dict[str, Any] | None = scm_args.compile_option('"torch.compile"')
matmul_precision: Literal["highest", "high", "medium"] = scm_args.matmul_precision_option()


@creator.command(name="model")
def create_model(
    cfg_path: str = Argument(..., help="Path to the model configuration file."),
    output: str | None = scm_args.output_script_path,
    parameters: list[dict] | None = template_param,
    classname: str = Option("Model", "--classname", "-n", help="Name of the generated model class."),
    structured_output: bool | None = Option(
        None,
        "--structured-output/--no-structured-output",
        help="Force dict (structured) output on the root model. By default the configuration's "
        "STRUCTURED_OUTPUT decides, which is false unless set. Ignored with --sublayer: the "
        "selected layer's own configuration decides.",
    ),
    sublayer: str | None = Option(
        None, "--sublayer", help="The reference to a sublayer in the template to build instead of the root layer."
    ),
) -> None:
    """Create a PyTorch model from the given configuration file and parameters."""
    torch_builder.TorchBuilder.from_path(cfg_path)(
        parameters=reduce_dict(parameters),
        classname=classname,
        forced_structured_output=structured_output,
        user_defined_layer=sublayer,
    )(output)


@creator.command(name="learner")
def create_learner(
    cfg_path: str = Argument(..., help="Path to the learner configuration file."),
    output: str | None = scm_args.output_script_path,
    parameters: list[dict] | None = template_param,
    classname: str = Option("Learner", "--classname", "-n", help="Name of the generated Learner class."),
) -> None:
    """Create a PyTorch learner class from the given configuration file and parameters."""
    builder = torch_builder.TorchLearnerBuilder.from_path(cfg_path)
    builder(parameters=reduce_dict(parameters), classname=classname)(output)


def _instantiate_models(patterns: list[dict]) -> "OrderedDict[str, Any]":
    """Instantiate models from a list of name-pattern mappings."""
    res: OrderedDict[str, Any] = OrderedDict()
    for raw in patterns:
        if len(raw) != 1:
            raise ValueError(f"Each model pattern should contain exactly one model definition. Got: {raw}")
        model_name, ptn = next(iter(raw.items()))
        res[model_name] = instantiate_object(ptn)
    return res


@app.command(name="time")
def measure_inference_time(
    model_pattern: Any = scm_args.model_pattern,
    shapes: dict | None = shapes,
    device: str | None = device,
    compile_pattern: dict[str, Any] | None = compile_pattern,
    training_mode: bool = scm_args.training_mode,
    warmup_runs: int = scm_args.warmup_runs,
    times: int = scm_args.times,
    batch_size: int = scm_args.batch_size,
    matmul_precision: Literal["highest", "high", "medium"] = matmul_precision,
) -> None:
    """Measure the average inference time of a PyTorch model."""
    torch.backends.cudnn.benchmark = True
    torch.set_float32_matmul_precision(matmul_precision)
    device = scm_torch.get_torch_device(device)
    print("Initializing the model...")
    with torch.device(device):
        model = instantiate_object(model_pattern)
        shapes = scm_torch.resolve_input_shapes(model, shapes)
        scm_torch.initial_model(model, shapes)
    print("Skipping compilation..." if compile_pattern is None else "Compiling the model...")
    model = scm_torch.SingleDeviceStrategy(device=device).compile(model, instantiator.instantiate(compile_pattern))
    if training_mode:
        model.train()
    else:
        model.eval()
    cuda_sync = torch.cuda.synchronize if "cuda" in device else lambda: None
    device_type = scm_torch.get_torch_device_type(device)

    def _measure_single_run() -> float:
        with torch.device(device):
            inputs = scm_torch.create_torch_inputs(shapes, batch_size=batch_size)
        start_time = time()
        with scm_torch.autocast_inputs(inputs, device_type):
            model(**inputs)
        cuda_sync()
        return time() - start_time

    print(f"Running {warmup_runs} warmup runs...")
    for _ in range(warmup_runs):
        _measure_single_run()
    elapsed_time = 0.0
    for ind in range(times):
        print(f"Running inference iteration {ind + 1}/{times}...")
        elapsed_time += _measure_single_run()
    mode_str = "training" if training_mode else "evaluation"
    print(f'Average inference time over {times} runs ("{mode_str}" mode): {elapsed_time / times:.6f} seconds.')


@app.command(name="ptflops")
def call_ptflops(
    model_pattern: Any = scm_args.model_pattern,
    shapes: dict | None = shapes,
    output_precision: int = Option(4, help="Decimal precision for FLOPs and parameters output."),
    flops_units: Literal["GMac", "MMac", "KMac"] = Option(
        "GMac", help="Unit for the reported multiply-accumulate count."
    ),
    param_units: Literal["M", "K", "B"] = Option(
        "M", help="Units for parameters: M (millions), K (thousands), or B (billions)."
    ),
    backend: Literal["pytorch", "aten"] = Option(
        "aten",
        help='Backend for the FLOPs computation. Do not use the "pytorch" backend for transformer architectures.',
    ),
    device: str | None = device,
) -> None:
    """Calculate the FLOPs and number of parameters of a PyTorch model using ptflops."""
    device = scm_torch.get_torch_device(device)
    with torch.device(device):
        model = instantiate_object(model_pattern)
        inputs, _ = scm_torch.initial_model(model, shapes)
        with scm_torch.autocast_inputs(inputs, scm_torch.get_torch_device_type(device)):
            flops, params = ptflops.get_model_complexity_info(
                model=model,
                input_res=(1,),
                print_per_layer_stat=True,
                input_constructor=lambda _: inputs,
                verbose=True,
                ignore_modules=[],
                custom_modules_hooks={},
                backend=backend,
                output_precision=output_precision,
                flops_units=flops_units,
                param_units=param_units,
            )
    if flops:
        print(f"{'Computational complexity: ':<30}  {flops:<8}")
    if params:
        print(f"{'Number of parameters: ':<30}  {params:<8}")


@app.command(name="calflops")
def call_calflops(
    model_pattern: Any = scm_args.model_pattern,
    shapes: dict | None = shapes,
    include_bp: bool = Option(False, help="Whether to include backpropagation in FLOPs computation."),
    output_precision: int = Option(4, help="Decimal precision for FLOPs and parameters output."),
    bp_factor: float = Option(2.0, help="Factor to multiply the forward FLOPs by to estimate backpropagation FLOPs."),
    device: str | None = device,
) -> None:
    """Calculate the FLOPs and number of parameters of a PyTorch model using calflops."""
    device = scm_torch.get_torch_device(device)
    with torch.device(device):
        model = instantiate_object(model_pattern)
        inputs, _ = scm_torch.initial_model(model, shapes)
        with scm_torch.autocast_inputs(inputs, scm_torch.get_torch_device_type(device)):
            flops, macs, params = calflops.calculate_flops(
                model=model,
                input_shape=None,
                args=[],
                kwargs=inputs,
                forward_mode="forward",
                include_backPropagation=include_bp,
                compute_bp_factor=bp_factor,
                print_results=True,
                print_detailed=True,
                output_as_string=True,
                output_precision=output_precision,
                output_unit=None,
                ignore_modules=None,
            )
    print(f"FLOPs: {flops}")
    print(f"MACs: {macs}")
    print(f"Parameters: {params}")


def _tear_down_failed_rank() -> None:
    """Print the in-flight exception, then abort the process group without waiting on the other ranks.

    `destroy_process_group` drains the group, and under NCCL that blocks while a peer still sits in a
    collective waiting for this rank. The failing rank then never exits, its traceback is never printed,
    and the job only dies on the NCCL watchdog timeout, naming a healthy collective. The traceback is
    printed first so it survives any teardown; `_abort_process_group` (torch>=2.6) then returns at once,
    and torch releases without it fall back to destroying the group.
    """
    traceback.print_exc()
    sys.stderr.flush()
    abort = getattr(torch.distributed.distributed_c10d, "_abort_process_group", None)
    (abort or torch.distributed.destroy_process_group)()


def _tear_down_finished_rank(distributed: bool) -> None:
    """Destroy the process group of a finished run, once nothing holds the wrapped models anymore.

    gloo stops its threads only when the last reference to the group is dropped, and a DDP wrapper holds one.
    A wrapper that outlives the call joins them later, while holding the GIL that a thread still releasing its
    last broadcast may be waiting for: the finished run then hangs, or aborts at interpreter exit. The caller
    drops its own references first; the collection is for the cycles the wrappers sit in.

    Args:
        distributed (bool): Whether the run joined a process group at all.
    """
    if distributed:
        gc.collect()
        torch.distributed.destroy_process_group()


def _cap_gpu_memory(device: str, fraction: float | None) -> None:
    """Cap the run's CUDA device at *fraction* of its memory.

    torch has no environment variable for this, so the cap is an API call, and it is applied to the
    one device the run resolved to rather than to every visible one: under a distributed launch that
    device is the process's own ``cuda:<LOCAL_RANK>``, so each rank caps what it allocates on and
    none of them touches a sibling's share. A CPU run has nothing to cap, and the fraction is still
    validated there so a bad value fails the same way on any machine.

    Args:
        device (str): The device the run resolved to, e.g. "cuda:1" or "cpu".
        fraction (float | None): The share of the device the run may take, None to leave it uncapped.

    Raises:
        ValueError: If the fraction is not greater than 0 and at most 1.
    """
    check_gpu_memory_fraction(fraction)
    if fraction is None or "cuda" not in device:
        return
    torch.cuda.set_per_process_memory_fraction(fraction, torch.device(device).index)


def _resolve_strategy(
    strategy_pattern: Any, device: str, local_rank: int, distributed: bool, **settings: Any
) -> "scm_torch.DistributedStrategy":
    """Resolve the run's strategy: an explicit pattern wins, then DDP when distributed, else single-device."""
    if strategy_pattern is not None:
        return instantiate_object(strategy_pattern)(device=device, local_rank=local_rank, **settings)
    if distributed:
        return scm_torch.DistributedDataParallelStrategy(device=device, local_rank=local_rank, **settings)
    return scm_torch.SingleDeviceStrategy(device=device, local_rank=local_rank, **settings)


def _assemble_learner(
    *,
    model_patterns: list[dict],
    input_shapes: dict[str, Any],
    strategy: "scm_torch.DistributedStrategy",
    learner_pattern: Any,
    learner_outputs: list[str] | None,
    device: str,
    distributed: bool,
) -> tuple["OrderedDict[str, torch.nn.Module]", "scm.Learner[torch.nn.Module]", list[str], "scm_torch.TorchTracker"]:
    """Resolve lazy shapes before a strategy prepares models for optimizer construction."""
    with torch.device(strategy.initialization_device):
        models = _instantiate_models(model_patterns)
        input_shapes = scm_torch.resolve_input_shapes(models, input_shapes) or {}
        scm_torch.initial_model(models, input_shapes)
        for name, model in models.items():
            if any(torch.nn.parameter.is_lazy(t) for t in (*model.parameters(), *model.buffers())):
                raise ValueError(f'Model "{name}" still has lazy state. Supply input shapes for initialization.')
    with torch.device(device):
        factory = instantiate_object(learner_pattern)
        if "__strategy__" in signature(factory).parameters:
            learner = factory(**models, __strategy__=strategy)
            models = OrderedDict((name, learner.models[name]) for name in models)
        else:
            models = strategy.prepare(models, {})
            learner = factory(**models)
            for optimizer in learner.optimizers.values():
                scm_torch.split_mixed_param_groups(optimizer)
        if isinstance(strategy, (scm_torch.TensorParallelStrategy, scm_torch.FullyShardedTensorParallelStrategy)):
            scalers = [name for name, scaler in getattr(learner, "grad_scalers", {}).items() if scaler.is_enabled()]
            if scalers:
                raise ValueError(
                    f"{type(strategy).__name__} cannot train with an enabled gradient scaler, but the learner has "
                    f"{', '.join(scalers)}: torch cannot unscale plain and DTensor gradients together, and the ranks "
                    "can disagree about skipping an overflowed step. Build the learner with MIXED_PRECISION: false "
                    "and MIXED_PRECISION_TYPE: bfloat16, or null for float32."
                )
        learner_outputs = get_module_outputs(learner, learner_outputs, "learner")
        tracker = scm_torch.TorchTracker.from_criteria(
            learner_outputs, partial(strategy.compile, compile_kw=strategy.compile_kw), distributed
        )
    if not distributed:
        for flow_name in list(learner.flow_functions):
            setattr(learner, flow_name, strategy.compile(getattr(learner, flow_name), strategy.compile_kw))
    return models, learner, learner_outputs, tracker


def _build_callbacks(
    *,
    trainer: "scm.BaseTrainer[Any]",
    provider: "scm.SimpleDataProvider",
    strategy: "scm_torch.DistributedStrategy",
    learner_outputs: list[str],
    bests: list["scm_torch.TorchBestCriterion"],
    dcp: bool | None,
    logger: "scm_loggers.Logger",
    ci: bool,
    is_main: bool,
) -> None:
    """Install the logger and the saver/best/display callbacks on the trainer."""
    saver = scm_torch.TrainingStateSaver(logger=logger, strategy=strategy, bests=bests, dcp=dcp)
    display: list[object] = []
    if is_main:
        display.append(
            scm.Printer()
            if ci
            else scm.ProgressBar(
                steps_per_epoch=provider.steps_per_epoch,
                validation_steps=provider.validation_steps,
                training_criteria=[f"{trainer.training_prefix}{n}" for n in learner_outputs],
                validation_criteria=[f"{trainer.validation_prefix}{n}" for n in learner_outputs],
            )
        )
    trainer.callbacks = [*display, logger, *bests, saver]


@app.command()
def export(source: Path = scm_args.checkpoint_source, destination: Path = scm_args.export_destination) -> None:
    """Export a trusted local checkpoint as a CPU .pt mapping of model names to inference weights."""
    if destination.exists():
        raise FileExistsError(destination)
    with loading(scm_loggers.NullLogger(), str(source), (), formats=("pt", "dcp")) as (path, storage):
        if storage == "dcp":
            torch_checkpoints.export_weights(path, destination)
        else:
            copyfile(path / "weights.pt", destination)


@app.command()
def train(  # noqa: PLR0913, PLR0917
    model_patterns: list[dict] = Argument(
        parser=dict_parser,
        help=scm_args.object_pattern_help("the model", "MyModel", keyed=True)
        + ' Pass one positional argument per model, each a mapping with exactly one "name: pattern" entry given '
        "inline; a file path is not accepted here. The names are passed to the --learner factory as keyword "
        "arguments and are the keys used by --initializer.",
    ),
    initializer_patterns: list[dict] | None = Option(
        None,
        "--initializer",
        "-I",
        parser=dict_parser,
        help=scm_args.object_pattern_help("the initializer", "initialize_fn", keyed=True, call=False)
        + " Key each pattern by one of the model names given as positional arguments; a key matching no model is "
        "ignored. Replicated models use rank 0 initialization and broadcast. Sharded models call the initializer "
        "on each rank after reset_parameters. Return True to confirm complete initialization of a module's direct "
        "parameters and buffers. Resume initializes only nonpersistent state on deferred models.",
    ),
    shapes: list[dict] | None = scm_args.shapes_option(
        SHAPES_HELP
        + " Repeat the option to declare more inputs; occurrences are merged at the top level, so an input named "
        "twice keeps only the last occurrence. When omitted, the INPUT_SHAPES declared by the built models are "
        "used, merged across them."
    ),
    device: str | None = Option(
        None,
        "--device",
        "-d",
        help=DEVICE_HELP + " Under a distributed launch the CUDA index is replaced by the process's LOCAL_RANK.",
    ),
    gpu_memory_fraction: float | None = Option(
        None,
        "--gpu-memory-fraction",
        help="Share of its GPU's memory the run may take, greater than 0 and at most 1. It is applied with "
        "torch.cuda.set_per_process_memory_fraction to the --device the run resolved to, so under a distributed "
        "launch each rank caps its own and a CPU run caps nothing. It bounds the caching allocator, which is what "
        "a run's tensors come from, and not what the driver context or NCCL reserve beside it. Uncapped when "
        "omitted.",
    ),
    learner_pattern: Any = scm_args.learner_pattern,
    learner_outputs: list[str] | None = scm_args.learner_outputs,
    compile_pattern: dict[str, Any] | None = compile_pattern,
    trainer_pattern: Any | None = scm_args.trainer_option(
        "trainer(device=..., learner=..., tracker=..., data=..., callbacks=[])", "TorchTrainer"
    ),
    epochs: int = scm_args.epochs,
    start_epoch: int = scm_args.start_epoch,
    resume: str | None = scm_args.resume_option(
        "Load a checkpoint directory in its saved format and continue at the next epoch.", "data-order, sampler or RNG"
    ),
    dcp: Annotated[
        bool | None,
        Option(
            "--dcp/--no-dcp",
            help="Save sharded checkpoints. Defaults on for FSDP2 and tensor parallelism, off otherwise.",
        ),
    ] = None,
    training_dataset_pattern: Any = scm_args.training_dataset_option(),
    validation_dataset_pattern: Any | None = scm_args.validation_dataset_pattern,
    validation_frequency: int = scm_args.validation_frequency,
    lower_criteria: list[str] = scm_args.lower_criteria,
    higher_criteria: list[str] = scm_args.higher_criteria,
    save_criteria: list[str] = scm_args.save_criteria,
    seed: int = scm_args.seed_option(),
    matmul_precision: Literal["highest", "high", "medium"] = matmul_precision,
    experiment: str = scm_args.experiment,
    logger_name: Literal["mlflow", "wandb"] = scm_args.logger_name,
    log_arguments: list[dict] | None = scm_args.log_arguments,
    log_artifacts: list[Path] | None = scm_args.log_artifacts,
    ci: bool = scm_args.ci,
    dist_backend: str | None = Option(
        None,
        envvar="DIST_BACKEND",
        help='Communication library for the distributed process group (e.g. "nccl", "gloo"). '
        "Selected automatically from the device when not specified.",
    ),
    dist_url: str | None = Option(
        None,
        envvar="DIST_URL",
        help='Rendezvous URL for setting up distributed training. Defaults to "env://" when not specified.',
    ),
    strategy_pattern: Any | None = Option(
        None,
        "--strategy",
        parser=path_or_any_parser,
        help=scm_args.object_pattern_help("the distributed strategy factory", "MyStrategy", call=False)
        + scm_args.PATH_FORM_HELP
        + " The factory receives device, local_rank, seed, resume, compile_kw and initializers. Defaults to "
        "DistributedDataParallelStrategy when a distributed environment is detected, otherwise SingleDeviceStrategy.",
    ),
) -> None:
    """Train PyTorch models with a Learner, recording the run to an experiment-tracking service."""
    if not model_patterns:
        raise ValueError("At least one model pattern must be provided.")
    device, global_rank, local_rank, world_size, distributed = scm_torch.initial_distributed_env(
        device=device, dist_backend=dist_backend, dist_url=dist_url, return_dict=False
    )
    try:
        _cap_gpu_memory(device, gpu_memory_fraction)
        torch.backends.cudnn.benchmark = True
        torch.set_float32_matmul_precision(matmul_precision)
        strategy = _resolve_strategy(
            strategy_pattern,
            device,
            local_rank,
            distributed,
            seed=seed,
            resume=resume is not None,
            compile_kw=instantiator.instantiate(compile_pattern),
            initializers=instantiator.instantiate(reduce_dict(initializer_patterns)),
        )
        os.environ["DATA_RANK"] = str(strategy.data_rank)
        os.environ["DATA_WORLD_SIZE"] = str(strategy.data_world_size)
        torch.manual_seed(seed + strategy.data_rank)
        np.random.seed(seed + strategy.data_rank)
        random.seed(seed + strategy.data_rank)
        is_main = global_rank == 0
        input_shapes = reduce_dict(shapes)
        training_dataset = instantiate_object(training_dataset_pattern)
        validation_dataset = instantiate_object(validation_dataset_pattern) if validation_dataset_pattern else None
        provider = scm.SimpleDataProvider(training_dataset=training_dataset, validation_dataset=validation_dataset)
        if is_main:
            print("Count the dataset sizes...")
            print(f"Training dataset size: {provider.steps_per_epoch} steps.")
            print(f"Validation dataset size: {provider.validation_steps} steps.")
        models, learner, learner_outputs, tracker = _assemble_learner(
            model_patterns=model_patterns,
            input_shapes=input_shapes,
            strategy=strategy,
            learner_pattern=learner_pattern,
            learner_outputs=learner_outputs,
            device=device,
            distributed=distributed,
        )
        if is_main:
            logger: scm_loggers.Logger = (
                scm_loggers.MLflowLogger if logger_name == "mlflow" else scm_loggers.WandbLogger
            )(experiment=experiment)
        else:
            logger = scm_loggers.NullLogger()
        bests = scm_torch.TorchBestCriterion.from_criteria(higher_criteria, lower_criteria, save_criteria, logger)
        if resume is not None:
            start_epoch = scm_torch.restore_training_state(
                resume=resume,
                bests=bests,
                strategy=strategy,
                models=dict(learner.models),
                learner=learner,
                start_epoch=start_epoch,
                is_main=is_main,
                logger=logger,
            )
        trainer_type = scm_torch.TorchTrainer if trainer_pattern is None else instantiate_object(trainer_pattern)
        trainer = trainer_type(device=device, learner=learner, tracker=tracker, data=provider, callbacks=[])
        _build_callbacks(
            trainer=trainer,
            provider=provider,
            strategy=strategy,
            learner_outputs=learner_outputs,
            bests=bests,
            dcp=dcp,
            logger=logger,
            ci=ci,
            is_main=is_main,
        )
        arguments = {
            **reduce_dict(log_arguments),
            "models": model_patterns,
            "parameters": {n: sum(p.numel() for p in m.parameters() if p.requires_grad) for n, m in models.items()},
            "initializers": initializer_patterns,
            "shapes": input_shapes,
            "device": device,
            "gpu_memory_fraction": gpu_memory_fraction,
            "strategy": strategy_pattern,
            "distributed": distributed,
            "world_size": world_size,
            "dcp": dcp,
            "learner": learner_pattern,
            "learner_outputs": learner_outputs,
            "compile": compile_pattern,
            "trainer": trainer_pattern,
            "epochs": epochs,
            "start_epoch": start_epoch,
            "resume": resume,
            "training_dataset": training_dataset_pattern,
            "validation_dataset": validation_dataset_pattern,
            "validation_frequency": validation_frequency,
            "lower_criteria": lower_criteria,
            "higher_criteria": higher_criteria,
            "save_criteria": save_criteria,
            "seed": seed,
            "matmul_precision": matmul_precision,
            "experiment": experiment,
            "logger": logger_name,
            "ci": ci,
        }
        with logger:
            logger.log_params(
                {
                    "cuda_version": torch.version.cuda,
                    "torch_version": torch.__version__,
                    "epochs": epochs,
                    "steps_per_epoch": provider.steps_per_epoch,
                    "validation_steps": provider.validation_steps,
                }
            )
            logger.log_dict(arguments, "arguments.yaml")
            if hasattr(learner, "param_group_names"):
                logger.log_dict(learner.param_group_names, "param_groups.yaml")
            for artifact in log_artifacts or []:
                logger.log_artifact(str(artifact))
            if is_main:
                print(f"Registered callbacks:\n{dump_yaml_to_string(trainer.describe())}")
            trainer.fit(epochs=epochs, start_epoch=start_epoch, validation_frequency=validation_frequency)
    except BaseException:
        if distributed:
            _tear_down_failed_rank()
        raise
    del models, learner, trainer
    _tear_down_finished_rank(distributed)


__all__ = ["app"]


if not TYPE_CHECKING:
    import sys

    from structcast.utils.lazy_import import LazySelectedImporter

    sys.modules[__name__] = LazySelectedImporter(__name__, globals())
