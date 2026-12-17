"""Builder for Keras models."""

import ast
from collections import defaultdict
from collections.abc import Mapping
from dataclasses import dataclass
from functools import cached_property
from typing import TYPE_CHECKING, Any, ClassVar, Literal, Self

from pydantic import field_validator, model_validator
from structcast.core.exceptions import SpecError

from structcast_model.builders.auto_name import AutoName
from structcast_model.builders.base import (
    BaseLearnerBuilder,
    BaseModelBuilder,
    LayerIntermediate,
    LearnerIntermediate,
    OptimizerSegment,
)
from structcast_model.builders.schema import LearnerBehavior, Template, UserDefinedLearner
from structcast_model.builders.utils import optimizer_hash, statement_names, stored_names
from structcast_model.utils.base import unique

_STATEFUL_KERAS_LAYERS = frozenset(
    {
        "AlphaDropout",
        "BatchNormalization",
        "Dropout",
        "GaussianDropout",
        "GaussianNoise",
        "SpatialDropout1D",
        "SpatialDropout2D",
        "SpatialDropout3D",
        "SyncBatchNormalization",
    }
)
"""Keras layers that draw from a seed or update their own variables, plus every `Random*` preprocessing layer.

Matched by the name a layer is constructed under, so a user-defined class doing the same thing --
including one reached through `_file_` -- is invisible here and documented in `REFERENCE.md` instead.
"""

_DROPOUT_KEYWORD_KERAS_LAYERS = frozenset({"Attention", "GRU", "LSTM", "MultiHeadAttention", "SimpleRNN"})
"""Keras layers that draw from a seed only through a `dropout` or `recurrent_dropout` keyword defaulting to 0.

Kept apart from `_STATEFUL_KERAS_LAYERS` because leaving the keyword out is itself a rate of 0, where
leaving out a `Dropout` rate only means it was passed some other way.
"""


def _stateful_sublayer(expression: str) -> str | None:
    """Return the blocklisted Keras layer one emitted constructor expression builds, if it builds one.

    A member of the Dropout family whose rate is a literal 0 is let through: `Dropout.call` is guarded
    by `self.rate > 0`, so it returns its input untouched and draws nothing, and the recomputation
    matches the first pass. That is the shape a stochastic-depth section takes when its rate is
    parametrized down to zero. The family takes its rate first, so `Dropout(0.0)` counts as much as
    `Dropout(rate=0.0)`; nothing else on the blocklist reads its first argument as a rate, and
    `BatchNormalization(0)` names an axis.

    The attention and recurrent layers draw under the same guard, once per rate keyword, so every one
    written has to be a literal 0 -- an `LSTM` with `recurrent_dropout=0.2` still draws -- and writing
    none is 0 too. They are judged by those keywords alone: their rates are never the first argument,
    so one passed positionally or through a `**` expansion is not seen.
    """
    try:
        node = ast.parse(expression, mode="eval").body
    except SyntaxError:
        return None
    if not isinstance(node, ast.Call):
        return None
    called = node.func
    name = called.attr if isinstance(called, ast.Attribute) else getattr(called, "id", "")
    if not (name in _STATEFUL_KERAS_LAYERS or name in _DROPOUT_KEYWORD_KERAS_LAYERS or name.startswith("Random")):
        return None
    rates = [k.value for k in node.keywords if k.arg in ("rate", "dropout", "recurrent_dropout")]
    if "Dropout" in name:
        rates += node.args[:1]
    if (rates or name in _DROPOUT_KEYWORD_KERAS_LAYERS) and all(
        isinstance(rate, ast.Constant) and rate.value == 0 for rate in rates
    ):
        return None
    return name


def _stateful_sublayers(layer: LayerIntermediate) -> list[str]:
    """Collect the blocklisted layers anywhere under one layer, its nested TYPE/CFG sections included.

    Recursion is the point: a stochastic-depth section is a sublayer of the block that gets
    checkpointed, one level down, and recomputation reaches just as far as the forward pass does.
    """
    found: list[str] = []
    for value in layer.layers.values():
        if isinstance(value, LayerIntermediate):
            found += _stateful_sublayers(value)
        elif name := _stateful_sublayer(value):
            found.append(name)
    return found


class KerasLayerIntermediate(LayerIntermediate):
    """Intermediate representation of a Keras layer.

    Generates a ``keras.Layer`` subclass with a ``call`` method that accepts a ``training`` keyword argument,
    propagating it to every sub-layer call to support Keras's standard training/inference mode.

    Example:
        >>> from structcast_model.builders.keras import KerasLayerIntermediate
        >>> script = KerasLayerIntermediate(
        ...     classname="Unit",
        ...     imports={},
        ...     inputs=["x"],
        ...     outputs=["y"],
        ...     layers={},
        ...     flow=[("x", "y", None)],
        ...     inference_flow=[],
        ...     structured_output=False,
        ... )._get_layer_script("Unit", [])
        >>> "class Unit(keras.layers.Layer):" in script
        True
    """

    default_imports: ClassVar[dict[str, set[str | None]]] = {"keras": {None}}
    """Default imports for Keras layers."""

    @model_validator(mode="after")
    def _reject_stateful_sublayers(self) -> Self:
        """Refuse to checkpoint a layer whose subtree carries state the recomputation would advance.

        Here rather than in the builder hook because the whole subtree is only assembled by the time
        the intermediate exists: the sublayers of the sublayers are what the earlier import-name scan
        could not see.
        """
        if self.gradient_checkpointing is None or not (stateful := _stateful_sublayers(self)):
            return self
        rate = "a literal rate of 0"
        if "Dropout" in stateful[0]:
            rate += ", keyword or first positional"
        raise SpecError(
            f'GRADIENT_CHECKPOINTING cannot be applied to a layer whose FLOW builds "{stateful[0]}", here or in '
            "one of its sublayers: keras.remat runs the wrapped body a second time in the backward pass, and a "
            "layer that draws from a seed or updates its own variables does it twice -- different gradients on "
            "the TensorFlow and PyTorch backends, a tracer error on JAX. Checkpoint a layer that holds no such "
            f"state, or parametrize {stateful[0]} down to {rate}, which draws nothing."
        )

    def _get_layer(self, layername: str) -> str:
        """Get the sub-layer with the given name."""
        return f"self.{layername}"

    def _forward_flow(self, flow: list[tuple[str, str, str | None]]) -> list[str]:
        """Generate call expressions that forward the ``training`` flag to sub-layers."""
        return [f"{o} = {self._get_layer(L)}({i}, training=training)" if L else f"{o} = {i}" for i, o, L in flow]

    def _get_layer_script(self, class_name: str, initialized_layers: list[str]) -> str:
        """Return the Python class script for a Keras layer."""
        indent = " " * 4
        sep = "\n" + indent * 2
        if self._forward_inference_flow:
            codes = [
                "if training:",
                *[indent + c for c in self._forward_training_flow],
                "else:",
                *[indent + c for c in self._forward_inference_flow],
            ]
        else:
            codes = self._forward_training_flow
        inputs = self._forward_inputs
        inputs += ", " if inputs else ""
        body = "call"
        wrapper = ""
        prologue = "super().__init__(**kwargs)"
        if self.gradient_checkpointing is not None:
            prologue += f"{sep}structcast_model.keras.layers.disable_flash_attention_for_remat()"
            body = "_call_body"
            remat = "keras.remat(lambda *arrays: self._call_body(*arrays, training=training, **kwargs))"
            wrapper = (
                f"    def call(self, {inputs}*, training = None, **kwargs):\n"
                f"        if training:\n"
                f"            return {remat}({self._forward_inputs})\n"
                f"        return self._call_body({inputs}training=training, **kwargs)\n\n"
            )
        return f"""\
class {class_name}(keras.layers.Layer):

    def __init__(self, **kwargs):
        {prologue}
        self.input_names = {self.inputs}
        self.input_shapes = {self.input_shapes}
        self.output_names = {self.outputs}
        {sep.join([f"{self._get_layer(v)}" for v in initialized_layers])}

{wrapper}    def {body}(self, {inputs}*, training = None, **kwargs):
        {sep.join(codes)}
        return {self._forward_outputs}
"""


@dataclass(kw_only=True, slots=True)
class KerasBuilder(BaseModelBuilder[KerasLayerIntermediate]):
    """Builder for Keras models.

    Generates Python scripts containing ``keras.Layer`` subclasses from a YAML template,
    following the same template-to-code pipeline as :class:`~structcast_model.builders.torch.TorchBuilder`.

    Example:
        >>> from structcast_model.builders.keras import KerasBuilder
        >>> raw = {
        ...     "INPUTS": ["x"],
        ...     "OUTPUTS": ["y"],
        ...     "FLOW": [["x", "y", {"_obj_": [["_addr_", "keras.layers.Dense"], ["_call_", {"units": 4}]]}]],
        ... }
        >>> built = KerasBuilder(raw=raw)(classname="TinyNet")
        >>> built.classname
        'TinyNet'
    """

    user_defined_layer_type: ClassVar[type[KerasLayerIntermediate]] = KerasLayerIntermediate

    def _resolve_gradient_checkpointing(
        self,
        imports: defaultdict[str, set[str | None]],
        config: bool | dict[str, Any],
    ) -> dict[str, str] | None:
        """Reject the mapping form: `keras.remat` takes the function alone.

        The sub-layers recomputation would run twice are rejected by
        `KerasLayerIntermediate._reject_stateful_sublayers`, which sees the whole subtree.

        What checkpointing adds to a layer is the JAX flash attention guard its `__init__` calls, qualified
        through `structcast_model.keras.layers` (`REFERENCE.md`, "GRADIENT_CHECKPOINTING").
        """
        if config is False:
            return None
        if isinstance(config, dict) and config:
            raise SpecError(
                f"GRADIENT_CHECKPOINTING keyword arguments {sorted(config)} have no Keras equivalent: "
                "keras.remat takes the function alone, so set GRADIENT_CHECKPOINTING to true and drop them."
            )
        imports["structcast_model.keras.layers"].add(None)
        return {}


class KerasLearnerBehavior(LearnerBehavior):
    """Learner behavior configuration for Keras.

    The shared behavior minus `EXTRA`: a Keras optimizer applies gradients through
    `optimizer.apply(gradients, variables)`, which takes nothing else, so the field is rejected
    rather than silently dropped. There is no `CLIP` field either -- clipping is a keyword of the
    Keras optimizer (`clipnorm` / `clipvalue` / `global_clipnorm`), so it belongs in `OPTIMIZER`
    and `_reject_clip` says so, rather than leaving the inherited `extra="forbid"`
    to report a `CLIP` key as one more unpermitted extra input.
    """

    @model_validator(mode="before")
    @classmethod
    def _reject_clip(cls, data: Any) -> Any:
        """Point a `CLIP` key at the Keras optimizer keyword that replaces it.

        Before, not after: `extra="forbid"` rejects the key first, and its generic "Extra inputs are
        not permitted" says nothing about where clipping went on this backend.
        """
        if isinstance(data, Mapping) and "CLIP" in data:
            raise SpecError(
                "CLIP has no Keras equivalent: a Keras optimizer clips its own gradients, so configure clipnorm, "
                "clipvalue or global_clipnorm in the OPTIMIZER pattern instead of adding a CLIP step."
            )
        return data

    @field_validator("EXTRA", mode="after")
    @classmethod
    def _reject_extra(cls, data: dict[str, Any]) -> dict[str, Any]:
        """Reject `EXTRA`, which nothing in the Keras update path could consume."""
        if data:
            raise SpecError(
                f"EXTRA has no Keras equivalent but got: {sorted(data)}. A Keras optimizer applies gradients "
                "through optimizer.apply(gradients, variables), which takes no further arguments: configure the "
                "optimizer itself in OPTIMIZER instead."
            )
        return data


class KerasUserDefinedLearner(UserDefinedLearner[KerasLearnerBehavior]):
    """User defined learner configuration for Keras."""

    MIXED_PRECISION: bool | dict[str, Any] = False
    """Whether to train under a `keras.mixed_precision` policy of `MIXED_PRECISION_TYPE`.

    A dictionary enables it too and carries the keyword arguments of the `keras.optimizers.LossScaleOptimizer`
    that a `float16` policy wraps every optimizer in; a `bfloat16` policy needs no scaling and stays unwrapped.
    The policy itself is set by the training CLI before the models are built, never by the generated learner.
    """

    MIXED_PRECISION_TYPE: Literal["bfloat16", "float16"] | None = None
    """The element type of the mixed precision policy, required exactly when `MIXED_PRECISION` is enabled."""

    @model_validator(mode="after")
    def _validate_mixed_precision(self) -> Self:
        """Require the two mixed precision fields to agree, since either one alone does nothing.

        `MIXED_PRECISION` selects the global policy and cannot pick an element type
        by itself; a type without it names a policy nobody would set.
        """
        enabled = bool(self.MIXED_PRECISION) if isinstance(self.MIXED_PRECISION, bool) else True
        if enabled and self.MIXED_PRECISION_TYPE is None:
            raise SpecError(
                "MIXED_PRECISION selects a keras.mixed_precision policy, which has no default element type: "
                "set MIXED_PRECISION_TYPE to float16 (loss scaled) or bfloat16 (unscaled)."
            )
        if not enabled and self.MIXED_PRECISION_TYPE is not None:
            raise SpecError(
                "MIXED_PRECISION_TYPE names the policy MIXED_PRECISION turns on, so alone it would be dropped: "
                "set MIXED_PRECISION to true (or to the LossScaleOptimizer keyword arguments), or remove the type."
            )
        if isinstance(self.MIXED_PRECISION, dict) and self.MIXED_PRECISION and self.MIXED_PRECISION_TYPE != "float16":
            raise SpecError(
                f"MIXED_PRECISION keyword arguments {sorted(self.MIXED_PRECISION)} are "
                f"keras.optimizers.LossScaleOptimizer arguments, which only a float16 policy wraps the optimizers "
                f"in, but MIXED_PRECISION_TYPE is {self.MIXED_PRECISION_TYPE!r}: set it to float16, or drop the "
                "keyword arguments and set MIXED_PRECISION to true."
            )
        return self


class KerasTemplateLearner(Template[KerasUserDefinedLearner]):
    """Template for Keras user-defined learners."""

    target_type: ClassVar[type[KerasUserDefinedLearner]] = KerasUserDefinedLearner


def _declares_ema(pattern: Any) -> bool:
    """Whether one dumped `OPTIMIZER` pattern turns the Keras optimizer's own EMA on.

    Read off the pattern as it was written, so an optimizer factory setting `use_ema` behind the
    template's back is invisible here and its average is never swapped in for inference -- the same
    reach `_STATEFUL_KERAS_LAYERS` has, and documented in `REFERENCE.md` the same way.
    """
    if isinstance(pattern, Mapping):
        return bool(pattern.get("use_ema")) or any(_declares_ema(value) for value in pattern.values())
    if isinstance(pattern, list):
        return any(_declares_ema(value) for value in pattern)
    return False


@dataclass(kw_only=True, slots=True)
class KerasOptimizerSegment(OptimizerSegment):
    """One optimizer step of a Keras learner flow, carrying the digest of the pattern that built it."""

    optimizer_hash: str
    """The digest of the segment's `OPTIMIZER` pattern, emitted as `OPTIMIZER_HASHES`."""

    uses_ema: bool = False
    """Whether the segment's `OPTIMIZER` pattern asks for the optimizer's own exponential moving average."""


class KerasLearnerIntermediate(LearnerIntermediate[KerasOptimizerSegment]):
    """Intermediate representation of a Keras learner.

    Every backend-specific mechanic -- how the loss is differentiated, how the optimizer is applied,
    how the step is compiled -- lives in the backend adapter the generated learner selects once,
    so the emitted script imports no framework beyond `keras` and branches on no
    backend. Each optimizer segment becomes one `_flow_<optimizer>` closure of `__init__` written in
    `keras.ops`, handed to the adapter as the `flow` of a `_segment_<optimizer>` attribute; the adapter
    turns them into the training step, compiled when `scm keras train --compile` asked for it.

    The emitted module holds imports and the class alone, and the class keeps no anonymous
    collection: the constants are class attributes, every segment is a named attribute, the batch
    travels as named parameters and the views are properties assembling literal dictionaries.
    """

    mixed_precision: bool | dict[str, Any]
    """Whether the optimizers are wrapped for loss scaling, and with which keyword arguments.

    Emitted as a literal into the `prepare` call, so a `dict` value has to be plain data.
    """

    mixed_precision_type: str | None
    """The element type of the mixed precision policy, or `None` if mixed precision is not used."""

    default_imports: ClassVar[dict[str, set[str | None]]] = {
        "keras": {None},
        "structcast_model.keras": {None},
    }
    """Default imports for Keras learners; the generated learner calls these fully qualified, off the package."""

    @cached_property
    def _segments(self) -> list[tuple[list[tuple[str, str, str | None]], KerasOptimizerSegment]]:
        """Split the training flow into the (flow steps, optimizer segment) pairs to emit in order."""
        segments: list[tuple[list[tuple[str, str, str | None]], KerasOptimizerSegment]] = []
        units: list[tuple[str, str, str | None]] = []
        for unit in self.flow:
            if isinstance(unit, OptimizerSegment):
                segments.append((units, unit))
                units = []
            else:
                units.append(unit)
        return segments

    @cached_property
    def _criteria(self) -> dict[str, list[str]]:
        """Get the criteria each segment reports, keyed by optimizer name.

        The adapter merges the segments' criteria last-wins and cannot see a clash, so two segments
        reporting the same name -- one of the two values silently lost -- is rejected here.
        """
        owners: dict[str, str] = {}
        criteria: dict[str, list[str]] = {}
        for units, segment in self._segments:
            if segment.optimizer == "inference":
                raise SpecError(
                    'An optimizer named "inference" emits a _flow_inference closure that collides with the '
                    "learner's own inference flow, so one of the two definitions would silently replace the "
                    "other: rename the optimizer."
                )
            names = [n for n in unique([n for _, o, _ in units for n in stored_names(o)]) if n in self.outputs]
            for name in names:
                if name in owners:
                    raise SpecError(
                        f'Criterion "{name}" is computed by both optimizer "{owners[name]}" and optimizer '
                        f'"{segment.optimizer}". The training step merges the criteria of its segments, so one of '
                        "the two values would be dropped without a word: rename one of them."
                    )
                owners[name] = segment.optimizer
            criteria[segment.optimizer] = names
        return criteria

    @cached_property
    def _averaging(self) -> list[KerasOptimizerSegment]:
        """The segments whose optimizer keeps an average, refusing two that would average one model.

        The swap `inference_step` runs can only put one average into a model, and it resolves the
        clash by letting the first optimizer win -- so the second one's average would be computed on
        every step and read by nobody. That is the silent drop `_criteria` refuses for a criterion
        name, refused here for the same reason.
        """
        segments = [segment for _, segment in self._segments if segment.uses_ema]
        owners: dict[str, str] = {}
        for segment in segments:
            for layer in segment.trainable_layers:
                if layer in owners:
                    raise SpecError(
                        f'Model "{layer}" is trained by optimizer "{owners[layer]}" and by optimizer '
                        f'"{segment.optimizer}", and both keep an exponential moving average of it. The '
                        "inference step can put only one of the two averages into the model, so the other would "
                        "be blended on every step and evaluated by nobody: leave use_ema on one of them."
                    )
                owners[layer] = segment.optimizer
        return segments

    @property
    def _flow_parameters(self) -> str:
        """The batch parameters of a flow: one keyword-only parameter per input name.

        Keyword-only because every caller of a flow -- the adapters, the distributed strategy --
        passes the batch by name, and a positional batch would silently take the entries in
        declaration order. The batch entries a FLOW reads off `kwargs` arrive as `**kwargs`: a flow is a
        function defined inside `__init__`, which binds only `__kwargs__`, so without the parameter a
        flow reading `kwargs` would find no such name at all.
        """
        return f"*, {self._forward_inputs}, **kwargs" if self.inputs else "**kwargs"

    def _kwargs_reads(self, units: list[tuple[str, str, str | None]]) -> list[str]:
        """The batch entries *units* read as `kwargs.get("n")`, `kwargs["n"]`, `"n" in kwargs` or `"n" not in kwargs`.

        Only these are handed to the backend's step: every argument of a compiled step is traced, and
        under `MirroredStrategy` sharded like the batch, so an entry nothing reads -- a file name, a
        scalar -- would fail a step that never needed it. A flow naming no entry hands the step exactly
        the batch it always did. A `kwargs` used any other way cannot be told apart from one that needs
        every entry, so it is rejected rather than guessed at. The two steps are asked separately, with
        the training segments and the inference flow: an entry only evaluation reads is not the
        training step's to trace or shard.
        """
        names: list[str] = []
        for inputs, output, layer in units:
            statement = ast.parse(self._flow_step(inputs, output, layer, training=False).strip())
            named: set[int] = set()
            for node in ast.walk(statement):
                if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr == "get":
                    holder, key = node.func.value, node.args[0] if node.args else None
                elif isinstance(node, ast.Subscript):
                    holder, key = node.value, node.slice
                elif (
                    isinstance(node, ast.Compare)
                    and len(node.ops) == 1
                    and isinstance(node.ops[0], (ast.In, ast.NotIn))
                ):
                    holder, key = node.comparators[0], node.left
                else:
                    continue
                if isinstance(holder, ast.Name) and holder.id == "kwargs":
                    if isinstance(key, ast.Constant) and isinstance(key.value, str):
                        names.append(key.value)
                        named.add(id(holder))
            for node in ast.walk(statement):
                if isinstance(node, ast.Name) and node.id == "kwargs" and id(node) not in named:
                    raise SpecError(
                        'A Keras FLOW reads "kwargs" other than as kwargs.get("name"), kwargs["name"], "name" in '
                        'kwargs or "name" not in kwargs with a literal name. The learner hands the compiled step '
                        "only the entries a flow names, because every argument of the step is traced and, under a "
                        "mirrored strategy, sharded like the batch; name the entry, or declare it as an input."
                    )
        return unique(names)

    def _step_arguments(self, units: list[tuple[str, str, str | None]]) -> str:
        """The arguments of one step call: the batch by name, then the entries *units* read off `kwargs`."""
        reads = self._kwargs_reads(units)
        forwarded = [f"**{{k: v for k, v in kwargs.items() if k in {tuple(reads)!r}}}"] if reads else []
        return ", ".join([*(f"{name}={name}" for name in self.inputs), *forwarded])

    def _flow_step(self, inputs: str, output: str, layer: str | None, *, training: bool) -> str:
        """Emit one flow step, running a model in the mode this flow needs it in.

        Only the models take a `training` flag: the other flow layers are losses and metrics, whose
        `__call__` has no such argument.
        """
        if layer is None:
            return f"{output} = {inputs}"
        arguments = ", ".join(p for p in (inputs, f"training={training}" if layer in self.models else "") if p)
        return f"{output} = {layer}({arguments})"

    def _get_forward_training_flow(self) -> list[str]:
        """Get the `_flow_<optimizer>` closure of every segment and its binding, as lines of the `__init__` body."""
        indent = " " * 4
        elsewhere = {name for units, _ in self._segments for _, output, _ in units for name in stored_names(output)}
        lines: list[str] = []
        for units, segment in self._segments:
            owned = segment.trainable_layers
            body = [self._flow_step(i, o, L, training=L in owned) for i, o, L in units]
            bound = set(self.inputs)
            for line in body:
                loads, stores = statement_names(line)
                if unbound := sorted(loads & (elsewhere - bound)):
                    raise SpecError(
                        f'Optimizer "{segment.optimizer}" reads "{unbound[0]}" before its own FLOW stores it. '
                        "A Keras segment is one function the backend adapter calls on the batch alone, so each "
                        "segment has to compute every value it reads: move that step into this segment's FLOW."
                    )
                bound |= stores
            criteria = ", ".join(f"{name!r}: {name}" for name in self._criteria[segment.optimizer])
            body.append(f"return {segment.loss}, {{{criteria}}}")
            lines.append(f"def _flow_{segment.optimizer}({self._flow_parameters}):")
            lines += [f"{indent}{line}" for line in body]
            lines.append(f"self._flow_{segment.optimizer} = _flow_{segment.optimizer}")
        return lines

    def _get_forward_inference_flow(self) -> list[str]:
        """Get the body of the `_flow_inference` closure, which runs every model in inference mode."""
        lines = [self._flow_step(i, o, L, training=False) for i, o, L in self.inference_flow]
        return [*lines, f"return {self._forward_outputs}"]

    _init_locals: ClassVar[frozenset[str]] = frozenset({"adapter", "inners", "windows"})
    """Locals `__init__` binds for the adapter bookkeeping, after the models and flow layers."""

    def _reject_reserved_names(self) -> None:
        """Reject a batch entry or a stored value named like a name the generated learner binds itself.

        The flows are closures of `__init__` reading the models, the optimizers and the flow layers by
        name, and the steps take the batch beside `self` and `**kwargs`, so a batch parameter or a local
        a flow stores under one of those names is what the flow would read, or a parameter the step
        cannot even declare twice.
        """
        closed = {"self", "kwargs", *self.models, *self.others, *self.layers}
        units = [u for u in (*self.flow, *self.inference_flow) if not isinstance(u, OptimizerSegment)]
        stored = [n for _, output, _ in units for n in stored_names(output)]
        for name in unique([*self.models, *self.others, *self.layers, *self.inputs, *stored]):
            if name in self._init_locals:
                raise SpecError(
                    f'Name "{name}" is reserved by the generated Keras learner: its __init__ binds it for the '
                    "backend adapter bookkeeping after the models and flow layers, so a model, layer, input or "
                    "stored value under it would be read as that bookkeeping by every flow. Rename it."
                )
        for name in unique([*self.inputs, *stored]):
            if name in closed:
                raise SpecError(
                    f'Name "{name}" is reserved by the generated Keras learner, so it cannot name an input or a '
                    "value its FLOW stores: the learner binds it for itself, a model, an optimizer or a flow "
                    "layer, and the flows are closures of __init__ reading those names while the steps take the "
                    "batch beside self and **kwargs. Rename one."
                )

    def _get_learner_script(self, initialized_layers: dict[str, str]) -> str:
        """Get the script for the learner: one class whose backend half is the adapter's."""
        self._reject_reserved_names()
        indent = " " * 4
        sep2 = "\n" + indent * 2
        sep3 = "\n" + indent * 3
        inputs = self._forward_inputs
        inputs += ", " if inputs else ""
        trained = self._step_arguments([unit for units, _ in self._segments for unit in units])
        evaluated = self._step_arguments(self.inference_flow)
        every_model = ", ".join(self.models)
        attributes = [f"self._segment_{segment.optimizer}" for _, segment in self._segments]
        listed = f"[{', '.join(attributes)}]"
        tupled = f"({', '.join(attributes)},)"
        body = [f"self.{name} = {name}" for name in self.models]
        body += [f"{k} = {v}" for k, v in initialized_layers.items() if k != v]
        body += [f"{k} = {v}" for k, v in self.others.items() if k != v]
        body += self._forward_training_flow
        body.append(f"def _flow_inference({self._flow_parameters}):")
        body += [f"{indent}{line}" for line in self._forward_inference_flow]
        body.append("self._flow_inference = _flow_inference")
        for _, segment in self._segments:
            owned = ", ".join(segment.trainable_layers)
            variables = (
                f"list({owned}.trainable_variables)"
                if len(segment.trainable_layers) == 1
                else f"[v for m in ({owned},) for v in m.trainable_variables]"
            )
            fields = [
                f"name={segment.optimizer!r},",
                f"flow=_flow_{segment.optimizer},",
                f"optimizer={segment.optimizer},",
                f"variables={variables},",
                f"models=[{owned}],",
            ]
            body.append(
                f"self._segment_{segment.optimizer} = "
                f"structcast_model.keras.AdapterSegment({sep3}{sep3.join(fields)}{sep2})"
            )
        body.append("adapter = structcast_model.keras.select_backend_adapter()")
        body.append(
            f"adapter.prepare({listed}, mixed_precision={self.mixed_precision!r}, "
            f"mixed_precision_type={self.mixed_precision_type!r})"
        )
        body.append(f'inners = [getattr(s.optimizer, "inner_optimizer", s.optimizer) for s in {tupled}]')
        body.append("windows = sorted({inner.gradient_accumulation_steps or 1 for inner in inners})")
        body.append(
            f'if len(windows) > 1:{sep3}raise ValueError(f"One learner, one update window: the optimizers '
            'disagree on gradient_accumulation_steps {windows}.")'
        )
        uses_ema = bool(self._averaging)
        if uses_ema:
            body.append('self._ema_optimizers = [inner for inner in inners if getattr(inner, "use_ema", False)]')
        body.append("self._steps = 0")
        body.append("self._last_updates = 0")
        body.append("self._has_updated = False")
        body.append(f"self._training_step = adapter.build_train_step({listed})")
        body.append(f"self._inference_step = adapter.build_inference_step(_flow_inference, models=[{every_model}])")
        body.append(f"self.inputs = {self.inputs}")
        body.append(f"self.outputs = {self.outputs}")
        clock = (
            f"int(keras.ops.convert_to_numpy({sep3}getattr({attributes[0]}.optimizer, "
            f'"inner_optimizer", {attributes[0]}.optimizer).iterations{sep2}))'
        )
        inference = [f"return self._inference_step({evaluated})"]
        ema_doc = ""
        if uses_ema:
            inference = [
                "# On the averaged weights, not the trained ones: a Keras optimizer keeps its EMA",
                "# beside the variables and only writes it back when training ends, so the flow",
                "# would otherwise read the raw weights. The `finally` is what keeps a flow that",
                "# raises from leaving the average in the model.",
                "structcast_model.keras.swap_ema_weights(self._ema_optimizers)",
                "try:",
                f"{indent}return self._inference_step({evaluated})",
                "finally:",
                f"{indent}structcast_model.keras.swap_ema_weights(self._ema_optimizers)",
            ]
            ema_doc = """
    An optimizer of this learner averages its weights (`use_ema`), so `inference_step` swaps that
    average into the variables the optimizer owns around the inference flow and swaps the trained
    weights back after it. The averaged weights are the optimizer's, which blends them on every
    `apply` -- accumulation no-ops included -- and the swap is a copy in both directions, so
    training resumes bit-exactly where it paused. Before the first update there is no average to
    read -- Keras starts it at zero and seeds it from the weights -- so an evaluation there reports
    the weights the learner was given.
"""
        models = ", ".join(f"{name!r}: self.{name}" for name in self.models)
        optimizers = ", ".join(f"{s.optimizer!r}: self._segment_{s.optimizer}.optimizer" for _, s in self._segments)
        optimizer_models = ", ".join(f"{s.optimizer!r}: {s.trainable_layers!r}" for _, s in self._segments)
        hashes = ", ".join(f"{s.optimizer!r}: {s.optimizer_hash!r}" for _, s in self._segments)
        return f"""\
class {self.classname}:
    \"\"\"Learner generated from a Keras learner template.

    One learner drives every Keras backend: the flows below are written in `keras.ops` alone, and
    the backend adapter selected in `__init__` owns the gradients, the optimizer application and the
    step compilation. The steps are built once here, so `prepare` -- which builds every optimizer
    against its variables and wraps it in a `keras.optimizers.LossScaleOptimizer` under a float16
    policy -- has run before any training step is built, compiled or not.

    The batch travels by name: the flows and the steps below take one keyword argument per input, so
    whoever rebinds a step -- the distributed strategy replicating it across devices, above all --
    hands the batch on as keyword arguments too. A batch entry no input declares and a FLOW reads by name,
    `kwargs.get("name")`, travels with it as `**kwargs`; the steps hand the compiled step those entries
    and no others. The keywords given at construction are `**__kwargs__`, a name no flow reads by accident.

    The `keras.mixed_precision` global policy is deliberately not set here: it has to be in place
    before the models are built, which happens before this learner exists, so the training CLI sets
    it and this learner only tells the adapter what it is.

    A model runs with `training=True` only inside the segment that owns it, and with
    `training=False` everywhere else, so a frozen model updates no normalization statistics.
    Learner-level flow layers -- the losses and metrics of the FLOW -- are locals of `__init__` the
    flows close over, so they must be stateless: only the models' variables are threaded through a
    compiled step, and a variable held by such a layer would freeze at its first value on the JAX
    backend.

    Gradient accumulation is the optimizer's (`gradient_accumulation_steps` in the OPTIMIZER
    pattern). The learner owns the training counters: `steps` counts every `training_step` call on
    the host, while `updates` and `has_updated` come from a post-step read of the first segment's
    optimizer counter -- detection, not prediction, so a float16 loss-scale skip, which freezes the
    counter, truthfully reports no update. `restore_counters` re-seeds `steps` after a checkpoint
    restore and re-baselines the counter read.
{ema_doc}    \"\"\"

    # Read by the training CLI off the class, after this module is imported and before the class is
    # instantiated: the `keras.mixed_precision` global policy has to be in place before the models
    # the learner receives are built.
    MIXED_PRECISION = {self.mixed_precision!r}
    MIXED_PRECISION_TYPE = {self.mixed_precision_type!r}
    # Read by the training CLI when a run resumes: the digest of each segment's OPTIMIZER pattern,
    # so a state saved under another optimizer is reported instead of silently continued.
    OPTIMIZER_HASHES = {{{hashes}}}

    def __init__(self, {self._learner_models}, **__kwargs__):
        {sep2.join(body)}

    def training_step(self, {inputs}**kwargs):
        self._steps += 1
        res = self._training_step({trained})
        # A genuine post-step read: the adapter has assigned the optimizer variables back by now, so
        # under a float16 loss-scale skip the frozen counter truthfully reports no update. The
        # public `iterations` already counts completed windows, accumulated or not. It is a host
        # read on every step and cannot be deferred -- `has_updated` answers for the step that just
        # ran -- but it is not an extra wait: the tracker reads this step's criteria back right
        # after, on the same computation. Under an accumulation window it costs one device division.
        current = {clock}
        self._has_updated = current > self._last_updates
        self._last_updates = current
        return res

    def inference_step(self, {inputs}**kwargs):
        {sep2.join(inference)}

    def restore_counters(self, steps: int, updates: int) -> None:
        # `updates` is ignored on purpose: the restored optimizer variables already carry the
        # count, and re-reading it here keeps the two sources from ever disagreeing.
        self._steps = steps
        self._last_updates = {clock}

    @property
    def steps(self):
        return self._steps

    @property
    def updates(self):
        return self._last_updates

    @property
    def has_updated(self):
        return self._has_updated

    @property
    def models(self):
        return {{{models}}}

    @property
    def optimizers(self):
        return {{{optimizers}}}

    @property
    def optimizer_models(self):
        return {{{optimizer_models}}}

    @property
    def flow_functions(self):
        return {{"_training_step": self._training_step, "_inference_step": self._inference_step}}

    @property
    def learning_rates(self):
        return {{s.name: float(keras.ops.convert_to_numpy(s.optimizer.learning_rate)) for s in {tupled}}}
"""


@dataclass(kw_only=True, slots=True)
class KerasLearnerBuilder(BaseLearnerBuilder[KerasLearnerIntermediate]):
    """Builder for Keras learners.

    The `OPTIMIZER` pattern is emitted as written -- a Keras optimizer already carries its clipping,
    its weight decay and its schedule, and reports its own learning rate -- and the backend adapter
    builds it against the variables of the segment it belongs to.
    """

    user_defined_learner_layer_type: ClassVar[type[KerasLearnerIntermediate]] = KerasLearnerIntermediate
    layer_builder_type: ClassVar[type[KerasBuilder]] = KerasBuilder
    template_type: ClassVar[type[KerasTemplateLearner]] = KerasTemplateLearner

    def _intermediate_fields(self, module: KerasUserDefinedLearner) -> dict[str, Any]:
        """Get the framework-specific fields of the built learner intermediate."""
        return {"mixed_precision": module.MIXED_PRECISION, "mixed_precision_type": module.MIXED_PRECISION_TYPE}

    def _build_segment(  # noqa: PLR0913, PLR0917
        self,
        imports: defaultdict[str, set[str | None]],
        module: Any,
        learner: LearnerBehavior,
        opt_name: str,
        naming: AutoName,
        layers: dict[str, LayerIntermediate | str],
        others: dict[str, str],
    ) -> KerasOptimizerSegment:
        """Build the segment, recording the digest of the optimizer pattern it was built from."""
        base = BaseLearnerBuilder._build_segment(self, imports, module, learner, opt_name, naming, layers, others)
        uses_ema = _declares_ema(learner.OPTIMIZER.model_dump(by_alias=True))
        return KerasOptimizerSegment(
            loss=base.loss,
            optimizer=base.optimizer,
            trainable_layers=base.trainable_layers,
            optimizer_hash=optimizer_hash(learner.OPTIMIZER),
            uses_ema=uses_ema,
        )


__all__ = [
    "KerasBuilder",
    "KerasLayerIntermediate",
    "KerasLearnerBehavior",
    "KerasLearnerBuilder",
    "KerasLearnerIntermediate",
    "KerasOptimizerSegment",
    "KerasTemplateLearner",
    "KerasUserDefinedLearner",
]


if not TYPE_CHECKING:
    import sys

    from structcast.utils.lazy_import import LazySelectedImporter

    sys.modules[__name__] = LazySelectedImporter(__name__, globals())
