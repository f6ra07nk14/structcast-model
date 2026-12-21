"""API-level tests for base builder utilities."""

import ast
from collections import defaultdict
from copy import deepcopy
from functools import reduce
from importlib import import_module
from importlib.util import module_from_spec, spec_from_file_location
import json
import os
from pathlib import Path
from re import findall
import subprocess
import sys
from types import ModuleType
from typing import TYPE_CHECKING, Any

import pytest
from structcast.core.exceptions import SpecError
from structcast.core.instantiator import ObjectPattern
from structcast.core.specifier import SpecIntermediate

from structcast_model.builders.base import (
    BaseLearnerBuilder,
    BaseModelBuilder,
    LayerIntermediate,
    LearnerIntermediate,
    OptimizerSegment,
)
from structcast_model.builders.constants import BOUND_CALLABLE_PREFIX
from structcast_model.builders.flax import FlaxLearnerBuilder
from structcast_model.builders.keras import KerasLearnerBuilder
from structcast_model.builders.schema import Parameters, UserLayer
from structcast_model.builders.torch import TorchBuilder, TorchLayerIntermediate, TorchLearnerBuilder
from structcast_model.builders.utils import resolve_getter, resolve_object, statement_names
from structcast_model.utils.base import load_any
from tests import CFG_DIR, FIXTURES_DIR

if TYPE_CHECKING:
    from structcast_model.builders.base import _Intermediate
else:
    # LazySelectedImporter only exposes __all__; get _Intermediate via its public subclass.
    _Intermediate = LayerIntermediate.__bases__[0]


def test_resolve_object_collects_import_and_class_name() -> None:
    """Resolve an object pattern and collect imports."""
    imports: defaultdict[str, set[str | None]] = defaultdict(set)
    raw = {"_obj_": [["_addr_", "torch.nn.Linear"], ["_call_", {"in_features": 8, "out_features": 4}]]}
    resolved, class_name = resolve_object(imports, ObjectPattern.model_validate(raw))
    assert resolved.startswith("Linear(")
    assert "'in_features': 8" in resolved
    assert "'out_features': 4" in resolved
    assert class_name == "Linear"
    assert imports["torch.nn"] == {"Linear"}


def _bound_callables(imports: "defaultdict[str, set[str | None]]") -> dict[str, set[str | None]]:
    """The module-level constants a resolution collected, keyed by the name they are bound under."""
    return {
        key.removeprefix(BOUND_CALLABLE_PREFIX): value
        for key, value in imports.items()
        if key.startswith(BOUND_CALLABLE_PREFIX)
    }


def test_resolve_object_with_bind_pattern() -> None:
    """A binding of literals resolves to one module-level constant shared by every use of it.

    The closure is what makes this worth pinning: nnx reads a callable attribute as part of a
    module's graphdef and compares it by identity, so a lambda built per instance would give two
    instances of one generated class two graphdefs -- and two `flax.nnx.jit` traces of one step.
    """
    imports: defaultdict[str, set[str | None]] = defaultdict(set)
    raw = {"_obj_": [["_addr_", "timm.utils.clip_grad.dispatch_clip_grad"], ["_bind_", {"value": 1.0, "mode": "norm"}]]}
    resolved, class_name = resolve_object(imports, ObjectPattern.model_validate(raw))
    # A second layer binding the same callable to the same arguments must reuse the same constant.
    again, _ = resolve_object(imports, ObjectPattern.model_validate(raw))

    assert class_name == "dispatch_clip_grad"
    assert resolved.isidentifier()
    assert again == resolved
    ((name, expressions),) = _bound_callables(imports).items()
    assert name == resolved
    (expression,) = expressions
    # `None` in an import bucket marks a whole-module import; a hoisted binding is always an expression.
    assert expression is not None
    assert "lambda" in expression
    assert "'value': 1.0" in expression
    assert "'mode': 'norm'" in expression


def test_resolve_object_keeps_an_evaluated_bind_pattern_at_the_instance() -> None:
    """An `eval:` value is written to be read where the object is built, so its binding stays there.

    `rngs` is the standing example: hoisting a binding that reads it to module level would be a
    NameError at import, and the same holds for every flow name an expression can reach.
    """
    imports: defaultdict[str, set[str | None]] = defaultdict(set)
    raw = {"_obj_": [{"_addr_": "flax.nnx.Linear"}, {"_bind_": {"rngs": "eval: rngs"}}]}
    resolved, _ = resolve_object(imports, ObjectPattern.model_validate(raw))

    assert resolved == "(lambda *_arg0, **_kw0: Linear(*_arg0, rngs=rngs, **_kw0))"
    assert _bound_callables(imports) == {}


def test_resolve_object_rejects_secondary_address_pattern() -> None:
    """Reject object patterns where non-first entries are address patterns."""
    imports: defaultdict[str, set[str | None]] = defaultdict(set)
    with pytest.raises(SpecError, match="Only the first pattern"):
        resolve_object(imports, ObjectPattern.model_validate({"_obj_": [["_addr_", "a.b"], ["_addr_", "c.d"]]}))


def test_resolve_object_supports_nested_object_and_attribute() -> None:
    """Resolve nested object first-pattern and attribute chaining."""
    imports: defaultdict[str, set[str | None]] = defaultdict(set)
    nested = {"_obj_": [{"_obj_": [["_addr_", "torch.nn.Identity"]]}]}
    resolved, class_name = resolve_object(imports, ObjectPattern.model_validate(nested))
    assert resolved == "Identity"
    assert class_name == "Identity"
    with_attr = {"_obj_": [["_addr_", "torch.nn"], {"_attr_": "Identity"}]}
    attr_resolved, _ = resolve_object(imports, ObjectPattern.model_validate(with_attr))
    assert attr_resolved == "nn.Identity"


def test_resolve_object_rejects_unsupported_literal_type() -> None:
    """Raise when bind arguments include unsupported Python literals."""
    imports: defaultdict[str, set[str | None]] = defaultdict(set)
    raw = {
        "_obj_": [
            ["_addr_", "torch.nn.Identity"],
            ["_call_", {"unexpected": {"not", "serializable"}}],
        ]
    }
    with pytest.raises(SpecError, match="Unsupported type for validation"):
        resolve_object(imports, ObjectPattern.model_validate(raw))


def test_resolve_object_supports_scalar_call_args() -> None:
    """Resolve call pattern with scalar argument payload."""
    imports: defaultdict[str, set[str | None]] = defaultdict(set)
    raw = {"_obj_": [["_addr_", "torch.manual_seed"], ["_call_", 42]]}
    resolved, class_name = resolve_object(imports, ObjectPattern.model_validate(raw))
    assert resolved == "manual_seed(42)"
    assert class_name == "manual_seed"


def test_resolve_getter_supports_source_eval_and_object() -> None:
    """Resolve source/eval/object specs into code strings."""
    imports: defaultdict[str, set[str | None]] = defaultdict(set)
    assert resolve_getter(imports, "model.layer") == "model['layer']"
    assert resolve_getter(imports, "eval: x + 1") == "x + 1"
    assert resolve_getter(imports, 7) == "7"
    assert resolve_getter(imports, {"_obj_": [["_addr_", "torch.nn.Identity"]]}) == "Identity"


def test_resolve_getter_supports_dict_tuple_and_constant() -> None:
    """Resolve nested dict/tuple values and constant specs."""
    imports: defaultdict[str, set[str | None]] = defaultdict(set)
    resolved = resolve_getter(imports, {"left": "x", "right": ("y", "constant:5")})
    assert resolved == "{'left': x, 'right': (y, '5')}"


def test_resolve_getter_rejects_unknown_identifier(monkeypatch: pytest.MonkeyPatch) -> None:
    """Raise when spec parser returns an unsupported identifier."""

    class _FakeSpec:
        identifier = "unsupported_identifier"
        value = "x"

    monkeypatch.setattr(SpecIntermediate, "convert_spec", lambda _raw: _FakeSpec())
    imports: defaultdict[str, set[str | None]] = defaultdict(set)
    with pytest.raises(SpecError, match="Unsupported spec identifier"):
        resolve_getter(imports, "x")


def test_statement_names_follow_the_statement_once_each() -> None:
    """Every learner builder emits flow parameters, returns and unpacking in this order, so it is the YAML's.

    A nested target is stored left to right as it is written, not in the breadth-first order of `ast.walk`
    (`last` before `left`), nor sorted, nor in a set's order, which follows `PYTHONHASHSEED`. A name read
    twice counts once, at its first read; a walrus or a comprehension variable takes its place as written.
    """
    assert statement_names("((left, right), last) = ((x, y), x)") == (["x", "y"], ["left", "right", "last"])
    assert statement_names("out = f(b, a, b)") == (["f", "b", "a"], ["out"])
    assert statement_names("out = [(z := w * k) for k in ks]") == (["w", "k", "ks"], ["out", "z", "k"])


def test_base_model_builder_from_path_and_user_defined_entry() -> None:
    """Build from path and resolve a named user-defined layer."""
    builder: BaseModelBuilder[LayerIntermediate] = BaseModelBuilder.from_path(
        CFG_DIR / "torch" / "models" / "ConvNeXtV2.yaml"
    )
    assert builder.current_path.endswith("cfg/torch/models/ConvNeXtV2.yaml")
    assert builder.from_references[builder.current_path] == ["__root__"]
    sublayer = builder(classname="BackboneOnly", user_defined_layer="Backbone")
    assert sublayer.classname == "BackboneOnly"
    assert sublayer.outputs == ["feat1", "feat2", "feat3", "feat4"]


def _import_module(module_path: Path) -> ModuleType:
    """Import the generated module from its file path."""
    spec = spec_from_file_location(module_path.stem, module_path)
    assert spec is not None
    assert spec.loader is not None
    module = module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_builder_emits_input_shapes_onto_the_generated_model(tmp_path: Path) -> None:
    """The declared INPUT_SHAPES survive as a literal, so a built model knows its own inputs without a --shape flag."""
    raw = {
        "INPUTS": ["x"],
        "OUTPUTS": ["y"],
        "INPUT_SHAPES": {"x": [3, 224, 224], "tokens": {"_SHAPE_": [512], "_DTYPE_": "int64"}},
        "FLOW": [["x", "y", {"_obj_": [["_addr_", "torch.nn.LazyLinear"], ["_call_", {"out_features": 2}]]}]],
    }
    expected = {"x": (3, 224, 224), "tokens": {"_SHAPE_": (512,), "_DTYPE_": "int64"}}
    built = TorchBuilder(raw=raw)(classname="TinyNet")
    assert built.input_shapes == expected
    module_path = tmp_path / "tiny_net.py"
    built(module_path)
    assert _import_module(module_path).TinyNet().input_shapes == expected


def test_builder_deduplicates_sublayers_sharing_input_shapes(tmp_path: Path) -> None:
    """Identical sub-layers still collapse into a single class now that input_shapes takes part in their hash."""
    raw = {
        "INPUTS": ["x"],
        "OUTPUTS": ["z"],
        "FLOW": [["x", "y", "first", {"TYPE": "Unit"}], ["y", "z", "second", {"TYPE": "Unit"}]],
        "Unit": {
            "INPUTS": ["a"],
            "OUTPUTS": ["b"],
            "FLOW": [["a", "b", {"_obj_": [["_addr_", "torch.nn.LazyLinear"], ["_call_", {"out_features": 2}]]}]],
        },
    }
    built = TorchBuilder(raw=raw)(classname="TinyNet")
    module_path = tmp_path / "tiny_net.py"
    built(module_path)
    assert module_path.read_text(encoding="utf-8").count("class Unit(") == 1
    model = _import_module(module_path).TinyNet()
    assert model.first is not model.second


def test_builder_imports_a_project_address_as_its_module_and_calls_it_qualified(tmp_path: Path) -> None:
    """A generated script reaches `structcast_model` only qualified off an imported package, never a from-import.

    A from-import would put the leaf name into the script's globals, where a flow name or a
    generated class of the same name silently replaces it; the layer is still named after the leaf.
    """
    raw = {
        "INPUTS": ["x"],
        "OUTPUTS": ["y"],
        "FLOW": [["x", "y", {"_obj_": [["_addr_", "structcast_model.torch.layers.ToChannelLast"], {"_call_": {}}]}]],
    }
    module_path = tmp_path / "tiny_net.py"
    TorchBuilder(raw=raw)(classname="TinyNet")(module_path)
    code = module_path.read_text(encoding="utf-8")
    assert "import structcast_model.torch.layers\n" in code
    assert "self.to_channel_last = structcast_model.torch.layers.ToChannelLast()" in code
    assert "from structcast_model" not in code
    assert _import_module(module_path).TinyNet().to_channel_last.__class__.__name__ == "ToChannelLast"


def test_builder_imports_a_package_address_as_the_package_and_calls_it_qualified(tmp_path: Path) -> None:
    """A helper a framework package re-exports is addressed off the package, the one spelling it serves.

    The twin of the `layers` subpackage case: `structcast_model.torch` lists symbols, not the `.py`
    modules defining them, so the address is emitted as written and has to resolve when the script runs.
    """
    raw = {
        "INPUTS": ["x"],
        "OUTPUTS": ["y"],
        "FLOW": [["x", "y", {"_obj_": [["_addr_", "structcast_model.torch.get_torch_device"], {"_call_": {}}]}]],
    }
    module_path = tmp_path / "tiny_net.py"
    TorchBuilder(raw=raw)(classname="TinyNet")(module_path)
    code = module_path.read_text(encoding="utf-8")
    assert "import structcast_model.torch\n" in code
    assert "self.get_torch_device = structcast_model.torch.get_torch_device()" in code
    assert "from structcast_model" not in code
    assert _import_module(module_path).TinyNet().get_torch_device in {"cpu", "cuda"}


def test_every_project_name_the_builders_emit_resolves_where_the_script_reaches_it() -> None:
    """A helper the builders emit but its package never re-exported renders a script that fails when it runs.

    A framework package serves only its `__all__`: symbols and its `layers` subpackage, never a `.py`
    module. The emitted names are read off the builder sources, so a helper added later is checked
    without a list to update. Bare string statements are docstrings, which name modules on purpose,
    and dict keys and subscripts are the import table, whose named leaves are checked on their module.
    """
    import_module("structcast_model.builders.flax")
    import_module("structcast_model.builders.keras")
    emitted: set[str] = set()
    for source in Path(str(import_module("structcast_model.builders.base").__file__)).parent.glob("*.py"):
        tree = ast.parse(source.read_text(encoding="utf-8"))
        skipped = {id(node.value) for node in ast.walk(tree) if isinstance(node, ast.Expr)}
        skipped |= {id(key) for node in ast.walk(tree) if isinstance(node, ast.Dict) for key in node.keys}
        skipped |= {id(node.slice) for node in ast.walk(tree) if isinstance(node, ast.Subscript)}
        for node in ast.walk(tree):
            if isinstance(node, ast.Constant) and isinstance(node.value, str) and id(node) not in skipped:
                emitted.update(findall(r"\bstructcast_model(?:\.\w+)+", node.value))
    assert {name.split(".")[1] for name in emitted} >= {"torch", "keras", "flax"}
    unresolved = []
    for name in sorted(emitted):
        import_module(name.rpartition(".")[0])  # the `import` line the script carries
        try:
            reduce(getattr, name.split(".")[1:], import_module("structcast_model"))
        except AttributeError:
            unresolved.append(name)
    assert unresolved == []

    classes = [_Intermediate]
    for cls in classes:
        classes += cls.__subclasses__()
    named = {
        (module, leaf)
        for cls in classes
        if cls.__module__.startswith("structcast_model.")
        for module, leaves in cls.default_imports.items()
        for leaf in leaves
        if leaf
    }
    assert ("structcast_model.torch.distributed", "sync_gate") in named
    assert [pair for pair in sorted(named) if not hasattr(import_module(pair[0]), pair[1])] == []


def test_layer_intermediate_default_methods_raise_not_implemented() -> None:
    """Default abstract-style methods raise in base intermediate types."""
    inter = LayerIntermediate(
        classname="Unit",
        imports={},
        inputs=["x"],
        outputs=["y"],
        layers={},
        flow=[],
        inference_flow=[],
        structured_output=False,
    )
    assert inter._get_layer("proj") == "proj"
    with pytest.raises(NotImplementedError, match="_get_layer_script"):
        inter._get_layer_script("Unit", [])


def test_intermediate_call_writes_default_and_explicit_paths(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Write generated scripts for default and string module paths."""
    unit = TorchLayerIntermediate(
        classname="TinyModel",
        imports={"json": {None}, "math": {"sqrt"}},
        inputs=["x"],
        outputs=["y"],
        layers={},
        flow=[("x", "y", None)],
        inference_flow=[],
        structured_output=False,
    )
    monkeypatch.chdir(tmp_path)
    unit()
    default_path = tmp_path / "tiny_model.py"
    assert default_path.exists()
    assert "import json" in default_path.read_text(encoding="utf-8")
    assert "from math import sqrt" in default_path.read_text(encoding="utf-8")
    explicit_path = tmp_path / "nested" / "module.py"
    unit(str(explicit_path))
    assert explicit_path.exists()


def test_base_model_builder_get_sublayer_cfg_with_type(tmp_path: Path) -> None:
    """Resolve sublayer from CFG+TYPE branch and derive subclass name."""
    cfg_path = tmp_path / "tmp_sub_cfg.yaml"
    cfg_path.write_text(
        "\n".join(
            [
                "INPUTS: [x]",
                "OUTPUTS: [y]",
                "FLOW:",
                "  - [x, y, {_obj_: [[_addr_, torch.nn.Identity]]}]",
                "Backbone:",
                "  INPUTS: [x]",
                "  OUTPUTS: [y]",
                "  FLOW:",
                "    - [x, y, {_obj_: [[_addr_, torch.nn.Identity]]}]",
            ]
        ),
        encoding="utf-8",
    )
    builder: BaseModelBuilder[LayerIntermediate] = BaseModelBuilder(raw={"FLOW": []})
    cfg_unit = UserLayer.model_validate({"CFG": cfg_path, "TYPE": "Backbone"})
    subclassname, _sub = builder._get_layer(Parameters(), cfg_unit)
    assert subclassname.endswith("Backbone")


def test_base_model_builder_flow_inputs_dict_and_partial_inout_error() -> None:
    """Cover dict INPUTS formatting and strict INPUTS/OUTPUTS pair validation."""
    raw_ok = {
        "INPUTS": ["x", "y"],
        "OUTPUTS": ["out"],
        "FLOW": [[{"left": "x", "right": "y"}, "out", {"_obj_": [["_addr_", "torch.add"]]}]],
    }
    built: LayerIntermediate = BaseModelBuilder(raw=raw_ok)(classname="DictInput")
    assert built.flow[0][0] == "left=x, right=y"
    raw_bad = {"FLOW": [{"INPUTS": "x"}]}
    with pytest.raises(SpecError, match="Both INPUTS and OUTPUTS"):
        BaseModelBuilder(raw=raw_bad)()


def test_base_learner_builder_duplicate_name_and_optimizer_raise() -> None:
    """Reject duplicate learner names and optimizer names."""
    opt = {"_obj_": [["_addr_", "torch.optim.SGD"]]}
    duplicate_learner = {
        "LEARNERS": [
            {
                "NAME": "main",
                "LOSS": "loss_a",
                "TRAINABLE_LAYERS": ["model"],
                "OPTIMIZER": opt,
                "FLOW": [["x", "loss_a"]],
            },
            {
                "NAME": "main",
                "LOSS": "loss_b",
                "TRAINABLE_LAYERS": ["model"],
                "OPTIMIZER": opt,
                "FLOW": [["x", "loss_b"]],
            },
        ],
    }
    with pytest.raises(SpecError, match='Duplicate variable name "main" for optimizer'):
        TorchLearnerBuilder(raw=duplicate_learner)()


def test_base_learner_builder_builds_a_framework_neutral_segment() -> None:
    """The base `_build_segment` records only what every framework shares.

    Everything torch-specific (clipping, gradient scaling) is added by a subclass through this seam,
    so a segment built by the base must stay a plain `OptimizerSegment`: if base ever grew a
    framework field again, a non-torch builder would inherit machinery it cannot honor.
    """
    raw = {
        "LEARNERS": [
            {
                "LOSS": "loss",
                "TRAINABLE_LAYERS": ["model"],
                "OPTIMIZER": {"_obj_": [["_addr_", "torch.optim.SGD"]]},
                "EXTRA": {"retain_graph": True},
                "FLOW": [["x", "loss"]],
            },
        ],
    }
    built = BaseLearnerBuilder[LearnerIntermediate[OptimizerSegment]](raw=raw)()
    segment = built.flow[-1]
    assert type(segment) is OptimizerSegment
    assert segment.loss == "loss"
    assert segment.backward_kwargs == "retain_graph=True"
    assert segment.optimizer == built.optimizers[0]
    assert segment.trainable_layers == ["model"]


def test_learner_extra_imports_are_collected_after_the_flow() -> None:
    """`EXTRA` resolves last so the emitted import header stays stable.

    `collected_imports` is insertion-ordered and drives the emitted `from ... import ...` lines, so
    resolving `EXTRA` before the flow would silently reorder the header of every regenerated learner.
    """
    raw = {
        "LEARNERS": [
            {
                "LOSS": "loss",
                "TRAINABLE_LAYERS": ["model"],
                "OPTIMIZER": {"_obj_": [["_addr_", "torch.optim.SGD"]]},
                "EXTRA": {"retain_graph": {"_obj_": [{"_addr_": "os.sep"}]}},
                "FLOW": [["x", "loss", "crit", {"_obj_": [{"_addr_": "torch.nn.MSELoss"}, "_call_"]}]],
                "INFERENCE_FLOW": [["x", "loss", "crit"]],
            },
        ],
    }
    built = BaseLearnerBuilder[LearnerIntermediate[OptimizerSegment]](raw=raw)()
    collected = list(built.collected_imports)
    assert collected.index("torch.nn") < collected.index("os")


# ---------------------------------------------------------------------------
# resolve_object — bind with list args (non-dict bind)
# ---------------------------------------------------------------------------


def test_resolve_object_with_list_bind_pattern() -> None:
    """Resolve an object pattern where bind arguments are a list (not a dict)."""
    imports: defaultdict[str, set[str | None]] = defaultdict(set)
    raw = {"_obj_": [["_addr_", "torch.nn.Identity"], ["_bind_", [1, 2, 3]]]}
    resolved, class_name = resolve_object(imports, ObjectPattern.model_validate(raw))
    assert class_name == "Identity"
    (expression,) = _bound_callables(imports)[resolved]
    assert expression is not None
    assert "lambda" in expression
    # list bind places positional args before *args
    assert "1, 2, 3" in expression


# ---------------------------------------------------------------------------
# resolve_object — _repr with dict and list values
# ---------------------------------------------------------------------------


def test_resolve_object_with_dict_literal_in_call() -> None:
    """Dict literal in call arguments is formatted correctly."""
    imports: defaultdict[str, set[str | None]] = defaultdict(set)
    raw = {
        "_obj_": [
            ["_addr_", "torch.nn.Identity"],
            ["_call_", {"config": {"nested_key": 42}}],
        ]
    }
    resolved, _ = resolve_object(imports, ObjectPattern.model_validate(raw))
    assert "'nested_key': 42" in resolved


def test_resolve_object_with_list_literal_in_call() -> None:
    """List literal in call arguments is formatted correctly."""
    imports: defaultdict[str, set[str | None]] = defaultdict(set)
    raw = {
        "_obj_": [
            ["_addr_", "torch.nn.Identity"],
            ["_call_", {"sizes": [1, 2, 3]}],
        ]
    }
    resolved, _ = resolve_object(imports, ObjectPattern.model_validate(raw))
    assert "[1, 2, 3]" in resolved


# ---------------------------------------------------------------------------
# TorchLearnerBuilder — full learner build with flow
# ---------------------------------------------------------------------------


def test_torch_learner_builder_simple_learner_generates_scripts() -> None:
    """Building a simple learner configuration produces scripts with training/inference steps."""
    raw = {
        "LEARNERS": [
            {
                "LOSS": "loss",
                "TRAINABLE_LAYERS": ["model"],
                "OPTIMIZER": {"_obj_": [["_addr_", "torch.optim.SGD"], ["_call_", {"lr": 0.01}]]},
                "FLOW": [["x", "loss", {"_obj_": [["_addr_", "torch.nn.Identity"]]}]],
            },
        ],
    }
    intermediate = TorchLearnerBuilder(raw=raw)()
    scripts = intermediate._get_scripts()
    combined = "\n".join(scripts)
    assert "class Learner" in combined
    assert "def training_step(self, x, **kwargs):" in combined
    assert "def inference_step(self, x, **kwargs):" in combined
    assert "optimizer" in combined.lower() or "sgd" in combined.lower()


def test_torch_learner_builder_with_mixed_precision() -> None:
    """Building with mixed precision generates GradScaler code."""
    raw = {
        "LEARNERS": [
            {
                "LOSS": "loss",
                "TRAINABLE_LAYERS": ["model"],
                "OPTIMIZER": {"_obj_": [["_addr_", "torch.optim.SGD"], ["_call_", {"lr": 0.01}]]},
                "FLOW": [["x", "loss", {"_obj_": [["_addr_", "torch.nn.Identity"]]}]],
            },
        ],
        "MIXED_PRECISION": True,
        "MIXED_PRECISION_TYPE": "float16",
    }
    intermediate = TorchLearnerBuilder(raw=raw)()
    scripts = intermediate._get_scripts()
    combined = "\n".join(scripts)
    assert "GradScaler" in combined
    assert "autocast" in combined


def test_torch_learner_builder_with_clip_gradient() -> None:
    """Building with CLIP generates a gradient clipping call."""
    raw = {
        "LEARNERS": [
            {
                "LOSS": "loss",
                "TRAINABLE_LAYERS": ["model"],
                "OPTIMIZER": {"_obj_": [["_addr_", "torch.optim.SGD"], ["_call_", {"lr": 0.01}]]},
                "CLIP": {
                    "_obj_": [
                        ["_addr_", "timm.utils.clip_grad.dispatch_clip_grad"],
                        ["_bind_", {"value": 1.0, "mode": "'norm'"}],
                    ]
                },
                "FLOW": [["x", "loss", {"_obj_": [["_addr_", "torch.nn.Identity"]]}]],
            },
        ],
    }
    intermediate = TorchLearnerBuilder(raw=raw)()
    scripts = intermediate._get_scripts()
    combined = "\n".join(scripts)
    assert "dispatch_clip_grad" in combined


def test_torch_learner_builder_with_accumulate_gradients() -> None:
    """Building with ACCUMULATE_GRADIENTS generates conditional update logic."""
    raw = {
        "LEARNERS": [
            {
                "LOSS": "loss",
                "TRAINABLE_LAYERS": ["model"],
                "OPTIMIZER": {"_obj_": [["_addr_", "torch.optim.SGD"], ["_call_", {"lr": 0.01}]]},
                "FLOW": [["x", "loss", {"_obj_": [["_addr_", "torch.nn.Identity"]]}]],
            },
        ],
        "ACCUMULATE_GRADIENTS": 4,
    }
    intermediate = TorchLearnerBuilder(raw=raw)()
    scripts = intermediate._get_scripts()
    combined = "\n".join(scripts)
    assert "__need_update__ = (self._steps - self._accumulation_start) % 4 == 0" in combined


def test_torch_learner_builder_with_extra_kwargs() -> None:
    """EXTRA dict in a learner generates kwargs in the backward call."""
    raw = {
        "LEARNERS": [
            {
                "LOSS": "loss",
                "TRAINABLE_LAYERS": ["model"],
                "OPTIMIZER": {"_obj_": [["_addr_", "torch.optim.SGD"], ["_call_", {"lr": 0.01}]]},
                "EXTRA": {"retain_graph": True},
                "FLOW": [["x", "loss", {"_obj_": [["_addr_", "torch.nn.Identity"]]}]],
            },
        ],
    }
    intermediate = TorchLearnerBuilder(raw=raw)()
    scripts = intermediate._get_scripts()
    combined = "\n".join(scripts)
    assert "retain_graph" in combined


# ---------------------------------------------------------------------------
# _Intermediate._get_scripts raises NotImplementedError (line 190)
# ---------------------------------------------------------------------------


def test_intermediate_get_scripts_raises_not_implemented() -> None:
    """_Intermediate._get_scripts must be overridden; calling it bare raises."""

    class _BareIntermediate(_Intermediate):
        """Subclass that does NOT override _get_scripts."""

    inter = _BareIntermediate(classname="Test", imports={})
    with pytest.raises(NotImplementedError, match="_get_scripts"):
        inter._get_scripts()


# ---------------------------------------------------------------------------
# Flow outputs: one rendering shared by every learner builder
# ---------------------------------------------------------------------------

LEARNER_BUILDERS: dict[str, type[BaseLearnerBuilder[Any]]] = {
    "torch": TorchLearnerBuilder,
    "flax": FlaxLearnerBuilder,
    "keras": KerasLearnerBuilder,
}
NESTED_STEP = ["eval: ((x, y), x)", [["first", "second"], "third"], None]


def _linear_learner(framework: str) -> tuple[dict[str, Any], str]:
    """Load the framework's single-segment learner fixture, a model on inputs `x` and `y`."""
    path = FIXTURES_DIR / "cfg" / framework / "LinearLearner.yaml"
    return load_any(path), str(path)


def _cross_segment_learner(framework: str) -> tuple[dict[str, Any], str]:
    """Add a nested target to the fixture's segment and a second segment reading all of its names."""
    raw, path = _linear_learner(framework)
    first = raw["LEARNERS"][0]
    first["FLOW"].append(["eval: ((x, y), x)", [["left", "right"], "last"], None])
    later = {key: deepcopy(value) for key, value in first.items() if key != "INFERENCE_FLOW"}
    later.update(NAME="optimizer_b", LOSS="carried", FLOW=[["eval: left + right + last", "carried", None]])
    raw["LEARNERS"].append(later)
    return raw, path


def _flow_function(script: str, name: str) -> ast.FunctionDef:
    (function,) = [n for n in ast.walk(ast.parse(script)) if isinstance(n, ast.FunctionDef) and n.name == name]
    return function


@pytest.mark.parametrize("framework", list(LEARNER_BUILDERS))
def test_every_backend_renders_nested_singleton_and_mapping_outputs_alike(framework: str) -> None:
    """The base renders the flow outputs once, so each backend stores the same names in the same order.

    A nested target unpacks by its declared structure: flattened to `first, second, third` it would fail
    to unpack the pair on the first batch. A one-name list binds the whole value, as it always has. A
    mapping is read through a generated temporary, one key per stored name. The checks of each backend
    -- reserved names, read-before-write, the values a segment returns -- see the names in a target
    only through `stored_names`, so a learner output stored inside one must still leave the training flow.
    """
    raw, path = _linear_learner(framework)
    raw["OUTPUTS"] = ["loss", "second"]
    steps = [NESTED_STEP, ["eval: x", ["single"], None], ["eval: {'a': x, 'b': y}", {"pa": "a", "pb": "b"}, None]]
    for flow in ("FLOW", "INFERENCE_FLOW"):
        raw["LEARNERS"][0][flow][:0] = deepcopy(steps)
    built = LEARNER_BUILDERS[framework](raw=raw, current_path=path)()

    rendered = [
        ("((x, y), x)", "((first, second), third)", None),
        ("x", "(single)", None),
        ("{'a': x, 'b': y}", "tmp_output", None),
        ("tmp_output['a']", "pa", None),
        ("tmp_output['b']", "pb", None),
    ]
    assert built.flow[: len(rendered)] == rendered
    # Each mapping step keeps a temporary of its own, so two expansions never read each other's value.
    assert built.inference_flow[: len(rendered)] == [
        *rendered[:2],
        ("{'a': x, 'b': y}", "tmp_1_output", None),
        ("tmp_1_output['a']", "pa", None),
        ("tmp_1_output['b']", "pb", None),
    ]
    assert built.stored_names("((first, second), third)") == ["first", "second", "third"]
    assert built.stored_names("(single)") == ["single"]
    assert built.stored_names("tmp_output") == ["tmp_output"]
    script = built.scripts[-1]
    assert "((first, second), third) = ((x, y), x)" in script
    assert "(single) = x" in script
    returned = _flow_function(script, "_flow_optimizer").body[-1]
    assert isinstance(returned, ast.Return)
    assert "second" in {n.id for n in ast.walk(returned) if isinstance(n, ast.Name)}


@pytest.mark.parametrize(
    ("framework", "flow", "message"),
    [
        ("flax", "FLOW", 'Optimizer "optimizer" reads "second" before its own FLOW stores it'),
        ("flax", "INFERENCE_FLOW", 'INFERENCE_FLOW reads "second" before it stores it'),
        ("keras", "FLOW", 'Optimizer "optimizer" reads "second" before its own FLOW stores it'),
    ],
)
def test_a_name_read_before_its_nested_target_stores_it_is_rejected(framework: str, flow: str, message: str) -> None:
    """A flow is emitted as one function, so a name its nested target stores is local to all of it.

    Reading it first is valid Python that raises `UnboundLocalError` on the first batch, so the order
    has to be refused while the script is still being generated -- for a name inside a target too.
    """
    raw, path = _linear_learner(framework)
    raw["LEARNERS"][0][flow][:0] = [["eval: second", "early", None], NESTED_STEP]
    with pytest.raises(SpecError, match=message):
        # `scripts` is a cached property: binding it is what runs the emission being rejected here.
        _ = LEARNER_BUILDERS[framework](raw=raw, current_path=path)().scripts


@pytest.mark.parametrize(
    ("framework", "message"),
    [
        ("torch", 'A FLOW of the learner stores "optimizer"'),
        ("flax", 'A FLOW of the learner stores "optimizer"'),
        ("keras", 'Name "optimizer" is reserved'),
    ],
)
def test_a_nested_target_cannot_store_the_optimizer(framework: str, message: str) -> None:
    """A name inside an unpacking target is a store like any other, so it cannot rebind the optimizer.

    The steps read the optimizer by name; a flow overwriting it would hand the update a batch value.
    """
    raw, path = _linear_learner(framework)
    raw["LEARNERS"][0]["FLOW"].append(["eval: ((x, x), x)", [["first", "optimizer"], "last"], None])
    with pytest.raises(SpecError, match=message):
        _ = LEARNER_BUILDERS[framework](raw=raw, current_path=path)().scripts


@pytest.mark.parametrize(
    ("framework", "rejection"),
    [
        ("torch", None),
        ("flax", None),
        ("keras", 'Optimizer "optimizer_b" reads "left" before its own FLOW stores it'),
    ],
)
def test_a_later_segment_reads_nested_names_only_where_the_backend_passes_them(
    framework: str, rejection: str | None
) -> None:
    """Torch and Flax hand what an earlier segment stored to a later one; Keras cannot.

    The torch and flax steps call the segments in order and pass the stored values on as parameters, so
    every name of a nested target has to reach the later flow. A Keras segment is called on the batch
    alone, so the same read must be refused instead of failing with a `NameError` on the first batch.

    The names travel in the order the YAML writes them: the earlier flow returns a target's names as it
    declares them, the later flow takes them as its step reads them -- not sorted, not in a set's order.
    """
    raw, path = _cross_segment_learner(framework)
    builder = LEARNER_BUILDERS[framework](raw=raw, current_path=path)
    if rejection is not None:
        with pytest.raises(SpecError, match=rejection):
            _ = builder().scripts
        return
    script = builder().scripts[-1]
    nested = {"left", "right", "last"}
    returned = _flow_function(script, "_flow_optimizer").body[-1]
    assert [n.id for n in ast.walk(returned) if isinstance(n, ast.Name) and n.id in nested] == ["left", "right", "last"]
    passed = _flow_function(script, "_flow_optimizer_b").args.args
    assert [arg.arg for arg in passed if arg.arg in nested] == ["left", "right", "last"]


@pytest.mark.parametrize("seed", ["0", "3"])
def test_torch_renders_the_cross_segment_names_in_yaml_order_in_every_process(seed: str) -> None:
    """The generated torch learner is the same script whatever `PYTHONHASHSEED` its builder ran under.

    The earlier flow returns the names of its nested target as the YAML declares them, the step unpacks
    them in that order, and the later flow takes and is called with them as its step reads them. Under
    a set's order, seeds 0 and 3 each rendered the names in another order. A fresh interpreter is the
    only way to choose the seed: the test session's own is fixed before any test runs.
    """
    raw, path = _cross_segment_learner("torch")
    render = (
        "import json, sys; from structcast_model.builders.torch import TorchLearnerBuilder; "
        "raw, path = json.load(sys.stdin); print(TorchLearnerBuilder(raw=raw, current_path=path)().scripts[-1])"
    )
    result = subprocess.run(
        [sys.executable, "-c", render],
        input=json.dumps([raw, path]),
        capture_output=True,
        text=True,
        check=False,
        env={**os.environ, "PYTHONHASHSEED": seed},
    )
    assert result.returncode == 0, result.stderr
    lines = {line.strip() for line in result.stdout.splitlines()}
    assert {
        "return loss, left, right, last",
        "loss, left, right, last = self._flow_optimizer(__need_update__, x, y, **kwargs)",
        "def _flow_optimizer_b(__need_update__, left, right, last, **kwargs):",
        "carried = self._flow_optimizer_b(__need_update__, left, right, last, **kwargs)",
    } - lines == set()
