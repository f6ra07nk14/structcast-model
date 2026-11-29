# StructCast-Model Reference

> **This document contains the schema and API reference extracted from the main [README](README.md).** For installation, quick start, and CLI usage, see the README first.

## Table of Contents

- [StructCast-Model Reference](#structcast-model-reference)
  - [Table of Contents](#table-of-contents)
  - [Schema Reference](#schema-reference)
    - [Template Parameters](#template-parameters)
    - [Model Template Schema](#model-template-schema)
      - [`FLOW` and `INFERENCE_FLOW`](#flow-and-inference_flow)
      - [`FLOW` Entry Format](#flow-entry-format)
      - [`TYPE`, `PARAM`, and `CFG`](#type-param-and-cfg)
    - [Learner Template Schema](#learner-template-schema)
      - [`LEARNERS`](#learners)
      - [`LEARNERS` Entry Keys](#learners-entry-keys)
  - [API Reference: `base_trainer.py`](#api-reference-base_trainerpy)
    - [Utility functions](#utility-functions)
    - [Protocols](#protocols)
    - [Event protocols](#event-protocols)
    - [State and callbacks](#state-and-callbacks)
    - [Core classes](#core-classes)
  - [API Reference: `trainer.py`](#api-reference-trainerpy)
    - [Utility functions](#utility-functions-1)
    - [Tracking and orchestration](#tracking-and-orchestration)
  - [API Reference: `optimizers.py`](#api-reference-optimizerspy)
    - [Loggers](#loggers)
    - [State backends](#state-backends)
    - [timm integrations](#timm-integrations)
  - [API Reference: `flax/optimizers.py`](#api-reference-flaxoptimizerspy)
  - [API Reference: `flax/trainer.py`](#api-reference-flaxtrainerpy)
  - [API Reference: `flax/distributed.py`](#api-reference-flaxdistributedpy)

---

## Schema Reference

All configuration templates under `cfg/` follow a shared schema that controls how YAML files are parsed, rendered, and validated by the code generators. This section explains every top-level key and sub-key that appears in these templates.

### Template Parameters

Every YAML template may begin with an optional top-level `PARAMETERS` block that declares named sets of values consumed by the Jinja rendering engine.

**`PARAMETERS`** — The top-level container for all template variable groups. Any key nested inside `PARAMETERS` (other than `DEFAULT` and `SHARED`) is treated as a named group that can be selected at render time.

```yaml
PARAMETERS:
  DEFAULT:
    backbone: atto
  SHARED:
    drop_path_rate: 0.0
    num_classes: 1000
  atto:
    dims: [40, 80, 160, 320]
    depths: [2, 2, 6, 2]
  femto:
    dims: [48, 96, 192, 384]
    depths: [2, 2, 6, 2]
```

**`DEFAULT`** — Defines the default template variables. These values are active when no named group is selected and can be overridden at the command line with `-p 'DEFAULT: {key: value}'`.

```yaml
DEFAULT:
  backbone: atto
  epochs: 300
  lr: 4.0e-3
```

**`SHARED`** — Defines variables that are merged into **every** named group (including `DEFAULT`). Use `SHARED` for constants that apply to all backbone or variant choices.

```yaml
SHARED:
  stem_kernel_size: 4
  kernel_size: 7
  norm_eps: 1.0e-6
```

**Named groups** — Any key in `PARAMETERS` that is not `DEFAULT` or `SHARED` is a named parameter group — for example `atto`, `femto`, `tiny`, or `base`. A named group is activated via `_jinja_group_` and its variables (merged with `SHARED`) replace the template variables for that rendering scope.

```yaml
atto:
  dims: [40, 80, 160, 320]
  depths: [2, 2, 6, 2]
femto:
  dims: [48, 96, 192, 384]
  depths: [2, 2, 6, 2]
```

**`_jinja_yaml_`** — Embeds an inline Jinja template that is rendered and merged back into the surrounding YAML. The rendered result must itself be valid YAML. `_jinja_yaml_` blocks are evaluated with the currently active template variables and can emit any number of sibling YAML keys or list entries.

```yaml
# From a torch learner template — ACCUMULATE_GRADIENTS is a torch-only key (see the learner schema).
_jinja_yaml_: |-
  {% if accumulate_gradients is none %}
  ACCUMULATE_GRADIENTS: null
  {% else %}
  ACCUMULATE_GRADIENTS: {{accumulate_gradients}}
  {% endif %}
```

Inside a `_jinja_yaml_` block you can also use standard Jinja control structures (`{% for %}`, `{% if %}`, `{% set %}`, etc.) as well as the custom filter `cumsum` (provided by `structcast_model.builders.jinja_filters`).

**`_jinja_group_`** — Selects a named parameter group from `PARAMETERS`, merging its values (together with `SHARED`) into the template variable scope for the enclosing block. `_jinja_group_` must appear alongside a `_jinja_yaml_` sibling that consumes the newly activated variables.

```yaml
- _jinja_group_: {{backbone}}
  _jinja_yaml_: |-
    - [_, cls, head, [_obj_, {_addr_: torch.nn.LazyLinear}, {_call_: {out_features: {{num_classes}}}}]]
```

When `backbone` resolves to `atto`, the `atto` group from `PARAMETERS` (merged with `SHARED`) becomes the local variable scope for the inner `_jinja_yaml_` block.

---

### Model Template Schema

The following keys appear in model configuration files such as [`cfg/torch/models/ConvNeXtV2.yaml`](cfg/torch/models/ConvNeXtV2.yaml). Each top-level key that is not `PARAMETERS` or a Jinja directive defines either the **root model** (using the reserved keys below) or a **named sublayer** (an arbitrary key whose value follows the same schema).

**`IMPORTS`** — Additional Python imports to inject at the top of the generated file. Accepts a dict mapping module names to lists of names to import, or an empty dict `{}` when no extra imports are needed.

```yaml
IMPORTS: {}
# or
IMPORTS:
  torch.nn: [Module, Linear]
  my_package.utils: null  # imports the entire module
```

**`INPUTS`** — Ordered list of tensor names that the generated `forward()` method accepts as keyword arguments. These names correspond to the first element of each `FLOW` entry and to the keys in the `inputs` dict passed at runtime.

```yaml
INPUTS: [image]
```

**`OUTPUTS`** — Ordered list of tensor names produced by the generated `forward()` method. When `STRUCTURED_OUTPUT` is `true`, these names become the keys of the returned dict; otherwise, they determine the order of the returned tuple.

```yaml
OUTPUTS: [cls]
# or, for a multi-output model:
OUTPUTS: [feat1, feat2, feat3, feat4]
```

**`STRUCTURED_OUTPUT`** — Controls the return type of the generated `forward()` method.

| Value             | Behavior                                                                 |
| ----------------- | ------------------------------------------------------------------------ |
| `true`            | Returns `{"cls": tensor, ...}` — a dict keyed by the names in `OUTPUTS`. |
| `false` (default) | Returns the bare value for a single output, else a tuple in `OUTPUTS` order. |

```yaml
STRUCTURED_OUTPUT: true
```

**`GRADIENT_CHECKPOINTING`** — Recomputes this layer's forward pass during the backward pass instead of keeping its activations alive, trading compute for memory. Available on all three frameworks (see [`docs/adr/0020`](docs/adr/0020-one-gradient-checkpointing-field-three-runtime-bases.md)); the key is valid on the root model and on any named sublayer, and applies to the layer it is written on, not to its sublayers.

| Value             | Behavior                                                                                                       |
| ----------------- | -------------------------------------------------------------------------------------------------------------- |
| `false` (default) | No checkpointing. The generated class is byte-for-byte what it was before this key existed.                     |
| `true`            | Checkpointing with the framework's defaults.                                                                    |
| `dict`            | Checkpointing; the dict carries the keyword arguments of the framework's mechanism, each value resolved like any other DSL value (so `eval:`, object patterns and callables work). Unknown keys are rejected at build time, by name. |

```yaml
# On the root model, or on any named sublayer:
GRADIENT_CHECKPOINTING: true

Block:
  GRADIENT_CHECKPOINTING: {use_reentrant: false}
  INPUTS: [x]
  OUTPUTS: [y]
  FLOW: [[x, y, [_obj_, {_addr_: torch.nn.LazyLinear}, {_call_: {out_features: 64}}]]]
```

**The recomputation is not free.** Every checkpointed layer runs its forward pass twice per training step, so the memory it saves is bought with roughly one extra forward pass over that layer. Apply it to the blocks that dominate activation memory — a transformer block, a backbone stage — not to a whole model whose activations already fit.

**Checkpointing follows training mode.** On torch it runs when the layer is in training mode and gradients are being recorded; on flax and keras when the call is a training call. A model a learner freezes runs in `eval()` (or `training=False`) while gradients still flow through it, and it is deliberately *not* checkpointed there: recomputing a forward pass that is defined to behave differently in the two modes is the anomaly, so the memory saving is declined rather than bought under other semantics. The torch `torch.is_grad_enabled()` half decides nothing beyond keeping a `torch.no_grad()` forward — an inference step — from paying for a checkpoint no backward pass will use. Two otherwise identical sublayers with different values stay two generated classes.

**The layer must hold no state the second pass would advance.** Recomputation runs the body twice, so anything inside a checkpointed layer that draws from a random seed or writes its own variables happens twice per training step:

- *torch* — a buffer-mutating sub-layer (`BatchNorm*`, and anything else updating running statistics in `forward`) updates those buffers **twice per step**; this is torch's own documented caveat, not something the builder detects. Dropout and other RNG layers are safe by default: `preserve_rng_state` is `true`, so the recomputation replays the same draw.
- *keras* — the builder **refuses at build time** when a checkpointed layer builds a Keras layer known to carry that state, anywhere in its subtree — its own `FLOW` or any `TYPE`/`CFG` sublayer below it, since recomputation reaches exactly as far as the forward pass does. The list is the `Dropout` family (`Dropout`, `SpatialDropout1D/2D/3D`, `GaussianDropout`, `GaussianNoise`, `AlphaDropout`), `BatchNormalization` / `SyncBatchNormalization`, every `Random*` preprocessing layer, and `MultiHeadAttention`, `Attention`, `LSTM`, `GRU` and `SimpleRNN`; the message names the sub-layer. A `Dropout`-family layer whose rate is a literal 0 is allowed, written as the `rate` keyword or as the first positional argument — the family takes it first, and it is the only one on the list whose first argument is read as a rate: `Dropout.call` is guarded by `rate > 0`, so it returns its input and draws nothing, which is how a template with parametrized stochastic depth (`cfg/keras/models/VisionTransformer.yaml`) turns checkpointing on — `drop_path_rate: 0.0` is required there, not decorative. The attention and recurrent layers draw under the same guard through their `dropout` and `recurrent_dropout` keywords, which default to 0: one is allowed when every such keyword it is written with is a literal 0, or when it is written with none — an `LSTM` with `dropout: 0` and `recurrent_dropout: 0.2` is still refused. Their rate is never the first argument, so for them a rate passed positionally or through an `eval:` `**` expansion is not seen. The check matches on the name a layer is constructed under, so the general constraint remains yours to keep: a **user-defined** class that consumes a seed or updates a variable — including one reached through `_file_` — is invisible to it and will silently give different gradients on TensorFlow and PyTorch, or a tracer error on JAX.
- *flax* — `nnx` state is threaded explicitly, so an `nnx.Rngs` draw or a variable update inside a rematerialized body is the same hazard; nothing detects it.

*torch* — the keywords of [`torch.utils.checkpoint.checkpoint`](https://docs.pytorch.org/docs/stable/checkpoint.html). The generated class inherits `structcast_model.torch.layers.GradientCheckpointingLayer`, which intercepts `__call__`: no wrapper module is introduced, so `named_modules()` paths, parameter names and state-dict keys — which `shard_modules` globs and in-place compilation depend on — are unchanged.

| Keyword              | Since torch | Notes                                                                                     |
| -------------------- | ----------- | ----------------------------------------------------------------------------------------- |
| `use_reentrant`      | 1.11        | Defaulted to `false` when the mapping leaves it out: torch itself has no usable default (it warns on every call and announces an exception in a later release). `true` selects the legacy variant, which computes no gradient unless one of the layer's **positional** arguments requires grad — a model whose batch enters as keyword arguments, or a first layer fed by plain data, silently gets no gradients from it. |
| `preserve_rng_state` | 1.0         | `true` by default; set `false` when the layer has no randomness to reproduce.               |
| `context_fn`         | 2.1         | Torch's selective-checkpointing knob, the counterpart of the flax `policy`: a callable returning the two context managers, typically `torch.utils.checkpoint.create_selective_checkpoint_contexts(...)`. Only with `use_reentrant: false`. |
| `determinism_check`  | 2.1         | `"default"` or `"none"`; only meaningful with `use_reentrant: false`.                       |
| `debug`              | 2.1         | Records the two traces and reports where they diverged; only with `use_reentrant: false`.   |
| `early_stop`         | 2.9         | `false` recomputes the whole layer instead of stopping at the last needed activation.        |

The floors above are the versions each keyword appeared in, not a supported-version floor (the project keeps [`docs/adr/0003`](docs/adr/0003-distributed-strategy-owns-the-distributed-lifecycle.md)'s guard-not-floor stance): an option unknown to the installed torch surfaces as a `TypeError` from `checkpoint` on the first training step.

*flax* — the keywords of [`flax.nnx.remat`](https://flax.readthedocs.io/en/latest/api_reference/flax.nnx/transforms.html): `policy`, `prevent_cse`, `static_argnums`, `graph` and `graph_updates`. A `policy` written as a plain name resolves to `jax.checkpoint_policies.<name>` (e.g. `dots_saveable`, `nothing_saveable`); anything else — an object pattern building a parameterized policy, say — resolves like any other DSL value. The generated module inherits `structcast_model.flax.layers.GradientCheckpointingModule` and emits its body as `_forward`.

`static_argnums` indexes the rematerialized callable, whose **argument 0 is the module itself**: the layer's first declared input is argument 1, the second is argument 2, and so on. `graph` and `graph_updates` are passed through as written.

```yaml
GRADIENT_CHECKPOINTING: {policy: dots_saveable, prevent_cse: false}
```

*keras* — [`keras.remat`](https://keras.io/api/utils/rematerialization/) (Keras 3.9+) takes the function alone, so a non-empty mapping is rejected at build time: use `GRADIENT_CHECKPOINTING: true`. The generated layer stays a plain `keras.layers.Layer` — which keeps the `call` signature Keras reads to route a batch passed by name — and emits its body as `_call_body`, wrapped by `call` on the training path alone.

**On the JAX backend a checkpointed Keras layer switches flash attention off for the process**, and logs a warning saying so: its generated `__init__` calls `structcast_model.keras.layers.disable_flash_attention_for_remat()` before it builds its own sub-layers, because `keras.layers.MultiHeadAttention` caches that decision when it is constructed. Inside a `keras.remat` body the JAX cuDNN fused attention kernel raises on a sequence length it cannot serve — ViT-B/16 at 224px asks it for 197 — where outside rematerialization Keras catches the same refusal and falls back to the unfused path; that fallback is what those shapes get anyway, so switching the kernel off costs them nothing and is what lets the recomputation run. Attention elsewhere in the process runs unfused too, which is slower; TensorFlow and torch runs are untouched, as is a layer constructed with an explicit `flash_attention=True`.

That wrapping is a Python `if training:`, so `training` has to be a Python value, not a traced tensor. Every generated learner passes a literal, and Keras itself passes a Python bool; a hand-written caller that threads a *traced* flag into a checkpointed layer gets `OperatorNotAllowedInGraphError` from TensorFlow instead of a silent wrong branch. Pass the flag as a Python value, or checkpoint a layer whose mode does not come from the graph.

#### `FLOW` and `INFERENCE_FLOW`

`FLOW` is the training-time execution graph: an ordered list of `LayerBehavior` entries (see [`FLOW` Entry Format](#flow-entry-format) below) that describes how tensors are routed through the model's submodules.

`INFERENCE_FLOW` is an optional alternative graph used only during inference — for example, to skip `DropPath` or other training-only layers. When `INFERENCE_FLOW` is absent, inference uses `FLOW` unchanged. Both fields must produce the same `INPUTS` and `OUTPUTS`.

```yaml
FLOW:
  - [image, {feature: feat4}, backbone, {TYPE: Backbone}]
  - [feature, _, [_obj_, {_addr_: torch.nn.AdaptiveAvgPool2d}, {_call_: {output_size: 1}}]]
  - [_, cls, head, [_obj_, {_addr_: torch.nn.LazyLinear}, {_call_: {out_features: 1000}}]]

# DropPath sublayer uses a simpler inference path
DropPath:
  FLOW: [[inp, out, [_obj_, {_addr_: timm.layers.DropPath}, {_call_: {drop_prob: 0.1}}]]]
  INFERENCE_FLOW: [[inp, out]]
```

#### `FLOW` Entry Format

Each entry in `FLOW` or `INFERENCE_FLOW` is a `LayerBehavior` — a list of 2 to 4 elements:

```
[INPUTS, OUTPUTS]
[INPUTS, OUTPUTS, NAME_or_LAYER]
[INPUTS, OUTPUTS, NAME, LAYER]
```

- **Position 0 — `INPUTS`**: Input variable name(s) for this step. A plain string (`image`, `feat1`) reads a named tensor from the current scope. Use `_` to pass the previous step's output forward. A nested list `[[a, b]]` collects tensors from multiple sources (e.g., for residual additions).
- **Position 1 — `OUTPUTS`**: Output variable name(s) produced by this step. Use `_` for intermediate values that need not be named. A dict `{alias: real_name}` renames the output in the current scope.
- **Position 2 — `NAME`**: (optional) A unique identifier for the generated submodule attribute. Auto-generated when omitted. Must be a valid Python identifier.
- **Position 2 or 3 — `LAYER`**: (optional) The layer definition — either a StructCast `ObjectPattern` (e.g., `[_obj_, {_addr_: torch.nn.ReLU}, _call_]`) or a `UserLayer` dict (see [`TYPE`, `PARAM`, and `CFG`](#type-param-and-cfg)).

```yaml
FLOW:
  - [image, {feature: feat4}, backbone, {TYPE: Backbone}]
  - [feature, _, [_obj_, {_addr_: torch.nn.AdaptiveAvgPool2d}, {_call_: {output_size: 1}}]]
  - [_, _, [_obj_, {_addr_: torch.nn.Flatten}, _call_]]
  - [_, cls, head, [_obj_, {_addr_: torch.nn.LazyLinear}, {_call_: {out_features: 1000}}]]
```

**`NAME`** — `NAME` appears in two contexts:

1. **As the third element of a `FLOW` entry** — sets the Python attribute name of the generated submodule (e.g., `"block0"`, `"head"`). Must be a valid Python identifier.
2. **As a key in a `LEARNERS` entry** — sets the generated attribute name for that entry's optimizer.

```yaml
# In FLOW:
- [feat1, feat1, "block0", {TYPE: Block, PARAM: {DEFAULT: {fout: 40}}}]

# In LEARNERS:
LEARNERS:
  - NAME: optimizer
    LOSS: ce_loss
    TRAINABLE_LAYERS: [model]
    OPTIMIZER: [_obj_, ...]
```

**`LAYER`** — The fourth (or third) element of a `FLOW` entry. Defines how the submodule for this step is constructed. Two forms are accepted:

- **StructCast `ObjectPattern`** — an `[_obj_, ...]` list that constructs a standard PyTorch module:

  ```yaml
  [_obj_, {_addr_: torch.nn.LazyConv2d}, {_call_: {out_channels: 40, kernel_size: 4, stride: 4}}]
  ```

- **`UserLayer` dict** — references a sublayer defined in the same file (via `TYPE`), the root template of an external file (via `CFG`), or a sublayer defined inside an external file (via both):

  ```yaml
  {TYPE: Backbone}
  {TYPE: Block, PARAM: {DEFAULT: {fout: 40, drop_path: 0.0}}}
  {CFG: cfg/torch/models/my_model.yaml}
  {CFG: cfg/torch/models/my_model.yaml, TYPE: MySublayer}
  ```

#### `TYPE`, `PARAM`, and `CFG`

These three keys form the `UserLayer` dict that activates a sublayer. At least one of `TYPE` or `CFG` must be
present:

- **`TYPE`** (`str`): Name of a sublayer defined as a top-level key — resolved in the same YAML file, or inside the `CFG` file when `CFG` is also set (e.g., `Backbone`, `Block`, `Stem`). A dotted path (e.g., `Block.Norm`) selects a sublayer nested inside another sublayer. The code generator expands it into a nested `nn.Module` subclass.
- **`PARAM`** (`PARAMETERS` dict): Template variable overrides passed when rendering the sublayer. Uses the same `DEFAULT` / `SHARED` / named-group structure as the top-level `PARAMETERS` block.
- **`CFG`** (file path): Path to an external YAML file. Allows reuse across multiple model templates. On its own it embeds that file's root template as the sublayer; combined with `TYPE` it selects a sublayer defined inside that file instead.

```yaml
# References Backbone sublayer defined in the same file, no parameter overrides
- [image, {feature: feat4}, backbone, {TYPE: Backbone}]

# References Block sublayer with per-instance parameter overrides
- [feat1, feat1, "block0", {TYPE: Block, PARAM: {DEFAULT: {fout: 40, drop_path: 0.0}}}]

# Embeds the root template of an external file as the sublayer, no TYPE needed
- [image, feature, backbone, {CFG: cfg/torch/models/my_model.yaml}]
```

---

### Learner Template Schema

The following keys appear in learner configuration files such as [`cfg/torch/learners/ConvNeXtV2.yaml`](cfg/torch/learners/ConvNeXtV2.yaml) and [`cfg/torch/learners/CycleGAN.yaml`](cfg/torch/learners/CycleGAN.yaml). `scm torch create learner` turns them into a class implementing the `Learner` protocol.

The schema splits in two (see [`docs/adr/0012`](docs/adr/0012-framework-neutral-learner-schema-with-torch-extensions.md)): [`builders/schema.py`](src/structcast_model/builders/schema.py) owns the framework-neutral `UserDefinedLearner` and `LearnerBehavior`, and [`builders/torch.py`](src/structcast_model/builders/torch.py) adds the torch-only keys as `TorchUserDefinedLearner` and `TorchLearnerBehavior`, reached through the `TorchTemplateLearner` the torch builder validates against. `scm flax create learner` validates against `FlaxUserDefinedLearner` in [`builders/flax.py`](src/structcast_model/builders/flax.py), which extends the neutral learner with `EMA` and its own `MIXED_PRECISION`. A key a framework's learner schema does not declare is **not** rejected: the template class accepts extra keys and routes them to the layer builder as user-defined layer declarations, so a top-level key nothing references is silently ignored. `ACCUMULATE_GRADIENTS` or `EMA` written in a Keras learner therefore builds and does nothing — check the generated learner when a key seems to have no effect.

**`IMPORTS`** — Same format as in the model schema. Injects additional Python imports into the generated learner file.

```yaml
IMPORTS: {}
```

**`INPUTS` and `OUTPUTS`** — `INPUTS` lists the tensor names the generated learner expects as keyword arguments during training and inference. `OUTPUTS` lists the criterion names produced by the flow; they become the learner's `outputs` attribute, which `scm torch train` reads to build the tracker. Both default to `[]`, which instructs the code generator to infer them automatically from the `LEARNERS` entries' `FLOW` definitions.

```yaml
INPUTS: []                # auto-inferred from LEARNERS[*].FLOW
OUTPUTS: [loss_G, loss_GAN, loss_cycle, loss_identity, loss_D_A, loss_D_B, fake_A, fake_B]
```

A batch entry no `INPUTS` names is not an error: the learner's steps collect it as `**kwargs` and hand it to the flow functions, where a `FLOW` or `INFERENCE_FLOW` reads it with `kwargs.get("name")`, for example `["eval: kwargs.get('scale', 1.0)", scale, null]`. A learner thus declares only the inputs every batch carries. Nothing is forwarded to a model on its own: the `FLOW` that wants a model to see an optional input writes it in the call, `INPUTS: {x: x, carry: 'eval: kwargs.get("carry")'}`, and the model reads it with its own `kwargs.get`. `kwargs` is a reserved name, and the keywords the learner is constructed with are `**__kwargs__`, a name no flow reads by accident. On Flax the training flows receive the entries as the dict parameter `kwargs` (`flax.nnx.value_and_grad` cannot resolve keywords to a variadic parameter), which reads the same inside the flow. On Keras the learner hands each backend step only the entries that step's flows name by literal name, `kwargs.get("name")`, `kwargs["name"]`, `"name" in kwargs` or `"name" not in kwargs` (the training step the training segments', the inference step the inference flow's), and rejects any other use of `kwargs` at build time, so an entry no flow names never reaches a step. A step that is traced, or sharded like the batch, then sees only what its flows use: under `MirroredStrategy` an entry a flow reads must be an array with a leading batch dimension, where a Python float is fine under a single-device `jax.jit` (it is traced). Keras on JAX under a `keras.distribution` (the `dp`, `fsdp` and `tp` presets) is the exception: it shards the whole batch before the learner's step sees it, as it did before this change, so there every entry, read or not, must be such an array. The models the CLI builds are `keras.Model(inputs, outputs)` graphs that take their declared inputs only, so on Keras the entries serve the flows' own reads. What a changed entry costs depends on what the framework compiles. A torch flow function is compiled by itself and is guarded only on the entries it reads: each distinct key set and `None` against a tensor compiles once, and a changed Python float may recompile (once per value on the torch versions that specialize floats), so pass a tensor for a value that changes every step; an unread entry costs nothing. A Flax step is compiled whole and is handed every entry: any change of the key set retraces it, read or not, a Python float is traced and does not, and an entry that is not an array (a string, say) is refused by `jax.jit`. A single-device Keras step, once `--compile` asks for it on the jax or tensorflow backend (the torch backend builds none), is compiled whole too but sees only the entries its flows name, so only their key set and types retrace it; `tf.function` also retraces for each distinct Python value, as it does for any argument ([`docs/adr/0025`](docs/adr/0025-generated-learners-hand-their-kwargs-to-every-flow.md)).

**`MIXED_PRECISION`** *(torch only, `TorchUserDefinedLearner`)* — Controls gradient scaling, which only counteracts float16 underflow. The generated learner constructs a `torch.amp.GradScaler` directly, on the training `device`.

| Value             | Behavior                                                                                                                                     |
| ----------------- | -------------------------------------------------------------------------------------------------------------------------------------------- |
| `false` (default) | No `GradScaler` is created. Autocast still runs when `MIXED_PRECISION_TYPE` is set — this is the bfloat16 path, which needs no scaler.        |
| `true`            | Gradient scaling enabled with default `GradScaler` settings; requires `MIXED_PRECISION_TYPE: float16`.                                        |
| `dict`            | Gradient scaling enabled; the dict is forwarded as keyword arguments to `torch.amp.GradScaler`. Requires `MIXED_PRECISION_TYPE: float16`.    |

```yaml
MIXED_PRECISION:
  init_scale: "eval: 2.0**16"
  growth_factor: 2.0
  backoff_factor: 0.5
  growth_interval: 2000
  enabled: True
```

**`MIXED_PRECISION_TYPE`** *(torch only, `TorchUserDefinedLearner`)* — The dtype forwarded to `torch.autocast` when mixed precision is enabled. Accepts `"bfloat16"` or `"float16"`. It is valid on its own — `MIXED_PRECISION: false` with `MIXED_PRECISION_TYPE: bfloat16` is autocast without a scaler. Enabling `MIXED_PRECISION` with anything other than `float16` raises a `SpecError` at build time, because gradient scaling only applies to float16.

```yaml
MIXED_PRECISION_TYPE: bfloat16
```

**`MIXED_PRECISION`** *(flax, `FlaxUserDefinedLearner`)* — The same key name as the torch field above, a different mechanism. Flax has no autocast — precision is `dtype`/`param_dtype` on the model's layers, as **Precision (Flax)** below describes — so this field only says whether the loss each optimizer segment differentiates is scaled, and no `MIXED_PRECISION_TYPE` sits beside it. It is what a `dtype: float16` model needs; a `bfloat16` or float32 one does not, and nothing refuses the pairing because the learner cannot see the model's element type.

| Value             | Behavior                                                                                                                                          |
| ----------------- | ------------------------------------------------------------------------------------------------------------------------------------------------- |
| `false` (default) | No scale. The learner is emitted byte for byte as it was before the field existed.                                                                 |
| `true`            | One [`flax.training.dynamic_scale.DynamicScale`](https://flax-linen.readthedocs.io/en/latest/api_reference/flax.training.html) per optimizer segment, on its own defaults. |
| `dict`            | The same, with the keyword arguments of `DynamicScale` — `scale`, `growth_factor`, `backoff_factor`, `growth_interval`, `minimum_scale` — each value resolved like any other DSL value. |

```yaml
MIXED_PRECISION: {scale: 65536.0, growth_interval: 2000}
```

Each scale is emitted as the learner attribute `<optimizer>_dynamic_scale`, as the torch scaler is emitted as `<optimizer>_grad_scaler`, and is exposed through a `grad_scalers` property so the training state saves and restores it in the slot the torch scaler states travel in. It is a parameter and a result of the generated `_training_step`, so a compiled run donates and carries it with the models and the optimizers rather than closing over the value the learner was built with.

The segment's flow differentiates its loss multiplied by the scale — that is what keeps a float16 backward out of the underflow range — while the criterion it reports stays the unscaled one. The update divides the scale back out in float32, and a gradient that came back non-finite leaves both the parameters and the optimizer state exactly as they were, through `jax.numpy.where` over that state, while the scale backs off. Under an `optax.MultiSteps` window that rollback covers the accumulator and the window counter too, so the non-finite micro-step is dropped and the window closes one step later; the torch scaler drops the whole window instead, because its accumulator is each parameter's own gradient buffer, which it can only discard entire. The counters keep intent semantics either way, as torch's do: `has_updated` reports that an apply was attempted, not that the scale let it land. See [`docs/adr/0023`](docs/adr/0023-flax-loss-scaling-drives-dynamicscale-from-outside.md).

Two consequences worth planning around. The scale's clock is the **step**, not the window: it is advanced on every micro-step, so `growth_interval` counts micro-steps and one bad micro-step backs the scale off immediately, where the torch scaler updates once per window. Nothing is unsound about that — the same scale multiplies the loss and divides the gradients of one step — but a window of `n` reaches a given growth `n` times sooner than the torch run beside it, so a `growth_interval` copied across the two backends is not the same interval. And the skip keeps a second live copy of the parameters and the optimizer state across the update, since `jax.numpy.where` needs both the state the update wrote and the state it replaced: the snapshot is byte for byte the size of that state — parameters, optimizer moments and the `MultiSteps` accumulator included — so the transient peak around each update is about twice it (16.79 MB of state, 16.79 MB of snapshot, on a 1024x1024 `nnx.Linear` under `adamw` and a window of four). Float16 is chosen for memory, so that cost is worth weighing against what the element type saves.

**`ACCUMULATE_GRADIENTS`** *(torch only, `TorchUserDefinedLearner`)* — The number of forward–backward steps to accumulate before calling the optimizer. Set to `null` to disable accumulation (optimizer steps every batch). When set to a positive integer `n`, each loss is divided by `n` before `backward()`, `optimizer.step()` and `optimizer.zero_grad()` are called once every `n` batches, on the n-th, 2n-th, ... call, and the generated `training_step` computes that gate from the learner's own step counter so `has_updated` reads `True` only after those steps — which is what makes the trainer fire `on_update` once per update rather than once per step.

```yaml
ACCUMULATE_GRADIENTS: null   # disabled
ACCUMULATE_GRADIENTS: 4      # accumulate over 4 steps
```

The Keras and Flax schemas carry no such field: each backend declares the accumulation window through the mechanism its framework already owns, inside the `OPTIMIZER` pattern, and the generated learner reads its `updates` and `has_updated` back from that mechanism after each step — so the update count tracks real optimizer applies (see [`docs/adr/0017`](docs/adr/0017-accumulation-gating-follows-each-backends-native-mechanism.md) and [`docs/adr/0018`](docs/adr/0018-the-learner-owns-the-training-counters.md)).

In Keras the window is the optimizer's own `gradient_accumulation_steps` keyword argument. After each step the generated learner reads the inner optimizer's counter and reports `has_updated` by delta against the previous read — detection rather than prediction, so when a float16 `LossScaleOptimizer` skips a step the frozen counter truthfully reports no update. All optimizers of a learner must share the same window — the generated `__init__` raises a `ValueError` otherwise.

```yaml
OPTIMIZER:
  - _obj_
  - _addr_: keras.optimizers.SGD
  - _call_:
      learning_rate: 0.1
      gradient_accumulation_steps: 4
```

In Flax the window is an [`optax.MultiSteps`](https://optax.readthedocs.io/) wrapping the entry's `tx`; it must be the outermost transformation (one nested inside e.g. `optax.chain` is rejected, as is a `MultiSteps` nested inside another). The generated `__init__` reads the window back from each built optimizer to validate it, and after each step the learner reads `MultiStepsState.gradient_step` to report `updates` and `has_updated`, so `every_k_schedule` must be an int literal (a callable is rejected), `should_skip_update_fn` is rejected, and every entry of a learner must declare the same window — an entry without `MultiSteps` counts as 1. Each rejection is a `ValueError` when the learner is instantiated, as in Keras. `MultiSteps` accumulates in float32 by default, which doubles accumulator memory against bfloat16 parameters; pass `accumulator_dtype` when that matters.

```yaml
OPTIMIZER:
  - _obj_
  - _addr_: flax.nnx.Optimizer
  - _bind_:
      tx:
        - _obj_
        - _addr_: optax.MultiSteps
        - _call_:
            opt: [_obj_, {_addr_: optax.sgd}, {_call_: {learning_rate: 0.1}}]
            every_k_schedule: 4
```

**`EMA`** *(torch and flax, not keras)* — The models an exponential moving average shadows, keyed by model name. Each key must name a model the learner trains; anything else is a `SpecError` naming it. `true` takes the defaults, and a mapping carries the keyword arguments of the framework's EMA class, each value resolved like any other DSL value (patterns and callables work). See [`docs/adr/0021`](docs/adr/0021-ema-as-learner-declared-shadow-models.md).

The average is emitted as the learner attribute `ema_<model>` and is a first-class flow name: `INFERENCE_FLOW` may run it, to validate over the averaged weights, while the training `FLOW` may not — an average is a copy no optimizer owns, so reading it there is a `SpecError`. It rides the generated `models` property, which is the persistence path: the existing `state_dict`/`load_state_dict` and best-checkpoint callbacks carry it with no change to the training-state payload. Blending happens once per Update, never on an accumulation micro-step, after every optimizer segment of the step has applied.

```yaml
EMA: {} # no averages (default)
EMA: {model: true} # one average over "model", with the framework defaults
EMA: {model: {decay: 0.99}} # the keywords of the framework's EMA class (flax here)
```

*torch* — [`torch.optim.swa_utils.AveragedModel`](https://docs.pytorch.org/docs/stable/optim.html#stochastic-weight-averaging) over the model, built from `getattr(model, "module", model)` because the models reach the learner already wrapped: a `DistributedDataParallel` wrapper cannot be copied, and the weights are the ones inside it. `multi_avg_fn: torch.optim.swa_utils.get_ema_multi_avg_fn(0.999)` is filled in when the mapping leaves it out — without it `AveragedModel` averages every Update equally, which is SWA rather than EMA — so a mapping declares keywords, not a different mechanism (pass `multi_avg_fn: null` for torch's own SWA). The first Update seeds the average from the current weights, and every Update after it is `decay * average + (1 - decay) * weights`. The averaged weights and `n_averaged` restore through the module's state dict like any model's state. A sharded model is refused rather than silently degraded: the generated `__init__` raises a `ValueError` when the model's parameters are `DTensor` shards, for two different reasons. Under FSDP2 the copy itself fails — `fully_shard` gives the module a class whose `__deepcopy__` raises. Under tensor parallelism the copy succeeds and the blend fails: `parallelize_module` shards only the modules its plan matched, and `get_ema_multi_avg_fn`'s `torch._foreach_lerp_` refuses the resulting mixed `DTensor`/plain parameter list at the second Update.

```yaml
EMA:
  model:
    multi_avg_fn: [_obj_, {_addr_: torch.optim.swa_utils.get_ema_multi_avg_fn}, {_call_: {decay: 0.99}}]
    use_buffers: true # average the buffers too; by default they are copied from the model each Update
```

Buffers — batch-normalization running statistics above all — travel either way: `use_buffers: false` (torch's default) copies them from the source model on every Update, `use_buffers: true` folds them into the same average as the weights.

*flax* — `flax.nnx.EMA` as `_ema_state_<model>`, with its `apply_to(<model>)` view bound to `ema_<model>` so the averaged weights are directly callable; the two share their variables, so saving the view saves the average. `decay: 0.999` and `only: flax.nnx.Param` are filled in when the mapping leaves them out: `nnx.EMA` tracks every Variable by default, and an RNG key cannot be blended at all (a `TypeError` on the first Update of any model with dropout), so the average is taken over the parameters, exactly as the optimizers are built `wrt=Param`. The update is a deliberate eager call at the end of the host `training_step`, not part of the traced step: an `nnx.EMA` a compiled step closes over is mutated at another trace level, which flax rejects, and threading it through the donated signature would change the step contract for a host call that costs nothing where it is. An average an `INFERENCE_FLOW` runs is passed to `_inference_step` as its own parameter, through an inference view of its own.

*keras* — nothing is declared: the Keras optimizer already owns EMA through its `use_ema`, `ema_momentum`, `ema_overwrite_frequency` keywords in the `OPTIMIZER` pattern, and the generated learner's `inference_step` is what evaluates the average. Keras keeps the average beside the weights and only writes it into them at `finalize_variable_values`, once training is over, so the step assigns the average into the trainable variables the optimizers own before the inference flow runs and puts the trained weights back after it, under a `try`/`finally`: an evaluation that raises strands nothing — the swap itself unwinds what it had traded if it fails partway — and the exchange is a copy in both directions, so the run continues from the weights it paused on, to the bit. It must be configured on the inner optimizer when a `LossScaleOptimizer` wraps it — that wrapper refuses `use_ema` and keeps no average — which is what the `OPTIMIZER` pattern builds and where the swap reads it from. The swap is emitted only when `use_ema` is written in that pattern: an optimizer factory turning EMA on behind the pattern's back is invisible to the builder, exactly as a user-defined layer holding state is to `GRADIENT_CHECKPOINTING`, and its average is then never evaluated. Two optimizers of one learner averaging the same model is a `SpecError` naming both: only one average can be in a model's variables at a time, so the other would be blended every step and read by nobody. Before the first Update there is no average yet — Keras starts it at zero and seeds it from the weights — so an evaluation there reports the weights the learner was given, not a model of zeros.

`ema_momentum` is not the horizon `decay` is on the other two backends, and the builder does not convert it: Keras blends on every `apply` call, including the accumulation no-ops of a `gradient_accumulation_steps` window, where the torch and flax `EMA` fields blend once per Update. Over a window of `k`, the setting matching a torch or flax `decay` is `ema_momentum: decay ** (1 / k)`, which is what `cfg/keras/learners/ImageClassifierShowcase.yaml` emits from its own `ema_decay` parameter rather than leaving the conversion to the reader. That matches the averaging *horizon*, not the exact sequence: within a window the first `k - 1` blends see the weights the previous Update left, so the two are identical only at `k = 1` and close for the small windows a recipe uses.

Two differences from the torch and flax averages survive on this backend and matter when validation is planned. Only the trainable variables are averaged: batch-normalization moving statistics and every other non-trainable variable stay as training left them, which is the same reading torch's `use_buffers: false` default gives and what flax's `only: Param` takes. And the average never reaches the best-model artifact: it lives in the optimizer state — it rides a resume checkpoint's optimizer variables, but `finalize_variable_values` is called by `fit()` and never by this trainer, so the best-model artifact a Keras run writes holds raw weights, where the torch and flax runs save the shadow model beside them. A Keras run therefore compares averaged validation numbers but ships trained weights.

```yaml
OPTIMIZER:
  - _obj_
  - _addr_: keras.optimizers.AdamW
  - _call_: {learning_rate: 0.001, use_ema: true, ema_momentum: 0.99}
```

#### Putting it together

One learner per framework turns every field above on at once over the shipped Vision Transformer, so the combination can be read in one file instead of assembled from four sections. `GRADIENT_CHECKPOINTING` is not among them — it belongs to the model — so each is paired with `cfg/<framework>/models/VisionTransformer.yaml` and a `-p` that sets the template's `gradient_checkpointing` parameter, which is `false` by default.

| Learner | Turns on | Command |
| ------- | -------- | ------- |
| [`cfg/torch/learners/ImageClassifierShowcase.yaml`](cfg/torch/learners/ImageClassifierShowcase.yaml) | `ACCUMULATE_GRADIENTS`, `MIXED_PRECISION_TYPE` (and `MIXED_PRECISION` when that type is `float16`), `EMA` | `-p "SHARED: {gradient_checkpointing: true}"` |
| [`cfg/flax/learners/ImageClassifierShowcase.yaml`](cfg/flax/learners/ImageClassifierShowcase.yaml) | `optax.MultiSteps`, `EMA` | `-p "SHARED: {gradient_checkpointing: true}"` |
| [`cfg/keras/learners/ImageClassifierShowcase.yaml`](cfg/keras/learners/ImageClassifierShowcase.yaml) | `gradient_accumulation_steps`, `MIXED_PRECISION`/`MIXED_PRECISION_TYPE`, `use_ema` | `-p "SHARED: {gradient_checkpointing: true}" -p "base: {drop_path_rate: 0.0}"` |

All three take one more parameter, `ema`, which is `true` by default and drops the average when it is not: `-p "SHARED: {ema: false}"`. It exists for the torch template, whose EMA an FSDP2 or tensor-parallel run refuses by design — a `DTensor` parameter list is one FSDP2 will not let an `AveragedModel` copy and one the averaging kernel will not blend — so without it the other features here could not be run under those strategies at all. The torch and flax `INFERENCE_FLOW`s then validate over `model` instead of `ema_<model>`, and the Keras optimizer loses `use_ema`/`ema_momentum`. Nothing on the other two backends needs the switch; it is spelled the same way on all three so the templates stay readable side by side.

Two of those cells are shorter than the others, and the files say why rather than papering over it. Flax splits mixed precision across two files: the element type is `dtype`/`param_dtype` on the model's layers, and the learner's `MIXED_PRECISION` only adds the loss scale a float16 model needs. The showcase learner parameterizes neither, so no `-p` reaches them, and a loss scale on a float32 showcase would buy nothing. Keras needs `drop_path_rate: 0.0`: a block's `DropPath` is a `keras.layers.Dropout` reached through a `TYPE` sublayer, which the build-time refusal above recurses into and rejects unless the rate is a literal 0, and `keras.remat` re-draws its seed on the recomputation — at rate 0 it draws nothing. The Keras showcase also casts the logits to float32 before the loss and the metrics, because `keras.metrics.sparse_top_k_categorical_accuracy` raises a `TypeError` on a bfloat16 prediction.

#### `LEARNERS`

An ordered list of `TorchLearnerBehavior` entries (`LearnerBehavior` for the other frameworks). Each entry defines one loss to differentiate, one optimizer to update, and its own execution graph. Multiple entries enable multi-optimizer training (e.g., GAN-style training where generator and discriminator optimizers are stepped independently).

During code generation, a mode preset runs before each entry's flow segment: the entry's trainable layers are set to training mode and every other model to eval mode. Nothing restores modes after the optimizer step — a later entry's preset (or nothing, for the last entry) is what changes them next.

```yaml
# Single-optimizer example (classification)
LEARNERS:
  - NAME: optimizer
    LOSS: ce_loss
    TRAINABLE_LAYERS: [model]
    OPTIMIZER: [_obj_, ...]
    CLIP: null
    EXTRA: {}
    FLOW:
      - [image, cls, model]
      - [{target: label, input: cls}, ce_loss, cross_entropy_loss, [_obj_, ...]]
    INFERENCE_FLOW:
      - [image, cls, model]
      - [{target: label, input: cls}, ce_loss, cross_entropy_loss]

# Multi-optimizer example (GAN)
LEARNERS:
  - NAME: optimizer_G
    LOSS: loss_G
    TRAINABLE_LAYERS: [G_AB, G_BA]
    OPTIMIZER: [_obj_, ...]
    FLOW: [...]          # generator forward + loss computation
    INFERENCE_FLOW: [...] # inference-only flow
  - NAME: optimizer_D_A
    LOSS: loss_D_A
    TRAINABLE_LAYERS: [D_A]
    OPTIMIZER: [_obj_, ...]
    FLOW: [...]          # discriminator A forward + loss computation
  - NAME: optimizer_D_B
    LOSS: loss_D_B
    TRAINABLE_LAYERS: [D_B]
    OPTIMIZER: [_obj_, ...]
    FLOW: [...]          # discriminator B forward + loss computation
```

**`LOSSES` and `TRAINABLE_LAYERS`** — Both fields default to `[]`, which instructs the code generator to infer their values automatically from the `LEARNERS` entries.

- **`LOSSES`** (`list[str]`): Explicit list of loss key names that the generated learner tracks. Auto-inferred from `LEARNERS[*].LOSS` when left as `[]`.
- **`TRAINABLE_LAYERS`** (`list[str]`): Explicit list of trainable model names the generated learner expects as constructor arguments. Auto-inferred from `LEARNERS[*].TRAINABLE_LAYERS` when left as `[]`.

```yaml
LOSSES: []           # auto-inferred
TRAINABLE_LAYERS: [] # auto-inferred
```

#### `LEARNERS` Entry Keys

Each entry in `LEARNERS` is a `TorchLearnerBehavior` with the following fields:

- **`NAME`** (`str`): Optional identifier for this entry. Used as the generated attribute name for the optimizer, and as its key in the learner's `optimizers` property. Must be a valid Python identifier.
- **`LOSS`** (`str`): The loss key (produced by the `FLOW`) that this entry differentiates.
- **`TRAINABLE_LAYERS`** (`list[str]`): Model names whose parameters this optimizer manages. Each value must match a model passed to the learner constructor.
- **`FLOW`** (`list`): Training-time execution graph for this entry. Uses the same entry format as model `FLOW` (see [`FLOW` Entry Format](#flow-entry-format)), plus support for `"eval: ..."` expressions and inline layer instantiation via StructCast patterns.
- **`INFERENCE_FLOW`** (`list`): Optional inference-time execution graph. When absent, `FLOW` is used for inference as well.
- **`OPTIMIZER`** (StructCast pattern): A StructCast `ObjectPattern` that constructs the optimizer, called with the named parameters of `TRAINABLE_LAYERS`. It may address `structcast_model.torch.create_opt` directly (through the package: a module path such as `structcast_model.torch.optimizers.create_opt` is emitted as written and fails when the generated script runs), or an optimizer + scheduler composition loaded from a file with `_file_` — see [`examples/torch/optimizers.py`](examples/torch/optimizers.py). Such a composition implements the event protocols itself, so the trainer steps its schedule when it scans the learner's `optimizers`.
- **`CLIP`** (StructCast pattern or `null`) *(torch only, `TorchLearnerBehavior`)*: Optional gradient-clipping callable. When non-null, the pattern is bound once and called before each optimizer step with the parameters identified by `TRAINABLE_LAYERS`. Set to `null` to disable gradient clipping.
- **`EXTRA`** (`dict`): Extra keyword arguments forwarded to the optimizer or the update logic in general. Default is `{}`.

```yaml
LEARNERS:
  - NAME: optimizer
    LOSS: ce_loss
    TRAINABLE_LAYERS: [model]
    OPTIMIZER:
      - _obj_
      - _addr_: AdamWWithCosine
        _file_: examples/torch/optimizers.py
      - _bind_:
          optimizer_kwargs:
            opt: adamw
            lr: 4.0e-3
            weight_decay: 0.001
          scheduler_kwargs:
            sched: cosine
            num_epochs: 300
            criterion: ce_loss
    CLIP:
      - _obj_
      - _addr_: timm.utils.clip_grad.dispatch_clip_grad
      - _bind_: {value: 1.0, mode: norm, norm_type: 2.0}
    EXTRA: {}
    FLOW:
      - [image, cls, model]
      - [{target: label, input: cls}, ce_loss, cross_entropy_loss, [_obj_, _addr_: torch.nn.CrossEntropyLoss, _call_]]
    INFERENCE_FLOW:
      - [image, cls, model]
      - [{target: label, input: cls}, ce_loss, cross_entropy_loss]
```

---

**Precision (Flax)** — Flax carries precision on the model, not on the learner: each `flax.nnx`
layer takes a `dtype` (compute) and a `param_dtype` (storage). Every generated model takes that pair
on its `__init__`, beside `rngs`, and the builder forwards it to every nested generated class — and
to nothing else. A third-party layer follows the pair only when the template wires it, exactly as
`rngs` is wired:

```yaml
[_obj_, {_addr_: flax.nnx.Linear}, {_call_: {in_features: 8, out_features: 4, rngs: "eval: rngs", dtype: "eval: dtype", param_dtype: "eval: param_dtype"}}]
```

```python
model = Model(rngs=nnx.Rngs(0), dtype=jnp.bfloat16)  # every layer the template wired, CycleGAN included
```

`dtype` defaults to `None`, which leaves each layer on its own compute type, and `param_dtype` to
`jax.numpy.float32`, which is the `flax.nnx` default — a model that names neither is the model this
builder emitted before the pair existed. A layer the template does not wire keeps its own defaults,
and a concrete value written on a layer — directly, or through the Jinja parameters of a `LAYER`
entry (`UserLayer.PARAM`) — is that layer's and wins: `Model(dtype=...)` will not move it. The
shipped image templates below only bake one when their `dtype` parameter is set, and otherwise wire
`"eval: dtype"`/`"eval: param_dtype"`, so a model built at their default takes the constructor's
value everywhere.

The builder never imports a layer address to decide any of this: `scm flax create model` only emits
code, so it runs where the addressed framework is not installed and never executes a `_file_`
module at build time. The price is that the template says which layers follow the pair — a layer
whose `dtype` means something else (the mask builders' `dtype` is the element type of the mask they
return) or that defaults differently (`flax.nnx.SimpleCell` computes in float32) is simply not wired.
Every parameterized layer in `cfg/flax/models/` is.

The template's own `dtype` parameter is the other half, and it is build time rather than construction time:
[`cfg/flax/models/VisionTransformer.yaml`](cfg/flax/models/VisionTransformer.yaml) parameterizes the
first of the pair as a `SHARED` template parameter, defaulting to `null`:

```bash
scm flax create model cfg/flax/models/VisionTransformer.yaml -p 'base: {dtype: bfloat16}' -o model.py
```

The override names the selected size group, not `SHARED`: a command-line `SHARED` is merged onto the
default group and reaches a size group only when the same invocation names that group too, so
`-p 'SHARED: {dtype: bfloat16}'` on its own renders the unchanged float32 module.

That threads `dtype` onto every parameterized layer — `Conv`, `Embed`, `LayerNorm`, `Linear` — and
leaves `param_dtype` at float32, so the weights, the gradients and the optax moments stay fp32 while
the matmuls and the normalizations run in bf16. It is *mixed* precision, the Flax spelling of the
torch `MIXED_PRECISION_TYPE: bfloat16` autocast over fp32 master weights, which is what makes the two
backends' bf16 runs comparable; pure bf16 storage would be a `param_dtype` too and is deliberately
not offered. Left unset the template emits byte-identical code to a build that never mentions it.

`dtype: float16` is the same threading, and it is the one case the model knob is not enough for: a
float16 backward underflows without a loss scale, and that one lives on the learner, as its
`MIXED_PRECISION` field. The two together are the Flax spelling of the torch
`MIXED_PRECISION_TYPE: float16` plus `GradScaler` pair.

**Precision (torch and Keras)** — the two learners the flax one is compared against,
[`cfg/torch/learners/ImageClassifier.yaml`](cfg/torch/learners/ImageClassifier.yaml) and
[`cfg/keras/learners/ImageClassifier.yaml`](cfg/keras/learners/ImageClassifier.yaml), parameterize
their precision as a single `mixed_precision_type`, because `MIXED_PRECISION` and
`MIXED_PRECISION_TYPE` cannot be set independently without building a refusal: the torch pair rejects
a scaler under bfloat16, and the Keras pair rejects either field alone. `null` is a float32 run,
`"bfloat16"` is unscaled autocast (the default on both), and `"float16"` adds the `GradScaler` there
and the `LossScaleOptimizer` here.

```bash
scm torch create learner cfg/torch/learners/ImageClassifier.yaml -p 'SHARED: {mixed_precision_type: null}' -o learner.py
```


## API Reference: `base_trainer.py`

[`src/structcast_model/base_trainer.py`](src/structcast_model/base_trainer.py) provides the framework-agnostic training loop, state management, and the protocol-routed callback system. Concrete trainers such as `TorchTrainer` build on top of these abstractions.

### Utility functions

**`get_dataset(dataset)`** — Resolves a `DatasetLike` or a zero-argument callable into an actual iterable. This allows lazy dataset construction.

**`get_dataset_size(dataset)`** — Returns the number of batches. Uses `__len__` when available, otherwise iterates to count.

### Protocols

**`Learner`** — The object that owns the models, the training counters, and defines how they learn. Members:

- `models` (property) — `dict[str, ModelT]` of the models to train, where `ModelT` is the model type the trainer is specialized to (`torch.nn.Module` for `TorchTrainer`); the trainer exposes them to every event as `info.models`.
- `optimizer_models` (property) — `dict[str, list[str]]` naming the models each optimizer updates (optimizer name -> model names); checkpointing uses it to pair sharded optimizer state with its modules, and an empty mapping means the pairing is not declared.
- `flow_functions` (property) — `dict[str, Any]` of the named flow callables a strategy or trainer may compile or rebind (attribute name -> callable); a caller that compiles or replicates one rebinds the attribute the key names, leaving the public steps eager. Empty when the learner has no separable flows.
- `steps` (property) — the number of completed training Steps (batch iterations), counted by the learner.
- `updates` (property) — the number of completed Updates (optimizer applies); it lags `steps` while gradients accumulate.
- `has_updated` (property) — whether the just-finished step landed an Update. The training loop runs the step and then reads this flag, so every count is a retrospective "completed" count ([`docs/adr/0018`](docs/adr/0018-the-learner-owns-the-training-counters.md)). One contract follows: during `on_training_step_begin` for step N, `info.step` reads N-1.
- `restore_counters(steps, updates)` — seeds the counters after a checkpoint restore. The resume paths call it with the counts from checkpoint meta, so the counters survive a resume.
- `training_step(**inputs) -> dict[str, Any]` — runs one training batch and returns its criteria.
- `inference_step(**inputs) -> dict[str, Any]` — runs one validation batch and returns its criteria.

One caveat for hand-written learners: under the tensorflow `MirroredStrategy` path the strategy replicates the learner's inner flow functions, not its public steps, so that `training_step` stays eager and its host-side counter bookkeeping keeps running in Python. `flow_functions` is what it replicates, which is why the member is part of the protocol rather than a generated-learner extra: a learner reaching that path with an empty mapping is an error, not a fallback to wrapping the public step.

Three required members are also read elsewhere in the toolkit: `optimizers` (a mapping, additionally scanned for event protocols by the trainer), `optimizer_models` (read whenever checkpointing saves or restores optimizer state, as described above), and `learning_rates` (shown by `ProgressBar` / `Printer` and logged by the loggers). Optional members: `grad_scalers` and `param_group_names` (saved and logged by the CLI), and `weight_decays` (per-group decay metrics merged into the logged epoch metrics; generated learners flatten it from `create_opt`'s parameter groups via `get_decays`).

**`DataProvider`** — Supplies the datasets of a whole run and their step counts: a `training_dataset` property, a `validation_dataset` property that may be `None` to skip validation, and `steps_per_epoch` / `validation_steps` properties (`validation_steps` is `0` without a validation dataset). Each dataset may be a dataset or a zero-argument callable returning one, and the dataset properties must return the same object on every read: the trainer reads them for the event-protocol scan and again in `fit()`. Both datasets are scanned against every event protocol, so a validation dataset implementing training-phase hooks receives those events too — guard on the split inside the hook, as `TimmDataLoaderWrapper` does.

**`OnBest`** — Protocol for the participants of `BestCriterion.on_best`, mirroring how the trainer routes events: an object with an `on_best(info: BaseInfo, best: BestCriterion)` method.

### Event protocols

`EVENTS` lists the eleven lifecycle events, and `EVENT_PROTOCOLS` maps each event name to the `runtime_checkable` protocol an object must implement to receive it:

| Event                                              | Protocol                                        | Fired                                        |
| -------------------------------------------------- | ----------------------------------------------- | -------------------------------------------- |
| `on_update`                                        | `OnUpdate`                                      | after a step in which the learner updated     |
| `on_training_begin` / `on_training_end`            | `OnTrainingBegin` / `OnTrainingEnd`             | around the training pass of an epoch          |
| `on_training_step_begin` / `on_training_step_end`  | `OnTrainingStepBegin` / `OnTrainingStepEnd`     | around each training step                     |
| `on_validation_begin` / `on_validation_end`        | `OnValidationBegin` / `OnValidationEnd`         | around the validation pass                    |
| `on_validation_step_begin` / `on_validation_step_end` | `OnValidationStepBegin` / `OnValidationStepEnd` | around each validation step                |
| `on_epoch_begin` / `on_epoch_end`                  | `OnEpochBegin` / `OnEpochEnd`                   | around a whole epoch, validation included     |

Every handler has the signature `(info: BaseInfo) -> None`, where `info` is the trainer itself, so the models are read from `info.models`. An object joins an event by defining the matching method — there is no registration call and no global registry. Because the protocols are `runtime_checkable`, only the method name is checked, not its signature.

### State and callbacks

**`BaseInfo`** — Dataclass holding mutable training state:

- `step` (property) — completed training steps, a read-only view of the learner's `steps` (0 on a bare info)
- `update` (property) — completed optimizer updates, a read-only view of the learner's `updates` (0 on a bare info)
- `epoch` — current epoch number
- `history` — per-epoch log dictionaries
- `logs(epoch=None)` — returns the log dict for the current (or given) epoch
- `models` (property) — the models by name; empty on a bare info, delegated to the learner by `BaseTrainer`

**`SimpleDataProvider`** — Dataclass implementing `DataProvider` over an already-built training dataset and an optional validation dataset.

```python
provider = SimpleDataProvider(training_dataset=train_loader, validation_dataset=valid_loader)
```

**`ProgressBar`** — Callback showing training and validation progress on a `tqdm` bar (`tqdm` must be installed). Constructor (keyword-only): `ProgressBar(steps_per_epoch=..., validation_steps=0, training_criteria=(), validation_criteria=())`, where the two criteria sequences name the log keys shown next to the bar. It writes the criteria of each finished epoch above the bar.

**`Printer`** — Callback printing the criteria of each finished epoch, for environments without a terminal. Both callbacks prepend the learner's `learning_rates` when it reports them.

### Core classes

**`BaseTrainer`** — The main training loop driver, and itself the `BaseInfo` passed to every event.

Required fields: `learner` (`Learner`), `tracker` (callable returning `dict[str, float]`, called once per step with the criteria of that step), `data` (`DataProvider`).

Optional fields: `callbacks` (sequence of participants, default `()`), `training_prefix` (default `""`), `validation_prefix` (default `"val_"`).

On first use (the first dispatched event) the trainer scans, in this order, the learner, the values of the learner's `optimizers` mapping, the tracker, the data provider, its `training_dataset` and `validation_dataset`, and then the `callbacks` in the order given. Each object is routed into every event whose protocol it implements, and is never registered twice for the same event. Because the scan is deferred, callbacks appended to the given sequence after construction — the CLI builds its display callbacks from the constructed trainer's prefixes — still take part.

Key methods:

- `describe()` — returns `dict[event, list[str]]` of the registered display names, omitting empty events
- `train(dataset)` — runs one training pass, returns the final step logs
- `evaluate(dataset)` — runs one validation pass, returns the final step logs
- `fit(epochs, start_epoch=1, validation_frequency=1)` — runs the full loop over the data provider's datasets and returns the complete history dict
- `update_models(inputs)` — performs one training step, returning its `criteria`; whether the step landed an Update is read from `learner.has_updated` by `train()`, and gradient synchronization is gated inside the generated training step, not here
- `evaluate_models(inputs)` — performs one validation step, returning its `criteria`; `evaluate()` calls it once per batch, as `train()` calls `update_models`, so a subclass overrides it to change how a validation batch runs. The default is `learner.inference_step(**inputs)`
- `sync()` — optional synchronization hook, no-op by default (overridden in `TorchTrainer`)

```python
trainer = BaseTrainer(
    learner=my_learner,
    tracker=my_tracker,
    data=SimpleDataProvider(training_dataset=train_loader, validation_dataset=valid_loader),
    callbacks=[Printer()],
)
history = trainer.fit(epochs=10)
```

**`BestCriterion`** — Callback monitoring one criterion for its best value. It implements `on_epoch_end`, so passing it in `callbacks` is all that is needed.

```python
class SaveCheckpoint:
    def on_best(self, info: BaseInfo, best: BestCriterion) -> None: ...  # log or save by best.value / best.step


checkpoint = BestCriterion(target="val_acc1", mode="max", callbacks=[SaveCheckpoint()])
trainer = TorchTrainer(device="cuda", learner=learner, tracker=tracker, data=data, callbacks=[checkpoint])
```

Fields: `target` (str), `mode` (`"min"` or `"max"`, default `"min"`), `callbacks` (list of `OnBest` participants, notified after every epoch in which the target appeared, whether or not it improved; named `callbacks` so the field cannot shadow the protocol method in an isinstance check). Properties: `value` (the best value so far) and `step` (the step at which it was reached).

---

## API Reference: `trainer.py`

[`src/structcast_model/torch/trainer.py`](src/structcast_model/torch/trainer.py) contains the PyTorch-specific runtime layer. The `DistributedStrategy` implementations it saves states through live in [`src/structcast_model/torch/distributed.py`](src/structcast_model/torch/distributed.py) — `SingleDeviceStrategy`, `DistributedDataParallelStrategy`, `FullyShardedDataParallelStrategy` (FSDP2, `torch>=2.6`), `TensorParallelStrategy` (`torch>=2.4`), and `FullyShardedTensorParallelStrategy`, which combines the last two — together with `sync_gate(model, armed)`, the per-call gradient-synchronization gate the generated learners use.

The two tensor-parallel strategies take a `parallel_modules` plan: ordered `(glob over named_modules() paths, style)` pairs, the globs being `shard_modules`' (`*` and `?` never cross a `.`), the first pair matching a path winning. A style is one of `PARALLEL_STYLES` — `"column"` (`ColwiseParallel`), `"row"` (`RowwiseParallel`), `"sequence"` (`SequenceParallel`), `"column_heads"` (`ColwiseParallel(use_local_output=False)`, whose output stays a `DTensor` for an attention head reshape to see the sharded head count) — or any `ParallelStyle` instance, written as an object pattern inside the strategy pattern. A pattern matching no module in any model is refused as a typo, and a tied parameter landing in two matched modules is refused before anything is parallelized, exactly as `shard_modules` does. `TensorParallelStrategy` builds a one-dimensional mesh over every rank; `FullyShardedTensorParallelStrategy` builds a two-dimensional `(dp, tp)` one, applies the plan on the `tp` submesh first and `fully_shard` on the `dp` submesh after — torchtitan's order — and is what `tensor_parallel_size` sizes. `loss_parallel` is out of scope ([`docs/adr/0022`](docs/adr/0022-tensor-parallel-strategies-on-a-second-mesh-axis.md)). A plan converts only the modules it names, so the parameters of everything else — a patch embedding, a class token, the norms, the head — stay plain tensors in the same parameter group, and torch's multi-tensor optimizer path refuses to fuse a group holding both kinds (`aten._foreach_lerp_.Scalar got mixed torch.Tensor and DTensor`, on the first `optimizer.step()`). `scm torch train` therefore runs `split_mixed_param_groups(optimizer)` over every learner optimizer right after the learner is built and before any resume, splitting a mixed group into one subgroup per kind with the same hyperparameters and the same parameter order — arithmetically a no-op, since grouping decides only which updates are fused into one kernel call, but it does mean a tensor-parallel run reports more groups in `param_groups.yaml` and in the `<optimizer>_group<i>_weight_decay` metrics than the same learner does on one device. A group that is already uniform is left untouched, so every other run is unaffected.

Every strategy also reports `data_rank` and `data_world_size`, the run's coordinates on the *data* axis: the global rank and world size under DDP and FSDP2, `0` and `1` under `TensorParallelStrategy` (whose ranks split one model and must therefore consume the identical batch), and the `dp` coordinate and size under the combination. `scm torch train` derives its per-rank seed from `data_rank` rather than the global rank (the process group's rank, which under a SLURM launch is the `SLURM_PROCID` the group was initialized with), and publishes both values as the `DATA_RANK` and `DATA_WORLD_SIZE` environment variables — a dataset is an independently instantiated object pattern the CLI hands nothing to, so a rank-aware loader reads them there. **A loader that shards on the global rank (a bare `torch.utils.data.distributed.DistributedSampler`, whose defaults are the process group's rank and size) is wrong under tensor parallelism**: pass `num_replicas=int(os.environ["DATA_WORLD_SIZE"])` and `rank=int(os.environ["DATA_RANK"])` instead. `sync_gate` needs nothing added for either strategy: a parallelized module is a plain `nn.Module` and DTensor emits each layer's collective inside the operation itself, so there is no deferred bucket to arm, while the combination still ends up with `fully_shard` on the model root, whose reduce-scatter — over the data axis alone — the gate arms as before.

Both multi-rank strategies convert every `BatchNorm` layer to `SyncBatchNorm` inside `wrap()`, before DDP construction or FSDP2 sharding; `SingleDeviceStrategy` never converts, and the conversion is skipped on CPU devices, where `SyncBatchNorm`'s training forward rejects the input. It runs through timm's `convert_sync_batchnorm`, so a fused `BatchNormAct2d` becomes a `SyncBatchNormAct` — a `torch.nn.SyncBatchNorm` subclass — keeping the activation that a plain replacement would drop. The conversion is idempotent — a layer that already is a `torch.nn.SyncBatchNorm` is left untouched, `process_group` included — so pre-converted models keep working; calling `torch.nn.SyncBatchNorm.convert_sync_batchnorm(model)` in the model definition is no longer needed. Bind `sync_batchnorm: false` on the strategy pattern to opt out — there is no CLI flag. Limitations: a non-timm third-party `_BatchNorm` subclass is flattened to a plain `SyncBatchNorm` (opt out and convert it yourself), `torch.compile` graph-breaks on `SyncBatchNorm`, and every replaced layer is a new object, so hooks registered on it are dropped — as is an in-place `--compile` of a model root or `shard_modules` match that is itself a `BatchNorm` layer.

### Utility functions

**`create_torch_inputs(shape, *, batch_size=1)`** — Creates dummy tensors from a tensor specification, or from a dict or list nesting more of them, using each specification's dtype and initializer. Used for model initialization and FLOPs inspection.

**`get_torch_device(device=None)`** — Returns the runtime device. Selects `cuda` when available and requested, otherwise falls back to `cpu`. `get_torch_device_type(device=None)` strips the rank suffix.

**`resolve_input_shapes(model, shapes=None)`** — Returns the input shapes to initialize with: explicit *shapes* win, otherwise the model's own `INPUT_SHAPES` attribute (or the merged attributes of a model mapping), otherwise `None`.

**`initial_model(model, shapes=None)`** — Walks a module or nested module structure, builds dummy inputs from the resolved shapes, and runs one forward pass to materialize lazy layers. Returns `(inputs, outputs)`; when no shapes are available, `inputs` is `None` and no forward pass is run.

**`autocast_inputs(inputs, device_type)`** — Returns the autocast context matching the element type of the dummy inputs, or a null context when they contain no low-precision floating point tensor.

**`initial_distributed_env(device=None, dist_backend=None, dist_url=None, *, return_dict=True)`** — Initializes the distributed environment and reports the resolved device, ranks, world size, and whether the run is distributed.

### Tracking and orchestration

**`TorchTracker`** — Wraps a `CriteriaTracker`, averaging the criteria of the current pass and returning float-valued logs. It implements `on_training_begin` and `on_validation_begin`, which reset the averages, so training and validation values never mix. In a distributed run it reduces each value across ranks with `all_reduce`.

```python
tracker = TorchTracker.from_criteria(["ce_loss", "acc1", "acc5"])
logs = tracker(ce_loss=loss_tensor, acc1=acc1_tensor, acc5=acc5_tensor)
```

**`TorchTrainer`** — Extends `BaseTrainer` with a `device` field and CUDA synchronization. It adds no gradient-synchronization context: generated learners gate synchronization per model call with `sync_gate`, so the trainer runs the step as-is.

```python
data = SimpleDataProvider(training_dataset=train_loader, validation_dataset=valid_loader)
trainer = TorchTrainer(
    device="cuda",
    learner=learner,
    tracker=tracker,
    data=data,
    callbacks=[
        ProgressBar(steps_per_epoch=data.steps_per_epoch, validation_steps=data.validation_steps),
        TorchBestCriterion(target="val_acc1", mode="max"),
    ],
)
history = trainer.fit(epochs=5)
```

**`TorchBestCriterion`** — `BestCriterion` specialized to `torch.nn.Module` models. `TorchBestCriterion.from_criteria(higher_criteria, lower_criteria, save_criteria, logger, strategy)` builds one monitor per criterion — `"max"` mode for the higher list, `"min"` for the lower — each logging its best value through *logger* and, for criteria named in *save_criteria*, saving the model states that reached it, produced through *strategy*. *logger* is a `NullLogger` on the ranks that write nothing, while the state dicts are still produced on every rank; the CLI appends the returned monitors to its callbacks.

**`TrainingStateSaver`** — Callback saving the full training state of each finished epoch through a logger, so a run can be resumed from it with `--resume`: the model and optimizer state dicts produced by the strategy through `torch.distributed.checkpoint.state_dict` (wrapper-free keys for raw, compiled, DDP, and FSDP2 models alike), the learner's gradient scaler state dicts, and the epoch/step/update counters, written as the `training_state` artifact. Producing the states is a collective that runs on every rank; only the ranks holding a logger write them.

```python
saver = TrainingStateSaver(logger=logger, strategy=strategy)
trainer = TorchTrainer(device="cuda", learner=learner, tracker=tracker, data=data, callbacks=[logger, saver])
```

**`restore_training_state(*, resume, strategy, models, learner, start_epoch, logger, is_main=True)`** — The counterpart of `TrainingStateSaver`: fetches the state through *logger*, loads it into the live models, optimizers and gradient scalers through *strategy*, seeds the learner's counters from the saved ones, and returns the epoch to continue at — the saved one plus one, which overrides *start_epoch* with a logged message ([`docs/adr/0005`](docs/adr/0005-checkpoints-through-dcp-state-dict-and-epoch-boundary-resume.md)). The logger owns the reference format and only rank 0 holds a real one: the `NullLogger` ranks fetch nothing and take the state from the strategy's broadcast.

The models and the learner of a CLI run are assembled inline by `scm torch train`, not by a factory class: the models are instantiated on the training device, initialized with dummy inputs, given their initializers on the main rank, broadcast via `sync_initial_weights`, compiled and wrapped by the strategy, and handed to the learner by name.

---

## API Reference: `optimizers.py`

**`create_opt(params, *, opt, layer_decay=None, layer_group_regexes=None, weight_decay=0.0, weight_decay_regexes=None, no_weight_decay_regexes=None, **kwargs)`** — Creates an optimizer over regex-grouped named parameters. Grouping runs first and is engine-agnostic; the engine is then chosen from *opt* across three paths: a callable is instantiated directly, an explicit `torch.optim.X` (or `torch.X`) name instantiates that class natively, and every bare name goes to `timm.optim.create_optimizer_v2` with timm's defaults. Layer decay emits an `lr_scale` per group: the callable and native engines bake it into the learning rate immediately, while the timm engine keeps it for its schedulers.

**`get_decays(optimizers)`** — Flattens the per-group `weight_decay` and `lr_scale` of every optimizer in the mapping into loggable metrics, keyed `{optimizer}_group{index}_weight_decay` / `{optimizer}_group{index}_lr_scale`. Generated learners expose the result as `weight_decays`, which the loggers merge into the epoch metrics.

**`set_lr_scale(optimizer, delete_lr_scale=False)`** — Bakes the `lr_scale` of every parameter group into its learning rate; groups without the key are untouched. Pass `delete_lr_scale=True` to drop the key so a later call cannot apply the same scale twice.

### Loggers

**`Logger`** (`structcast_model.loggers.base`) — The runtime-checkable protocol both backends implement: `log_params`, `log_dict`, `log_artifact`, `log_metric`, `log_metrics`, `log_state_dict`, `on_epoch_end`, and the `__enter__` / `__exit__` pair that owns the run.

**`MLflowLogger`** (`structcast_model.loggers.mlflow`) and **`WandbLogger`** (`structcast_model.loggers.wandb`) — Record a run to MLflow or to Weights & Biases through that protocol. Each is a context manager owning the run: entering it starts the run, leaving it ends the run. Both also implement `on_epoch_end`, which logs the criteria of the finished epoch together with the learner's learning rates and its optional `weight_decays` — so passing a logger in `callbacks` is enough to get per-epoch metrics, including weight/layer-decay dynamics.

```python
from structcast_model.loggers.mlflow import MLflowLogger

with MLflowLogger(experiment="my-experiment") as logger:
    trainer = TorchTrainer(device="cuda", learner=learner, tracker=tracker, data=data, callbacks=[logger])
    logger.log_params({"epochs": 5})
    trainer.fit(epochs=5)
```

`MLflowLogger` needs the `mlflow` extra, `WandbLogger` the `wandb` extra; each module imports its backend at import time and raises a descriptive `ImportError` from the constructor when it is missing.

### State backends

**`StateBackend`** (`structcast_model.loggers.state_backends`) — The protocol deciding what a saved training state looks like on disk: a `suffix`, `save(states, directory, name)` returning the written path, and `load(path)`. Both loggers take one as a `state_backend` field, defaulting to `TorchStateBackend`; `scm flax train` passes a `FlaxStateBackend` instead. A backend returns state in host memory only — numpy arrays or CPU tensors, never device-resident state — because placing it is the distributed strategy's job, which is what keeps a checkpoint independent of the topology that wrote it ([`docs/adr/0015`](docs/adr/0015-logger-state-backends-and-single-file-archives.md)).

**`TorchStateBackend`** — One `torch.save` pickle, suffix `.pt`, the format every torch run has used. `load` reads it with `map_location="cpu"` and `weights_only=True`, because the reference is user input and an unpickled checkpoint executes code.

**`FlaxStateBackend`** — An [orbax](https://orbax.readthedocs.io/) composite checkpoint packed into one gzipped tar, suffix `.tar.gz`, because orbax writes a directory while every transport around the loggers carries a file. Each top-level entry becomes one orbax item: array trees through the standard handler, JSON-serializable entries (`meta`, and `grad_scalers`, which a loss-scaled learner fills with plain numbers) as plain JSON. `load` extracts with the stdlib `filter="data"` guard — and refuses outright on an interpreter older than Python 3.11.4, which has no extraction filters — then restores without naming a target or a sharding, so a state saved on four devices comes back on any topology.

`MLflowLogger.log_state_dict` writes the artifact as `<name><suffix>`, a single file, where `mlflow.pytorch.log_state_dict` used to write a directory. `fetch_training_state` still reads that older layout: a downloaded artifact directory is searched for the active backend's suffix first, then for a legacy `*.pth`, which is read as a torch pickle whatever the logger's backend is.

### timm integrations

These are example code in [`examples/torch/data.py`](examples/torch/data.py), not package API: the CLI knows nothing about timm and loads them from a configuration by file path (`_addr_` plus `_file_`), the same way the optimizer compositions are loaded.

**`TimmDatasetWrapper`** — Holds validated dataset configuration and lazily calls `timm.data.create_dataset(...)`.

**`TimmDataLoaderWrapper`** — Builds a timm dataloader with support for:

- Prefetching
- Channels-last memory format conversion
- Mixup and cutmix data augmentation
- Train/validation-specific augmentation settings
- Distributed device initialization
- Optional `FlexSpec` output remapping

It implements `on_epoch_begin` and `on_training_begin`, which forward the new epoch to its dataset or `DistributedSampler` (`set_epoch`) and turn mixup off once `mixup_off_epoch` is reached. The trainer scans the provider datasets for event protocols — on every rank — so these hooks run without any further wiring.

The dataset template at [`cfg/torch/others/default_timm.yaml`](cfg/torch/others/default_timm.yaml) formats into this wrapper.

**`TimmDataProvider`** — `DataProvider` over a `training` wrapper and an optional `validation` dataset. The trainer scans both datasets directly, and the wrapper hooks no-op on validation splits, so the provider forwards nothing. The CLI always composes a `SimpleDataProvider`; use this one when wiring a trainer programmatically.

```python
provider = TimmDataProvider(training=training_wrapper, validation=validation_wrapper)
```

---

## API Reference: `flax/optimizers.py`

[`src/structcast_model/flax/optimizers.py`](src/structcast_model/flax/optimizers.py) holds the optimizer helpers a Flax learner template and its generated class use. All three are re-exported from `structcast_model.flax`.

**`get_learning_rate(optimizer)`** — Returns the learning rate an `nnx.Optimizer`'s state currently reports, as a float32 scalar. Optax stores no rate of its own — a constant lives in the update closure, and a schedule leaves only its step count behind — so the rate is readable only when the transformation was built through [`optax.inject_hyperparams`](https://optax.readthedocs.io/en/latest/api/utilities.html#optax.inject_hyperparams), which is why `FlaxLearnerBuilder` wraps the factory carrying `learning_rate` in it ([`docs/adr/0013`](docs/adr/0013-flax-optimizers-are-dsl-built-nnx-optimizers.md)). The walk is a pure pytree traversal, so calling it inside a traced training step compiles to a reference to the state array rather than to a host read. The result is NaN when the chain injects no rate at all, or several of them, since neither case names a single rate to report.

**`unwrap_variables(tree)`** — Returns the pytree with every `flax.nnx.Variable` leaf replaced by the value it holds, so a state can be filtered or serialized by value. It is `nnx.as_pure` written out by hand: the supported flax floor, 0.12.6, still calls that function `nnx.pure`, and one walk here keeps a single code path across the whole supported range.

**`no_weight_decay_mask(*regexes)`** — Returns the mask callable `optax.adamw(mask=...)` and `optax.masked` consume: it maps a parameter tree to a same-structure tree of booleans, `False` where the leaf's dotted path (`"encoder.bias"`) matches any of the regexes. The match is a search, not an anchor, so a plain `"bias"` exempts every bias in the tree.

```python
no_weight_decay_mask(r"\.bias$")({"layer": {"kernel": 1.0, "bias": 2.0}})
# {'layer': {'bias': False, 'kernel': True}}
```

---

## API Reference: `flax/trainer.py`

[`src/structcast_model/flax/trainer.py`](src/structcast_model/flax/trainer.py) is the Flax runtime layer: the dummy-input helpers `scm flax time` uses, plus the tracker, the trainer, and the checkpointing callbacks of a `scm flax train` run. The strategy those callbacks produce their states through is [`FlaxDistributedStrategy`](#api-reference-flaxdistributedpy).

**`create_jax_inputs(shape, *, batch_size=1)`** — Creates dummy JAX arrays from a tensor specification, or from a dict or list nesting more of them, using each specification's dtype and initializer. A floating point specification defaults to a uniform random initializer, an integer one to `jax.numpy.zeros`.

**`get_jax_devices()`** and **`get_jax_device(device=None)`** (in [`flax/utils.py`](src/structcast_model/flax/utils.py)) — The available devices as an ordered `{"cpu:0": Device}` mapping, and one looked up by that name; `None` returns the first. An unknown name raises with the available ones listed.

**`resolve_input_shapes(model, shapes=None)`** — The shared helper from `structcast_model.utils.base`, re-exported here: explicit *shapes* win, otherwise the model's own `INPUT_SHAPES` attribute (merged across a model mapping), otherwise `None`.

**`ShardedDataset(dataset, strategy)`** — Frozen dataclass wrapping a dataset -- an iterable of batches, or a callable returning one -- so that every batch it yields is placed across *strategy*'s mesh as it is read; `len()` counts an epoch through the wrapped dataset and places nothing. The wrapped dataset's event methods are copied onto the instance in `__post_init__` rather than forwarded from `__getattr__`, because the trainer picks an event's participants with `isinstance` against a runtime-checkable protocol, and that check looks attributes up statically. `scm flax train` builds one per split and hands both to its data provider.

**`FlaxTracker`** — Running mean of the criteria of one training or validation split. It sums on device as plain JAX arrays and returns Python floats — the contract `BaseTrainer.tracker`, the epoch history, the `BestCriterion` comparison, and `log_metric` all consume — reading the host once per step with a single `jax.device_get`. It implements `on_training_begin` and `on_validation_begin`, which reset the sums, so training and validation values never mix. Unlike `TorchTracker` there is no all-reduce: this project runs JAX in one process, and GSPMD under `nnx.jit` makes a criterion computed from a sharded batch already the global value.

```python
tracker = FlaxTracker.from_criteria(["ce_loss", "acc1"])
logs = tracker(ce_loss=loss, acc1=acc1)
```

**`FlaxTrainer`** — `BaseTrainer` specialized to `nnx.Module` models, with nothing added: `sync()` stays the inherited no-op, because `FlaxTracker.logs` already waits for each step's program, and the devices a run uses are the strategy's mesh rather than a trainer field.

**`FlaxBestCriterion`** — `BestCriterion` specialized to `nnx.Module` models, the twin of `TorchBestCriterion`, duplicated rather than shared because importing either module imports its framework. `FlaxBestCriterion.from_criteria(higher_criteria, lower_criteria, save_criteria, logger, strategy)` builds one monitor per criterion — `"max"` mode for the higher list, `"min"` for the lower — each logging its best value through *logger* and, for criteria named in *save_criteria*, saving the model states that reached it as a `best_<criterion>` artifact produced through *strategy*.

**`FlaxTrainingStateSaver`** — Callback saving the training state of each finished epoch through a logger as the `training_state` artifact, so a run can be resumed from it with `--resume`: the model and optimizer states the strategy produces, a `grad_scalers` slot carrying the current scale and the run of finite steps behind it for each `DynamicScale` a `MIXED_PRECISION` learner declared — empty without one, so both frameworks resume from the same payload shape — and a `meta` mapping of the epoch, step, and update counters plus whatever `extra_meta` the caller adds — the CLI adds the seed, a configuration hash, and the optimizer hashes.

```python
saver = FlaxTrainingStateSaver(logger=logger, strategy=strategy, extra_meta={"seed": 42})
trainer = FlaxTrainer(learner=learner, tracker=tracker, data=data, callbacks=[logger, saver])
```

**`restore_training_state(*, resume, strategy, models, learner, start_epoch, logger, optimizer_hashes=None, config_hash=None, is_main=True)`** — Fetches the state through *logger*, loads it into the live models and optimizers through *strategy*, rebinds each `DynamicScale` a `MIXED_PRECISION` learner declared to the carry the state holds for it, and returns the epoch to continue at: the saved one plus one, which overrides *start_epoch* with a logged message ([`docs/adr/0005`](docs/adr/0005-checkpoints-through-dcp-state-dict-and-epoch-boundary-resume.md)). Optax rebuilds its transformation from configuration and the restore cannot see it, so a changed optimizer or a changed configuration warns rather than refuses — extending a schedule or lowering the rate of a fine-tune is legitimate.

---

## API Reference: `flax/distributed.py`

[`src/structcast_model/flax/distributed.py`](src/structcast_model/flax/distributed.py) holds the single strategy class a Flax run trains through. JAX expresses single-device, data-parallel, and fully-sharded execution with the same mechanism — a device mesh plus a `PartitionSpec` per array — so there is one class here instead of the three torch has, and what distinguishes the modes is a preset naming the mesh to build and the rules deciding each parameter's spec ([`docs/adr/0014`](docs/adr/0014-flax-strategies-are-spec-presets-on-an-explicit-mesh.md)).

**`FlaxDistributedStrategy`** — Satisfies the torch `DistributedStrategy` protocol structurally, so the trainer and the checkpointing callbacks treat both backends alike. Constructing it activates its mesh process-wide (`jax.set_mesh` takes effect at `__init__`), which is what makes models built afterwards land on it — so `scm flax train` builds it before anything else.

Fields: `preset` (`"single"`, `"dp"`, `"fsdp"`, `"tp"`, or `"fsdp_tp"`, default `"single"`), `device` (the device the `single` preset runs on, e.g. `"cpu:0"`; the first available one by default), `devices` (how many devices the multi-device presets span; every available one by default), `model_devices` (how many of them the model axis spans under the `tp` presets; every device under `tp`, required under `fsdp_tp`), `data_axis_mode` and `model_axis_mode` (`"auto"` or `"explicit"` each, see below), `rules` (ordered `(parameter-path regex, tactic)` pairs replacing the preset's table), and `min_size` (parameters smaller than this many bytes stay replicated, default 1 MiB — the `fsdp` tactic's cutoff alone, since a `column`/`row` rule names one half of a plan whose other half is named too).

Members:

- `mesh` (property) — the activated mesh, for placing a batch or reading its size
- `wrap(models)` — places every parameter on the sharding its first matching rule asks for and returns the same models. Nothing is wrapped: sharding is a property of the arrays, so the module objects and the step closures capturing them survive, and an optimizer built afterwards inherits the shardings for its own state
- `sync_initial_weights(models)` — a no-op: this project runs JAX in one process, so that process initializes every device
- `compile(module, compile_kw)` — `nnx.jit(module, **compile_kw)`, or *module* unchanged when *compile_kw* is `None`; the caller owns which arguments are static and which are donated. `scm flax train` compiles the learner's steps through this seam when `--compile` asks for it, which is off unless given, exactly as in `scm torch train`
- `shard_batch(batch)` — splits a batch across the mesh along its leading dimension and commits it to the devices, raising when an entry has no leading dimension or one the mesh size does not divide
- `state_dict(models, optimizers=None, optimizer_models=None)` and `load_state_dict(models, optimizers, optimizer_models, state)` — the full state (parameters, batch statistics, and RNG state) to and from host memory, keyed by model and by optimizer name. A typed RNG key travels as its raw key data and is rewrapped on the way back, and a restored leaf takes the dtype and the sharding of the live array it replaces — which is what makes a state saved on four devices load onto one. *optimizer_models* is accepted for protocol compatibility and unused: nnx optimizer state is already keyed by parameter path

Module constants: `AXIS` (`"data"`, the mesh axis every preset builds), `MODEL_AXIS` (`"model"`, the second one the `tp` presets add), `TP_PRESETS` (the presets that build it), `TACTICS` (`"replicate"`, `"fsdp"`, `"column"`, and `"row"`), and `PRESET_RULES` (each preset's ordered rule table). The `fsdp` tactic only ever splits a parameter's leading dimension — sharding any other one puts the parameter's own axis on the axis the batch is already split along — and falls back to replication for a parameter with fewer than two dimensions, one below `min_size`, or one whose leading dimension the **data axis** size does not divide — the data axis and not the mesh, since on the two-dimensional `fsdp_tp` mesh the mesh is wider and dividing by it would leave replicated exactly the parameters the data axis alone would have sharded.

Tensor parallelism ([`docs/adr/0022`](docs/adr/0022-tensor-parallel-strategies-on-a-second-mesh-axis.md)) is the `tp` and `fsdp_tp` presets, whose mesh is `(data, model)`. `column` splits a parameter by its last dimension — a one-dimensional bias with it, since a column-parallel bias belongs to the output dimension — while `row` splits by the first one **and pins a one-dimensional bias to `P()`**: a bias split along the model axis, or added once per shard, is counted as many times as that axis is wide by the reduction a row-parallel layer ends in, which is the one tensor-parallel mistake that reports a plausible loss instead of an error, so it lives in the tactic where a rule table cannot reach it. Both fall back to replication for a dimension the model axis does not divide. Precedence is the table's own order, first match wins, as everywhere: under `fsdp_tp` the tensor-parallel rules come before the catch-all `fsdp` one, and each parameter is sharded on one axis or the other. Under these two presets alone, a parameter **no** rule matched keeps the sharding it was constructed with, so a model template's own `nnx.with_partitioning` or `dot_general` annotations survive a strategy that says nothing about them; `dp` and `fsdp` are unchanged and replicate whatever no rule shards. `shard_batch` divides by the data axis only and places `P("data")` on the two-dimensional mesh, because every device of one model-axis group runs the same items.

Each mesh axis takes the type its own field names, and both default to `AxisType.Auto`: `data_axis_mode` types the data axis every preset builds, `model_axis_mode` the model axis the `tp` presets add (and it is refused on the presets that build none, while `data_axis_mode` is accepted on all of them). The two are independent — jax meshes may mix axis types, and `(Auto data, Explicit model)` is what an annotated tensor-parallel template wants — with one exception: `nnx.with_partitioning` initializers refuse a mixed mesh (`Mesh must have all axes as Explicit or all axes as Auto`), so a template written from those sets both fields to `"explicit"`. Under the Auto data axis a model carrying no sharding annotation at all traces, and under an Auto model axis the compiler inserts a row-parallel layer's reduction itself, so a plain layer parallelizes with no model-template change. An Explicit data axis is the opt-in that gives that up: a typed axis demands an `out_sharding` wherever a replicated array meets a sharded one, and those points sit inside library code no template can annotate — `nnx.Embed`'s gather of a replicated table with data-sharded indices and the class-token `jnp.concatenate` both raise `ShardingTypeError` under one, which is why it is no longer the default (the H200 amendment to [`docs/adr/0022`](docs/adr/0022-tensor-parallel-strategies-on-a-second-mesh-axis.md)). Under `model_axis_mode: "explicit"`, `wrap()` verifies that every layer a `row` rule matched carries a `dot_general` hook of its own, raising with the layer path and the template line that fixes it. That hook is **`dot_general_out(*spec)`** (in [`flax/utils.py`](src/structcast_model/flax/utils.py), re-exported from `structcast_model.flax`) — a `jax.lax.dot_general` placing its result on `PartitionSpec(*spec)`, reached from a model template as `dot_general: "eval: dot_general_out(None, None)"`, whose batch entry becomes `'data'` when `data_axis_mode` is `"explicit"` too: an `out_sharding` may name Explicit axes only, so naming an Auto axis in it raises. It is a closure rather than a `functools.partial` because Flax passes `out_sharding=` explicitly on every call to the hook, silently overriding a keyword a partial bound.
