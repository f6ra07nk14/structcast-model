# Tensor-parallel strategies on a second mesh axis

> **Amended by H200 validation: the flax data axis is Auto, not Explicit.** The Explicit data axis
> below rejects legitimate models. An Explicit axis demands an `out_sharding` at every point where a
> replicated array meets a sharded one, and those points sit inside code no model template can
> annotate — `nnx.Embed`'s `jnp.take` of a replicated table with data-sharded indices
> (`ShardingTypeError: Use .at[...].get(out_sharding=)`, `SmallLanguageModel`) and the class-token
> `jnp.concatenate` of `P(None, None, None)` onto `P("data", None, None)` (`All operands should have
> the same sharding`, `VisionTransformer`); two of the three flax templates would not trace under any
> preset, on one device as much as on eight, since axis typing is a type-system property and not a
> layout. So every mesh axis is now Auto by default, and typed sharding is opted into one axis at a
> time — `model_axis_mode: explicit` for the model axis, `data_axis_mode: explicit` for the data one
> — by the annotated templates that already required it. The explicit mode itself is unchanged; what
> it costs to make typing the default is what changed.

> **Amended 2026-12-23: clipping spans meshes, and `scm torch train` refuses a gradient scaler.** A plan converts only
> the modules it names, so a run holds plain gradients next to `DTensor` ones under
> `TensorParallelStrategy`, and `DTensor` gradients on two meshes under
> `FullyShardedTensorParallelStrategy`. torch refuses to clip or unscale the first mix in one call, and
> to take a total norm over the second. Clipping is supported: `clip_gradients` takes one norm per
> mesh, combines them into one total and scales every gradient by the same coefficient. Clipping each
> group by its own norm raises nothing and is wrong. A gradient scaler is refused before training
> instead, under both strategies: where torch does not raise, it shares an overflow only over the mesh
> of the first gradient, so ranks can disagree about skipping a step without an error
> (`pytorch/pytorch#209801`, tracked in #48). Supporting it would mean overriding the private
> `GradScaler._unscale_grads_`, and bfloat16 needs no scaler.

All three backends gain tensor parallelism behind their existing strategy surfaces, including the
two-dimensional data×model combinations, with the declaration living in the strategy pattern —
never in a model template, which must keep running unchanged under `single`/`dp`/`tp`.

- **torch** — a `TensorParallelStrategy` (1-D) and an FSDP2+TP combination on a 2-D
  `init_device_mesh`, the mesh construction lifted out of the FSDP2 class; TP applies first,
  `fully_shard` wraps the result on the data submesh (torchtitan's order). The plan is a
  `parallel_modules` table of house segment-globs to styles — a short vocabulary (`column`, `row`,
  `sequence`, `column_heads` for the `use_local_output=False` attention shape) with an
  object-pattern escape hatch for any `ParallelStyle` the vocabulary lacks. Globs compile through
  the existing `shard_modules` machinery: unmatched patterns error, the tied-parameter check runs.
  The protocol gains `data_rank`/`data_world_size` — the demonstrated defect ADR-0003 demands:
  ranks of one TP group must consume the identical batch and identical dropout seed, and both the
  dataset patterns and the CLI's `seed + rank` derivation previously only knew the global rank.
  `loss_parallel` is out of scope (cross-entropy-only, mean-reduction constraints).
- **flax** — `tp` and `fsdp_tp` presets add a `"model"` axis and the tactics `column` and `row`.
  The `row` tactic shards the kernel only and pins the bias to `P()` — the one silent-wrong-answer
  TP mistake (a sharded or per-shard-added bias is multiply-counted by the all-reduce) is encoded
  in the tactic, unreachable from a rule table. The data axis stays Explicit; the model axis
  defaults to `AxisType.Auto`, so plain layers row-parallelize with no model-template change. The
  drift argument that once justified Explicit-everywhere for accumulation did not survive
  re-verification: the zeros-inheritance hazard is fixed upstream (`shard_like`), the oscillation
  did not reproduce on the current stack, and a sharding flip costs at most one extra cache entry
  plus resharding, not perpetual retraces. A strategy option `model_axis_mode: explicit` restores
  typed shardings for templates that carry their own annotations — `dot_general:
  "eval: dot_general_out(...)"` (the shipped helper; `functools.partial` silently loses to flax's
  explicit `out_sharding=` pass-through) or `nnx.with_partitioning` initializers — and only in
  that mode does `wrap` verify every row-matched layer carries the hook, erroring with the exact
  YAML fix otherwise. Precedence under the tp presets: a rule match wins; an unmatched parameter
  keeps its construction sharding, so template annotations survive. `dp`/`fsdp` semantics are
  untouched.
- **keras** — `tp` on the JAX backend only, through `RuleModelParallel.get_variable_layout`
  learning non-leading axes on a 2-D mesh with the batch dimension named; the TensorFlow and torch
  backends get `REJECTED` rows naming the reason, because both would otherwise fail silently
  (ADR-0016's matrix exists for exactly this).

## Consequences

- Supersedes ADR-0014's "TP is out of scope" clause and narrows its "Explicit axis types
  everywhere": the model axis of the flax tp presets is Auto by default, by choice, with the
  explicit mode one option away. Amends ADR-0003's three-strategies enumeration and its protocol
  member list.
- CONTEXT.md's Strategy-preset glossary gains `tp` and the combined presets.
- H200 validation must include numerics parity (tp degree 2 and 4 against single-device loss
  curves), the (2,2) combination, and throughput — a TP mistake is a silent numeric one.
