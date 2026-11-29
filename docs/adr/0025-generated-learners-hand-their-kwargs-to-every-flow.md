# Generated learners hand the batch entries no input declares to every flow function

A learner's `training_step` and `inference_step` have always taken `**kwargs`, and nothing read
them: a flow function received the declared `INPUTS` and nothing else, so an optional input — one a
model reads with `kwargs.get("name")` — had to be declared, which makes the learner require it on
every batch. Worse, `kwargs` was a name a flow could still *read*. The flow functions are closures
of `__init__(self, <models>, **kwargs)`, so a FLOW writing `eval: kwargs.get("scale", 1.0)` resolved
`kwargs` to the keywords the learner was **constructed** with and ignored the step's. Measured on
6.1.0, on all three frameworks: a learner built with `scale=100.0` multiplied its loss by 100, and a
step called with `scale=2.0` changed nothing.

Three changes, the same in torch, flax and keras:

1. The generated `__init__` takes `**__kwargs__`. No flow reads the construction keywords by
   accident: one reading `kwargs` finds the step's entries, or no such name at all.
2. Every flow function takes the step's entries as a trailing `**kwargs` — torch `_flow_<opt>` and
   `_flow_inference`, keras `_flow_<opt>` and `_flow_inference` (keyword-only, after the inputs). The
   flax training flows take them as a plain parameter named `kwargs` holding the dict, because
   `nnx.value_and_grad` cannot resolve the keywords of a call to a variadic parameter
   (`TypeError: keyword arguments could not be resolved to positions`, ADR-0019); inside the flow the
   name reads the same. The flax inference flow is the body of `_inference_step`, which already took
   `**kwargs`.
3. `training_step` and `inference_step` pass them on. `kwargs` stays a reserved name, for an input
   and for a value a FLOW stores: an input called that would be a duplicate parameter, and so would
   the flax parameter a later flow takes for a stored one.

**Forwarding to a model is the FLOW's to write.** A model call gets exactly the `INPUTS` its FLOW
lists, so an optional input is `INPUTS: {x: x, carry: 'eval: kwargs.get("carry")'}`. A first version
forwarded all of the entries to every model call on its own. It was dropped: the learner never sees
a model (the models are constructor arguments built from a separate template), so it could neither
filter by the names a model reads nor know the model accepts `**kwargs`; a hand-written model without
one would have started failing on any extra batch entry; and on keras it could not work at all, the
models the CLI builds being `keras.Model(inputs, outputs)` graphs that take their declared inputs and
ignore an extra keyword (measured: no change in the output). Written in the FLOW, the same forwarding
is visible in the template and changes nothing for a learner that does not use it.

**Keras hands each step only the entries its own flows read.** The steps of the other two already
passed every undeclared entry on to the compiled step; keras never did, and the adapters trace every
argument of its step (`jax.jit`, `tf.function`) and a mirrored strategy shards each of them like the
batch. Forwarding everything made a string entry no flow reads crash a jax-compiled step that ran on
6.1.0 (measured), and a scalar or `None` one would be refused by the shard. The keras builder therefore
collects the names a flow reads as `kwargs.get("name")`, `kwargs["name"]`, `"name" in kwargs` or
`"name" not in kwargs`, once for the training segments and once for the inference flow, and has each
step hand over exactly its own: an entry only evaluation reads is not the training step's to trace. A
learner whose flows read none keeps the call it had, byte for byte, and any other use of `kwargs`
(`dict(kwargs)`, a computed name) is a `SpecError`, since it could need every entry. Where the step is
sharded, an entry a flow reads must be an array with a leading batch dimension (a mirrored strategy);
a single-device `jax.jit` traces a Python float without complaint. JAX under a `keras.distribution`
(the `dp`, `fsdp` and `tp` presets) wraps the public step and shards the whole batch before the filter
can run, as it did on 6.1.0, so there every entry must be such an array; moving the filter ahead of that wrapper would need the learner to publish the
names it reads, which this change does not add. On keras the entries serve the flows' own reads — a
loss weight, say — and not the model.

**Compilation depends on what the framework compiles.** A torch flow function is compiled by itself
(`torch.compile(fullgraph=True)`; measured on eager, aot_eager and inductor): one taking `**kwargs`
it never reads compiles to one graph whatever keys the step brings, and one reading an entry is guarded
on it — a distinct key set and `None` against a tensor each compile once, and a changed Python float
may recompile (once per value on the torch versions that specialize floats). A
flax step is compiled whole and handed every entry, so any change of key set retraces it, read or not
(measured with `nnx.jit`), a Python float is traced and costs nothing, and an entry that is not an
array is refused by `jax.jit`, as it already was. A single-device keras step, once `--compile` asks for it on jax or tensorflow, is compiled whole too but
sees only the entries its flows name, so only their key set and types retrace it; `tf.function`
retraces for each distinct Python value of any argument. The tests run each framework's compiled step
with the entry, without it, and set to `None` where the framework takes it; on keras they skip the
compiled variants on the torch backend, which builds no compiled step.
