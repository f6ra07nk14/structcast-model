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

1. The generated `__init__` takes `**__kwargs__`. No flow can read the construction keywords by
   accident, and one reading `kwargs` can no longer close over them.
2. Every flow function takes the step's entries as a trailing `**kwargs` — torch `_flow_<opt>` and
   `_flow_inference`, keras `_flow_<opt>` and `_flow_inference` (keyword-only, after the inputs). The
   flax training flows take them as a plain parameter named `kwargs` holding the dict, because
   `nnx.value_and_grad` cannot resolve the keywords of a call to a variadic parameter
   (`TypeError: keyword arguments could not be resolved to positions`, ADR-0019); inside the flow the
   name reads the same. The flax inference flow is the body of `_inference_step`, which already took
   `**kwargs`.
3. `training_step` and `inference_step` pass them on. `kwargs` stays a reserved name: an input called
   that would be a duplicate parameter.

**Forwarding to a model is the FLOW's to write.** A model call gets exactly the `INPUTS` its FLOW
lists, so an optional input is `INPUTS: {x: x, carry: 'eval: kwargs.get("carry")'}`. A first version
forwarded all of the entries to every model call on its own. It was dropped: the learner never sees
a model (the models are constructor arguments built from a separate template), so it could neither
filter by the names a model reads nor know the model accepts `**kwargs`; a hand-written model without
one would have started failing on any extra batch entry; and on keras it could not work at all, the
models the CLI builds being `keras.Model(inputs, outputs)` graphs that take their declared inputs and
ignore an extra keyword (measured: no change in the output). Written in the FLOW, the same forwarding
is visible in the template and changes nothing for a learner that does not use it.

On keras the entries therefore serve the flows' own reads — a loss weight, say — and not the model.

**Compilation.** A flow function taking `**kwargs` it never reads compiles to one graph whatever keys
the step brings (measured with `torch.compile(fullgraph=True)`). One that reads an entry is guarded
on what it reads: a distinct key set, a `None` against a tensor, and a distinct Python float each
compile once more, so a value that changes every step should travel as a tensor. The tests run each
framework's compiled step with the entry, without it, and set to `None`.
