# Training documentation history

Citations removed from user-facing material and implementation text. Locations refer to the source before removal.

## 2026-12-21 · ADR-0002

- `README.md:989` — Inline citation to ADR-0002.

## 2026-12-21 · ADR-0003

- `REFERENCE.md:196` — Inline citation to ADR-0003.
- `tests/keras/test_distributed.py:982` — That habit is exactly what `docs/adr/0003` puts the broadcast behind the strategy for: a run

## 2026-12-21 · ADR-0004

- `examples/README.md:346` — inside the traced region, where `torch.compile` wants it outside (`docs/adr/0004`). The signature is
- `examples/README.md:77` — `torch.compile` is applied to the flows, never to the step (`docs/adr/0004`), so `scm torch train
- `examples/flax/simple_training.py:204` — Unlike the torch side, where the flow inside the step is compiled (`docs/adr/0004`), a Flax
- `examples/torch/simple_training.py:164` — The flow functions are what `torch.compile` is applied to, never the step (ADR-0004): the
- `examples/torch/simple_training.py:211` — in the flow function instead, which is the unit the CLI compiles (ADR-0004, docs/adr/0018).
- `tests/torch/test_distributed.py:604` — """Compile units follow the shard boundaries: a root graph buries the per-block hooks (ADR-0004)."""

## 2026-12-21 · ADR-0005

- `REFERENCE.md:794` — Inline citation to ADR-0005.
- `REFERENCE.md:909` — Inline citation to ADR-0005.
- `tests/commands/test_cmd_keras.py:979` — through the strategy, and their writes land in the null logger. See `docs/adr/0005`.

## 2026-12-21 · ADR-0007

- `tests/test_mypy_protocol_canary.py:15` — See docs/adr/0007-mypy-tests-resolve-src-with-tripwires.md.

## 2026-12-21 · ADR-0008

- `tests/torch/test_distributed.py:241` — opaque ``KeyError: 'state.0.step'``. Both must become one explicit refusal (ADR-0008).
- `tests/torch/test_distributed.py:433` — beside DTensor parameters without an error (ADR-0008) — the worst of the silent outcomes, so the

## 2026-12-21 · ADR-0012

- `REFERENCE.md:313` — Inline citation to ADR-0012.

## 2026-12-21 · ADR-0013

- `REFERENCE.md:866` — Inline citation to ADR-0013.
- `examples/flax/simple_training.py:119` — # wraps a template's optimizer pattern in it for the same reason (`docs/adr/0013`).

## 2026-12-21 · ADR-0014

- `REFERENCE.md:915` — Inline citation to ADR-0014.
- `tests/flax/test_distributed.py:838` — ADR-0014 records for a mesh change rather than bitwise. The `(2, 2)` combination is the same
- `tests/torch/test_trainer_distributed.py:477` — # difference is what a tensor-parallel run is allowed to cost (ADR-0014's tolerance).

## 2026-12-21 · ADR-0015

- `REFERENCE.md:827` — Inline citation to ADR-0015.
- `tests/flax/test_training_state.py:327` — new one from the old step count: the loader says so rather than refusing, per `docs/adr/0015`.
- `tests/keras/test_training_state.py:294` — refusing, per `docs/adr/0015`.

## 2026-12-21 · ADR-0016

- `examples/README.md:451` — JAX refuses an unbuilt optimizer inside the step it threads, and above all inside a jitted one (`docs/adr/0016`).
- `tests/builders/test_keras_builder.py:375` — while looking like it had (`docs/adr/0016`).
- `tests/builders/test_keras_builder.py:511` — which makes distinct names the generator's job (`docs/adr/0016`).
- `tests/builders/test_keras_builder.py:707` — `CLIP` and `ACCUMULATE_GRADIENTS` are refused by the Keras learner schema (`docs/adr/0016`), so
- `tests/commands/test_cmd_keras.py:132` — This is the one command that takes no --backend and inherits the ambient one (`docs/adr/0016`),
- `tests/commands/test_cmd_keras.py:757` — The generated learner deliberately does not set it (`docs/adr/0016`): it receives models that
- `tests/keras/test_adapters.py:6` — rather than an exception is what `docs/adr/0016` rejected the alternatives for.
- `tests/keras/test_learner_runtime.py:245` — steps: 2 over an epoch of 4 steps, as the torch and flax learners report. ADR-0016 accepted the
- `tests/keras/test_learner_runtime.py:286` — silently and the guidance would send readers to a dead end (`docs/adr/0016`).
- `tests/keras/test_training_state.py:268` — backends (`docs/adr/0016`), so a state written on one must not quietly continue on another --

## 2026-12-21 · ADR-0017

- `README.md:320` — Inline citation to ADR-0017.
- `README.md:340` — Inline citation to ADR-0017.
- `README.md:348` — Inline citation to ADR-0017.
- `REFERENCE.md:378` — Inline citation to ADR-0017.
- `tests/builders/test_schema.py:334` — optimizer's `gradient_accumulation_steps` kwarg, flax via `optax.MultiSteps` (docs/adr/0017) --
- `tests/flax/test_cfg_templates.py:604` — mechanism, and ADR-0017 keeps the mechanism out of the chain when it is not asked for. Rendering
- `tests/flax/test_learner_runtime.py:492` — the window closes on the k-th call, as it does on torch (`docs/adr/0017`).
- `tests/keras/test_learner_runtime.py:269` — (`docs/adr/0017` -- a ValueError, since generated scripts import no builder errors).
- `tests/keras/test_learner_runtime.py:329` — the overflow -- `docs/adr/0017` accepted that misreport -- but the post-step counter read asks

## 2026-12-21 · ADR-0018

- `README.md:340` — Inline citation to ADR-0018.
- `README.md:348` — Inline citation to ADR-0018.
- `REFERENCE.md:378` — Inline citation to ADR-0018.
- `REFERENCE.md:641` — Inline citation to ADR-0018.
- `examples/README.md:71` — (`docs/adr/0018`): completed steps, completed optimizer applies, and whether the step that just
- `examples/flax/simple_training.py:179` — # The learner owns the training counters: the trainer only reads them (docs/adr/0018).
- `examples/keras/simple_training.py:166` — # The learner owns the training counters: the trainer only reads them (docs/adr/0018).
- `examples/torch/simple_training.py:140` — # The learner owns the training counters: the trainer only reads them (docs/adr/0018).
- `examples/torch/simple_training.py:211` — in the flow function instead, which is the unit the CLI compiles (ADR-0004, docs/adr/0018).
- `tests/commands/test_cmd_keras.py:321` — # written learner reads the optimizer's own counter back after each step (`docs/adr/0018`).
- `tests/commands/test_cmd_torch.py:850` — `docs/adr/0018` closes -- so the resumed run's own saved state must count on from the first
- `tests/commands/test_cmd_torch.py:929` — three steps late -- the saved-but-never-restored hole `docs/adr/0018` closes.
- `tests/fakes.py:15` — """A `Learner` owning nothing, whose counters advance the way `docs/adr/0018` has a learner move them.
- `tests/fakes.py:5` — `docs/adr/0018` -- so each test's fake is only the behaviour it asserts on.
- `tests/fakes.py:83` — (`docs/adr/0018`), so a test running a callback without a trainer drives them from here.
- `tests/flax/test_learner_runtime.py:489` — after each step (`docs/adr/0018`), so the event may only fire on the step the weights actually
- `tests/flax/test_training_state.py:240` — the first -- the saved-but-never-restored hole `docs/adr/0018` closes.
- `tests/keras/test_distributed.py:497` — host bookkeeping eager (`docs/adr/0018`): it wraps the inner flow, not the public step.
- `tests/keras/test_distributed.py:785` — counters of `docs/adr/0018` keep running in Python. Wrapping a public step instead traces that
- `tests/keras/test_learner_runtime.py:246` — divergence (4 there); counting from the optimizer's own counter removes it (`docs/adr/0018`).
- `tests/keras/test_learner_runtime.py:330` — after the answer exists (`docs/adr/0018`): `steps` still counts every batch, `updates` counts
- `tests/keras/test_training_state.py:200` — hole `docs/adr/0018` closes.
- `tests/keras/test_training_state.py:228` — resume path seeds `steps` and re-baselines the cached last read instead (`docs/adr/0018`). A

## 2026-12-21 · ADR-0019

- `examples/README.md:349` — `donate_argnames` straight off it (`docs/adr/0019`). A hand-written learner opts into donation by
- `examples/README.md:459` — `has_updated is False` truthfully, without a line of the learner changing (`docs/adr/0019`).
- `examples/flax/simple_training.py:102` — what lets the CLI compile and donate it (`docs/adr/0019`). Extra methods named after a lifecycle
- `tests/builders/test_flax_builder.py:776` — every step (`docs/adr/0019`). Both templates offer clipping and accumulation as independent
- `tests/flax/test_simple_training_example.py:69` — """The step signature is the donation contract a hand-written learner opts into (ADR-0019).
- `tests/keras/test_examples.py:763` — """`updates` is read back off the optimizer, not incremented next to it (`docs/adr/0019`).

## 2026-12-21 · ADR-0020

- `REFERENCE.md:156` — Inline citation to ADR-0020.
- `tests/builders/test_gradient_checkpointing.py:4` — against the keywords of that framework's mechanism (`docs/adr/0020`). What is asserted here is what

## 2026-12-21 · ADR-0021

- `README.md:597` — Inline citation to ADR-0021.
- `REFERENCE.md:406` — Inline citation to ADR-0021.
- `tests/builders/test_cfg_builders_advanced.py:508` — never trained, so it is put in eval mode once (`docs/adr/0021`).
- `tests/builders/test_flax_builder.py:1091` — an RNG key cannot be multiplied by a float at all (`docs/adr/0021`).
- `tests/flax/test_ema.py:1` — """Runtime tests for the `EMA` shadow models a Flax learner declares (`docs/adr/0021`).
- `tests/torch/test_ema.py:1` — """Runtime tests for the `EMA` shadow models a torch learner declares (`docs/adr/0021`).

## 2026-12-21 · ADR-0022

- `README.md:488` — Inline citation to ADR-0022.
- `README.md:878` — Inline citation to ADR-0022.
- `REFERENCE.md:739` — Inline citation to ADR-0022.
- `REFERENCE.md:932` — Inline citation to ADR-0022.
- `REFERENCE.md:934` — Inline citation to ADR-0022.
- `tests/commands/test_cmd_torch.py:834` — (`docs/adr/0022`). The seed derivation reads the same coordinate.
- `tests/flax/test_distributed.py:531` — code. That is the point of the flag, and the reason it is not the default (`docs/adr/0022`).
- `tests/torch/test_trainer_distributed.py:396` — """The batch every rank of a tensor-parallel group must see: one model, one batch (ADR-0022)."""

## 2026-12-21 · ADR-0023

- `REFERENCE.md:367` — Inline citation to ADR-0023.

## 2026-12-21 · ADR-0024

- `README.md:983` — Inline citation to ADR-0024.
- `src/structcast_model/commands/shared_args.py:112` — `docs/adr/0024` gives the flag a single meaning -- what the command runs, handed to the
- `src/structcast_model/torch/distributed.py:1185` — Named, not yet sharded: compile runs before wrap (ADR-0024), so this walks the plain modules
- `tests/commands/test_cmd_flax.py:671` — """The local "none" spelling of off was retired by ADR-0024, and must not come back silently.
- `tests/commands/test_main.py:44` — """`--compile` means one thing on all six commands (`docs/adr/0024`), so one factory declares all six.

## 2026-12-21 · ADR-0025

- `REFERENCE.md:328` — Inline citation to ADR-0025.

## Verification tracking

The following checks need authenticated remote runs or GPU hardware. The local MLflow file store
and W&B offline artifact manifest only exercise local publication.

- [ ] W&B remote. Publish and download complete checkpoints to a clean directory on one node.
- [ ] MLflow remote. Repeat against a remote artifact store and verify the manifest appears last.
- [ ] On each service, resume Torch DCP, Flax Orbax and Keras NPZ and Orbax. Compare the next
  update, counters and exported inference with uninterrupted training. Verify cross-run best
  references after a partial replacement and interrupted upload or download.
- [ ] Check GPU and NCCL random initialization, mixed precision, compiled execution, transfer
  costs and peak device and host memory, including Orbax restore.
