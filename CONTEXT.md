# StructCast Model

Configuration-driven toolkit for generating models and training workflows from YAML templates, with a
framework-agnostic training loop specialized for PyTorch, Keras, and Flax.

## Language

### Training loop

**Learner**:
The object that owns the models being trained and the training counters: how a training step runs, how an
inference step runs, and whether the just-finished step landed an Update.
_Avoid_: Backward, backward class, backward pass configuration

**Pairing**:
The Learner's declaration of which models each optimizer updates (`optimizer_models`). What allows a training
state to key optimizer state by parameter name rather than by position.
_Avoid_: optimizer mapping, optimizer-model map

**Trainer**:
Runs the training loop — epochs, steps, and validation — over a Learner, dispatching lifecycle events to callbacks.

**Step**:
One iteration over a single batch of inputs during training or validation.

**Update**:
One application of the Learner's optimizers. With gradient accumulation, several steps may pass between updates.

**Epoch**:
One full pass over the training dataset, optionally followed by validation.

**Event**:
A named moment in the training lifecycle at which callbacks run: update, training begin/end, training step
begin/end, validation begin/end, validation step begin/end, epoch begin/end.

**Callback**:
An object that reacts to one or more events. Which events it receives is determined by which event protocols it
implements.
_Avoid_: hook, listener

**Criterion**:
A named scalar produced by a training or inference step — a loss or a metric — tracked across steps.
(Plural: criteria.)

**Tracker**:
Averages per-step criteria into per-epoch metric values.
_Avoid_: logger

**Logger**:
Records a training run to an experiment-tracking service (MLflow, wandb): parameters, metrics, artifacts, and
model state. Also retrieves a saved training state to resume from — each logger accepts only references to its
own service, or a local path.
_Avoid_: tracker

**Best criterion**:
Monitors one criterion for its best value seen so far and notifies its on-best participants after every epoch
that produced the criterion.

**Distributed strategy**:
The replaceable unit that decides how models are distributed across devices — wrapped or partitioned,
gradient-synchronized, weight-initialized, compiled (where the compile units sit) — and turned into
checkpointable state. Exactly one strategy
is active per training run; single-device training uses a strategy too, not a special case.
_Avoid_: dist_fn, wrapper function, backend

**Strategy preset**:
A named sharding-rule table (`single`, `dp`, `fsdp`, `tp`, and combined forms such as `fsdp_tp`)
selecting how a distributed strategy partitions parameters, optimizer state, and batches across the
devices of one host.
_Avoid_: ZeRO stage, parallelism mode, sharding config

**Compile unit**:
What `--compile` hands to a framework's graph compiler: the timed forward call under `time`, and under
`train` the Learner's generated step functions — the flow functions on torch, where the models are compile
units too and the Distributed strategy decides the boundaries. Compiled only where `--compile` asks for it;
eager everywhere else.
_Avoid_: jit, graph mode, keras.Model.compile

**Keras backend**:
The engine — TensorFlow, JAX, or PyTorch — that Keras executes on, fixed for the whole process
before Keras first imports. Each training run names exactly one; it is not a Distributed strategy.
_Avoid_: backend (unqualified), framework (for the engine under Keras)

**Backend adapter**:
The single component owning everything Keras-backend-specific in a training run — gradient
computation, optimizer application, variable state handling, and step compilation — selected once
from the active Keras backend.
_Avoid_: backend branch, per-backend conditional

**State backend**:
The framework-specific component that stores weights and resume data in files or sharded directories.
A Logger transfers complete artifacts. A strategy provides the target layout for distributed restore.

**Training state**:
The weights and complementary data needed to resume at an epoch boundary, including optimizer and
scaler state, counters and the target, direction, value and step of every best criterion.
Torch resumes with a fresh gradient accumulation window. Saving alone preserves live gradients
across epochs. Only completed updates contribute gradients to the saved weights.

**Checkpoint strategy**:
The operations that run a shared filesystem or logger action once and synchronize participating
processes. The checkpoint lifecycle owns staging, publication and best records. Framework code
owns tensor serialization and restoration.

**Checkpoint manifest**:
The completion record for a saved epoch. It identifies weights and resume data and preserves the
source run and immutable location of each saved best. Multiple criteria can reference the same weights.

**Shadow model**:
A learner-declared exponential moving average (EMA). Torch and Flax expose independent inference
models. Keras uses optimizer averages during validation and retains live variables for training.

### Data

**Dataset**:
An iterable of input dictionaries consumed by training or validation steps, or a callable returning such an
iterable.

**DataProvider**:
Supplies the training dataset, the optional validation dataset, and their step counts (`steps_per_epoch`,
`validation_steps`) for a whole training run; given to a Trainer at construction, which scans the provider and its
datasets for event protocols. The dataset properties must return the same object on every read.
_Avoid_: DataModule, dataset wrapper

### Configuration

**Object pattern**:
A YAML/CLI expression describing how to instantiate an object (`_obj_` / `_addr_` / `_call_`).

**Optimizer segment**:
One `LEARNERS` entry of a learner template: a loss, the flow computing it, the trainable layers that
entry's optimizer owns, and that optimizer. A learner has one segment per optimizer, applied in order.
_Avoid_: optimizer block, learner behavior

