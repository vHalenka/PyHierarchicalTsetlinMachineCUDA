"""Train independent repetitions on one GPU using the existing stream dispatcher."""
from time import perf_counter

from . import tm


def add_run_arguments(parser, default_runs):
    def boolean(value):
        if value.lower() not in ("true", "false"):
            raise ValueError(value)
        return value.lower() == "true"

    parser.add_argument("--runs", default=default_runs, type=int)
    parser.add_argument("--concurr_runs", type=boolean, nargs="?", const=True, default=True,
                        metavar="True|False", help="Train independent runs concurrently when possible (default: True)")


def _room(cost):
    free, total = tm.cuda.mem_get_info()
    # Leave room for evaluation and one extra learner for transient allocations.
    reserve = max(total // 8, 512 << 20)
    return max(0, (free - reserve) // (2 * cost) - 1)


def _capacity(model, X, Y, free):
    if type(model) is not tm.TsetlinMachine or model.trainer is None:
        return 1, 0
    # Prepare the first real learner without launching a training step.
    model._fit_binary(X[:1], Y[:1], [])
    encoded = len(Y) * (model.number_of_literal_chunks + 1) * 4
    cost = max(0, free - tm.cuda.mem_get_info()[0]) + encoded + X.size * 4
    # Avoid a small excess over a power of two (e.g. 132 vs 128 streams)
    # when rounding down would leave at most 5% of device slots unused.
    limit = int(model.trainer.capacity)
    rounded = 1 << (limit.bit_length() - 1)
    return (rounded if rounded >= 0.95 * limit else limit), cost


def _fit(models, X, Y):
    """Return the number trained. Deferred learners have not started."""
    if len(models) == 1:
        models[0].fit(X, Y)
        return 1
    pending = []
    for model in models:
        if model.trainer is None:
            raise ValueError("All runs must use the same trainer configuration")
        try:
            model._fit_binary(X, Y, pending)
        except tm.cuda.MemoryError:
            if not pending:
                raise
            break
    if not pending:
        raise RuntimeError("No training jobs were queued")
    return tm._train_group(pending, allow_partial=True)


def fit_runs(factory, X, Y, runs, epochs=1, *, concurr_runs=True):
    """Yield (run, epoch, model) after each fit, with zero-based indices.

    factory(run) must build a fresh, identically configured model for each run.
    Models in a group advance together. Consume results before the next epoch.
    """
    for epoch, _, group in fit_run_groups(factory, X, Y, runs, epochs, concurr_runs=concurr_runs):
        for run, model in group:
            yield run, epoch, model


def fit_run_groups(factory, X, Y, runs, epochs=1, *, batches=1, concurr_runs=True):
    """Yield epoch, group training time and indexed learners for reporting."""
    if runs < 1 or epochs < 1:
        return
    free = tm.cuda.mem_get_info()[0]
    first = 0
    models = [factory(0)]
    limit, cost = _capacity(models[0], X, Y, free) if concurr_runs and runs > 1 and len(Y) else (1, 0)
    while first < runs:
        width = min(limit, max(1, _room(cost))) if cost else 1
        for run in range(first + len(models), min(first + width, runs)):
            try:
                models.append(factory(run))
            except tm.cuda.MemoryError:
                if not models:
                    raise
                break

        width = len(models)
        baseline = slow = 0
        training_time = 0
        for step in range(epochs * batches):
            epoch, batch = divmod(step, batches)
            rows = slice(batch * len(Y) // batches, (batch + 1) * len(Y) // batches)
            # Recheck memory each epoch so transient pressure need not persist.
            available = min(width, max(1, _room(cost))) if width > 1 else 1
            offset = 0
            while offset < len(models):
                size = min(available, len(models) - offset)
                start = perf_counter()
                count = _fit(models[offset:offset + size], X[rows], Y[rows])
                elapsed = perf_counter() - start
                training_time += elapsed
                offset += count
                if count < size:
                    available = count
                if count != width or width == 1:
                    continue
                # Learn the baseline from actual fits, excluding evaluation time.
                if baseline and elapsed > 1.35 * baseline:
                    slow += 1
                    if slow == 3:
                        width //= 2
                        baseline = slow = 0
                else:
                    slow = 0
                    baseline = 0.9 * baseline + 0.1 * elapsed if baseline else elapsed
            if batch == batches - 1:
                yield epoch, training_time, enumerate(models, first)
                training_time = 0
        first += len(models)
        models = []
