#   Copyright 2024 - present The PyMC Developers
#
#   Licensed under the Apache License, Version 2.0 (the "License");
#   you may not use this file except in compliance with the License.
#   You may obtain a copy of the License at
#
#       http://www.apache.org/licenses/LICENSE-2.0
#
#   Unless required by applicable law or agreed to in writing, software
#   distributed under the License is distributed on an "AS IS" BASIS,
#   WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
#   See the License for the specific language governing permissions and
#   limitations under the License.

"""The conformance kit: checks that a step honours PyMC's step contract.

Each check drives the step directly, with no sampler, on the reference models
(:mod:`pymc.testing.reference_models`) that its requirements and competence allow:

- :func:`check_contract`: types, stats, pickling and records;
- :func:`check_purity`: ``init`` and ``transition`` depend on ``(state, bundle)`` only;
- :func:`check_resumability`: a run resumed from a recorded control point matches an
  uninterrupted run bitwise;
- :func:`check_invariance`: chains started from exact posterior draws stay exact.

Run them all with :func:`check_step`, or one test per check with :func:`parametrize_with_checks`::

    @parametrize_with_checks([Metropolis()])
    def test_conformance(step, check):
        check(step)

With fixed seeds the statistical check isn't flaky: a given seed always passes or always fails.
"""

from __future__ import annotations

import copy
import dataclasses
import functools
import math

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import numpy as np

from scipy import stats as st

from pymc.initial_point.base import InitResult
from pymc.monitors.base import Monitor
from pymc.testing.reference_models import ReferenceModel, for_step

if TYPE_CHECKING:
    from pymc.bundles.base import CompiledBundle
    from pymc.step_methods.base import Step, StepState

__all__ = [
    "ConformanceError",
    "RecordingMonitor",
    "Settings",
    "check_contract",
    "check_invariance",
    "check_purity",
    "check_resumability",
    "check_step",
    "parametrize_with_checks",
]


class ConformanceError(AssertionError):
    """A step breaks a contract."""


@dataclass(frozen=True)
class Settings:
    seed: int = 1234
    chains: int = 2000  # invariance: chains started from exact draws
    steps: int = 10  # invariance: transitions of each chain, with the params frozen
    alpha: float = 1e-3  # invariance: the family-wise level, Bonferroni-corrected
    tune: int = 6  # resumability: the default schedule's phases
    draws: int = 6


DEFAULT = Settings()


class RecordingMonitor(Monitor):
    """Keeps every event it receives, in order."""

    progress_interval = 0.0

    def __init__(self) -> None:
        self.events: list[tuple[str, Any]] = []

    def on_start(self, info: Any) -> None:
        self.events.append(("start", info))

    def on_progress(self, event: Any) -> None:
        self.events.append(("progress", event))

    def on_phase_end(self, event: Any) -> None:
        self.events.append(("phase_end", event))

    def on_warning(self, warning: Any) -> None:
        self.events.append(("warning", warning))

    def on_finish(self, report: Any) -> None:
        self.events.append(("finish", report))

    def kinds(self) -> list[str]:
        return [kind for kind, _ in self.events]


# Helpers


def _same(a: Any, b: Any) -> bool:
    """Equal values, arrays bitwise (NaNs included), generators by their state."""
    if isinstance(a, np.random.Generator) or isinstance(b, np.random.Generator):
        return (
            isinstance(a, np.random.Generator)
            and isinstance(b, np.random.Generator)
            and _same(a.bit_generator.state, b.bit_generator.state)
        )
    if isinstance(a, np.ndarray | np.generic) or isinstance(b, np.ndarray | np.generic):
        a, b = np.asarray(a), np.asarray(b)
        return (
            a.shape == b.shape
            and a.dtype == b.dtype
            and bool(np.array_equal(a, b, equal_nan=a.dtype.kind in "fc"))
        )
    if dataclasses.is_dataclass(a) and not isinstance(a, type):
        return type(a) is type(b) and all(
            _same(getattr(a, field.name), getattr(b, field.name)) for field in dataclasses.fields(a)
        )
    if isinstance(a, Mapping):
        return isinstance(b, Mapping) and a.keys() == b.keys() and all(_same(a[k], b[k]) for k in a)
    if isinstance(a, list | tuple):
        return type(a) is type(b) and len(a) == len(b) and all(map(_same, a, b))
    if isinstance(a, float) and isinstance(b, float) and math.isnan(a) and math.isnan(b):
        return True
    return bool(a == b)


def _models(step: Step) -> list[ReferenceModel]:
    if step.vars is not None:
        raise ConformanceError(
            "The kit samples its own reference models: construct the step without vars"
        )
    models = for_step(step)
    if not models:
        raise ConformanceError(f"No reference model suits {type(step).__name__}")
    return models


def _bundle(step: Step, reference: ReferenceModel) -> CompiledBundle:
    from pymc.bundles.model import ModelBundleCache

    return ModelBundleCache(reference.build()).get(step.Bundle)


def _starts(
    step: Step, bundle: CompiledBundle, positions: np.ndarray, seed: int
) -> tuple[list[StepState], InitResult]:
    """States at the given positions, not yet completed by init, one RNG stream each."""
    dtype = np.result_type(*(var.dtype for var in bundle.space.vars))
    positions = np.asarray(positions).astype(dtype)
    init_result = InitResult(positions=positions)
    params = step.default_params(bundle, init_result)
    rngs = np.random.default_rng(seed).spawn(len(positions))
    states = [step.State.new(x, params, rng) for x, rng in zip(positions, rngs)]
    return states, init_result


def _pickles(obj: Any) -> None:
    """Workers receive steps, states and bundles with cloudpickle, as pm.sample's do."""
    import cloudpickle

    cloudpickle.loads(cloudpickle.dumps(obj))


def _fail(step: Step, reference: ReferenceModel | None, message: str) -> ConformanceError:
    where = f" on {reference.name}" if reference is not None else ""
    return ConformanceError(f"{type(step).__name__}{where}: {message}")


def _check_stats(step: Step, reference: ReferenceModel, stats: Mapping[str, Any]) -> None:
    if set(stats) != set(step.stats):
        missing, extra = set(step.stats) - set(stats), set(stats) - set(step.stats)
        raise _fail(
            step,
            reference,
            f"transition's stats differ from the declared ones: missing {sorted(missing)}, "
            f"undeclared {sorted(extra)}",
        )
    for name, stat in step.stats.items():
        if stat.dtype == np.dtype(object):
            continue
        value = np.asarray(stats[name])
        if not np.can_cast(value.dtype, stat.dtype, casting="same_kind"):
            raise _fail(
                step, reference, f"stat {name!r} is {value.dtype}, but is declared {stat.dtype}"
            )
        if value.ndim != len(stat.shape) or any(
            want is not None and want != got for want, got in zip(stat.shape, value.shape)
        ):
            raise _fail(
                step,
                reference,
                f"stat {name!r} has shape {value.shape}, but is declared {stat.shape}",
            )


# The checks


def check_contract(step: Step, settings: Settings = DEFAULT) -> None:
    """Types, stats, pickling and records.

    ``init`` and ``transition`` return the declared ``State`` and ``Signals``, and stats with the
    declared names, dtypes and shapes; the step, a state and the bundle pickle (with
    cloudpickle, as for workers); the step and a
    state record and come back equal; an ``extendable`` step's ``finalize`` leaves the state as
    it is; the default adapters bind to the step; the default schedule can be recorded.
    """
    from pymc.sampling.codec import (
        NotRecordableError,
        check_recordable,
        constructor_arguments,
        decode_value,
        encode_value,
    )
    from pymc.tuning.adaptation import OnBlock
    from pymc.tuning.schedule import default_schedule
    from pymc.tuning.validation import ScheduleError, check_binding

    for entry in step.default_adapters():
        adapter = entry.adapter if isinstance(entry, OnBlock) else entry
        try:
            check_binding(adapter, type(step))
        except ScheduleError as err:
            raise _fail(step, None, f"a default adapter doesn't bind: {err}") from err
    try:
        check_recordable(step, default_schedule(step, settings.tune, settings.draws))
        recorded = decode_value(encode_value(step))
    except NotRecordableError as err:
        raise _fail(step, None, f"it can't be recorded: {err}") from err
    if type(recorded) is not type(step) or not _same(
        constructor_arguments(recorded), constructor_arguments(step)
    ):
        raise _fail(step, None, "it doesn't come back equal from its record")
    _pickles(step)

    for reference in _models(step):
        bundle = _bundle(step, reference)
        rng = np.random.default_rng(settings.seed)
        (state,), _ = _starts(step, bundle, reference.draw(rng, 1), settings.seed)
        state = step.init(state, bundle)
        if not isinstance(state, step.State):
            raise _fail(step, reference, f"init returned a {type(state).__name__}")
        for _ in range(3):
            state, stats, signals = step.transition(state, bundle)
            if not isinstance(state, step.State):
                raise _fail(step, reference, f"transition returned a {type(state).__name__}")
            if not isinstance(signals, step.Signals):
                raise _fail(step, reference, f"transition's signals are a {type(signals).__name__}")
            _check_stats(step, reference, stats)
        _pickles(state)
        _pickles(bundle)
        try:
            recorded_state = decode_value(encode_value(state))
        except NotRecordableError as err:
            raise _fail(step, reference, f"its state can't be recorded: {err}") from err
        if not _same(recorded_state, state):
            raise _fail(step, reference, "its state doesn't come back equal from its record")
        if step.extendable and not _same(step.finalize(state.snapshot(), bundle), state):
            raise _fail(step, reference, "it is extendable, but finalize changes the state")


def check_purity(step: Step, settings: Settings = DEFAULT) -> None:
    """``init`` is idempotent, and ``transition`` depends on ``(state, bundle)`` only.

    A state and its snapshot give identical transitions, and a snapshot that neither was given is
    left unchanged. A counter kept on the step, or the global RNG, breaks this.
    """
    for reference in _models(step):
        bundle = _bundle(step, reference)
        rng = np.random.default_rng(settings.seed)
        (state,), _ = _starts(step, bundle, reference.draw(rng, 1), settings.seed)
        state = step.init(state, bundle)
        if not _same(step.init(state.snapshot(), bundle), state):
            raise _fail(step, reference, "init isn't idempotent")
        for _ in range(2):
            state, _, _ = step.transition(state, bundle)
        twin, bystander = state.snapshot(), state.snapshot()
        witness = bystander.snapshot()
        for _ in range(3):
            result = step.transition(state, bundle)
            twin_result = step.transition(twin, bundle)
            if not _same(result, twin_result):
                raise _fail(
                    step,
                    reference,
                    "a state and its snapshot gave different transitions: transition depends "
                    "on something besides (state, bundle), such as a counter kept on the step "
                    "or the global RNG",
                )
            state, twin = result[0], twin_result[0]
        if not _same(bystander, witness):
            raise _fail(step, reference, "transition changed a snapshot it wasn't given")


class _Recorder:
    """Keeps copies of what the loop records; ignores checkpoints."""

    def __init__(self) -> None:
        self.records: list[tuple[str, np.ndarray, dict[str, Any]]] = []

    def record(self, phase: Any, point: Any, stats: Mapping[str, Any]) -> None:
        self.records.append((phase.name, point.state.position.copy(), copy.deepcopy(dict(stats))))

    def checkpoint(self, payload: Any) -> None:
        pass


def check_resumability(step: Step, settings: Settings = DEFAULT) -> None:
    """A run resumed from a recorded control point matches an uninterrupted run bitwise.

    It runs the default schedule, and resumes once from the middle of each phase, after
    recording the control point with the step samplers' codec.
    """
    from pymc.sampling.step.loop import ControlPoint, run_chain
    from pymc.sampling.step.sampler import StepCheckpointCodec
    from pymc.tuning.schedule import default_schedule, resolve_blocks

    codec = StepCheckpointCodec()
    schedule = resolve_blocks(default_schedule(step, settings.tune, settings.draws), step)
    for reference in _models(step):
        bundle = _bundle(step, reference)
        rng = np.random.default_rng(settings.seed)
        (start,), init_result = _starts(step, bundle, reference.draw(rng, 1), settings.seed)
        full = _Recorder()
        for _ in run_chain(
            step, bundle, schedule, init_result, full, ControlPoint.fresh(start.snapshot())
        ):
            pass
        for stop in (settings.tune // 2, settings.tune + settings.draws // 2):
            before = _Recorder()
            loop = run_chain(
                step, bundle, schedule, init_result, before, ControlPoint.fresh(start.snapshot())
            )
            for _ in range(stop):
                point = next(loop)
            encoded = codec.encode(point)
            loop.close()
            after = _Recorder()
            for _ in run_chain(
                step,
                bundle,
                schedule,
                init_result,
                after,
                codec.decode(encoded, codec.format),
            ):
                pass
            if not _same(before.records + after.records, full.records):
                raise _fail(
                    step,
                    reference,
                    f"a run resumed after iteration {stop} differs from an uninterrupted run",
                )


def _pvalue(y: np.ndarray) -> float:
    """Two-sided p-value of mean(y) = 0, from the normal approximation."""
    se = np.std(y, ddof=1) / np.sqrt(len(y))
    if se == 0:
        return 1.0 if np.all(y == 0) else 0.0
    return float(2 * st.norm.sf(abs(np.mean(y)) / se))


def check_invariance(step: Step, settings: Settings = DEFAULT) -> None:
    """Chains started from exact posterior draws still follow the posterior.

    With the params frozen at their defaults, ``settings.chains`` chains start from exact draws
    and take ``settings.steps`` transitions each. Their end points are compared with fresh exact
    draws (a KS test per coordinate) and with the exact mean and covariance; the tests are
    Bonferroni-corrected to a family-wise level ``settings.alpha``.
    """
    for reference in _models(step):
        bundle = _bundle(step, reference)
        rng = np.random.default_rng(settings.seed)
        starts, _ = _starts(step, bundle, reference.draw(rng, settings.chains), settings.seed + 1)
        ends = np.empty((settings.chains, bundle.space.ndim))
        for i, state in enumerate(starts):
            state = step.init(state, bundle)
            for _ in range(settings.steps):
                state, _, _ = step.transition(state, bundle)
            ends[i] = state.position
        exact = reference.draw(rng, settings.chains)
        deviations = ends - reference.mean
        pvalues = {}
        for j in range(ends.shape[1]):
            pvalues[f"distribution of x[{j}]"] = float(st.ks_2samp(ends[:, j], exact[:, j]).pvalue)
            pvalues[f"mean of x[{j}]"] = _pvalue(deviations[:, j])
            for k in range(j + 1):
                y = deviations[:, j] * deviations[:, k] - reference.cov[j, k]
                pvalues[f"covariance of x[{j}], x[{k}]"] = _pvalue(y)
        threshold = settings.alpha / len(pvalues)
        failed = {name: p for name, p in pvalues.items() if p < threshold}
        if failed:
            raise _fail(
                step,
                reference,
                f"after {settings.steps} steps from exact draws, the chains no longer follow the "
                f"posterior (p-values below {threshold:.1e}): {failed}",
            )


CHECKS: tuple[Callable[..., None], ...] = (
    check_contract,
    check_purity,
    check_resumability,
    check_invariance,
)


def check_step(step: Step, settings: Settings = DEFAULT) -> None:
    """Run every check; the first that fails raises a :class:`ConformanceError`."""
    for check in CHECKS:
        check(step, settings)


def parametrize_with_checks(steps: Sequence[Step], settings: Settings = DEFAULT) -> Any:
    """A ``pytest.mark.parametrize`` over ``(step, check)``: one test per step and check."""
    import pytest

    return pytest.mark.parametrize(
        "step, check",
        [
            pytest.param(
                step,
                functools.partial(check, settings=settings),
                id=f"{type(step).__name__}-{check.__name__}",
            )
            for step in steps
            for check in CHECKS
        ],
    )
