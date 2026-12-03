"""``gh.plan`` over datasets read into one Session plans each over its own source."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import awkward as ak
import boost_histogram as bh
import numpy as np
import pytest
from graphed import Session
from graphed.awkward import AwkwardBackend, from_parquet
from graphed.core.execution import Plan, SequentialRunner

import graphed_histogram as gh


def _met(events: Any) -> gh.boost.Histogram:
    h = gh.boost.Histogram(bh.axis.Regular(4, 0.0, 8.0), storage=bh.storage.Int64())
    return h.fill(events.met)


def test_two_datasets_in_one_session_each_fill_their_own(tmp_path: Path) -> None:
    session = Session(AwkwardBackend())
    data = {"dy": [1.0, 3.0, 5.0], "ttbar": [7.0, 7.5]}
    fileset = {}
    for name, met in data.items():
        ak.to_parquet(ak.Array({"met": met}), tmp_path / f"{name}.parquet")
        fileset[name] = from_parquet(name, str(tmp_path / f"{name}.parquet"), session=session)
    plan = gh.plan({name: {"met": _met(ev)} for name, ev in fileset.items()}, steps_per_file=1)
    assert isinstance(plan, Plan)
    out = SequentialRunner().run(plan).value
    assert len(plan.tasks) == 2
    np.testing.assert_array_equal(out["dy"]["met"].values(), [1, 1, 1, 0])
    np.testing.assert_array_equal(out["ttbar"]["met"].values(), [0, 0, 0, 2])


def test_one_output_over_two_datasets_is_still_refused(tmp_path: Path) -> None:
    session = Session(AwkwardBackend())
    events = []
    for name in ("a", "b"):
        ak.to_parquet(ak.Array({"met": [1.0]}), tmp_path / f"{name}.parquet")
        events.append(from_parquet(name, str(tmp_path / f"{name}.parquet"), session=session))
    h = gh.boost.Histogram(bh.axis.Regular(4, 0.0, 8.0), storage=bh.storage.Int64())
    h.fill(events[0].met)
    h.fill(events[1].met)
    with pytest.raises(TypeError, match="exactly one partitioned source"):
        gh.plan({"h": h})


def test_one_output_over_two_sessions_names_collate(tmp_path: Path) -> None:
    events = []
    for name in ("a", "b"):
        ak.to_parquet(ak.Array({"met": [1.0]}), tmp_path / f"{name}.parquet")
        path = str(tmp_path / f"{name}.parquet")
        events.append(from_parquet(name, path, session=Session(AwkwardBackend())))
    h = gh.boost.Histogram(bh.axis.Regular(4, 0.0, 8.0), storage=bh.storage.Int64())
    h.fill(events[0].met)
    h.fill(events[1].met)
    with pytest.raises(TypeError, match="collate one plan per Session"):
        gh.plan({"h": h})


def test_histserv_over_two_datasets_in_one_session_names_the_dataset(tmp_path: Path) -> None:
    session = Session(AwkwardBackend())
    events = []
    for name in ("a", "b"):
        ak.to_parquet(ak.Array({"met": [1.0]}), tmp_path / f"{name}.parquet")
        events.append(from_parquet(name, str(tmp_path / f"{name}.parquet"), session=session))
    served = _met(events[0])
    served.hold_partials(histserv=object())
    with pytest.raises(TypeError, match="over one dataset in one Session"):
        gh.plan({"h": served, "g": _met(events[1])})
