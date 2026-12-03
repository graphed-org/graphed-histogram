What changed
============

0.0.9 (unreleased)
------------------

Requires ``graphed`` 0.0.12 or later. At release, set that floor in ``pyproject.toml`` and pin CI's
``GRAPHED`` back to the PyPI release.

Fixed
~~~~~

* A plan whose fills the optimizer merges with another output reads each fill at its own position
  among the plan's outputs (graphed#228). graphed 0.0.12 refuses such a plan with an older
  graphed-histogram, naming the upgrade.
* ``gh.plan`` over several datasets read into one Session, as ``uproot.graphed`` 5.7.8 reads them
  into the current one, plans each dataset over its own source; it raised "aggregate_plan needs
  exactly one partitioned source".

0.0.8
-----

Requires ``graphed`` 0.0.11 or later.

Added
~~~~~

* ``gh.plan`` takes a histogram, a sequence, or mappings nested to any depth, over any number of
  Sessions, and ``run(plan).value`` comes back in that nesting: a coffea fileset's
  ``{"DY": {"zmass": h}, ...}`` is one plan with the sum of the tasks, with no ``graphed.collate`` or
  ``gh.unpack``. An output is a histogram or a ``{label: histogram}``. ``gh.label_listing`` takes
  nested mappings, and ``gh.unpack`` recurses into a collated value and unpacks an unpacked one to
  itself. ``gh.plan`` now also names its outputs in ``repr(plan)``, on a graphed whose plans show
  them.
* ``h.plan()`` and ``gh.plan()`` run over a ``graphed.join``, keyed or positional, with several
  outputs past the join, in any nesting. A plan over a join runs on ``SequentialRunner`` and
  ``SubmitRunner``; it cannot be collated with other Sessions. Both are annotated
  ``Plan | DurablePlanV2``: code that reads ``plan.tasks`` or ``plan.process``, or passes the plan
  to a runner typed for ``Plan`` alone, such as ``ProcessPoolExecutor``, narrows with
  ``isinstance(plan, graphed.core.Plan)``.
* Reading a histogram with staged fills warns, at your line: ``gh.UnrunHistogramWarning``, a
  ``UserWarning`` that the standard warning filter turns into an error. That covers every read of
  its bins and what builds on them (``h[...]``, ``project``, arithmetic, ``==``, ``hist.Hist(h)``),
  none of which is recorded into the run (:ref:`reading-before-it-runs`).
* ``repr(h)`` and ``str(h)`` end in ``# N staged fills, not run`` while ``h`` has staged fills.
* ``graphed_histogram.__version__``, read from the installed package.
* ``graphed.materialize(h)`` takes a deferred histogram (``gh.Histogram``, ``hist.graphed.Hist``)
  and returns a new filled histogram, as a runner does: the in-memory class it extends
  (``bh.Histogram``, ``hist.Hist``), or ``{label: histogram}`` for a varied one, in one read of
  each source with the call's other results. ``h`` itself stays un-run. A histogram with no fills
  comes back empty, and an in-memory source, which has no plan, fills too. A histserv-backed
  histogram needs a plan on an executor that starts its servers, so ``materialize`` raises naming
  that.
* ``h.plan(events_per_task=N)`` and ``gh.plan(..., events_per_task=N)`` cut each file into tasks of
  ``N`` entries, through ``graphed.aggregate_plan`` (graphed#201).
* ``weight=`` takes a flat ``graphed.vary(1.0, "lumi", up=1.025, down=0.975)`` factor, alone or in
  a list. It multiplies into the first array factor, or into ones when there is none (graphed#180).
* ``gh.plan`` takes whole-dataset reductions beside histograms, ``{"h": h, "sumw": gak.sum(w,
  axis=None)}``, each back under its name as its value, or ``{label: value}`` for a varied one, from
  the same read. ``gh.plan(..., writes={"skim": parquet_write(...)})`` writes a skim in that pass, and
  ``out["skim"]`` is its part paths. Any other array raises a ``TypeError`` naming the rule, in
  place of an ``AttributeError``.

Changed
~~~~~~~

* ``dir(graphed_histogram)`` is ``__all__``, so tab completion shows the public names only.
* ``run(gh.plan({...})).value`` is ``{name: histogram}`` or ``{name: {label: histogram}}``, so
  ``value["met"]["nominal"]`` replaces ``value[("met", "nominal")]``. Code that calls ``gh.unpack``
  keeps working. A histserv-backed plan keeps the slot keys, for every output in it, and
  ``gh.unpack`` reads those as before. A tuple key in the mapping refuses, as ``gh.unpack`` would
  read it as ``(output, label)``: nest the mapping instead.
* The README reads a ROOT file first (``uproot.graphed``, uproot 5.7.7 or later), teaches
  ``graphed.materialize`` for values in this process, and shows several datasets in one plan with
  ``gh.plan`` and its ``graphed.collate`` form; "Two datasets in one plan" is no longer listed as
  unsupported. Every python block in it runs in the test suite.
* ``gh.plan``, ``gh.unpack``, ``gh.label_listing``, ``gh.add_histograms``, ``Histogram.fill`` and
  ``Histogram.plan`` carry runnable examples, which the test suite runs, and no public docstring
  names a private one.
* ``h.plan()``, ``gh.plan`` and ``graphed.materialize`` refuse a deferred histogram that holds counts
  no ``.fill()`` recorded (``h + eager``, ``h += eager``, a write to ``h.view()``), since a run
  builds its result from zero and would drop them. Add them to the result with
  ``gh.add_histograms(result, counts)`` instead.
* The README opens with a quick look: a ROOT file in, a ``hist.Hist`` out with
  ``graphed.materialize(h)``, plotted, in this process. Its install line adds ``hist[plot]>=2.12``,
  the first ``hist`` with ``hist.graphed`` (#68).

Fixed
~~~~~

* A fill the recorded types rule out raises ``GraphedTypeError`` at the fill line, naming the axis
  and the type, before any data is read: a record on an axis, a weight, the ambient weight or
  ``sample=``, and, in any variation, axes or ``sample=`` at different list depths
  (``fill(met=ev.MET_pt, njet=ev.Jet_pt)``, which paired the wrong values silently when the counts
  happened to match). A jagged value alone still fills flattened.
* **Behavior change:** ``fill(a=gak.flatten(x), b=jagged)`` filled on 0.0.7 and now raises. A
  flattened column and a per-event one have the same recorded type, so it cannot be told from the
  mistake above. Flatten every jagged axis.
* ``copy.copy(h)`` and ``h.copy(deep=False)`` no longer share what ``h`` recorded, so a fill on the
  copy stages on the copy alone.
* ``h.copy()`` and ``copy.deepcopy(h)`` work on a histogram with staged fills, which raised
  ``cannot pickle 'builtins.GraphStore' object``. The copy shares the recorded graph and any
  histserv context, and owns its storage, axes and list of fills.
* ``gh.plan`` and ``h.plan()`` keep the partitioning chosen at read time: ``steps_per_file`` now
  defaults to ``None``, the source's own setting, as in ``graphed.aggregate_plan``, so
  ``from_parquet(..., steps_per_file=3)`` gives three tasks without repeating it on the plan. An
  explicit value still overrides, and a source that sets nothing is still one step per file.

0.0.7
-----

Requires ``graphed`` 0.0.10 or later.

Changed
~~~~~~~

* A result is dense when the run returns it: the plan's ``finalize`` runs once, on the head, after
  the last combine, and makes each chunked result the class you instantiated, so
  ``run(plan).value`` and ``gh.unpack`` hold a plain ``boost_histogram.Histogram``, ``hist.Hist``
  or ``hist.NamedHist`` (``type(result) is hist.Hist``). There is no chunked-until-read phase: no
  stand-in subclass, no densifying on the first read, no "chunked" repr. Partials and merges stay
  chunked in every task (:ref:`chunked-partials`).
* ``session.materialize`` on a fill node gives the dense histogram, as does ``gh.FillEvaluator``;
  ``FillEvaluator(..., partial=True)`` gives the chunked partial a plan's tasks fill.
* ``gh.boost.pieces`` carries a ``finalize`` for the plan it feeds, and its ``externals`` are keyed
  by ``graphed.execute.external_key``.

0.0.6
-----

Requires ``graphed`` 0.0.9 or later.

Changed
~~~~~~~

* A histogram with a category axis keeps its partials and merges chunked, one dense slice per
  filled category key (``hist.chunked.ChunkedHist``), so a task that fills a few of many category
  combinations ships and merges only those. The result is the same dense
  ``boost_histogram.Histogram``, bin for bin; partials stay dense where chunking cannot hold them
  (:ref:`chunked-partials`). ``hist`` 2.11 or later is now a dependency, and with it
  ``boost-histogram`` 1.7 or later.
* ``gh.dense_backed(h)`` keeps ``h``'s partials and merges dense.
* A plan's result is the class you instantiated. ``hist.graphed.Hist`` and ``NamedHist`` results
  are now ``hist.Hist`` and ``hist.NamedHist`` with the histogram's ``name``, ``label`` and
  ``metadata``, and a ``gh.boost.Histogram(metadata=...)`` result keeps its ``metadata``; both
  were a plain ``boost_histogram.Histogram`` without them.
* A fill takes a scalar (``str``, ``int``, ``float``, ``bool`` or a numpy scalar) for any axis, ``weight=`` factor
  or ``sample=`` and broadcasts it per entry, as an eager fill does:
  ``h.fill(dataset="DYJets", pt=events.Muon.pt)``. Fills with different constants are different
  nodes. Every fill needs a graphed Array on at least one axis.
* A histserv server's predicted size counts ``B`` = 227 MiB before any histogram (was 164 MiB) and
  ``I`` = 170 B per histogram per task (was 160 B), so offered ``memory_mb`` sizes below 227 are
  refused. GitHub's ubuntu-24.04 runner image 20261018 grew an idle server's resident memory by
  33 MiB; ``B`` now leaves room for another change of that size.

0.0.5
-----

Requires ``graphed`` 0.0.7 or later.

Filling on histserv servers
~~~~~~~~~~~~~~~~~~~~~~~~~~~

* ``graphed_histogram.histserv`` fills histograms on `histserv <https://pypi.org/project/histserv/>`_
  servers instead of carrying them through the reduction tree: back a histogram with a
  ``histserv.Context`` and ``gh.plan`` sizes it, packs it onto servers of the sizes you offer and
  declares those servers in ``plan.services`` for the executor to start (:ref:`histserv`). Install
  with ``pip install "graphed-histogram[histserv]"``; it uses
  graphed 0.0.7's service surface (``graphed.services``).
* ``gh.boost.pieces(histograms)`` hands out the parts ``gh.plan`` builds from, so a plan can put
  your histograms beside outputs of its own.

Changed
~~~~~~~

* Two fills the optimizer merges into one (``weight=[w]`` and ``weight=[w * 1.0]``) are now read
  once per fill, so the histogram is what filling twice gives, in ``gh.plan`` and ``h.plan()``
  alike. Both used to refuse the plan.
* ``h.plan()`` refuses a histserv-backed histogram; plan it with ``gh.plan``.

0.0.4
-----

Requires ``graphed`` 0.0.5 or later.

Growth axes
~~~~~~~~~~~

* ``StrCategory([], growth=True)``, ``IntCategory([], growth=True)``, ``Integer(...,
  growth=True)`` and ``Regular(..., growth=True)`` now fill over a partitioned source: each
  partition grows its own axes, and ``gh.add_histograms`` merges the partial results — a
  category union in partition order, and a bin-aligned union for growing ``Regular`` axes. The
  result, and the closed list of ways it differs from one eager fill of the whole dataset, is
  in :ref:`growth-axes`. A growing ``Variable`` axis still raises ``TypeError``.
* ``gh.spec_of`` refuses, with a ``TypeError`` naming it, any axis option its description cannot
  carry — a transform, ``circular``, category ``overflow=False``, a growing ``Variable`` — where
  it used to drop the option silently. A spec with a growth axis is version 2; every other spec
  keeps its version-1 bytes and content hash.
* Requires boost-histogram 1.4.1 or later.

0.0.3
-----

Packaging
~~~~~~~~~

* The MIT ``LICENSE`` file ships in the repository and in the sdist, so a conda-forge recipe can
  take the license from the package it builds (#16). Nothing else changes: this release is
  0.0.2's code, tested against graphed 0.0.3.

0.0.2
-----

Systematic variations reach your histograms
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

* Fill with a varied array — a jet-energy scale shifted up and down, a scale factor with an
  uncertainty — and you get one histogram per universe, keyed by label, out of the same single
  pass over your files. ``fill`` lines the axis values, the weight factors and ``sample=`` up
  itself, whatever selection each of them came through (#2).
* ``variation_axis=True`` puts those universes on a ``StrCategory("variation")`` axis of *one*
  histogram instead. A variation that only changes the weight then costs one fill over shared
  values rather than one fill per label, and the result is an ordinary ``bh.Histogram`` that
  merges, slices and plots like any other (#4).
* ``gh.label_listing({name: hist})`` tells you which variations reach which output before you
  read a byte — the check to run before you submit a job (#3).
* A variation whose point names another variation's coordinate now lands in that universe
  rather than in one of its own, so joint points give you the histogram you meant (#8).
* ``gh.fill_nodes_by_label(h)`` maps each label to the fill it was recorded on, when you want
  to see where a label ended up (#2).

Fixed
~~~~~

* A fill whose weight is per-event while its values are per-object used to multiply the two
  elementwise and quietly fill the wrong thing. The weight is now broadcast into the values'
  row space, and a pairing that cannot be lined up names the operand instead of guessing (#11).
* A fill whose inputs come from a correctionlib correction runs, rather than failing with a
  missing evaluator, and its systematic universes stay distinct when the run goes through a
  process pool (#5, with the fix in ``graphed``).

Upgrading from 0.0.1
~~~~~~~~~~~~~~~~~~~~

* What a runner hands back for ``gh.plan({...})`` is now keyed by ``(name, label)`` wherever
  variations are involved. Call ``gh.unpack(value)`` to get ``{name: histogram}`` — or
  ``{name: {label: histogram}}`` for a varied one — the way you read results before. An output
  no variation reaches keeps its bare-name key, so an analysis without systematics reads
  exactly as it did (#2).
* Fills that carry variations cannot go through the single-histogram ``h.plan()``, which would
  sum the universes into one histogram. Plan them through ``gh.plan({...})``, whose per-name
  results keep them apart (#2).

Documentation
~~~~~~~~~~~~~

* The README and every docs page were rewritten for someone with an analysis to run: a
  complete program in the first screen, the variations walkthrough, and the limitations each
  paired with its workaround (#6, #7).
* Read the Docs builds the documentation again (#1).

Under the hood: the merge queue is gated by CI, the ``graphed`` build the tests run against is
pinned, and the type checker now covers the test tree as well as the package (#9, #10, #13, #14).

0.0.1
-----

First release: deferred ``boost_histogram`` and ``hist`` filling on ``graphed`` task graphs.
``.fill()`` records and a runner computes, several histograms share one pass over the data, and
a histogram's axes-and-storage description is what a worker resolves a fill by — so the same
plan fills the same histogram wherever it runs.
