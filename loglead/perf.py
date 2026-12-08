"""Time of each step of a tool call, for the cost of each voter.

Terms: a **tool** is an MCP tool, such as ``anomaly_file_content``. A **call**
is one run of a tool. A **step** is one function in :data:`STEPS`. A **voter**
is a detector or a measure that gives its own score, such as ``KMeans``,
``NEP`` or ``Prefix``.

:func:`instrument` wraps the steps. No other LogLead module has timer code. If
the host does not call :func:`instrument`, no step is wrapped, and the cost is 0.

Each run of a step sends one DEBUG record to the logger ``loglead.perf``, with
the dict ``record.perf``:

* ``step``: the step, as ``Class.method`` or ``module.function``.
* ``voter``: the voter of the step, or ``None`` if the voters of the call share
  the step. A tool with one voter (``new_tokens``) has only ``None`` steps: all
  of its time is that voter's.
* ``wall_s``, ``cpu_s``: self time, i.e. the time of the step without the
  steps that it runs. The steps do not overlap, so their sum is less than or
  equal to the time of the call. ``cpu_s`` is process time: sklearn threads
  make it larger than ``wall_s``.
* ``cache``: ``"hit"`` or ``"miss"`` for the cache steps (the session caches,
  and ``prepare_content``: ``hit`` if the column was there before), else
  ``None``. After a hit, the fit of the voter is in an earlier call.
* ``rows``: the rows that the step reads, or ``None``.

LogLead does not configure logging: the host sets the level of
``loglead.perf`` to DEBUG and adds a handler. Without that, the steps send no
records.
"""

import importlib
import inspect
import logging
import threading
import time

logger = logging.getLogger(__name__)

# (owner, attribute, voter, cache, rows)
# owner: "module" or "module:Class".
# voter: a name, None (shared), "arg:<parameter>" (the value of that argument),
#   or "model" (from the class of self.model, see MODEL_VOTERS).
# cache: the attribute of self that holds the cache, keyed by the first argument;
#   "columns": hit if the returned frame has no new columns; None.
# rows: "X_train", "X_test" (rows of self.X_train or self.X_test),
#   "arg:<parameter>" (height or length of that argument), or None.
STEPS = [
    # Words, events and other content columns: shared steps of all tools.
    ("loglead.delta.log_root", "prepare_content", None, "columns", "arg:df"),
    # Cache steps.
    ("loglead.mcp.session:Session", "cached_vocabulary", None, "vocabularies", None),
    ("loglead.mcp.session:Session", "cached_clean_range", None, "clean_ranges", None),
    ("loglead.mcp.session:Session", "cached_folder_counts", None, "folder_counts", None),
    ("loglead.mcp.session:Session", "cached_sequence_model", None, "sequence_models", None),
    ("loglead.mcp.session:Session", "cached_anomaly_model", None, "anomaly_models", None),
    # anomaly_*: the vectors are shared; fit and predict are per voter.
    ("loglead.anomaly_detection:AnomalyDetector", "prepare_train_test_data", None, None, None),
    ("loglead.anomaly_detection:AnomalyDetector", "_prepare_data", None, None, "arg:df_seq"),
    ("loglead.anomaly_detection:AnomalyDetector", "train_KMeans", "KMeans", None, "X_train"),
    ("loglead.anomaly_detection:AnomalyDetector", "train_IsolationForest", "IsolationForest", None, "X_train"),
    ("loglead.anomaly_detection:AnomalyDetector", "train_RarityDetector", "RarityDetector", None, "X_train"),
    ("loglead.anomaly_detection:AnomalyDetector", "train_OOVDetector", "OOVDetector", None, "X_train"),
    ("loglead.anomaly_detection:AnomalyDetector", "predict", "model", None, "X_test"),
    # distance_*: all voters come from one word count, so all steps are shared.
    ("loglead.delta.distance", "distance_folder_filename", None, None, None),
    ("loglead.delta.distance", "_word_counts", None, None, "arg:frame"),
    ("loglead.delta.distance", "_count_pair_distances", None, None, "arg:folders"),
    ("loglead.delta.distance", "_counts_distances", None, None, None),
    # new_tokens: one voter.
    ("loglead.delta.vocabulary", "vocabulary", None, None, "arg:df"),
    ("loglead.delta.vocabulary", "_new_token_rows", None, None, "arg:df"),
    # log_line_clustering: each bucket measure is a voter.
    ("loglead.enhancers:EventLogEnhancer", "minhash", "Minhash", None, None),
    ("loglead.delta.line_clustering", "_bucket_histogram", "arg:measure", None, "arg:target_df"),
    # sequence_line_event_prediction: the voters NEP and LAP.
    ("loglead.delta.sequence", "_events", None, None, "arg:df"),
    ("loglead.delta.sequence", "_baseline_model", None, None, "arg:baseline_lines"),
    ("loglead.sequence_modelling:NextEventPredictionNgram", "create_ngram_model", "NEP", None, "arg:train_data"),
    ("loglead.sequence_modelling:LookaheadPairs", "create_model", "LAP", None, "arg:train_data"),
    ("loglead.delta.sequence", "_nep_scores", "NEP", None, "arg:events"),
    ("loglead.delta.sequence", "_lap_scores", "LAP", None, "arg:events"),
    # The reply and the result tables of each tool.
    ("loglead.delta.export", "write_table", None, None, "arg:df"),
    ("loglead.mcp.formatting", "result", None, None, None),
]

# The class of AnomalyDetector.model -> the voter, as loglead.delta.anomaly.DETECTORS names it.
MODEL_VOTERS = [
    ("KMeans", "KMeans"),
    ("IsolationForest", "IsolationForest"),
    ("rarity_detector", "RarityDetector"),
    ("RarityModel", "RarityDetector"),
    ("OOV_detector", "OOVDetector"),
]

_MODEL_VOTER = dict(MODEL_VOTERS)
_originals = []          # (owner object, attribute, original as found in its __dict__)
_local = threading.local()


def _owner(name):
    module_name, _, class_name = name.partition(":")
    module = importlib.import_module(module_name)
    return getattr(module, class_name) if class_name else module


def _size(value):
    if value is None:
        return None
    if hasattr(value, "height"):
        return value.height
    if hasattr(value, "shape"):
        return value.shape[0]
    try:
        return len(value)
    except TypeError:
        return None


def _wrap(function, step, voter, cache, rows):
    # bind_partial costs microseconds, so only the rows that read an argument pay it.
    signature = inspect.signature(function) if "arg:" in f"{voter}{rows}" else None

    def argument(args, kwargs, name):
        return signature.bind_partial(*args, **kwargs).arguments.get(name)

    def wrapper(*args, **kwargs):
        if not logger.isEnabledFor(logging.DEBUG):
            return function(*args, **kwargs)
        hit = None
        if cache and cache != "columns":
            hit = args[1] in getattr(args[0], cache)
        stack = _local.__dict__.setdefault("stack", [])
        # [wall, cpu] of the steps that this step runs
        stack.append([0.0, 0.0])
        wall, cpu = time.perf_counter(), time.process_time()
        try:
            result = function(*args, **kwargs)
        finally:
            wall, cpu = time.perf_counter() - wall, time.process_time() - cpu
            inner = stack.pop()
            if stack:
                stack[-1][0] += wall
                stack[-1][1] += cpu
        if cache == "columns":
            hit = result[0].width == argument(args, kwargs, "df").width
        if voter == "model":
            name = type(args[0].model).__name__
            who = _MODEL_VOTER.get(name, name)
        elif voter and voter.startswith("arg:"):
            who = argument(args, kwargs, voter[4:])
        else:
            who = voter
        if rows in ("X_train", "X_test"):
            size = _size(getattr(args[0], rows, None))
        elif rows:
            size = _size(argument(args, kwargs, rows[4:]))
        else:
            size = None
        record = {"step": step, "voter": who, "wall_s": wall - inner[0], "cpu_s": cpu - inner[1],
                  "cache": None if hit is None else ("hit" if hit else "miss"), "rows": size}
        logger.debug("%s %s %.6f s", step, who, record["wall_s"], extra={"perf": record})
        return result

    wrapper.__wrapped__ = function
    wrapper.__name__ = function.__name__
    wrapper.__qualname__ = getattr(function, "__qualname__", function.__name__)
    wrapper.__doc__ = function.__doc__
    return wrapper


def instrument():
    """Wrap each step in :data:`STEPS`. If the steps are wrapped, do nothing.

    :raises AttributeError: if a step in STEPS does not exist (a rename must
        update STEPS). Then no step is wrapped.
    """
    if _originals:
        return
    found = []
    for owner_name, attribute, voter, cache, rows in STEPS:
        owner = _owner(owner_name)
        # From __dict__, not getattr: a method must stay a plain function on its class.
        if attribute not in vars(owner):
            raise AttributeError(f"loglead.perf.STEPS: {owner_name} has no {attribute!r}")
        found.append((owner, attribute, vars(owner)[attribute], voter, cache, rows))
    for owner, attribute, original, voter, cache, rows in found:
        step = f"{owner.__name__.rpartition('.')[2]}.{attribute}"
        setattr(owner, attribute, _wrap(original, step, voter, cache, rows))
        _originals.append((owner, attribute, original))


def uninstrument():
    """Put back the original functions."""
    while _originals:
        owner, attribute, original = _originals.pop()
        setattr(owner, attribute, original)
