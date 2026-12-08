"""Tests for ``loglead/perf.py``: the records of the steps of each tool call.

A plain script, like the rest of ``tests/``: each check prints ``ok`` or ``FAIL``,
and the exit code is not zero if a check failed. It makes its own small log root,
so it needs no download::

    uv run --extra mcp tests/mcp/perf.py

It runs the tools that LogVoter calls, with the arguments that LogVoter gives,
and prints the steps of each tool and the time of the call that no step has
(``other``). Times are printed, not asserted. The scores of the voters with
detectors are compared by rank, because they are not reproducible to the last digit.
"""

import collections
import logging
import os
import shutil
import sys
import tempfile
import time

import numpy
import polars as pl
from scipy.stats import spearmanr

from loglead import perf
from loglead.delta import line_clustering
from loglead.delta.anomaly import DEFAULT_DETECTORS

try:
    from loglead.mcp import server
    from loglead.mcp.session import SessionStore
except ImportError as exc:
    raise SystemExit(f"Cannot import loglead.mcp ({exc}). Install it: uv sync --extra mcp") from exc

SEED = 42
CLEANS = [f"run_{index}" for index in range(6)]
# (tool, target, arguments): as LogVoter's config.yml calls them.
TOOLS = [
    ("distance_folder_filename", "run_6", {"threshold": False}),
    ("distance_folder_content", "run_6", {"threshold": False}),
    ("distance_file_content", "run_6", {"threshold": False}),
    ("log_line_clustering", "run_6", {}),
    ("new_tokens", "run_7", {}),
    ("anomaly_folder_filename", ["run_6", "run_7"], {"threshold": False}),
    ("anomaly_folder_content", ["run_6", "run_7"], {"threshold": False}),
    ("anomaly_file_content", ["run_6", "run_7"], {"threshold": True}),
    ("anomaly_line_content", ["run_6", "run_7"], {"threshold": True, "plot": False}),
    ("sequence_line_event_prediction", "run_6", {"plot": False}),
]
DETECTOR_STEPS = {f"AnomalyDetector.{step}" for step in
                  ("train_KMeans", "train_IsolationForest", "train_RarityDetector",
                   "train_OOVDetector", "predict")}
# tool -> (steps and voters that its records must have)
EXPECTED = {
    "distance_folder_filename": ({"distance.distance_folder_filename"}, set()),
    "distance_folder_content": ({"distance._word_counts", "Session.cached_folder_counts"}, set()),
    "distance_file_content": ({"distance._word_counts", "Session.cached_folder_counts"}, set()),
    "log_line_clustering": ({"line_clustering._bucket_histogram"},
                            set(line_clustering.DEFAULT_BUCKET_MEASURES)),
    "new_tokens": ({"vocabulary.vocabulary", "vocabulary._new_token_rows"}, set()),
    "anomaly_folder_filename": (DETECTOR_STEPS, set(DEFAULT_DETECTORS)),
    "anomaly_folder_content": (DETECTOR_STEPS, set(DEFAULT_DETECTORS)),
    "anomaly_file_content": (DETECTOR_STEPS | {"Session.cached_anomaly_model"},
                             set(DEFAULT_DETECTORS)),
    "anomaly_line_content": (DETECTOR_STEPS | {"Session.cached_anomaly_model"},
                             set(DEFAULT_DETECTORS)),
    "sequence_line_event_prediction": ({"NextEventPredictionNgram.create_ngram_model",
                                        "LookaheadPairs.create_model", "sequence._nep_scores",
                                        "sequence._lap_scores"}, {"NEP", "LAP"}),
}
# Tools without detectors: their tables must have the same rows with and without instrument().
EXACT = {"distance_folder_filename", "distance_folder_content", "distance_file_content",
         "log_line_clustering", "new_tokens", "sequence_line_event_prediction"}

failures = []


def ok(name, condition, detail=""):
    print(f"  {'ok  ' if condition else 'FAIL'} {name}" + (f"  [{detail}]" if detail and not condition else ""))
    if not condition:
        failures.append(name)


class Collect(logging.Handler):
    def __init__(self):
        super().__init__()
        self.records = []

    def emit(self, record):
        self.records.append(record.perf)


def make_log_root(root):
    """8 runs of 2 files. run_7 has two lines in a new order and one new line."""
    steps = ["start job", "read config", "connect db", "load data", "process batch",
             "write output", "close db", "stop job"]
    for index in range(8):
        folder = os.path.join(root, f"run_{index}")
        os.makedirs(folder, exist_ok=True)
        for name in ("a.log", "b.log"):
            lines = list(steps) * (2 + index % 3)
            if index == 7:
                lines[3], lines[5] = lines[5], lines[3]
                lines.insert(9, "ERROR disk failure on node 7")
            with open(os.path.join(folder, name), "w") as handle:
                handle.writelines(f"2024-01-01 10:00:{i:02d} INFO {line} id={index * 100 + i}\n"
                                  for i, line in enumerate(lines))


def open_session(workdir, root, name):
    server.STORE = SessionStore(cache_dir=os.path.join(workdir, name, "cache"),
                                output_root=os.path.join(workdir, name, "output"))
    server.open_log_root(path=root, session_id=name)


def call(session_id, tool, target, args):
    numpy.random.seed(SEED)
    started = time.perf_counter()
    reply = getattr(server, tool)(session_id, target, baseline_folders=CLEANS, max_rows=1, **args)
    return reply, time.perf_counter() - started


def tables(session_id, reply):
    """The result tables of a reply, in order."""
    ids = [reply["result_id"]] if "result_id" in reply else []
    ids += [entry["result_id"] for entry in reply.get("files", []) if "result_id" in entry]
    return [server.STORE.get(session_id).get_result(result_id)[1] for result_id in ids]


def same_rows(a, b):
    """The same rows, in any order: log_line_clustering does not keep the order of its buckets."""
    return a.columns == b.columns and a.sort(a.columns).equals(b.sort(b.columns))


# KMeans is not in the list: on this small data, two runs without instrument() give
# different KMeans clusters, so KMeans and the scores made from it (rank_sum, the
# threshold scores) change from run to run. The other three are stable.
STABLE_SCORES = ["IF_pred_ano_proba", "RM_pred_ano_proba", "OOVD_pred_ano_proba"]


def same_ranks(a, b):
    """Each column of STABLE_SCORES has the same order in a and in b (Spearman >= 0.99)."""
    if not set(STABLE_SCORES) <= set(a.columns):
        return False
    for column in STABLE_SCORES:
        x, y = a[column].fill_null(numpy.nan).to_numpy(), b[column].fill_null(numpy.nan).to_numpy()
        both = ~(numpy.isnan(x) | numpy.isnan(y))
        if both.sum() < 3 or numpy.ptp(x[both]) == 0 and numpy.ptp(y[both]) == 0:
            continue
        if spearmanr(x[both], y[both]).statistic < 0.99:
            return False
    return True


def report(tool, records, wall):
    total = sum(record["wall_s"] for record in records)
    print(f"     {tool}: call {wall:.3f} s, Σ steps {total:.3f} s, other {wall - total:.3f} s")
    rows = collections.defaultdict(lambda: [0, 0.0])
    for record in records:
        row = rows[(record["step"], record["voter"], record["cache"])]
        row[0] += 1
        row[1] += record["wall_s"]
    for (step, voter, cache), (n, seconds) in sorted(rows.items(), key=lambda item: -item[1][1]):
        print(f"       {step:45} {str(voter):16} {str(cache):5} n={n:<4} {seconds:.4f} s")


def main():
    workdir = tempfile.mkdtemp(prefix="loglead_perf_")
    root = os.path.join(workdir, "root")
    make_log_root(root)
    log = logging.getLogger("loglead.perf")
    collect = Collect()
    log.addHandler(collect)
    log.propagate = False
    try:
        print("1. STEPS")
        perf.instrument()
        perf.uninstrument()
        ok("each function in STEPS exists", True)
        perf.STEPS.append(("loglead.delta.distance", "no_such_function", None, None, None))
        try:
            perf.instrument()
            ok("a function that does not exist stops instrument()", False)
        except AttributeError as exc:
            ok("a function that does not exist stops instrument()", True, str(exc))
        finally:
            perf.STEPS.pop()
        ok("...and then nothing is wrapped", not perf._originals)

        print("2. off")
        log.setLevel(logging.DEBUG)
        open_session(workdir, root, "plain")
        plain = {}
        for tool, target, args in TOOLS:
            reply, _ = call("plain", tool, target, args)
            plain[tool] = tables("plain", reply)
        ok("without instrument(), loglead.perf gets no records", not collect.records,
           f"{len(collect.records)} records")
        perf.instrument()
        log.setLevel(logging.NOTSET)
        logging.getLogger("loglead").setLevel(logging.ERROR)
        call("plain", "anomaly_folder_content", ["run_6", "run_7"], {"threshold": False})
        ok("with instrument() and loglead set to ERROR, no records", not collect.records,
           f"{len(collect.records)} records")
        logging.getLogger("loglead").setLevel(logging.NOTSET)

        print("3. on: the steps of each tool")
        log.setLevel(logging.DEBUG)
        open_session(workdir, root, "timed")
        for tool, target, args in TOOLS:
            collect.records.clear()
            reply, wall = call("timed", tool, target, args)
            records = list(collect.records)
            report(tool, records, wall)
            steps = {record["step"] for record in records}
            voters = {record["voter"] for record in records} - {None}
            expected_steps, expected_voters = EXPECTED[tool]
            ok(f"{tool}: its steps are recorded", expected_steps <= steps,
               f"missing {sorted(expected_steps - steps)}")
            ok(f"{tool}: its voters are recorded", expected_voters <= voters,
               f"missing {sorted(expected_voters - voters)}")
            total = sum(record["wall_s"] for record in records)
            ok(f"{tool}: Σ step time <= call time", total <= wall, f"{total:.4f} > {wall:.4f}")
            ok(f"{tool}: no step has a negative self time",
               all(record["wall_s"] >= 0 for record in records))
            timed = tables("timed", reply)
            if tool in EXACT:
                ok(f"{tool}: the same tables as without instrument()",
                   len(timed) == len(plain[tool])
                   and all(same_rows(a, b) for a, b in zip(timed, plain[tool])))
            else:
                ok(f"{tool}: the same score order as without instrument()",
                   len(timed) == len(plain[tool])
                   and all(same_ranks(a, b) for a, b in zip(timed, plain[tool])))

        print("4. cache")
        collect.records.clear()
        call("timed", "anomaly_file_content", ["run_6", "run_7"], {"threshold": True})
        caches = {record["cache"] for record in collect.records
                  if record["step"] == "Session.cached_anomaly_model"}
        ok("a second anomaly_file_content call gets the models from the cache", caches == {"hit"},
           str(caches))
        ok("...and fits no KMeans",
           not any(record["step"] == "AnomalyDetector.train_KMeans" for record in collect.records))

        print("5. uninstrument")
        perf.uninstrument()
        from loglead.delta import distance
        ok("the original functions are back", not hasattr(distance._word_counts, "__wrapped__"))
    finally:
        perf.uninstrument()
        log.removeHandler(collect)
        shutil.rmtree(workdir, ignore_errors=True)

    print(f"\n{len(failures)} FAILED" if failures else "\nAll checks passed")
    for name in failures:
        print(f"  {name}")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
