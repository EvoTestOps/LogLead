"""MCP server exposing LogLead's log folder comparison analyses.

Wraps :mod:`loglead.delta` in a session model so a log root is loaded, masked,
and parsed once and then interrogated repeatedly. The tool mimics
LogDelta's logic.

Run it with ``loglead-mcp`` (stdio, what MCP clients expect) or
``loglead-mcp --transport http --port 8000``.
"""

from __future__ import annotations

import argparse
import contextlib
import functools
import hashlib
import inspect
import json
import logging
import os
import sys
import time
from pathlib import Path
from typing import Optional, Sequence, Union

import polars as pl
import yaml

try:  # MCP SDK 2.x
    from mcp.server.mcpserver import MCPServer as _Server
    from mcp.server.mcpserver.exceptions import ToolError as _ToolError
except ImportError:  # MCP SDK 1.x, where the same class was called FastMCP
    from mcp.server.fastmcp import FastMCP as _Server
    from mcp.server.fastmcp.exceptions import ToolError as _ToolError

from ..delta import (anomaly, distance, export, line_clustering, log_root, masking, scoring,
                     sequence, split, visualize, vocabulary)
from ..loaders import DEFAULT_MAX_DETECT_FILES
from . import crash, formatting
from .session import SessionStore

logger = logging.getLogger(__name__)

mcp = _Server("loglead", instructions="""\
Compares log folders (test runs, deployments, nodes -- any set of logs that
belong together) to find which one looks wrong.
Start with peek_log_root to see what is on disk without loading it -- it also
says when a path is one big log file rather than a set of log folders, which
split_log_file turns into slices you can compare. Then open_log_root, and drill
down through folder-name, folder-content, file-content, and line-content, in
that order.

1) Start by finding a good mask pattern if the default masking does not suit your log root.
Run new_tokens over a couple of known good log folders. If you see token-wise differences,
they are a good indication of what needs to be masked. Once you have a good mask pattern,
run remask_log_root. Ensure your mask matches your target. When finding execution anomalies,
you want to mask things like IP addresses. If you are searching for security anomalies, you might
want to keep IP addresses. Masking too much or too little will cause problems. 

2) Then work top down.
Top-level approaches are statistical machine learning approaches. The intended path is: folder/file/line, 
and in tools, distance_* or anomaly_* functions. Both distance and anomaly functions return a threshold_score, 
if you pass clean baseline.
First, look at the folder level to see which folder is the outlier, then the same at the file
level within that folder to see which file is the outlier, then at the line
level within that file to see which lines are the outliers. It is recommended
to run line-level anomaly detection and look at lines that have high
anomaly scores.

3) Other tools 
- log_line_clustering that clusters lines and profiles how often each cluster occurs (fuzzy diff) 
in baseline and target. 
- new_tokens  lists the words a log folder has that
baseline folders never have, and filter_log_lines(new_tokens_vs=..., only_new=True)
shows the lines they are on. read_bucket_lines opens a log_line_clustering bucket
and shows every line in it.
- sequence_line_event_prediction learns the order of events in baseline folders and 
predicts the next event in a sequence. familiar lines skipped, repeated, or out of sequence
- plot tools can be usefull for user needing visualizations. 

4) Remember to search for distributional pattern anomalies, order anomalies and point anomalies.

5) Try also relaxing the mask. Too tight mask can miss anomalies.

Write custom scripts only as last resort. The tools listed here are faster as they run on top of
Rust and are optimized for speed. Custom scripts will be slower and will not scale to large log folders.
""")

#: Set by main(); tests and demos construct their own.
STORE = SessionStore()

#: Crash log for whatever cache directory STORE points at. See crash_log().
_CRASH_LOG = None

#: A log folder selector: an exact name, "ALL", an int N, a "Prefix*" wildcard, or a list.
FolderSelector = Union[str, int, Sequence[str]]

#: A file selector: same forms, resolved against the target log folder's files.
FileSelector = Union[str, int, Sequence[str]]

#: Which figures a plot tool should build: any subset of ``visualize.PLOTS``.
PlotSelector = Sequence[str]


class _NoteCollector(logging.Handler):
    """Collects WARNING+ records logged under 'loglead' during one tool call, so they can be
    added to the result's ``notes`` (docs/logging.md §6). The logger's own level is left alone;
    only this handler is scoped to WARNING and only for the call's duration."""

    def __init__(self):
        super().__init__(level=logging.WARNING)
        self.messages = []

    def emit(self, record):
        self.messages.append(self.format(record))


def _add_warning_notes(result, messages):
    seen = []
    for message in messages:
        if message not in seen:
            seen.append(message)
    if not seen:
        return
    notes = list(result.get("notes") or [])
    notes.extend(seen[:10])
    if len(seen) > 10:
        notes.append(f"{len(seen) - 10} more warning(s) on the server's stderr.")
    result["notes"] = notes


def tool(fn):
    """Register a function as an MCP tool, keep stdout clean, and time it.

    LogLead and the libraries it uses print a lot of messages while running --
    warnings, status notes, and so on. Normally that's fine, but the stdio
    connection to the MCP client also uses stdout to send its own messages, so
    any of these extra prints would corrupt that connection. This wrapper sends
    them to stderr instead, where they're harmless.

    It also puts ``elapsed_seconds`` on every result.

    And it is where a call is written down before it runs, so that a call which
    *never returns* -- the OOM killer takes the whole process, uncatchably, and
    the connection dies with it -- can still be named afterwards. See
    :mod:`loglead.mcp.crash`. That costs one small file written and removed per
    call, ~0.2ms, against 3ms for the cheapest tool there is;
    ``LOGLEAD_MCP_CRASH_LOG=0`` turns it off.

    The wrapper is what gets returned, so direct Python callers -- the demo,
    :func:`run_config`, the tests -- get the same behaviour an MCP client does.
    """
    signature = inspect.signature(fn)

    @functools.wraps(fn)
    def wrapper(*args, **kwargs):
        started = time.perf_counter()
        recorder = crash_log()
        _record_call(recorder, fn.__name__, signature, args, kwargs)
        collector = _NoteCollector()
        loglead_logger = logging.getLogger("loglead")
        loglead_logger.addHandler(collector)
        try:
            with contextlib.redirect_stdout(sys.stderr):
                result = fn(*args, **kwargs)
        finally:
            loglead_logger.removeHandler(collector)
            # A raised exception is not a crash: the client was told about it.
            # Only a call that never reaches here leaves its breadcrumb behind.
            recorder.finish_call()
        if isinstance(result, dict):
            result.setdefault("elapsed_seconds", round(time.perf_counter() - started, 2))
            _report_crashes(recorder, result)
            _add_warning_notes(result, collector.messages)
        return result

    @functools.wraps(wrapper)
    def reported(*args, **kwargs):
        try:
            return wrapper(*args, **kwargs)
        except _ToolError:
            raise
        except Exception as exc:
            logger.info("Tool %s failed", fn.__name__, exc_info=True)
            raise _ToolError(f"{type(exc).__name__}: {exc}") from exc

    mcp.tool()(reported)
    return wrapper


def crash_log():
    """The crash log for whatever cache directory ``STORE`` is using.

    Rebuilt when ``STORE`` is replaced -- ``main()``, the tests, the demo -- so
    the ledger always sits beside the parquet cache whose recovery advice it
    gives. It sweeps on first use, so a report is ready even when nobody called
    :meth:`crash.CrashLog.sweep` at startup.
    """
    global _CRASH_LOG
    if _CRASH_LOG is None or _CRASH_LOG.cache_dir != STORE.cache_dir:
        _CRASH_LOG = crash.CrashLog(STORE.cache_dir)
    return _CRASH_LOG


def _record_call(recorder, name, signature, args, kwargs):
    """Write the breadcrumb for one call, with its arguments and its session.

    The *effective* arguments are recorded rather than the ones the caller
    spelled out, because the expensive defaults are exactly the ones nobody
    passes: ``target_folder`` defaults to ``"ALL"`` and would otherwise be
    absent from the record of the call it killed. Which ones were explicit is
    kept alongside, so a report can quote the call as it was written.
    """
    if not recorder.enabled:
        return
    try:
        bound = signature.bind_partial(*args, **kwargs)
        explicit = list(bound.arguments)
        bound.apply_defaults()
        effective = dict(bound.arguments)
    except TypeError:  # a malformed call the tool itself is about to reject
        explicit, effective = list(kwargs), dict(kwargs)
    session = None
    if effective.get("session_id"):
        try:
            session = STORE.get(effective["session_id"])
        except Exception:  # an unknown id is the tool's error to raise, not ours
            session = None
    recorder.start_call(name, effective, explicit, session, effective.get("path"))


def _open_log_root_defaults():
    """``open_log_root``'s own defaults, read from its signature rather than copied."""
    return {name: parameter.default
            for name, parameter in inspect.signature(open_log_root).parameters.items()
            if parameter.default is not inspect.Parameter.empty}


def _recovery_call(record):
    """A ready-to-run ``open_log_root`` that brings the dead session back.

    Only the arguments that differ from the defaults, plus the path and the
    session id: a fifteen-argument call is not one a client will read. An
    argument the breadcrumb had to cut short is left out and named, since a
    truncated folder_names would rename twenty log folders of five thousand.
    """
    open_args = record.get("open_args")
    if not open_args:
        return None
    defaults = _open_log_root_defaults()
    truncated = set(record.get("truncated_args") or ())
    keys = [key for key, value in open_args.items()
            if key not in truncated
            and (key in ("path", "session_id") or key not in defaults
                 or ((value or defaults[key]) and value != defaults[key]))]
    call = crash.render_call("open_log_root", open_args, keys)
    if truncated:
        call += f" (then re-apply {', '.join(sorted(truncated))}, too long to record here)"
    return call


def _report_crashes(recorder, result):
    """Put any unreported crash in front of the model, once, on the next result.

    Notes rather than an error, because there is nothing to attach an error to:
    the call that died was never answered and its connection is gone. This is
    the first moment the server can say anything at all, whichever tool it
    happens to be answering.
    """
    records = recorder.take_pending()
    if not records:
        return
    result["notes"] = (crash.crash_notes(records, _recovery_call)
                       + list(result.get("notes") or []))
    result["server_crash"] = [crash.summarize(record) for record in records[-3:]]


def _write(session, df, analysis, level, **name_parts):
    """Persist a full result table and return its path."""
    stem = export.build_file_name(analysis=analysis, level=level, **name_parts)
    return export.write_table(df, str(session.output_dir), stem, session.table_format)


# --------------------------------------------------------------------------- #
# Log root / session
# --------------------------------------------------------------------------- #

@tool
def peek_log_root(
    path: str,
    filename_pattern: str = "*.log",
    probe_files: int = 5,
    sample_lines: int = 5,
    max_children: int = 50,
    max_file_names: int = 20,
) -> dict:
    """Look at a directory without loading it. Call this before open_log_root.

    Reports how many log folders and files are there, how big they are, what
    they are called, what format they look like, and what a few of the actual
    log lines say -- by stat'ing the files and reading a few hundred lines,
    never by parsing them. open_log_root reads everything and can take minutes;
    this takes under a second and tells you whether it is worth it.

    `file_names` groups the files by name with the digits collapsed, e.g.
    978 files named `container_#_#_#_#.log`. One shape means one kind of file,
    and open_log_root's default format sampling can speak for all of them;
    several shapes mean the log root may hold several formats, so check what
    `probed` says about each and consider max_detect_files=0 or a pinned
    format.

    Point it at a directory holding several datasets and it lists each of them,
    so you can see what is available before choosing one. Point it at a single
    log file and it says so: one file is one log folder, and every analysis here
    compares log folders against each other, so a single file has to be cut into
    slices first with split_log_file.

    Read `notes` in the result -- it says what is wrong or what to do next.

    Args:
        path: A directory, or a single log file.
        filename_pattern: Glob deciding which files count. The same pattern you
            would pass to open_log_root, so a peek reporting zero files is
            telling you that open_log_root would find none either.
        probe_files: How many files to detect the format of and sample lines
            from. The largest file of each distinct file-name shape is taken
            first, so two kinds of file get one probe each.
        sample_lines: Raw log lines returned per probed file.
        max_children: Subdirectories listed.
        max_file_names: File-name shapes listed in `file_names`.
    """
    return log_root.peek_log_root(
        path,
        filename_pattern=filename_pattern,
        probe_files=probe_files,
        sample_lines=sample_lines,
        max_children=max_children,
        max_file_names=max_file_names,
    )


def _split_out_dir(path, n_slices, by):
    """Where a split goes when the caller does not say.

    Keyed on the source file's fingerprint and the split parameters, so asking
    for the same split twice reuses the slices instead of rewriting them -- the
    same bargain SessionStore's parquet cache makes, and worth more here, since
    the slices are a second copy of the log on disk.
    """
    stat = os.stat(path)
    payload = "|".join([
        os.path.abspath(path), str(stat.st_size), f"{stat.st_mtime:.0f}", str(n_slices), by,
    ])
    digest = hashlib.sha256(payload.encode()).hexdigest()[:16]
    stem = os.path.splitext(os.path.basename(path))[0]
    return STORE.cache_dir / "splits" / f"{stem}-{digest}"


@tool
def split_log_file(
    path: str,
    n_slices: int = 10,
    by: str = "lines",
    out_dir: Optional[str] = None,
    stem: Optional[str] = None,
    refresh: bool = False,
) -> dict:
    """Cut one big log file into slices, so it can be analysed as a log root.

    Every analysis here compares log folders against each other, so a single log
    file -- one long stream of lines -- has nothing to compare and cannot be
    analysed as it stands. Cutting it into slices gives it something: the slices
    become log folders, and asking which slice looks unlike the others is asking
    whether the log changed part way through.

    The slices are written side by side as `<name>_slice_000.log`,
    `<name>_slice_001.log`, ... in one directory, which is itself a log root --
    pass that directory to open_log_root next. Nothing is read into memory, so
    the file can be far larger than RAM.

    Splitting the same file the same way twice reuses the slices already on
    disk rather than writing them again.

    Because each slice is one file in its own log folder, the folder-level
    tools are the ones to use on a split file: distance_folder_content,
    anomaly_folder_content and plot_folder_content. The file-level and
    line-level tools (distance_file_content, anomaly_file_content,
    log_line_clustering, anomaly_line_content) match files by name across log
    folders, and no two slices share a file name, so they find nothing here.

    Args:
        path: The log file to cut. A .gz is decompressed on the way in.
        n_slices: How many slices. More slices means finer resolution on where
            the log changed, and less text in each one to judge it by.
        by: "lines" gives every slice the same number of log lines, which is
            what makes slices comparable; "bytes" gives them the same size on
            disk in a single pass, which is faster but leaves the line counts
            uneven wherever line lengths vary.
        out_dir: Where to write the slices. Defaults to a directory beside the
            session cache, named after the file and the split.
        stem: Name the slices after this instead of the file's own name.
        refresh: Split again even if these slices already exist.
    """
    source = os.path.abspath(os.path.expanduser(path))
    if not os.path.isfile(source):
        raise FileNotFoundError(
            f"Not a file: {source}. split_log_file cuts up one log file; a directory of logs is "
            f"already a log root, so pass it to open_log_root instead."
        )
    chosen = Path(os.path.expanduser(out_dir)) if out_dir else _split_out_dir(
        source, n_slices, by
    )
    # The manifest is written beside the slices so a reused split reports the
    # same thing a fresh one does, line counts included, without reading them
    # back. It also makes a half-written split visible: slices with no manifest
    # are not treated as a usable result.
    record = chosen / "split_manifest.json"
    reused = record.is_file() and not refresh
    if reused:
        manifest = json.loads(record.read_text())
        # The stored one is how long the original split took; this call did
        # not split anything, and @tool fills in what it actually cost.
        manifest.pop("elapsed_seconds", None)
    else:
        # Clearing the directory first is only safe when we picked it: it is
        # ours, keyed on this exact split. A caller-supplied out_dir that
        # already holds something raises instead, unless refresh says otherwise.
        manifest = split.split_log_file(
            source, str(chosen), n_slices=n_slices, by=by, stem=stem,
            overwrite=out_dir is None or refresh,
        )
        record.write_text(json.dumps(manifest, indent=2))
    manifest["reused_existing_slices"] = reused
    manifest["notes"] = [
        f"These slices are a log root. Open it with "
        f"open_log_root(path={str(chosen)!r}) to analyse them.",
        "Each slice is one file in its own log folder, so the log folders are named after the "
        "files, extension included (e.g. 'BGL_slice_000.log'). set_folder_names can rename them.",
        "Compare the slices with distance_folder_content, anomaly_folder_content or "
        "plot_folder_content. The file-level and line-level tools match files by name across log "
        "folders, and no two slices share a name, so those come back empty.",
    ]
    return manifest


@tool
def open_log_root(
    path: Union[str, Sequence[str]],
    filename_pattern: str = "*.log",
    format: str = "auto",
    max_detect_files: int = DEFAULT_MAX_DETECT_FILES,
    mask: bool = True,
    mask_pattern: str = masking.DEFAULT_PATTERN,
    parsers: Optional[Sequence[str]] = None,
    file_name_normalizer: str = "none",
    min_file_size: int = 0,
    output_dir: Optional[str] = None,
    table_format: str = "csv",
    session_id: Optional[str] = None,
    refresh: bool = False,
    folder_names: Optional[dict] = None,
    keep_original_folder_name: bool = True,
) -> dict:
    """Load a log root -- a directory of log folders -- into a session.

    A **log folder** is any set of logs that belong together, be it a test run,
    a day, or a release -- it's the unit that gets compared against the rest.
    If `path` has subdirectories, each one is a log folder, and can hold
    several files (e.g. one folder per test run). If a file sits directly in
    `path` instead, with no subdirectory, that single file is its own log
    folder (e.g. one file per block id, compared file-to-file). A log root can
    have both kinds at once. Files are matched by name across log folders. Do
    this once, then run as many analyses against the returned `session_id` --
    nothing is re-read or re-parsed.

    Args:
        path: The log root directory. Its subdirectories are log files or log
            folders. Pass a list of directories, e.g.
            ["/data/Labeled", "/data/Hidden_Group_1"], when the log folders
            you want to compare are not siblings under one path -- each root
            keeps its own subdirectories as its own log folders, but folder
            names get
            prefixed with that root's directory name (a run named "correct_1"
            under .../Labeled becomes folder "Labeled/correct_1") so a
            same-named folder under a different root is never pooled with it.
            The given directories' own names must therefore be distinct.
            Passing their common ancestor instead does not give the same
            result even when one exists: a log folder is only ever an
            *immediate* subdirectory of `path`, so opening .../LO2-Challenge
            (the parent of both "Labeled" and "Hidden_Group_1") would treat
            each of those two as one giant log folder, losing the individual
            runs inside them.
        filename_pattern: Glob applied inside each log folder.
        format: How to read the files. The default, "auto", looks at each file
            and guesses its format. Check the result's `detected_formats`
            field to see what it guessed, since that's the only place a wrong
            guess shows up. To skip guessing, name a format instead: "raw" (plain text,
            one line per log entry), "json", "syslog", "logfmt", "access_log",
            "delimited". For a more exact match, add a known layout after a
            slash, e.g. "json/nginx_json", "delimited/zeek",
            "access_log/combined", "syslog/rfc5424". These are the same names
            `detected_formats` reports, so you can take a guess it made and
            feed it back in to force every file to use it.
        max_detect_files: With format="auto", how many files to look at before
            reading the rest the same way. Detection costs a read per file, so
            a log root of thousands of files -- one per block, one per slice --
            would spend minutes on it; the files probed are spread over the
            distinct file-name shapes, since files of different formats are
            nearly always named differently. peek_log_root's `file_names` says
            how many shapes there are. Pass 0 to detect every file, which is
            worth it when one odd file among thousands would have to be read
            differently. Ignored unless format="auto".
        mask: Replace volatile tokens (ids, IPs, timestamps, hex) with
            placeholders. Almost always wanted.
        mask_pattern: A built-in -- "merged" (the default, every per-dataset
            mask below in one), a per-dataset mask ("hdfs", "bgl", "lo2", "zeek",
            ...; see list_mask_patterns), or LogDelta's "myllari_extended",
            "myllari", "drain_loglead", "drain_orig" -- or the name of a pattern
            registered earlier with register_mask_pattern, to use your own
            regexes instead of or on top of a built-in one. See
            list_mask_patterns for what is available.
        parsers: Template log parsers to run up front, e.g. tipping ["tip"] or ["drain"].
        file_name_normalizer: "none", or "strip_folder_id" when file names embed
            the folder id (Hadoop container logs do). Without it, file-level and
            line-level analyses find no files in common between log folders.
        min_file_size: Skip files this size or smaller, in bytes.
        output_dir: Where result tables and plots are written.
        table_format: "csv" (tab-separated, drops list columns) or "xlsx".
        session_id: Choose your own handle instead of a generated one.
        refresh: Ignore any cached parquet and re-read from disk.
        folder_names: Pass new folder names as dict. Often log folders names are ids
            dates which hard for humans to track. This allows renaming them so 
            they make sense: {folder name: meaningful name}, e.g.
            {"application_1445062781478_0012": "PageRank_MachineDown"} or
            {"logs_2024_11_04": "FailingRunThursday"} Where the meaningful names come from is up to
            you -- a ground-truth label file shipped with the dataset, a
            deployment log, or your own knowledge of what each one was. Can also
            be applied later with set_folder_names.
        keep_original_folder_name: append the folder name to the name you gave, so
            log folders stay traceable and multi-part names line up with
            group_by_indices. Pass False to use the given name.
    """
    session, info = STORE.open(
        path=path,
        filename_pattern=filename_pattern,
        format=format,
        max_detect_files=max_detect_files,
        mask=mask,
        mask_pattern=mask_pattern,
        parsers=parsers or (),
        file_name_normalizer=file_name_normalizer,
        min_file_size=min_file_size,
        output_dir=output_dir,
        table_format=table_format,
        session_id=session_id,
        refresh=refresh,
        folder_names=folder_names,
        keep_original_folder_name=keep_original_folder_name,
    )
    summary = session.summary()
    summary.update(info)
    folders = session.folders
    summary["folders"] = folders[:50]

    notes = []
    # Before anything about this open: what this log root did to a previous
    # process. It outlives the restart that found it, so a client meeting this
    # log root for the first time is warned too.
    history = crash_log().history(crash.root_key(session.roots))
    if history:
        summary["previous_crashes"] = [crash.summarize(record) for record in history[-3:]]
        notes.append(crash.history_note(history))
    if len(folders) > 50:
        notes.append(f"{len(folders)} log folders total; first 50 listed. "
                     "Use describe_log_root for the rest.")
    # "text/<format>" is timestamped text and a good outcome; a bare "text" is the fallback that
    # matched nothing, which is the one case worth naming a format by hand for.
    probed = info.get("probed_files")
    n_read = sum(summary.get("detected_formats", {}).values())
    if probed is not None and probed < n_read:
        notes.append(f"The format was detected from {probed} of the {n_read} files and applied to "
                     f"all of them -- they agreed, but files that were not probed could still "
                     f"differ. Re-open with max_detect_files=0 to detect every file, or with "
                     f"format= to pin one.")
    unmatched = summary.get("detected_formats", {}).get("text", 0)
    if unmatched:
        notes.append(f"{unmatched} file(s) matched no known format and were read as plain text, "
                     f"one event per line. Pass format= explicitly if they are structured.")
    if info.get("dropped_rows"):
        notes.append(f"{info['dropped_rows']} row(s) dropped: null message or undecodable "
                     f"characters.")
    if notes:
        summary["notes"] = notes
    return summary


@tool
def register_mask_pattern(
    name: str,
    patterns: Sequence[dict],
    base: Optional[str] = None,
    description: Optional[str] = None,
    overwrite: bool = False,
) -> dict:
    """Define a named, reusable mask pattern for use as open_log_root's mask_pattern.

    Once registered, use `name` anywhere `mask_pattern` is accepted --
    including in a later open_log_root call for a log root you have not
    opened yet.

    Args:
        name: How this pattern is referenced later. Letters, digits, "_" and
            "-" only; cannot reuse a built-in name (merged, the per-dataset
            masks, myllari_extended, myllari, drain_loglead, drain_orig).
        patterns: `[{"replacement": "${start}<APP_ID>${end}", "regex": "..."}, ...]`,
            applied in this order. Wrap the part that must survive in named
            groups `start`/`end` the way the built-ins do (see
            list_mask_patterns for examples) so text next to the match is not
            eaten by it.
        base: An existing pattern name (built-in or already-registered) whose
            patterns run first; `patterns` is appended after it. Leave unset
            to define `name` from scratch, with no built-in patterns applied.
        description: Free text noting what this pattern is for, returned by
            list_mask_patterns.
        overwrite: Replace an existing registration with this name. Without
            it, registering an existing name is an error -- open_log_root
            sessions already opened with the old version keep it (they cache
            what they resolved at open time); only a later open_log_root call
            picks up the change.
    """
    record = STORE.mask_registry.register(
        name, patterns, base=base, description=description, overwrite=overwrite
    )
    record["notes"] = [
        f"{len(record['patterns'])} pattern(s) resolved for {name!r}. "
        f"Pass mask_pattern={name!r} to open_log_root to use it."
    ]
    return record


@tool
def list_mask_patterns() -> dict:
    """List built-in and registered mask patterns, with what each one matches.

    The per-dataset masks are given as positions in "merged" (with their
    replacement, for reading): every pair they use is there, regex included.
    """
    builtins = {
        pattern_name: [{"replacement": r, "regex": p} for r, p in pattern]
        for pattern_name, pattern in masking.PATTERNS.items()
        if pattern_name not in masking.DATASET_MASKS
    }
    position = {pair: i for i, pair in enumerate(masking.merged)}
    return {
        "builtin": builtins,
        "dataset_masks": {name: [{"merged_index": position[pair], "replacement": pair[0]}
                                 for pair in pattern]
                          for name, pattern in masking.DATASET_MASKS.items()},
        "custom": STORE.mask_registry.list_records(),
    }


@tool
def remask_log_root(session_id: str, mask_pattern: str) -> dict:
    """Apply a different mask to an already-open log root, keeping the session_id.

    Drops the columns derived from the old masked text -- parsed event ids,
    words, trigrams -- and discards stashed results. A pattern this log root
    already has a cached copy of is restored with the columns that copy held;
    any other pattern is computed fresh.

    Args:
        session_id: Handle from open_log_root.
        mask_pattern: A built-in name ("merged", a per-dataset mask such as
            "hdfs", or LogDelta's "myllari_extended") or one registered with
            register_mask_pattern. A session opened with mask=False can be
            given a mask this way.
    """
    session, info = STORE.remask(session_id, mask_pattern)
    summary = session.summary()
    summary.update(info)

    notes = [f"Masked with {mask_pattern!r}. Analyses using mask=True now see the new text."]
    if info["restored_from_cache"]:
        notes.append(
            "This mask had been used on this log root before, so everything computed under it "
            "came back with it: the parsed event ids, words and trigrams it already had are "
            "ready to use, and need no recomputing."
        )
    if info["dropped_columns"]:
        notes.append(
            f"Dropped {len(info['dropped_columns'])} column(s) derived from the old "
            f"masking: {', '.join(info['dropped_columns'])}. They are recomputed on "
            f"demand by the next analysis that needs them."
        )
    if info["discarded_results"]:
        notes.append(
            f"Discarded {len(info['discarded_results'])} stashed result(s) computed under "
            f"the old mask ({', '.join(info['discarded_results'])}). Re-run the analyses "
            f"whose answers you still need."
        )
    summary["notes"] = notes
    return summary


@tool
def list_log_roots() -> dict:
    """List every open session with its size and what has been computed."""
    return {"sessions": STORE.list()}


@tool
def describe_log_root(session_id: str, include_files: bool = False) -> dict:
    """Report the log folders, file counts, and line counts of an open log_root.

    Args:
        session_id: Handle from open_log_root.
        include_files: Also list every distinct file name and how many log folders
            contain it. Useful for picking a `target_files` value.
    """
    session = STORE.get(session_id)
    aggs = [pl.col("file_name").n_unique().alias("n_files"), pl.len().alias("n_lines")]
    columns = ["folder", "file_name"]
    if "folder_original" in session.df.columns:
        # Show what each log folder is called on disk, so a new name can still be
        # traced back to its folder.
        aggs.append(pl.col("folder_original").first().alias("folder_original"))
        columns.append("folder_original")
    
    per_folder = session.df.select(columns).group_by("folder").agg(aggs).sort("folder")
    out = session.summary()
    out["folders_detail"] = per_folder.to_dicts()

    if include_files:
        per_file = (
            session.df.select("file_name", "folder").group_by("file_name")
            .agg([pl.col("folder").n_unique().alias("n_folders"), pl.len().alias("n_lines")])
            .sort("n_folders", descending=True)
        )
        out["files_detail"] = per_file.to_dicts()
        out["notes"] = [
            "Files present in many log folders are the comparable ones; a file "
            "present in only one has nothing to compare against in "
            "distance_file_content, anomaly_file_content, log_line_clustering, "
            "or anomaly_line_content, which all pair a file with its namesake in "
            "another log folder."
        ]
    return out


@tool
def set_folder_names(
    session_id: str, folder_names: dict, keep_original_folder_name: bool = True
) -> dict:
    """Give log folders meaningful names in place of their directory names.

    A log folder is named after the directory it was read from, and that is what
    every plot legend, result row and output file is labelled with -- so a tree
    of `application_1445062781478_0012` directories is hard to follow. The new
    name can be anything useful: a ground-truth label like `PageRank_MachineDown`
    if the dataset ships one, or simply something descriptive like
    `FailingRunThu`. Where those names come from is up to you; datasets record
    this kind of thing in wildly different ways, if at all.

    Nothing on disk is renamed. The folder name is kept in a `folder_original`
    column, and because names are always applied to the original, calling this
    again replaces the previous mapping rather than stacking onto it.

    Keeping the folder name as a suffix makes two other things work:
    `group_by_indices=[0, 1]` on the plot tools groups by `PageRank_MachineDown`,
    and `baseline_folders` accepts wildcards like `"PageRank_Normal*"`.

    Nothing is re-read or re-parsed -- every column computed so far is kept.

    Args:
        session_id: Handle from open_log_root.
        folder_names: {directory name: meaningful name}. Log folders left out keep their
            current name. Folder names must match the log root exactly; unknown
            ones are an error.
        keep_original_folder_name: append the folder name, giving
            `PageRank_MachineDown_application_1445062781478_0012`. Pass False to
            use the given name verbatim, e.g. just `FailingRunThu`; the resulting
            names must still be unique.
    """
    session, info = STORE.set_folder_names(session_id, folder_names, keep_original_folder_name)
    folders = session.folders
    return {
        "session_id": session_id,
        "named": info["named"],
        "unnamed": len(info["unnamed"]),
        "folders": folders[:50],
        "notes": (
            [f"{len(info['unnamed'])} log folder(s) kept their directory name, "
             f"e.g. {info['unnamed'][:3]}."] if info["unnamed"] else []
        ),
    }


@tool
def close_log_root(session_id: str) -> dict:
    """Close a session and free its memory. The parquet cache is kept."""
    return {"closed": STORE.close(session_id)}


def _selected_lines(session, folder: str, file_name: str) -> pl.DataFrame:
    selected = session.df.filter(
        (pl.col("folder") == folder) & (pl.col("file_name") == file_name)
    ).with_row_index("line_number")
    if selected.height == 0:
        raise ValueError(
            f"No lines for folder={folder!r} file={file_name!r}. "
            "Check describe_log_root for valid names."
        )
    return selected


@tool
def read_log_lines(
    session_id: str,
    folder: str,
    file_name: str,
    offset: int = 0,
    limit: int = 100,
    masked: bool = False,
) -> dict:
    """Read actual log lines. Use this to see the evidence behind a score.

    For lines filtered by new/unseen tokens, use filter_log_lines instead.

    Args:
        session_id: Handle from open_log_root.
        folder: Log folder name.
        file_name: File name, relative to its log folder.
        offset: First line to return, 0-based.
        limit: How many lines (capped at 500).
        masked: Return the masked text instead of the raw message.
    """
    session = STORE.get(session_id)
    column = "e_message_normalized" if masked else "m_message"
    if column not in session.df.columns:
        raise ValueError(f"Column {column!r} is not available in this session.")

    selected = _selected_lines(session, folder, file_name)
    limit = max(1, min(int(limit), 500))
    window = selected.slice(offset, limit).select(["line_number", column])
    return {
        "session_id": session_id,
        "folder": folder,
        "file_name": file_name,
        "total_lines": selected.height,
        "offset": offset,
        "returned": window.height,
        "lines": window.to_dicts(),
    }


@tool
def filter_log_lines(
    session_id: str,
    folder: str,
    file_name: str,
    new_tokens_vs: FolderSelector,
    offset: int = 0,
    limit: int = 100,
    masked: bool = False,
    only_new: bool = False,
    match_file_name: bool = False,
) -> dict:
    """Read log lines annotated with their new tokens. Use this to find suspicious
    lines in a log folder, or to see the evidence behind a new_tokens result.

    Each line lists its new tokens: words that occur in none of the baseline
    log folders. Pass only_new to return just the lines that have new tokens --
    useful for finding suspicious lines if you have set a proper masking.

    Also useful for finding tokens that would need masking. 

    Args:
        session_id: Handle from open_log_root.
        folder: Log folder name.
        file_name: File name, relative to its log folder.
        new_tokens_vs: Baseline log folders -- "ALL", a list, an int N, or
            "Prefix*". Point it at known-good folders when you have them: a word
            that also occurs in a baseline folder is not new. Words come from
            the masked text when the session is masked.
        offset: First line to return, 0-based. With only_new, counted among the
            lines that have new tokens.
        limit: How many lines (capped at 500).
        masked: Return the masked text instead of the raw message.
        only_new: Return only lines with at least one new token.
        match_file_name: Compare against the same-named file in the baseline
            folders only, rather than all their files.
    """
    session = STORE.get(session_id)
    column = "e_message_normalized" if masked else "m_message"
    if column not in session.df.columns:
        raise ValueError(f"Column {column!r} is not available in this session.")

    _, field = session.ensure_content(session.masked, "Words")
    session.flush()

    selected = _selected_lines(session, folder, file_name)
    limit = max(1, min(int(limit), 500))
    result = {
        "session_id": session_id,
        "folder": folder,
        "file_name": file_name,
        "total_lines": selected.height,
        "offset": offset,
    }

    _, baseline = log_root.prepare_folders(session.df, folder, new_tokens_vs)
    vocab = vocabulary.baseline_vocabulary(
        session.df, baseline, field, match_file_name, session.cached_vocabulary
    )
    if match_file_name and vocab.filter(pl.col("file_name") == file_name).height == 0:
        raise ValueError(
            f"No baseline log folder has a file named {file_name!r}. Leave "
            "match_file_name unset to compare against all their files."
        )
    annotated = vocabulary.annotate(selected, vocab, field)
    has_new = annotated.filter(pl.col("new_tokens").list.len() > 0)
    window = ((has_new if only_new else annotated)
              .slice(offset, limit).select(["line_number", column, "new_tokens"]))
    result.update({
        "n_baseline_folders": len(baseline),
        "lines_with_new_tokens": has_new.height,
        "baseline_vocabulary_size": vocab.height,
    })
    if only_new and offset + window.height < has_new.height:
        result["notes"] = [
            f"Showing {window.height} of {has_new.height} lines with new tokens. "
            "Raise offset for the next page."
        ]
    result.update({"returned": window.height, "lines": window.to_dicts()})
    return result


@tool
def search_log_lines(
    session_id: str,
    pattern: str,
    folders: Optional[Sequence[str]] = None,
    files: Optional[Sequence[str]] = None,
    regex: bool = True,
    ignore_case: bool = False,
    limit: int = 50,
) -> dict:
    """Find log lines matching a pattern, and count matches per log folder.

    The per-folder counts are often the answer on their own: a message that
    appears only in the suspect log folder, or 50x more often there, explains its
    anomaly score.

    Args:
        session_id: Handle from open_log_root.
        pattern: Regex, or a literal substring when regex is False.
        folders: Restrict to these log folders. Defaults to all.
        files: Restrict to these file names. Defaults to all.
        regex: Treat pattern as a regular expression.
        ignore_case: Case-insensitive matching.
        limit: Maximum matching lines returned (capped at 200).
    """
    session = STORE.get(session_id)
    df = session.df
    if folders:
        df = df.filter(pl.col("folder").is_in(list(folders)))
    if files:
        df = df.filter(pl.col("file_name").is_in(list(files)))

    if regex:
        needle = f"(?i){pattern}" if ignore_case else pattern
        matches = df.filter(pl.col("m_message").str.contains(needle))
    elif ignore_case:
        matches = df.filter(
            pl.col("m_message").str.to_lowercase().str.contains(pattern.lower(), literal=True)
        )
    else:
        matches = df.filter(pl.col("m_message").str.contains(pattern, literal=True))

    per_folder = (
        matches.select("folder").group_by("folder").agg(pl.len().alias("matches"))
        .sort("matches", descending=True)
    )
    limit = max(1, min(int(limit), 200))
    sample = matches.select(["folder", "file_name", "m_message"]).head(limit)

    return {
        "session_id": session_id,
        "pattern": pattern,
        "total_matches": matches.height,
        "folders_with_matches": per_folder.height,
        "matches_per_folder": per_folder.to_dicts(),
        "sample": sample.to_dicts(),
        "truncated": matches.height > sample.height,
    }


@tool
def new_tokens(
    session_id: str,
    target_folder: str,
    baseline_folders: FolderSelector = "ALL",
    target_files: FileSelector = "ALL",
    match_file_name: bool = False,
    mask: bool = True,
    content_format: str = "Words",
    max_rows: int = 25,
) -> dict:
    """List the tokens a log folder has that the baseline folders never have.

    A new token is either something that went differently -- an error message,
    an event the others never logged -- or an id, path or number the mask
    missed. The second kind turns up in every log folder; register_mask_pattern
    and remask_log_root remove it.

    One row per new token: how often it occurs, on how many lines and files,
    and the first line it is on. lines_with_new_tokens_pct is the percentage
    of target lines with a new token: one new token on many lines is a
    different finding from many new tokens on one line.

    Fast even on large log roots, and a repeat call reuses the baseline.

    Args:
        session_id: Handle from open_log_root.
        target_folder: Exact log folder name.
        baseline_folders: The baseline -- "ALL", a list, an int N, or
            "Prefix*". Point it at known-good folders when you have them: a
            failure that also happens in a baseline folder puts its words in
            the baseline, and they are no longer new.
        target_files: "ALL", a list, an int N, or a "name*" wildcard.
        match_file_name: Judge each file against the same-named file in the
            baseline folders only. Files no baseline folder has are skipped.
        mask: Take tokens from the masked text.
        content_format: "Words", "3grams", or "Parse-<Algorithm>". With a parser
            each line is one token, its event type, so the rows are new message
            types.
        max_rows: Rows returned inline.
    """
    vocabulary.check_content_format(content_format)
    session = STORE.get(session_id)
    _, field = session.ensure_content(mask, content_format)
    session.flush()
    table, info = vocabulary.new_token_table(
        session.df, target_folder, baseline_folders, target_files, field,
        match_file_name, session.cached_vocabulary,
    )
    level = 3 if match_file_name else 2
    artifact = _write(session, table, "new", level, target_folder=target_folder,
                      baseline_folder="Many", mask=mask, content_format=content_format)

    n_baseline = len(info["baseline_folders"])
    notes = [
        f"A token is new when none of the {n_baseline} baseline log folders has it, so "
        "a failure that also occurs in a baseline folder is not new. Point "
        "baseline_folders at known-good log folders when you have them.",
        "Tokens that are ids, paths or numbers are gaps in the mask rather than findings: "
        "register_mask_pattern (base= the current pattern), then remask_log_root.",
        f'See them in context with read_log_lines(session_id="{session_id}", '
        f'folder="{target_folder}", file_name=<file_name>, '
        f"new_tokens_vs={json.dumps(baseline_folders)}, only_new=True"
        + (", match_file_name=True)." if match_file_name else ")."),
    ]
    if table.height == 0:
        notes.insert(0, "Nothing new: every token of the target also occurs in the "
                        "baseline log folders.")
    if info["skipped_files"]:
        notes.append(f"{len(info['skipped_files'])} target file(s) skipped: no baseline "
                     "log folder has a file of that name.")
    return formatting.result(
        session, "new_tokens", level,
        {"target_folder": target_folder, "baseline_folders": baseline_folders,
         "target_files": target_files, "match_file_name": match_file_name, "mask": mask,
         "content_format": content_format},
        table, artifact, max_rows, sort_by=["count"], notes=notes,
        extra={
            "n_baseline_folders": n_baseline,
            "n_target_files": len(info["target_files"]),
            "skipped_files": info["skipped_files"][:20],
            "n_lines": info["n_lines"],
            "lines_with_new_tokens": info["lines_with_new_tokens"],
            "lines_with_new_tokens_pct": (info["lines_with_new_tokens"] / info["n_lines"] * 100
                                          if info["n_lines"] else 0.0),
            "new_token_occurrences": info["new_token_occurrences"],
            "baseline_vocabulary_size": info["baseline_vocabulary_size"],
        },
    )


# --------------------------------------------------------------------------- #
# Result tables
# --------------------------------------------------------------------------- #

#: What ``where`` clauses may say. Structured triples rather than an expression
#: string, because the clause arrives from a model and nothing here evaluates
#: what it is handed -- the same reason masking patterns resolve by name only.
#: Each lambda takes a Polars column expression ``col`` and a literal ``value``,
#: and returns a boolean Polars expression. ``_where_expr`` below builds ``col``
#: as ``pl.col(column)`` and passes the result to ``DataFrame.filter()``.
_QUERY_OPS = {
    "==": lambda col, value: col == value,
    "!=": lambda col, value: col != value,
    "<": lambda col, value: col < value,
    "<=": lambda col, value: col <= value,
    ">": lambda col, value: col > value,
    ">=": lambda col, value: col >= value,
    "in": lambda col, value: col.is_in(list(value)),
    "not_in": lambda col, value: ~col.is_in(list(value)),
    "contains": lambda col, value: col.cast(pl.Utf8).str.contains(str(value), literal=True),
    "is_null": lambda col, value: col.is_null(),
    "not_null": lambda col, value: col.is_not_null(),
}


def _where_expr(df, clause):
    """Turn one ``[column, op, value]`` triple into a Polars predicate."""
    if not isinstance(clause, (list, tuple)) or len(clause) != 3:
        raise ValueError(
            f"Each where clause is [column, operator, value]; got {clause!r}."
        )
    column, op, value = clause
    if column not in df.columns:
        raise ValueError(
            f"No column {column!r} in this result. Columns: {', '.join(df.columns)}."
        )
    if op not in _QUERY_OPS:
        raise ValueError(
            f"Unknown operator {op!r}. Use one of: {', '.join(_QUERY_OPS)}."
        )
    return _QUERY_OPS[op](pl.col(column), value)


@tool
def query_result(
    session_id: str,
    result_id: str,
    where: Optional[Sequence[Sequence]] = None,
    sort_by: Optional[str] = None,
    descending: bool = True,
    max_rows: int = 25,
    offset: int = 0,
) -> dict:
    """Filter the full table an earlier analysis produced.

    Every analysis returns `result_id`; the table
    itself stays in the session. Using `result_id` ask for
    the rows that answer your question instead of scrolling. 

    Examples:
        query_result(s, rid, where=[["lines", "<", 5]])
            log folders with fewer than 5 lines.
        query_result(s, rid, where=[["folder", "contains", "PageRank"]])
            one family of log folders, whatever their score.
        query_result(s, rid, where=[["rank_sum", ">", 12]], sort_by="rank_sum")
            every row with rank_sum over 12, sorted highest first.

    Args:
        session_id: Handle from open_log_root.
        result_id: From the result of any analysis tool, e.g. "anomaly_folder_content-1a2b3c4d".
            Results live in the server process only, and only the most recent
            few per session; re-run the analysis if the id has aged out.
        where: Clauses as [column, operator, value], combined with AND.
            Operators: ==, !=, <, <=, >, >=, in, not_in, contains (plain
            substring, no regex), is_null, not_null. The value for `in` /
            `not_in` is a list; for is_null / not_null it is ignored but the
            three-part shape stays, e.g. ["duration", "is_null", null].
        sort_by: Column to order by. Defaults to the order the analysis left,
            which for a ranking is already the meaningful one.
        descending: Sort direction.
        max_rows: Rows returned inline.
        offset: Skip this many matching rows first, to page through them.
    """
    session = STORE.get(session_id)
    analysis, df = session.get_result(result_id)

    matched = df
    for clause in where or []:
        matched = matched.filter(_where_expr(df, clause))
    if sort_by:
        if sort_by not in matched.columns:
            raise ValueError(
                f"No column {sort_by!r} in this result. Columns: {', '.join(df.columns)}."
            )
        matched = matched.sort(sort_by, descending=descending, nulls_last=True)

    offset = max(0, int(offset))
    page = matched.slice(offset, max(0, int(max_rows)))
    records = formatting.rows_to_records(page, page.height)

    notes = []
    if matched.height == 0:
        notes.append(
            "Nothing matched. 'summary' below is the whole table, so you can pick a "
            "threshold that does."
        )
    elif offset + len(records) < matched.height:
        notes.append(
            f"Rows {offset + 1}-{offset + len(records)} of {matched.height} matching "
            f"({df.height} in the table). Raise offset for the next page."
        )
    return {
        "session_id": session_id,
        "analysis": "query_result",
        "source_analysis": analysis,
        "result_id": result_id,
        "n_rows_total": df.height,
        "n_rows_matched": matched.height,
        "offset": offset,
        "sorted_by": sort_by,
        "columns": df.columns,
        "rows": records,
        "truncated": offset + len(records) < matched.height,
        "summary": formatting.numeric_summary(matched if matched.height else df),
        "notes": notes,
    }


# --------------------------------------------------------------------------- #
# Distance
# --------------------------------------------------------------------------- #

_DISTANCE_NOTE = (
    "All measures are distances (larger = more different). rank_sum combines "
    "them scale-free; prefer it over zscore_sum."
)

_DISTANCE_SUBSET_NOTE = (
    "Default measures {missing} did not run ({count} ran: {names}), so rank_sum "
    "here combines {count} measures instead of {total} and is a weaker, "
    "differently-scaled ranking -- not comparable with a default rank_sum. Re-run "
    "with measures unset to add {missing} unless you have a specific reason to "
    "isolate one."
)

#: One measure makes rank_sum a relabelling of that measure, not a combination.
_DISTANCE_SINGLE_MEASURE_NOTE = (
    "With one measure, rank_sum is simply that measure's rank, so it carries none "
    "of the cross-measure agreement it is there to provide."
)


_CLEAN_RANGE_NOTE = (
    "threshold_score above 1 means the target differs from the baseline folders "
    "more than any baseline folder differs from the others; 0 means as much as "
    "a typical one, below 0 less. clean_min/clean_mid/clean_max are the min, median and "
    "max of each baseline folder's median distance to the other baseline folders, "
    "and threshold_score = (target - clean_mid) / (clean_max - clean_mid), "
    "with target the target's median distance to them. This is a clean baseline only if the "
    "baseline folders are known-clean runs. If every target you check lands "
    "inside the clean range, either at least one baseline folder is not really "
    "clean and stretches clean_max, or the targets really are normal; both are "
    "possible, so check which. The per-comparison distances are not inline; "
    "query_result on result_id returns them."
)

_NO_CLEAN_RANGE_NOTE = (
    "No clean_range: it needs at least {minimum} baseline folders, {n} given. "
    "Pass 3 or more known-clean runs as baseline_folders to get one."
)

_FILE_CLEAN_RANGE_NOTE = (
    "Each file has its own clean range, from the baseline folders that have that "
    "file, and threshold_score compares the target's copy of that file with theirs. A "
    "file with fewer than 3 such folders has no clean_range row."
)

_CLEAN_SAMPLE_NOTE = (
    "clean_range comes from {sampled} of the {n} baseline folders, evenly spaced "
    "in name order; threshold_score still uses the target's distance to all {n}. "
    "Pass only known-clean runs as baseline_folders for a range that reflects "
    "clean variation."
)


def _clean_range_notes(clean, n_baseline):
    notes = [_CLEAN_RANGE_NOTE]
    if n_baseline > distance.MAX_CLEAN_FOLDERS:
        notes.append(_CLEAN_SAMPLE_NOTE.format(sampled=distance.MAX_CLEAN_FOLDERS,
                                               n=n_baseline))
    flat = clean.filter(pl.col("threshold_score").is_null())["measure"].unique(
        maintain_order=True).to_list()
    if flat:
        notes.append(
            f"threshold_score is null for {', '.join(flat)}: clean_max equals clean_mid "
            "there, so the baseline folders give no spread to scale by."
        )
    return notes


def _distance_result(session, analysis, level, params, results, artifact, max_rows, sort_by,
                     notes, clean, n_baseline, extra_notes=()):
    """The distance result envelope: rows, or with a clean range the clean_range
    table instead -- per-comparison rows stay queryable through result_id."""
    if clean is None:
        return formatting.result(session, analysis, level, params, results, artifact, max_rows,
                                 sort_by=sort_by, notes=notes)
    notes = [*notes, *_clean_range_notes(clean, n_baseline), *extra_notes]
    records = formatting.rows_to_records(clean, clean.height)
    if "file_name" in clean.columns:
        ranked = clean.sort("threshold_score", descending=True, nulls_last=True)
        records = formatting.rows_to_records(ranked, max_rows)
        if clean.height > len(records):
            clean_id = session.stash_result(f"{analysis}_clean_range", clean)
            notes.append(f"Showing {len(records)} of {clean.height} clean_range rows, "
                         "largest threshold_score first. "
                         + formatting.query_hint(session.session_id, clean_id, clean,
                                                 "threshold_score"))
    payload = formatting.result(session, analysis, level, params, results, artifact, 0,
                                sort_by=sort_by, notes=notes, extra={"clean_range": records})
    del payload["rows"]
    return payload


def _distance_notes(measures, *extra):
    """Standing distance guidance, plus a warning if the caller narrowed ``measures``.

    Mirrors ``_anomaly_notes``: a model narrowing ``measures`` to save time is
    exactly what rank_sum exists to guard against, so the result says so rather
    than leaving it to a docstring the model saw once.
    """
    notes = [_DISTANCE_NOTE]
    used = distance.DEFAULT_MEASURES if measures is None else list(measures)
    missing = [name for name in distance.DEFAULT_MEASURES if name not in used]
    if missing:
        notes.append(_DISTANCE_SUBSET_NOTE.format(
            count=len(used), names=", ".join(used) or "none",
            missing=", ".join(missing), total=len(distance.DEFAULT_MEASURES),
        ))
        if len(used) == 1:
            notes.append(_DISTANCE_SINGLE_MEASURE_NOTE)
    notes.extend(extra)
    return notes


@tool
def distance_folder_filename(
    session_id: str,
    target_folder: str,
    baseline_folders: FolderSelector = "ALL",
    threshold: bool = True,
    max_rows: int = 25,
) -> dict:
    """Compare log folders by which file names they contain. Never opens a file.

    The cheapest signal available. A log folder that
    crashed early might be missing files, one that retried might have extra ones.

    Args:
        session_id: Handle from open_log_root.
        target_folder: Exact log folder name to investigate.
        baseline_folders: The baseline the target is compared against --
            "ALL", a list of names, an int N for the first N, or a "Prefix*"
            wildcard. The target is always excluded. Pass known-clean runs here
            when you have them.
        threshold: Leave True to learn whether the target is abnormal: the
            target is compared against baseline and gets a score per measure
            (threshold_score). Needs 3 or more baseline folders. 0 is a typical
            baseline folder and 1 the most unusual one, so 1 or lower means
            within the baseline range and above 1 outside it; 2 means twice as
            far from typical as the most unusual baseline folder. Around 2 or
            more is most likely an anomaly; just above 1 may still be normal
            variation. Set False when you want the closest matches and not how
            unusual the target is; rows are then returned and nothing extra is
            computed.
        max_rows: Rows returned inline, largest distance (least similar) first.
            Not used when threshold is True. For the closest matches
            instead, call query_result on the returned result_id with
            sort_by="jaccard distance", descending=False.
    """
    session = STORE.get(session_id)
    results = distance.distance_folder_filename(session.df, target_folder, baseline_folders)
    artifact = _write(session, results, "dis", 1, target_folder=target_folder, baseline_folder="Many")
    notes = ["Distances: 1.0 means no file names in common, 0.0 means identical sets."]
    clean = None
    if threshold:
        clean = distance.filename_clean_range(
            session.df, results["baseline_folder"].to_list(), session.cached_clean_range)
        if clean is None:
            notes.append(_NO_CLEAN_RANGE_NOTE.format(minimum=distance.MIN_CLEAN_FOLDERS,
                                                     n=results.height))
        else:
            clean = distance.scale_to_clean_range(results, clean)
    return _distance_result(
        session, "distance_folder_filename", 1,
        {"target_folder": target_folder, "baseline_folders": baseline_folders,
         "threshold": threshold},
        results, artifact, max_rows, "jaccard distance", notes, clean, results.height,
    )


@tool
def distance_folder_content(
    session_id: str,
    target_folder: str,
    baseline_folders: FolderSelector = "ALL",
    mask: bool = True,
    content_format: str = "Words",
    vectorizer: str = "Count",
    measures: Optional[Sequence[str]] = None,
    threshold: bool = True,
    max_rows: int = 25,
) -> dict:
    """Compare log folders by their log text content, with several distance measures.

    The default measures are cosine, jaccard, and containment distance
    (larger = more different); rank_sum/zscore_sum in the result combine them
    scale-free -- prefer rank_sum. Each measure is a pairwise comparison, so
    cost increases with baseline_folders; all three are cheap (matrix ops on
    vectors already built). Compression distance (a bz2 pass over the full
    text) is available but off by default: it gets slow as log folders grow
    and its ranking is less reliable. Containment: 0 when every word of the
    smaller side also appears in the larger one, so a run that stopped early
    can score 0 while cosine and jaccard still see a difference. Like cosine
    and jaccard it is symmetric: swapping target and baseline gives the same
    value.
    Args:
        session_id: Handle from open_log_root.
        target_folder: Exact log folder name to investigate.
        baseline_folders: The baseline the target is compared against --
            "ALL", a list, an int N, or a "Prefix*" wildcard. Pass known-clean
            runs here when you have them.
        mask: Compare masked text. Requires a session opened with mask=True.
        content_format: "Words", "3grams", "Sklearn" (raw text), or
            "Parse-<Algorithm>" such as "Parse-Tip" or "Parse-Drain".
        vectorizer: "Count" or "Tfidf".
        measures: Leave unset. ["cosine", "jaccard", "containment"] then run
            and rank_sum combines them, which is what makes the ranking
            trustworthy. Add "compression" only when explicitly asked for it.
            Compression distance is slow and its ranking is often less reliable.
        threshold: Leave True to learn whether the target is abnormal: the
            target is compared against baseline and gets a score per measure
            (threshold_score). Needs 3 or more baseline folders. 0 is a typical
            baseline folder and 1 the most unusual one, so 1 or lower means
            within the baseline range and above 1 outside it; 2 means twice as
            far from typical as the most unusual baseline folder. Around 2 or
            more is most likely an anomaly; just above 1 may still be normal
            variation. Set False when you want the closest matches and not how
            unusual the target is; rows are then returned and nothing extra is
            computed.
        max_rows: Rows returned inline, largest distance (least similar) first.
            Not used when threshold is True. For the closest matches
            instead, call query_result on the returned result_id with
            sort_by="rank_sum", descending=False.
    """
    session = STORE.get(session_id)
    session.ensure_content(mask, content_format)
    results, session.df = distance.distance_folder_content(
        session.df, target_folder, baseline_folders, mask, content_format, vectorizer,
        measures, session.cached_folder_counts,
    )
    session.flush()
    artifact = _write(
        session, results, "dis", 2, target_folder=target_folder, baseline_folder="Many",
        mask=mask, content_format=content_format, vectorizer=vectorizer,
    )
    params = {"target_folder": target_folder, "baseline_folders": baseline_folders,
              "mask": mask, "content_format": content_format, "vectorizer": vectorizer,
              "measures": measures, "threshold": threshold}
    notes = _distance_notes(measures)
    clean = None
    if threshold:
        clean = distance.clean_range(
            session.df, results["baseline_folder"].to_list(), mask, content_format,
            vectorizer, measures, session.cached_clean_range,
        )
        if clean is None:
            notes.append(_NO_CLEAN_RANGE_NOTE.format(minimum=distance.MIN_CLEAN_FOLDERS,
                                                     n=results.height))
        else:
            clean = distance.scale_to_clean_range(results, clean)
    return _distance_result(
        session, "distance_folder_content", 2, params, results, artifact, max_rows,
        "rank_sum", notes, clean, results.height,
    )


@tool
def distance_file_content(
    session_id: str,
    target_folder: str,
    baseline_folders: FolderSelector = "ALL",
    target_files: FileSelector = "ALL",
    mask: bool = True,
    content_format: str = "Words",
    vectorizer: str = "Count",
    measures: Optional[Sequence[str]] = None,
    threshold: bool = True,
    max_rows: int = 25,
) -> dict:
    """Compare each file against the same-named file in other log folders.

    Only files present in both log folders can be compared -- use
    `describe_log_root(include_files=True)` to see which those are.
    The default measures are cosine, jaccard, and containment distance
    (larger = more different); rank_sum/zscore_sum in the result combine them
    scale-free -- prefer rank_sum. Each measure is a pairwise comparison, so
    cost increases with baseline_folders; all three are cheap (matrix ops on
    vectors already built). Compression distance (a bz2 pass over the full
    text) is available but off by default: it gets slow as log folders grow
    and its ranking is less reliable. Containment: 0 when every word of the
    smaller side also appears in the larger one, so a run that stopped early
    can score 0 while cosine and jaccard still see a difference. Like cosine
    and jaccard it is symmetric: swapping target and baseline gives the same
    value.

    Args:
        session_id: Handle from open_log_root.
        target_folder: Exact log folder name to investigate.
        baseline_folders: The baseline the target is compared against --
            "ALL", a list, an int N, or a "Prefix*" wildcard. Pass known-clean
            runs here when you have them.
        target_files: "ALL", a list of file names, an int N, or a "name*" wildcard.
        mask: Compare masked text.
        content_format: "Words", "3grams", "Sklearn", or "Parse-<Algorithm>".
        vectorizer: "Count" or "Tfidf".
        measures: Leave unset. ["cosine", "jaccard", "containment"] then run
            and rank_sum combines them, which is what makes the ranking
            trustworthy. Add "compression" only when explicitly asked for it.
            Narrowing this weakens rank_sum; do it only to answer a question
            about one measure.
        threshold: Leave True to learn which files are abnormal: every file
            is compared against baseline and gets a score per measure
            (threshold_score). 0 is a typical baseline folder and 1 the most
            unusual one, so 1 or lower means within the baseline range and
            above 1 outside it; 2 means twice as far from typical as the most
            unusual baseline folder. Around 2 or more is most likely an anomaly;
            just above 1 may still be normal variation. Set False when you want
            the closest matches and not how unusual the files are; rows are
            then returned and nothing extra is computed.
        max_rows: Rows returned inline, largest distance (least similar) first,
            or with threshold the scores, highest first. For the closest matches
            instead, call query_result on the returned result_id with
            sort_by="rank_sum", descending=False.
    """
    session = STORE.get(session_id)
    session.ensure_content(mask, content_format)
    results, session.df = distance.distance_file_content(
        session.df, target_folder, baseline_folders, target_files, mask,
        content_format, vectorizer, measures, session.cached_folder_counts,
    )
    session.flush()
    artifact = _write(
        session, results, "dis", 3, target_folder=target_folder, baseline_folder="Many",
        mask=mask, content_format=content_format, vectorizer=vectorizer,
    )
    notes = _distance_notes(measures)
    clean = None
    n_baseline = (results.group_by("file_name").len()["len"].max()
                     if results.height else 0)
    if threshold:
        clean = distance.file_content_clean_range(
            session.df, results, mask, content_format, vectorizer, measures,
            session.cached_clean_range,
        )
        if clean is None:
            notes.append(_NO_CLEAN_RANGE_NOTE.format(minimum=distance.MIN_CLEAN_FOLDERS,
                                                     n=n_baseline))
    return _distance_result(
        session, "distance_file_content", 3,
        {"target_folder": target_folder, "baseline_folders": baseline_folders,
         "target_files": target_files, "mask": mask, "content_format": content_format,
         "vectorizer": vectorizer, "measures": measures, "threshold": threshold},
        results, artifact, max_rows, "rank_sum", notes, clean, n_baseline,
        extra_notes=[_FILE_CLEAN_RANGE_NOTE],
    )


_LINE_BUCKET_NOTE = (
    "Each row is a group of look-alike lines, not a line. target_only=true "
    "means no baseline log folder has any line in that bucket, so those are "
    "the extra lines; baseline_only=true is the reverse, lines the target is "
    "missing, such as a step that did not run. A large delta_pct on a shared "
    "bucket is a frequency shift, which a line-by-line comparison cannot see "
    "at all. Rank by the "
    "coarsest measure that flags a bucket: a coarse measure absorbs benign "
    "variation and so has a lower false-positive floor, but is blind to "
    "anomalies that differ only late in the line. read_bucket_lines reads the "
    "lines behind a bucket, given its 'bucket' value and the same measure and "
    "content parameters this call used."
)


@tool
def log_line_clustering(
    session_id: str,
    target_folder: str,
    baseline_folders: FolderSelector = "ALL",
    target_files: FileSelector = "ALL",
    mask: bool = True,
    content_format: str = "Words",
    measures: Optional[Sequence[str]] = None,
    prefix_tokens: int = 3,
    minhash_rows: int = 4,
    max_rows: int = 25,
) -> dict:
    """Which kinds of line does this file have that the other do not have?
    Groups / clusters lines by their content (FuzzyDiff). Allows two use cases
    1) Comparing target vs baseline on log line group frequencies which indicate 
    execution pattern anomalies  2) Finding groups that mainly appear in target
    or baseline which both indicate point anomalies, but of different nature.
    Former indicates an extra log line while the latter missing log lines.  
     
    Grouping can be done with different measures, e.g. prefix token match
    (fastest), exact match (also fast, but needs accurate masking), or minhash
    (slowest, but tolerates inaccurate masking). Content_format allows different
    inputs words, character 3grams etc. 

    Args:
        session_id: Handle from open_log_root.
        target_folder: Exact log folder name to investigate.
        baseline_folders: The baseline the target is compared against --
            "ALL", a list, an int N, or a "Prefix*" wildcard. Pass known-clean
            runs here when you have them. These are pooled into one baseline, so widening this makes
            target_only stricter rather than producing more output.
        target_files: "ALL", a list of file names, an int N, or a "name*" wildcard.
        mask: Must be true. On raw lines nearly every line is distinct, so
            almost all of them land in target-only buckets and say nothing.
        content_format: "Words", "3grams", "Sklearn", or "Parse-<Algorithm>".
            "Prefix" and "Minhash" read tokens, so they need "Words" or "3grams";
            "Exact" buckets any of them, a parser's mined template included.
        measures: Leave unset for ["Prefix", "Exact"], coarse first. Both are
            near-free, so the pair runs on every call. Also accepts "Minhash",
            : Minhash is more robust but slower than Prefix or Exact. Minhass
            tolerates masking problems that  missed a parameter and, 
            unlike "Prefix", is not blind to a late-line
            anomaly. It costs about 2x the default pair over "Words" and about
            10x over "3grams", so run it as a second pass over what the default
            flagged.
        prefix_tokens: How many leading tokens "Prefix" groups on.
        minhash_rows: Min-hashes per "Minhash" signature. More rows means fewer
            collisions, so finer buckets.
        max_rows: Rows returned inline: target-only buckets, then baseline-only
            ones, then the rest, largest first within each.
    """
    session = STORE.get(session_id)
    # Before ensure_content, not after: it rebuilds the content column whenever the
    # source changes, so letting a call we are about to reject reach it would leave
    # the session holding tokens built from m_message and silently mismatch every
    # bucket a later mask=True call recomputes.
    line_clustering.require_bucket_mask(mask)
    # ensure_content materializes the content column over the whole log root, so
    # check there is something to compare before paying for it -- otherwise a log
    # root whose folders share no file name pays in full for an empty result.
    comparable = line_clustering.comparable_files(
        session.df, target_folder, baseline_folders, target_files
    )
    if comparable:
        session.ensure_content(mask, content_format)

    per_file, summary, session.df = line_clustering.log_line_clustering(
        session.df, target_folder, baseline_folders, target_files, mask,
        content_format, measures, prefix_tokens, minhash_rows,
    )
    session.flush()

    files, frames = [], []
    for _, file_name, bucket_df in per_file:
        artifact = _write(
            session, bucket_df, "dis", 4, target_folder=target_folder,
            baseline_folder="Many", mask=mask, file=file_name,
        )
        files.append({
            "file_name": file_name,
            "measures": line_clustering.summarize_line_buckets(bucket_df).to_dicts(),
            "artifact": artifact,
        })
        frames.append(bucket_df.with_columns(pl.lit(file_name).alias("file_name")))

    buckets = (pl.concat(frames, how="vertical_relaxed")
               .sort(["target_only", "baseline_only", "target_n", "baseline_n"],
                     descending=True)
               if frames else pl.DataFrame())
    return formatting.result(
        session, "log_line_clustering", 4,
        {"target_folder": target_folder, "baseline_folders": baseline_folders,
         "target_files": target_files, "mask": mask, "content_format": content_format,
         "measures": measures, "prefix_tokens": prefix_tokens,
         "minhash_rows": minhash_rows},
        buckets, None, max_rows, sort_by="target_only",
        notes=[_LINE_BUCKET_NOTE],
        extra={"n_files": len(files), "files": files,
               "summary": summary.to_dicts() if summary.height else []},
    )


@tool
def read_bucket_lines(
    session_id: str,
    folder: str,
    file_name: str,
    bucket: str,
    measure: str = "Prefix",
    mask: bool = True,
    content_format: str = "Words",
    prefix_tokens: int = 3,
    minhash_rows: int = 4,
    offset: int = 0,
    limit: int = 100,
    masked: bool = False,
) -> dict:
    """Read every log line in one log_line_clustering bucket.

    A bucket row names a group of look-alike lines and shows one of them; this
    shows the rest. Use it on a target_only bucket to read the point anomaly it
    found, or on a bucket with a large delta_pct to see what the frequency
    shift is made of.

    Pass the `bucket` value from the row, with the same measure, mask,
    content_format and prefix_tokens the log_line_clustering call used. The
    bucket label is recomputed from them rather than stored, so parameters that
    disagree match no line.

    Args:
        session_id: Handle from open_log_root.
        folder: Log folder the bucket was found in -- the target_folder of the
            log_line_clustering call.
        file_name: File name, relative to its log folder.
        bucket: The `bucket` value of the row to open.
        measure: The measure that row's `measure` column names -- "Prefix",
            "Exact" or "Minhash".
        mask: Whether that run bucketed masked text. Must match it.
        content_format: The representation that run bucketed. Must match it.
        prefix_tokens: Leading tokens "Prefix" grouped on. Must match it.
        minhash_rows: Min-hashes per "Minhash" signature. Must match it.
        offset: First line to return, 0-based, among the bucket's lines.
        limit: How many lines (capped at 500).
        masked: Return the masked text instead of the raw message.
    """
    session = STORE.get(session_id)
    column = "e_message_normalized" if masked else "m_message"
    if column not in session.df.columns:
        raise ValueError(f"Column {column!r} is not available in this session.")
    # Names are checked the way every line-reading tool checks them, so a typo
    # in a folder or file name is not reported as an empty bucket.
    _selected_lines(session, folder, file_name)

    # Through the session, not straight to prepare_content: EventLogEnhancer
    # short-circuits on the output column without checking which input built it,
    # so a session whose content column was last built from the other source
    # would relabel every line here and report the bucket as empty.
    session.ensure_content(mask, content_format)

    lines, session.df = line_clustering.lines_in_bucket(
        session.df, folder, file_name, bucket, measure, mask,
        content_format, prefix_tokens, minhash_rows,
    )
    session.flush()

    limit = max(1, min(int(limit), 500))
    offset = max(0, int(offset))
    window = lines.slice(offset, limit).select(["line_number", column])
    result = {
        "session_id": session_id,
        "folder": folder,
        "file_name": file_name,
        "bucket": bucket,
        "measure": measure,
        "lines_in_bucket": lines.height,
        "offset": offset,
        "returned": window.height,
        "lines": window.to_dicts(),
    }
    if lines.height == 0:
        result["notes"] = [
            f"No line of {folder}/{file_name} is in this bucket. The label is "
            "recomputed, so this is what a measure, mask, content_format or "
            "prefix_tokens differing from the log_line_clustering call looks "
            "like -- check them against that call's 'params'."
        ]
    elif offset + window.height < lines.height:
        result["notes"] = [
            f"Lines {offset + 1}-{offset + window.height} of {lines.height} in this "
            "bucket. Raise offset for the next page."
        ]
    return result


# --------------------------------------------------------------------------- #
# Anomaly
# --------------------------------------------------------------------------- #

_ANOMALY_NOTE = (
    "Rank by rank_sum of 4 detectors. Single detector, each is on its own scale and "
    "is weak evidence alone. rank_sum beats zscore_sum, which one "
    "distorted detector can dominate. No labels here, so this is suspicion, not a verdict. "
    "OOVD_pred_ano_proba counts occurrences of tokens no baseline folder has; check a high "
    "one with new_tokens before dismissing it as mask noise."
)

_SUBSET_NOTE = (
    "Only {count} of the 4 detectors ran ({names}), so rank_sum here combines {count} of "
    "them instead of 4 and is a weaker, differently-scaled ranking -- not comparable with a "
    "4-detector rank_sum. "
    "Re-run with detectors unset to add {missing} unless you have a specific reason to "
    "exclude them."
)

#: One detector makes rank_sum a relabelling of that detector, not a combination.
_SINGLE_DETECTOR_NOTE = (
    "With one detector, rank_sum is simply that detector's rank, so it carries none of "
    "the cross-detector agreement it is there to provide."
)


_ANOMALY_CLEAN_RANGE_NOTE = (
    "Rows with above_clean_max > 0 score higher than every sampled clean run on that many "
    "detectors; 0 means no detector puts the row outside clean variation. Each sampled "
    "baseline folder was scored like a target, against the other baseline folders, and "
    "clean_range gives the min, median and max of those scores per detector. "
    "<detector>_threshold_score = (score - clean_mid) / (clean_max - clean_mid): 0 is "
    "a typical clean run, below 0 lower than typical, above 1 beyond every one. This is a clean baseline "
    "only if the baseline folders are known-clean runs. If every target you check lands inside the clean range, "
    "either at least one baseline folder is not really clean and stretches clean_max, or "
    "the targets really are normal; both are possible, so check which."
)

_ANOMALY_LINE_CLEAN_RANGE_NOTE = (
    "Lines with above_clean_max > 0 score higher than any line of a clean run on that many "
    "detectors. Each sampled baseline folder's copy of the file was scored like the "
    "target, against the other baseline folders, and each file's clean_range gives the "
    "min, median and max of those copies' highest line scores per detector. This is a clean "
    "baseline only if the baseline folders are known-clean runs; if no line of any target "
    "rises above it, either a baseline folder is not really clean or the targets are "
    "normal, so check which."
)

_TARGETS_IN_CLEAN_RANGE_NOTE = (
    "Some baseline folders are also targets here, so their own rows fall inside the "
    "clean range by construction; above_clean_max is informative for the other targets."
)

_ANOMALY_FILE_CLEAN_RANGE_NOTE = (
    "Each file has its own clean range, from the baseline folders that have that file. "
    "A file with fewer than 3 such folders has no clean_range and no above_clean_max."
)

_ANOMALY_CLEAN_SAMPLE_NOTE = (
    "clean_range comes from {sampled} of the {n} baseline folders, evenly spaced in name "
    "order, one extra model fit each unless the folder was already scored against the "
    "others as a target."
)

def _anomaly_clean_range(session, field, key, target_names, baseline_folders,
                         baseline_names, detectors, vectorizer, detector_params, scored,
                         file_name=None, lines=False, get_model=None):
    """clean_range for one anomaly fit, reusing the scores the call already has."""
    present = None if file_name is None else anomaly.folders_with_file(session.df, file_name)
    clean_names = anomaly.clean_folders(baseline_names, target_names, present)
    known = anomaly.known_scores(session.df, baseline_folders, clean_names, scored, present)
    clean = anomaly.clean_range(
        session.df, field, clean_names, file_name, lines, detectors, vectorizer,
        detector_params, known, session.cached_clean_range, key, get_model,
    )
    return clean, clean_names


def _anomaly_scored_clean_range(session, results, target_folder, baseline_folders, mask,
                                content_format, detectors, vectorizer, detector_params,
                                get_model=None):
    """Add above_clean_max and <detector>_threshold_score to a folder- or file-level
    anomaly result. Returns (results, clean_range records, notes)."""
    session.df, field = log_root.prepare_content(session.df, mask, content_format)
    target_names = log_root.resolve_target_folders(session.df, target_folder)
    baseline_names = log_root.resolve_baseline_folders(session.df, baseline_folders)
    key = (mask, content_format)
    if "target_folder" not in results.columns:
        scored = {name: rows for (name,), rows in
                  results.partition_by("folder", as_dict=True).items()}
        clean, clean_names = _anomaly_clean_range(
            session, field, key, target_names, baseline_folders, baseline_names,
            detectors, vectorizer, detector_params, scored)
        if clean is None:
            return results, None, [_NO_CLEAN_RANGE_NOTE.format(
                minimum=anomaly.MIN_CLEAN_FOLDERS, n=len(clean_names))]
        return (anomaly.scale_to_clean_range(results, clean),
                formatting.rows_to_records(clean, clean.height),
                _anomaly_clean_notes(clean_names, target_names))

    results = results.with_row_index("_order")
    frames, cleans, all_clean_names = [], [], set()
    for (file_name,), rows in results.partition_by("file_name", as_dict=True).items():
        scored = {name: part for (name,), part in
                  rows.partition_by("target_folder", as_dict=True).items()}
        clean, clean_names = _anomaly_clean_range(
            session, field, key, target_names, baseline_folders, baseline_names,
            detectors, vectorizer, detector_params, scored, file_name=file_name,
            get_model=get_model)
        if clean is None:
            frames.append(rows)
            continue
        all_clean_names.update(clean_names)
        frames.append(anomaly.scale_to_clean_range(rows, clean))
        cleans.append(clean.select(pl.lit(file_name).alias("file_name"), pl.all()))
    results = pl.concat(frames, how="diagonal_relaxed").sort("_order").drop("_order")
    if not cleans:
        return results, None, [_NO_CLEAN_RANGE_NOTE.format(
            minimum=anomaly.MIN_CLEAN_FOLDERS, n=len(baseline_names))]
    clean = pl.concat(cleans)
    return (results, formatting.rows_to_records(clean, clean.height),
            [*_anomaly_clean_notes(sorted(all_clean_names), target_names),
             _ANOMALY_FILE_CLEAN_RANGE_NOTE])


def _anomaly_clean_notes(clean_names, target_names, line_level=False):
    notes = [_ANOMALY_LINE_CLEAN_RANGE_NOTE if line_level else _ANOMALY_CLEAN_RANGE_NOTE]
    if len(clean_names) > anomaly.MAX_CLEAN_FOLDERS:
        notes.append(_ANOMALY_CLEAN_SAMPLE_NOTE.format(sampled=anomaly.MAX_CLEAN_FOLDERS,
                                                       n=len(clean_names)))
    if set(clean_names) & set(target_names):
        notes.append(_TARGETS_IN_CLEAN_RANGE_NOTE)
    return notes


def _anomaly_notes(detectors, *extra):
    """Standing anomaly guidance, plus a warning if the caller narrowed the detectors.

    Models driving these tools tend to read a single detector's score as a finding
    and to narrow ``detectors`` to save time, which is exactly what rank_sum exists
    to prevent -- so the result says so whenever it happens, rather than only in a
    docstring the model saw once.
    """
    notes = [_ANOMALY_NOTE]
    used = anomaly.DEFAULT_DETECTORS if detectors is None else list(detectors)
    missing = [name for name in anomaly.DEFAULT_DETECTORS if name not in used]
    if missing:
        notes.append(_SUBSET_NOTE.format(
            count=len(used), names=", ".join(used) or "none",
            missing=", ".join(missing), total=len(distance.DEFAULT_MEASURES),
        ))
        if len(used) == 1:
            notes.append(_SINGLE_DETECTOR_NOTE)
    notes.extend(extra)
    return notes


@tool
def anomaly_folder_filename(
    session_id: str,
    target_folder: FolderSelector = "ALL",
    baseline_folders: FolderSelector = "ALL",
    detectors: Optional[Sequence[str]] = None,
    detector_params: Optional[dict] = None,
    threshold: bool = True,
    max_rows: int = 25,
) -> dict:
    """Train anomaly detection model on log file names.
    Score whole log folders, by their set of file names.

    Args:
        session_id: Handle from open_log_root.
        target_folder: Log folders to score -- "ALL", a name, an int N, or "Prefix*".
            Targets outside baseline_folders share one fit, so "Anomaly_*" vs
            "Normal_*" trains once; a target inside it gets its own fit.
        baseline_folders: The training baseline -- "ALL", a list, an int N, or
            "Prefix*". Pass known-clean runs here when you have them.
        detectors: Leave unset. All four of ["KMeans", "IsolationForest",
            "RarityDetector", "OOVDetector"] then run and rank_sum combines them,
            which is what makes the ranking trustworthy. Narrowing this weakens
            rank_sum; do it only to answer a question about one detector.
        detector_params: Per-detector overrides, e.g.
            {"KMeans": {"n_clusters": 3}, "RarityDetector": {"threshold": 100}}.
        threshold: Leave True to learn whether a target is abnormal: every
            target is compared against baseline and gets a score per detector
            (<detector>_threshold_score), plus above_clean_max, the number of
            detectors scoring it above 1. 0 is a typical baseline folder and 1
            the most unusual one, so 1 or lower means within the baseline range
            and above 1 outside it; 2 means twice as far from typical as the
            most unusual baseline folder. Around 2 or more is most likely an
            anomaly; just above 1 may still be normal variation. Costs one extra
            model fit per baseline folder, at most 10, none for folders the call
            already scored against the others (target_folder="ALL"). Set False
            to skip it.
        max_rows: Rows returned inline.
    """
    session = STORE.get(session_id)
    results, session.df = anomaly.anomaly_folder(
        session.df, target_folder, baseline_folders, file=True, detectors=detectors,
        mask=False, detector_params=detector_params,
    )
    session.flush()
    clean, clean_notes = None, []
    if threshold and results.height:
        results, clean, clean_notes = _anomaly_scored_clean_range(
            session, results, target_folder, baseline_folders, False, "File",
            detectors, "Count", detector_params)
    artifact = _write(session, results, "ano", 1, target_folder="Many", baseline_folder="Many")
    return formatting.result(
        session, "anomaly_folder_filename", 1,
        {"target_folder": target_folder, "baseline_folders": baseline_folders,
         "detectors": detectors, "detector_params": detector_params, "threshold": threshold},
        results, artifact, max_rows, sort_by=["rank_sum", "zscore_sum"],
        notes=_anomaly_notes(detectors, *clean_notes),
        extra={"clean_range": clean} if clean is not None else None,
    )


@tool
def anomaly_folder_content(
    session_id: str,
    target_folder: FolderSelector = "ALL",
    baseline_folders: FolderSelector = "ALL",
    detectors: Optional[Sequence[str]] = None,
    mask: bool = True,
    content_format: str = "Words",
    vectorizer: str = "Count",
    detector_params: Optional[dict] = None,
    threshold: bool = True,
    max_rows: int = 25,
) -> dict:
    """Train anomaly detection models on baseline_folders' log text, then
    score whole log folders by their log text.

    Args:
        session_id: Handle from open_log_root.
        target_folder: Log folders to score -- "ALL", a name, an int N, or "Prefix*".
            Targets outside baseline_folders share one fit, so "Anomaly_*" vs
            "Normal_*" trains once; a target inside it gets its own fit.
        baseline_folders: The training baseline -- "ALL", a list, an int N, or
            "Prefix*". Pass known-clean runs here when you have them.
        detectors: Leave unset so all four run -- rank_sum is only trustworthy
            when it combines all of them. Narrowing this weakens the ranking.
        mask: Use masked text. Requires a session opened with mask=True.
        content_format: "Words", "3grams", "Sklearn", or "Parse-<Algorithm>".
        vectorizer: "Count" or "Tfidf".
        detector_params: Per-detector keyword overrides.
        threshold: Leave True to learn whether a target is abnormal: every
            target is compared against baseline and gets a score per detector
            (<detector>_threshold_score), plus above_clean_max, the number of
            detectors scoring it above 1. 0 is a typical baseline folder and 1
            the most unusual one, so 1 or lower means within the baseline range
            and above 1 outside it; 2 means twice as far from typical as the
            most unusual baseline folder. Around 2 or more is most likely an
            anomaly; just above 1 may still be normal variation. Costs one extra
            model fit per baseline folder, at most 10, none for folders the call
            already scored against the others (target_folder="ALL"). Set False
            to skip it.
        max_rows: Rows returned inline.
    """
    session = STORE.get(session_id)
    session.ensure_content(mask, content_format)
    results, session.df = anomaly.anomaly_folder(
        session.df, target_folder, baseline_folders, file=False, detectors=detectors,
        mask=mask, content_format=content_format, vectorizer=vectorizer,
        detector_params=detector_params,
    )
    session.flush()
    clean, clean_notes = None, []
    if threshold and results.height:
        results, clean, clean_notes = _anomaly_scored_clean_range(
            session, results, target_folder, baseline_folders, mask, content_format,
            detectors, vectorizer, detector_params)
    artifact = _write(
        session, results, "ano", 2, target_folder="Many", baseline_folder="Many", mask=mask,
        content_format=content_format, vectorizer=vectorizer,
    )
    return formatting.result(
        session, "anomaly_folder_content", 2,
        {"target_folder": target_folder, "baseline_folders": baseline_folders,
         "detectors": detectors, "mask": mask, "content_format": content_format,
         "vectorizer": vectorizer, "detector_params": detector_params, "threshold": threshold},
        results, artifact, max_rows, sort_by=["rank_sum", "zscore_sum"],
        notes=_anomaly_notes(detectors, *clean_notes),
        extra={"clean_range": clean} if clean is not None else None,
    )


@tool
def anomaly_file_content(
    session_id: str,
    target_folder: FolderSelector,
    baseline_folders: FolderSelector = "ALL",
    target_files: FileSelector = "ALL",
    detectors: Optional[Sequence[str]] = None,
    mask: bool = True,
    content_format: str = "Words",
    vectorizer: str = "Count",
    detector_params: Optional[dict] = None,
    threshold: bool = True,
    max_rows: int = 25,
) -> dict:
    """Train anomaly detection models on baseline_folders' log text, per file,
    then score each file of the target log folder against the same file elsewhere.

    Narrows a suspicious log folder down to the file worth reading.

    Files are matched by name across log folders: the baseline for security.log
    is the other log folders' security.log, one document each. A target file
    that no baseline log folder has is skipped, so this level needs log
    folders that share file names -- if each log folder holds one uniquely-named
    file, use anomaly_folder_content instead.

    Models fitted on the same baseline folders are kept in the session and reused
    by later calls. IsolationForest and KMeans are random, so a reused model gives
    the scores it gave before, which can differ a little from a fresh fit's.

    Args:
        session_id: Handle from open_log_root.
        target_folder: Log folders to score -- a name, "ALL", an int N, or "Prefix*".
        baseline_folders: The training baseline -- "ALL", a list, an int N, or
            "Prefix*". Pass known-clean runs here when you have them.
        target_files: "ALL", a list, an int N, or a "name*" wildcard.
        detectors: Leave unset so all four run -- rank_sum is only trustworthy
            when it combines all of them. Narrowing this weakens the ranking.
        mask: Use masked text.
        content_format: "Words", "3grams", "Sklearn", or "Parse-<Algorithm>".
        vectorizer: "Count" or "Tfidf".
        detector_params: Per-detector keyword overrides.
        threshold: Leave True to learn whether a target is abnormal: every
            target is compared against baseline and gets a score per detector
            (<detector>_threshold_score), plus above_clean_max, the number of
            detectors scoring it above 1. 0 is a typical baseline folder and 1
            the most unusual one, so 1 or lower means within the baseline range
            and above 1 outside it; 2 means twice as far from typical as the
            most unusual baseline folder. Around 2 or more is most likely an
            anomaly; just above 1 may still be normal variation. Costs one extra
            model fit per baseline folder, at most 10, none for folders the call
            already scored against the others (target_folder="ALL"). Set False
            to skip it. folder_summary then gives one row per target folder:
            per detector, the highest threshold score over its files and the
            file that has it, for comparing target folders.
        max_rows: Rows returned inline.
    """
    session = STORE.get(session_id)
    session.ensure_content(mask, content_format)
    results, session.df = anomaly.anomaly_file_content(
        session.df, target_folder, baseline_folders, target_files, detectors, mask,
        content_format, vectorizer, detector_params, session.cached_anomaly_model,
    )
    session.flush()
    clean, clean_notes = None, []
    if threshold and results.height:
        results, clean, clean_notes = _anomaly_scored_clean_range(
            session, results, target_folder, baseline_folders, mask, content_format,
            detectors, vectorizer, detector_params, session.cached_anomaly_model)
    artifact = _write(
        session, results, "ano", 3, target_folder="Many", baseline_folder="Many", mask=mask,
        content_format=content_format, vectorizer=vectorizer,
    )
    return formatting.result(
        session, "anomaly_file_content", 3,
        {"target_folder": target_folder, "baseline_folders": baseline_folders,
         "target_files": target_files, "detectors": detectors, "mask": mask,
         "content_format": content_format, "vectorizer": vectorizer,
         "detector_params": detector_params, "threshold": threshold},
        results, artifact, max_rows, sort_by=["rank_sum", "zscore_sum"],
        notes=_anomaly_notes(detectors, *clean_notes),
        extra={"clean_range": clean,
               "folder_summary": _folder_summary(
                   results, [c for c in results.columns if c.endswith("_threshold_score")])}
        if clean is not None else None,
    )


def _folder_summary(per_file, columns):
    """scoring.highest_file as records. ``per_file`` is a frame or the line tools'
    per-file entries."""
    if not columns:
        return []
    if not isinstance(per_file, pl.DataFrame):
        per_file = pl.from_dicts(
            [{key: entry.get(key) for key in ("target_folder", "file_name", *columns)}
             for entry in per_file], infer_schema_length=None)
    summary = scoring.highest_file(per_file, columns)
    return formatting.rows_to_records(summary, summary.height)


def _line_score_files(session, per_file, analysis, short, score_columns, title, sort_by,
                      max_rows, plot=True, **name_parts):
    """One result entry per scored file of a line-level tool: table, plot, and top lines.

    :param per_file: ``(target_folder, file_name, scored_df)`` triples.
    :param short: file-name prefix of the written table; the plot gets ``<short>_plot``.
    :param title: plot title, completed with the log folder and file.
    :param plot: False writes no plot; the entry's ``plot`` is then None.
    :param name_parts: forwarded to :func:`export.build_file_name`.
    """
    files = []
    for folder_name, file_name, scored in per_file:
        scored = scoring.add_combined_scores(scored, score_columns)
        artifact = _write(
            session, scored, short, 4, target_folder=folder_name, baseline_folder="Many",
            file=file_name, **name_parts,
        )
        plot_path = None
        if plot:
            stem = export.build_file_name(
                analysis=f"{short}_plot", level=4, target_folder=folder_name,
                baseline_folder="Many", file=file_name, **name_parts,
            )
            plot_path = export.write_figure(
                visualize.plot_line_scores(
                    scored,
                    f"{title}<br>Target log folder: {folder_name}<br>Target file: {file_name}"),
                str(session.output_dir), stem,
            )
        ranked, sorted_by = formatting.sort_for_preview(scored, sort_by)
        top_lines = formatting.rows_to_records(ranked, max_rows)
        # These tools build their own per-file entries rather than going through
        # formatting.result, so they stash their own tables -- one per file, which
        # is why Session bounds how many results it keeps.
        result_id = session.stash_result(analysis, scored)
        entry_notes = []
        if scored.height > len(top_lines):
            entry_notes.append(
                f"Showing {len(top_lines)} of {scored.height} scored lines, sorted by "
                f"{sorted_by} descending."
            )
            entry_notes.append(
                formatting.query_hint(session.session_id, result_id, scored, sorted_by)
            )
        files.append({
            "target_folder": folder_name,
            "file_name": file_name,
            "n_lines": scored.height,
            "sorted_by": sorted_by,
            "result_id": result_id,
            "top_lines": top_lines,
            "artifact": artifact,
            "plot": plot_path,
            "notes": entry_notes,
        })
    return files


def _line_clean_range(session, per_file, target_folder, baseline_folders, mask,
                      content_format, detectors, vectorizer, detector_params, get_model):
    """Add above_clean_max to every scored line, one clean range per file name.
    Returns (per_file, clean_range records by file name, notes)."""
    session.df, field = log_root.prepare_content(session.df, mask, content_format)
    target_names = log_root.resolve_target_folders(session.df, target_folder)
    baseline_names = log_root.resolve_baseline_folders(session.df, baseline_folders)
    ranges, all_clean_names = {}, set()
    for file_name in dict.fromkeys(file_name for _, file_name, _ in per_file):
        scored = {name: frame for name, other, frame in per_file if other == file_name}
        clean, clean_names = _anomaly_clean_range(
            session, field, (mask, content_format), target_names, baseline_folders,
            baseline_names, detectors, vectorizer, detector_params, scored,
            file_name=file_name, lines=True, get_model=get_model)
        if clean is not None:
            ranges[file_name] = clean
            all_clean_names.update(clean_names)
    if not ranges:
        return per_file, {}, [_NO_CLEAN_RANGE_NOTE.format(
            minimum=anomaly.MIN_CLEAN_FOLDERS, n=len(baseline_names))]
    per_file = [(name, file_name, anomaly.scale_to_clean_range(frame, ranges[file_name],
                                                              per_detector=False)
                 if file_name in ranges else frame)
                for name, file_name, frame in per_file]
    notes = _anomaly_clean_notes(sorted(all_clean_names), target_names, line_level=True)
    if len(ranges) < len({file_name for _, file_name, _ in per_file}):
        notes.append(_ANOMALY_FILE_CLEAN_RANGE_NOTE)
    return (per_file,
            {file_name: formatting.rows_to_records(clean, clean.height)
             for file_name, clean in ranges.items()},
            notes)


@tool
def anomaly_line_content(
    session_id: str,
    target_folder: FolderSelector,
    baseline_folders: FolderSelector = "ALL",
    target_files: FileSelector = "ALL",
    detectors: Optional[Sequence[str]] = None,
    mask: bool = True,
    content_format: str = "Words",
    vectorizer: str = "Count",
    detector_params: Optional[dict] = None,
    threshold: bool = True,
    max_rows: int = 20,
    sort_by: str = "rank_sum",
    plot: bool = True,
) -> dict:
    """Train anomaly detection models on baseline_folders' log text, per line,
    then score every line of a target file, returning the worst with their text.

    The end of the drill-down. Each returned row is a real log line with its
    score, so you can read what actually made the log folder look wrong. Writes an
    interactive HTML plot of scores against line number per file.

    This function scores each line as a bag of words and so cannot see a familiar 
    line in an unfamiliar place: a step skipped, repeated, or out of sequence. To
    score each line based on its order, use sequence_line_event_prediction instead.

    Models fitted on the same baseline folders are kept in the session and reused
    by later calls. IsolationForest and KMeans are random, so a reused model gives
    the scores it gave before, which can differ a little from a fresh fit's.
    
    Args:
        session_id: Handle from open_log_root.
        target_folder: Log folders to score -- a name, "ALL", an int N, or "Prefix*".
        baseline_folders: The training baseline -- "ALL", a list, an int N, or
            "Prefix*". Pass known-clean runs here when you have them.
        target_files: Which files to score. Narrow this -- one table, and with
            plot one plot, is produced per file.
        detectors: Leave unset so all four run -- rank_sum is only trustworthy
            when it combines all of them. Narrowing this weakens the ranking.
        mask: Use masked text for scoring; the returned text is always raw.
        content_format: "Words", "3grams", "Sklearn", or "Parse-<Algorithm>".
        vectorizer: "Count" or "Tfidf".
        detector_params: Per-detector keyword overrides.
        threshold: Leave True to learn which lines are abnormal: every line
            is compared against baseline and gets above_clean_max, the number
            of detectors scoring it above the highest-scoring baseline line.
            0 means within the baseline range; the more detectors, the more
            likely an anomaly. Each file also gets
            <detector>_above_clean_max_pct, the percentage of its lines above
            that detector's clean_max, for comparing files, and folder_summary
            the highest of those per target folder with the file that has it,
            for comparing target folders. Costs one extra model fit per baseline
            folder, at most 10. Set False to skip it.
        max_rows: Top-scoring lines returned per file.
        sort_by: Score column to rank lines by. Keep "rank_sum" -- a single
            detector column such as "RM_pred_ano_proba" ranks by that detector
            alone and is for investigating one detector, not for finding the
            worst lines. "moving_avg_100_RM_pred_ano_proba" and its siblings are
            the exception worth reaching for: they find suspicious *regions*
            rather than single lines.
        plot: Write an interactive HTML plot of the line scores per file. Leave True
            when you will look at the plots; set False when you only need the
            numbers, since the plots take much of the call's time.
    """
    session = STORE.get(session_id)
    session.ensure_content(mask, content_format)
    per_file, session.df = anomaly.anomaly_line_content(
        session.df, target_folder, baseline_folders, target_files, detectors, mask,
        content_format, vectorizer, detector_params, session.cached_anomaly_model,
    )
    session.flush()
    clean_by_file, clean_notes = {}, []
    if threshold and per_file:
        per_file, clean_by_file, clean_notes = _line_clean_range(
            session, per_file, target_folder, baseline_folders, mask, content_format,
            detectors, vectorizer, detector_params, session.cached_anomaly_model)

    files = _line_score_files(
        session, per_file, "anomaly_line_content", "ano", scoring.ANOMALY_COLUMNS,
        f"Anomaly scores - mask:{mask}, {content_format}, {vectorizer}",
        [sort_by, "rank_sum"], max_rows, plot, mask=mask, content_format=content_format,
        vectorizer=vectorizer,
    )

    for entry, (_, _, scored) in zip(files, per_file):
        if entry["file_name"] in clean_by_file:
            entry["clean_range"] = clean_by_file[entry["file_name"]]
            entry.update(anomaly.above_clean_max_pct(scored, entry["clean_range"]))
    pct_columns = list(dict.fromkeys(key for entry in files for key in entry
                                     if key.endswith("_above_clean_max_pct")))

    return {
        "session_id": session_id,
        "analysis": "anomaly_line_content",
        "level": 4,
        "params": {"target_folder": target_folder, "baseline_folders": baseline_folders,
                   "target_files": target_files, "detectors": detectors, "mask": mask,
                   "content_format": content_format, "vectorizer": vectorizer,
                   "detector_params": detector_params, "threshold": threshold, "plot": plot},
        "n_files": len(files),
        "files": files,
        **({"folder_summary": _folder_summary(files, pct_columns)} if pct_columns else {}),
        "notes": _anomaly_notes(
            detectors,
            "A single high line is often noise; a sustained rise in "
            "moving_avg_100_* marks the region where it went wrong.",
            *clean_notes,
        ),
    }


_SEQUENCE_NOTE = (
    "Scores event (line) order, not content. NEP_pred_ano_proba is 0 when the line is the event "
    "the baseline predicts after the previous lines and 1 when the baseline never saw that "
    "n-gram; nep_predict/nep_expected show what was expected instead. LAP_pred_ano_proba is "
    "the share of the line's pairs with earlier lines the baseline never had. One unexpected "
    "line raises the lines after it too, so read the first high line of a run. rank_sum "
    "combines both. No labels here, so this is suspicion, not a verdict."
)

_SEQUENCE_SUBSET_NOTE = (
    "Only {names} ran, so rank_sum is simply its rank. Re-run with detectors unset to add "
    "{missing} unless you have a specific reason to isolate one."
)


def _sequence_notes(detectors):
    """Standing sequence guidance, plus a warning if the caller narrowed the detectors."""
    notes = [_SEQUENCE_NOTE]
    used = sequence.DEFAULT_DETECTORS if detectors is None else list(detectors)
    missing = [name for name in sequence.DEFAULT_DETECTORS if name not in used]
    if missing:
        notes.append(_SEQUENCE_SUBSET_NOTE.format(names=", ".join(used),
                                                  missing=", ".join(missing)))
    return notes


@tool
def sequence_line_event_prediction(
    session_id: str,
    target_folder: FolderSelector,
    baseline_folders: FolderSelector = "ALL",
    target_files: FileSelector = "ALL",
    detectors: Optional[Sequence[str]] = None,
    mask: bool = True,
    content_format: str = "Parse-Drain",
    ngrams: int = 5,
    window: int = 10,
    max_rows: int = 20,
    sort_by: str = "rank_sum",
    plot: bool = True,
) -> dict:
    """Learn the order of events, then
    score every line of the target file by how expected it is after the lines
    before it, returning the least expected with their text.

    Args:
        session_id: Handle from open_log_root.
        target_folder: Log folders to score -- a name, "ALL", an int N, or "Prefix*".
        baseline_folders: The training baseline.
        target_files: Which files to score. Narrow this -- one table, and with
            plot one plot, is produced per file.
        detectors: "NEP" (next event prediction, n-gram) and "LAP" (lookahead
            pairs). Leave unset so both run -- rank_sum combines them.
        mask: Use masked text for events; the returned text is always raw.
        content_format: One event per line: "Parse-<Algorithm>" (e.g.
            "Parse-Drain", template ids) or "Sklearn" (the masked line itself
            is the event, so any unmasked variable part makes a new event).
            "Words" and "3grams" are rejected.
        ngrams: n-gram length; the previous ngrams-1 events predict the next.
            Shorter tolerates more variation in the baseline, longer is stricter.
        window: lookahead pairs matches each line against this many lines before it.
        max_rows: Top-scoring lines returned per file.
        sort_by: Score column to rank lines by. "moving_avg_100_NEP_pred_ano_proba"
            finds sustained regions of unexpected order rather than single lines.
        plot: Write an interactive HTML plot of the line scores per file. Leave True
            when you will look at the plots; set False when you only need the
            numbers, since the plots take much of the call's time.

    Each file also gets mean_<score column> per detector that ran: a high line
    can be one unexpected line, the mean tells how much of the file is out of
    order, for comparing files. folder_summary gives per target folder the
    highest of those means and the file that has it, for comparing target folders.
    """
    session = STORE.get(session_id)
    session.ensure_content(mask, content_format)
    per_file, session.df = sequence.sequence_line_event_prediction(
        session.df, target_folder, baseline_folders, target_files, detectors, mask,
        content_format, ngrams, window, session.cached_sequence_model,
    )
    session.flush()

    files = _line_score_files(
        session, per_file, "sequence_line_event_prediction", "seq", sequence.SEQUENCE_COLUMNS,
        f"Sequence scores - mask:{mask}, {content_format}, ngrams:{ngrams}, window:{window}",
        [sort_by, "rank_sum", *sequence.SEQUENCE_COLUMNS], max_rows, plot, mask=mask,
        content_format=content_format,
    )
    for entry, (_, _, scored) in zip(files, per_file):
        entry.update({f"mean_{column}": round(scored.get_column(column).mean(), 4)
                      for column in sequence.SEQUENCE_COLUMNS
                      if column in scored.columns and scored.height})

    return {
        "session_id": session_id,
        "analysis": "sequence_line_event_prediction",
        "level": 4,
        "params": {"target_folder": target_folder, "baseline_folders": baseline_folders,
                   "target_files": target_files, "detectors": detectors, "mask": mask,
                   "content_format": content_format, "ngrams": ngrams, "window": window,
                   "plot": plot},
        "n_files": len(files),
        "files": files,
        "folder_summary": _folder_summary(
            files, [f"mean_{column}" for column in sequence.SEQUENCE_COLUMNS
                    if any(f"mean_{column}" in entry for entry in files)]),
        "notes": _sequence_notes(detectors),
    }


# --------------------------------------------------------------------------- #
# Visualize
# --------------------------------------------------------------------------- #

#: The two axes every plot tool shares, and so what its `summary` describes --
#: these are what the picture shows, and a plot result sends no points.
PLOT_AXES = ("unique_terms", "lines")


def _target_point(points, folder):
    """The target log folder's own row, with its percentile on each axis.

    The target is the point the plot draws as a cross, so it is the one row a
    caller always wants -- and the percentiles are what make it readable.
    """
    if not folder or "folder" not in points.columns:
        return None
    row = points.filter(pl.col("folder") == folder)
    if row.height == 0:  # target filtered out, e.g. it lacks this file
        return None
    record = formatting.rows_to_records(row, 1)[0]
    for axis in PLOT_AXES:
        if axis in points.columns:
            record[f"{axis}_pct"] = formatting.percentile_of(points, axis, row[axis][0])
    return record


def _plot_result(session, analysis, level, params, points, figures):
    artifacts = {}
    for suffix, fig in figures.items():
        if fig is None:  # not requested via `plots`
            continue
        stem = export.build_file_name(
            analysis=f"{analysis}_{suffix}", level=level,
            target_folder=params.get("target_folder", ""), baseline_folder="Many",
            mask=params.get("mask", False),
            content_format=params.get("content_format", ""),
            vectorizer=params.get("vectorizer", ""),
            file=params.get("file", ""),
        )
        artifacts[suffix] = export.write_figure(fig, str(session.output_dir), stem)
    # The numbers are the result for a caller that cannot see the HTML, so the
    # note says what they mean rather than pointing at the picture.
    unit = "file names" if level == 1 else "terms"
    notes = [f"One point per log folder. unique_terms is how many distinct {unit} it "
             "uses (the x axis), lines is its line count (the y axis, log scale). "
             "A log folder far from the others on either is worth a look."]
    # A log root of one-file log folders makes the file-name plot degenerate: every
    # point shares an x, and a caller reading only the numbers sees a range of
    # zero width with nothing to say it was never going to differ. The
    # docstring says this too, but only this fires when it is actually happening.
    if level == 1 and points.height > 1 and points["unique_terms"].n_unique() == 1:
        count = points["unique_terms"][0]
        notes.append(
            f"CAUTION: every log folder here contains the same number of files ({count}), "
            "so the x axis is a single value and separates nothing. This plot needs log "
            "folders holding several files each. Use plot_folder_content, which reads the "
            "log text, or anomaly_folder_content for a ranking."
        )
    if "umap_x" in points.columns:
        notes.append("umap_x/umap_y place the same log folders in 2D: outliers sit away "
                     "from the cluster. The axes have no units -- only relative "
                     "positions mean anything.")
    else:
        notes.append('No UMAP was run, so there are no umap_x/umap_y columns. Pass '
                     'plots=["umap", "scatter"] if the positions above leave the answer '
                     'unclear; it sees which terms differ, not just how many, and costs '
                     'tens of seconds on a few thousand log folders.')

    # A plot result carries no rows, unlike every other tool here, because a
    # scatter has no top N: both ends of both axes matter, and so does the
    # target, which on a large log root is nowhere near the top of either (on
    # 5,000 HDFS log folders it ranks ~4,000th by unique_terms). Any first-N of
    # the points would be one arbitrary corner of the picture, so the shape of
    # it is described instead and the points themselves are a query away.
    result_id = session.stash_result(analysis, points)
    notes.append(
        "The points are not listed here -- 'summary' is the range of each axis and "
        "'target' is where the target log folder falls in it. Pick a threshold from "
        f'those and query_result(session_id="{session.session_id}", '
        f'result_id="{result_id}", where=[["lines", "<", <value>]]) returns exactly the '
        "log folders you mean."
    )
    payload = {
        "session_id": session.session_id,
        "analysis": analysis,
        "level": level,
        "params": params,
        "n_rows": points.height,
        "result_id": result_id,
        "summary": formatting.numeric_summary(points, PLOT_AXES),
        "plots": artifacts,
        "notes": notes,
    }
    target_point = _target_point(points, params.get("target_folder"))
    if target_point is not None:
        payload["target"] = target_point
    return payload


@tool
def plot_folder_filename(
    session_id: str,
    target_folder: str,
    baseline_folders: FolderSelector = "ALL",
    group_by_indices: Optional[Sequence[int]] = None,
    random_seed: Optional[int] = 42,
    plots: PlotSelector = visualize.DEFAULT_PLOTS,
) -> dict:
    """Scatter plot of every log folder, with an optional UMAP embedding. Scatter axes:
    X AXIS: distinct file names the log folder contains.
    Y AXIS: total log lines it contains, on a log scale.

    X and Y are the "unique_terms" and "lines" columns of the points,
    respectively, so you can read the plot without opening the HTML: "summary"
    gives each axis's range, "target" says where the target log folder sits,
    and query_result fetches any points you then want to see -- "every log
    folder under 5 lines", say. ("unique_terms" is the generic column name;
    here the terms are file names.)

    This plot is only useful when a log folder holds several files that recur
    by name across folders -- one file per container, service, task, or node.
    If every log folder holds one file, the X axis is the same for all of
    them and separates nothing; use plot_folder_content instead.

    Screening signals, not proof, since neither axis looks at file contents:
      - Fewer files can mean a component never started or died early; more
        can mean retries, since a restarted attempt writes under a new name.
      - Line count is roughly how much work happened: far fewer can mean an
        early crash/timeout/kill, far more can mean looping, retrying, or
        verbose stack traces.
    So a log folder with entirely ordinary counts can still hold one fatal
    line.

    UMAP cost: ~41s on 5,000 log folders vs under a second for the default --
    it stays off by default; ask for it only when the scatter leaves the
    answer unclear.

    Args:
        session_id: Handle from open_log_root.
        target_folder: Log folder to highlight with a cross marker.
        baseline_folders: Log folders to include. "ALL", a list, an int N, or "Prefix*".
        group_by_indices: Underscore-separated parts of the folder name to colour
            by, e.g. [0, 1] colours "PageRank_DiskFull_application_1" by
            "PageRank_DiskFull".
        random_seed: Makes the UMAP layout reproducible. Pass null for a fresh
            one; re-running with different layouts is a good stability check.
            Ignored unless you asked for "umap".
        plots: Which plots to build. One HTML file is written per entry.
            "scatter" (the default): the file-names-against-lines scatter
                described above. Cheap at any size.
            "umap": a different plot of the same log folders, based on which
                distinct file names each shares with the others, not just how
                many. Axes are "umap_x"/"umap_y" with no units -- only relative
                distance means anything, and outliers sit away from the cluster.
            Pass ["umap", "scatter"] for both; they share one vectorization, so
            both together cost no more than "umap" alone.
    """
    session = STORE.get(session_id)
    points, fig_umap, fig_scatter, session.df = visualize.plot_folder(
        session.df, target_folder, baseline_folders, file=True, random_seed=random_seed,
        group_by_indices=group_by_indices, mask=False, plots=plots,
    )
    session.flush()
    return _plot_result(
        session, "plot_folder_filename", 1,
        {"target_folder": target_folder, "baseline_folders": baseline_folders,
         "group_by_indices": group_by_indices, "random_seed": random_seed,
         "plots": list(plots)},
        points, {"umap": fig_umap, "scatter": fig_scatter},
    )


@tool
def plot_folder_content(
    session_id: str,
    target_folder: str,
    baseline_folders: FolderSelector = "ALL",
    group_by_indices: Optional[Sequence[int]] = None,
    mask: bool = True,
    content_format: str = "Words",
    vectorizer: str = "Count",
    random_seed: Optional[int] = 42,
    plots: PlotSelector = visualize.DEFAULT_PLOTS,
) -> dict:
    """Scatter plot of every log folder, with an optional UMAP embedding. Scatter axes:
    X AXIS: how many distinct terms the log folder's log text uses. A "term" is
        whatever `content_format` says -- a word by default, otherwise a
        3-gram or a parsed event template.
    Y AXIS: how many log lines it contains in total, on a log scale.

    X and Y are the "unique_terms" and "lines" columns of the points,
    respectively, so you can read the plot without opening the HTML: the
    result gives the range of each axis ("summary") and where the target log
    folder sits in it ("target"), and query_result returns any points you
    then want to see.

    Unlike plot_folder_filename this works whatever the folders hold, including
    one file each, because it reads the log text rather than the file layout.

    Screening signals, not proof, since neither axis looks at what the text says:
      - Distinct terms is vocabulary variety: more can mean it reached code
        paths the others didn't (error branches, stack traces); fewer means
        it never got far enough to say much.
      - Line count is roughly how much work happened: far fewer can mean an
        early crash/timeout/kill, far more can mean looping, retrying, or
        verbose stack traces.
    So a log folder can use exactly the usual number of words -- one of them
    just "OutOfMemoryError" -- and still look ordinary here.

    UMAP cost: ~41s on 5,000 log folders vs under a second for the default --
    it stays off by default; ask for it only when the scatter leaves the
    answer unclear.

    Args:
        session_id: Handle from open_log_root.
        target_folder: Log folder to highlight with a cross marker.
        baseline_folders: Log folders to include.
        group_by_indices: Folder-name parts to colour by, e.g. [0, 1].
        mask: Use masked text.
        content_format: "Words", "3grams", "Sklearn", or "Parse-<Algorithm>".
            Decides what counts as a term on the x axis.
        vectorizer: "Count" or "Tfidf".
        random_seed: Makes the UMAP layout reproducible; ignored unless you
            asked for "umap".
        plots: Which plots to build. One HTML file is written per entry.
            "scatter" (the default): the terms-against-lines scatter described
                above. Cheap at any size.
            "umap": a different plot of the same log folders, based on which
                distinct terms each shares with the others, not just how many.
                Axes are "umap_x"/"umap_y" with no units -- only relative
                distance means anything, and outliers sit away from the cluster.
            Pass ["umap", "scatter"] for both; they share one vectorization, so
            both together cost no more than "umap" alone.
    """
    session = STORE.get(session_id)
    session.ensure_content(mask, content_format)
    points, fig_umap, fig_scatter, session.df = visualize.plot_folder(
        session.df, target_folder, baseline_folders, file=False, random_seed=random_seed,
        group_by_indices=group_by_indices, mask=mask, content_format=content_format,
        vectorizer=vectorizer, plots=plots,
    )
    session.flush()
    return _plot_result(
        session, "plot_folder_content", 2,
        {"target_folder": target_folder, "baseline_folders": baseline_folders,
         "group_by_indices": group_by_indices, "mask": mask,
         "content_format": content_format, "vectorizer": vectorizer,
         "random_seed": random_seed, "plots": list(plots)},
        points, {"umap": fig_umap, "scatter": fig_scatter},
    )


@tool
def plot_file_content(
    session_id: str,
    target_folder: str,
    baseline_folders: FolderSelector = "ALL",
    target_files: FileSelector = "ALL",
    group_by_indices: Optional[Sequence[int]] = None,
    mask: bool = True,
    content_format: str = "Words",
    vectorizer: str = "Count",
    random_seed: Optional[int] = 42,
    plots: PlotSelector = visualize.DEFAULT_PLOTS,
) -> dict:
    """Scatter plot of one named file across log folders, each copy of it as one point.

    One plot per file you ask for. Within a plot, one point per log folder that
    has a file of that name:

    X AXIS: how many distinct terms that log folder's copy of the file uses. A
        "term" is whatever `content_format` says -- a word by default.
    Y AXIS: how many lines that copy has, on a log scale.

    X and Y are the "unique_terms" and "lines" columns of the points,
    respectively. Each file's entry carries the range of each axis
    ("summary"), where the target log folder sits in it ("target"), and a
    "result_id" -- query_result returns that file's points, one row per log
    folder holding a file of that name.

    This is the drill-down from the whole-folder plots: which log folder's
    copy of *this* file is the odd one out. A file only one log folder has is
    skipped -- there is nothing to compare it against.

    UMAP is slow, and one UMAP layout runs per file named in target_files --
    so cost increases the more files you ask for. Narrow target_files before adding "umap".

    Args:
        session_id: Handle from open_log_root.
        target_folder: Log folder to highlight with a cross marker.
        baseline_folders: Log folders to include.
        target_files: Which files to plot. "ALL", a list, an int N, or a
            wildcard, resolved against the files the target log folder has.
        group_by_indices: Folder-name parts to colour by, e.g. [0, 1].
        mask: Use masked text.
        content_format: "Words", "3grams", "Sklearn", or "Parse-<Algorithm>".
            Decides what counts as a term on the x axis.
        vectorizer: "Count" or "Tfidf".
        random_seed: Makes the UMAP layout reproducible; ignored unless you
            asked for "umap".
        plots: Which plots to build. One HTML file is written per entry, per file.
            "scatter" (the default): the terms-against-lines scatter described
                above. Cheap, linear in the files named.
            "umap": a different plot of the same points, based on which
                distinct terms each shares with the others. Axes are
                "umap_x"/"umap_y" with no units -- only relative distance
                means anything.
            Pass ["umap", "scatter"] for both; per file they share one
            vectorization, so both cost no more than "umap" alone.
    """
    session = STORE.get(session_id)
    session.ensure_content(mask, content_format)
    per_file, session.df = visualize.plot_file_content(
        session.df, target_folder, baseline_folders, target_files, random_seed,
        group_by_indices, mask, content_format, vectorizer, plots,
    )
    session.flush()

    files = []
    for file_name, points, fig_umap, fig_scatter in per_file:
        params = {"target_folder": target_folder, "mask": mask,
                  "content_format": content_format, "vectorizer": vectorizer,
                  "file": file_name}
        entry = _plot_result(
            session, "plot_file_content", 3, params,
            points, {"umap": fig_umap, "scatter": fig_scatter},
        )
        entry["file_name"] = file_name
        files.append(entry)

    return {
        "session_id": session_id,
        "analysis": "plot_file_content",
        "level": 3,
        "params": {"target_folder": target_folder, "baseline_folders": baseline_folders,
                   "target_files": target_files, "mask": mask,
                   "content_format": content_format, "vectorizer": vectorizer,
                   "plots": list(plots)},
        "n_files": len(files),
        "files": files,
    }


# --------------------------------------------------------------------------- #
# Reading LogDelta's YAML config format
# --------------------------------------------------------------------------- #
# TODO this LogDelta thing might not be needed here or at all. Delete?
#: LogDelta's step keys. These are a published *file format*, not an import --
#: nothing here depends on LogDelta -- so they keep its "run" vocabulary
#: verbatim. Only the values move with our renames.
_STEP_TOOLS = {
    "distance_run_file": distance_folder_filename,
    "distance_run_content": distance_folder_content,
    "distance_file_content": distance_file_content,
    "distance_line_content": log_line_clustering,
    "anomaly_run_file": anomaly_folder_filename,
    "anomaly_run_content": anomaly_folder_content,
    "anomaly_file_content": anomaly_file_content,
    "anomaly_line_content": anomaly_line_content,
    "plot_run_file": plot_folder_filename,
    "plot_run_content": plot_folder_content,
    "plot_file_content": plot_file_content,
}

#: Likewise for step arguments. Without this the kwargs filter below would drop
#: a LogDelta ``target_run:`` *silently*, and the analysis would quietly run
#: against a default instead of the folder the config asked for.
_STEP_ARGS = {
    "target_run": "target_folder",
    "comparison_runs": "baseline_folders",
}

#: What a LogDelta step means but does not say. Its plot steps always draw both
#: the UMAP and the scatter view, and a config has no key to ask for either, so
#: reproducing one means requesting both here -- our own default is the cheap
#: half. Overridden by anything the config does state.
_STEP_DEFAULTS = {
    "plot_run_file": {"plots": visualize.PLOTS},
    "plot_run_content": {"plots": visualize.PLOTS},
    "plot_file_content": {"plots": visualize.PLOTS},
}

# LogDelta names preprocessing steps after its own functions; map to ours.
_PREPROCESSING = {"remove_run_name_from_file_names": "strip_folder_id"}


@tool
def run_config(config_path: str, session_id: Optional[str] = None,
               format: str = "auto") -> dict:
    """Run an existing LogDelta YAML config, then leave the logs open.

    Reproduces a batch config in one call and hands back the `session_id`, so
    you can follow up interactively without reloading anything.

    Args:
        config_path: Path to a LogDelta config.yml. Relative paths inside it
            resolve against the config file's own directory.
        session_id: Choose the handle for the session this opens.
        format: As in open_log_root. A LogDelta config says nothing about the
            format -- LogDelta reads every file as plain text -- so pass "raw"
            to reproduce its numbers exactly; the default detects per file.
    """
    path = os.path.abspath(os.path.expanduser(config_path))
    if not os.path.isfile(path):
        raise FileNotFoundError(f"Config file not found: {path}")
    base = os.path.dirname(path)
    with open(path) as handle:
        config = yaml.safe_load(handle) or {}

    def resolve(value):
        return value if os.path.isabs(value) else os.path.join(base, value)

    input_folder = config.get("input_data_folder") or os.environ.get("LOG_DATA_PATH")
    if not input_folder:
        raise ValueError(
            "Config has no 'input_data_folder' and LOG_DATA_PATH is not set."
        )

    regex_masking = config.get("regex_masking") or {}
    mask = bool(regex_masking.get("enabled", False))
    patterns = regex_masking.get("pattern") or []
    # LogDelta applies each pattern in turn but normalize() is idempotent, so
    # only the last one ever took effect. Use it directly.
    mask_pattern = patterns[-1]["name"] if patterns else masking.DEFAULT_PATTERN

    pre_parse = config.get("pre_parse") or {}
    parsers = []
    if mask and pre_parse.get("enabled"):
        parsers = [
            p["name"].split("-", 1)[1].lower() for p in pre_parse.get("parsers", [])
        ]

    normalizer = "none"
    for step in config.get("preprocessing_steps") or []:
        mapped = _PREPROCESSING.get(step.get("name"))
        if mapped:
            normalizer = mapped

    output_folder = config.get("output_folder")
    session_info = open_log_root(
        path=resolve(input_folder),
        format=format,
        mask=mask,
        mask_pattern=mask_pattern,
        parsers=parsers,
        file_name_normalizer=normalizer,
        output_dir=resolve(output_folder) if output_folder else None,
        table_format=config.get("table_output", "csv"),
        session_id=session_id,
    )
    sid = session_info["session_id"]
    session = STORE.get(sid)

    executed, failed = [], []
    for step_name, items in (config.get("steps") or {}).items():
        tool = _STEP_TOOLS.get(step_name)
        if tool is None:
            failed.append({"step": step_name, "error": "unknown step"})
            continue
        for item in items or []:
            renamed = {_STEP_ARGS.get(k, k): v for k, v in item.items()}
            kwargs = {k: v for k, v in renamed.items() if k in tool.__annotations__}
            kwargs = {**_STEP_DEFAULTS.get(step_name, {}), **kwargs}
            try:
                tool(session_id=sid, **kwargs)
                executed.append({"step": step_name, "params": kwargs})
            except Exception as exc:  # keep going; report at the end
                failed.append({"step": step_name, "params": kwargs, "error": str(exc)})

    return {
        "session_id": sid,
        "config": path,
        "log_root": session_info,
        "output_dir": str(session.output_dir),
        "n_executed": len(executed),
        "executed": executed,
        "failed": failed,
        "notes": ["The session stays open -- pass this session_id to any tool to "
                  "drill in without reloading."],
    }


# --------------------------------------------------------------------------- #

def main():
    parser = argparse.ArgumentParser(description="LogLead MCP server")
    parser.add_argument(
        "--transport", default="stdio", choices=["stdio", "sse", "streamable-http"],
        help="stdio (default) is what MCP clients launch.",
    )
    parser.add_argument("--host", default="127.0.0.1", help="HTTP transports only.")
    parser.add_argument("--port", type=int, default=8000, help="HTTP transports only.")
    parser.add_argument(
        "--cache-dir", default=None,
        help="Parquet cache location. Defaults to $LOGLEAD_MCP_CACHE or "
             "$XDG_CACHE_HOME/loglead-mcp.",
    )
    parser.add_argument(
        "--output-dir", default=None,
        help="Root for result tables and plots. Defaults to <cache-dir>/output.",
    )
    parser.add_argument(
        "--log-level", default=os.environ.get("LOGLEAD_MCP_LOG_LEVEL", "INFO"),
        help="Level for the 'loglead' logger. Also LOGLEAD_MCP_LOG_LEVEL. Above WARNING also "
             "stops warnings from being added to tool results' notes.",
    )
    args = parser.parse_args()

    logging.getLogger("loglead").setLevel(args.log_level)

    global STORE
    STORE = SessionStore(cache_dir=args.cache_dir, output_root=args.output_dir)

    # Anything left in flight belongs to a process that is gone. Say so here for
    # whoever reads the server log; the client is told on its first tool result.
    for record in crash_log().sweep():
        logger.warning("[loglead-mcp] the previous process died during %s (started %s); "
                        "reporting it on the first result.",
                        record.get('tool'), record.get('started_at'))

    kwargs = {} if args.transport == "stdio" else {"host": args.host, "port": args.port}
    mcp.run(transport=args.transport, **kwargs)


if __name__ == "__main__":
    main()
