"""Long-lived sessions: load, mask, and parse a log root exactly once.

This is the point of the MCP server. Loading logs is cheap; masking them and
running a template parser over it is not, and a real investigation runs dozens
of analyses over the same data. LogDelta re-derived every enhanced column on
every step because its analysis functions discarded the frame they enhanced.

A :class:`Session` holds the enhanced frame and grows it in place:

* opening a log root reads it, masks it, and pre-parses whatever was asked for;
* every later analysis calls :meth:`Session.ensure_content`, which adds only
  the column that is actually missing and keeps it;
* the frame is mirrored to a parquet cache, so restarting the server re-attaches
  in seconds instead of re-parsing.
"""

from __future__ import annotations  # `X | None` annotations on Python 3.9

import hashlib
import json
import logging
import os
import shutil
import time
import uuid
from collections import OrderedDict
from dataclasses import dataclass, field as dataclass_field
from datetime import datetime, timezone
from pathlib import Path

import polars as pl

from ..delta import export, log_root, masking
from ..enhancers import EventLogEnhancer
from ..loaders import DEFAULT_MAX_DETECT_FILES

logger = logging.getLogger(__name__)
from .mask_registry import MaskPatternRegistry

#: Columns present straight from the loader, before any enhancement. Which
#: columns a session *requires* is :data:`log_root.REQUIRED_COLUMNS`, checked at
#: load time where the loader can still be named in the error.
BASE_COLUMNS = ("m_message", "file_name", "orig_file_name", "folder")

#: How many analysis result tables a session keeps for ``query_result``. An
#: analysis returns a preview; the table it previewed stays here so the caller
#: can filter it afterwards instead of being handed rows nobody chose.
#:
#: Two bounds because the tables differ by orders of magnitude: one
#: ``plot_file_content`` call over a folder of files stashes a table per file,
#: each a handful of rows, while one ``anomaly_line_content`` call stashes a
#: scored frame per file with a row per log line and a column per detector.
#: Counting alone would evict useful tables for the first and hold far too much
#: for the second.
MAX_RESULTS = 50
MAX_RESULT_ROWS = 1_000_000

#: How many baseline vocabularies a session keeps for new-token lookups -- the
#: distinct tokens of one set of baseline log folders each. See cached_vocabulary.
MAX_VOCABULARIES = 8

#: How many clean ranges a session keeps. Each is a few rows, but costs a
#: pairwise distance per pair of baseline log folders to build.
MAX_CLEAN_RANGES = 16

#: Word counts a session keeps for the distance tools, one per log folder or per
#: (log folder, file name). Bounded by entries and by distinct words in total:
#: a folder of unmasked lines can hold a million distinct tokens.
MAX_FOLDER_COUNTS = 10_000
MAX_FOLDER_COUNT_WORDS = 5_000_000

#: Trained sequence detectors a session keeps, one per (baseline log folders, file
#: name, settings). Bounded by entries and by the baseline lines they were
#: trained on, which is what their n-gram and pair counts grow with.
MAX_SEQUENCE_MODELS = 1_000
MAX_SEQUENCE_MODEL_LINES = 2_000_000

#: Fitted anomaly detectors a session keeps, one set per (baseline log folders,
#: file name, settings). A set is about 0.5 MB, nearly all of it IsolationForest's
#: trees, whatever the number of lines; the largest measured was 3.6 MB.
MAX_ANOMALY_MODELS = 1_000


def default_cache_dir():
    """Cache root: ``$LOGLEAD_MCP_CACHE``, else ``$XDG_CACHE_HOME/loglead-mcp``."""
    explicit = os.environ.get("LOGLEAD_MCP_CACHE")
    if explicit:
        return Path(explicit).expanduser()
    xdg = os.environ.get("XDG_CACHE_HOME")
    base = Path(xdg).expanduser() if xdg else Path.home() / ".cache"
    return base / "loglead-mcp"


@dataclass
class Session:
    """One loaded log root, plus every enhanced column derived from it so far."""

    session_id: str
    #: One directory per element. Almost always one -- see :func:`log_root.read_log_roots`
    #: for what changes when it is more.
    roots: tuple
    filename_pattern: str
    df: pl.DataFrame
    masked: bool
    mask_pattern: str | None
    file_name_normalizer: str
    output_dir: Path
    cache_path: Path | None = None
    #: Format name the log root was read with. See log_root.available_formats().
    format: str = "auto"
    #: {detected format: n files} when "auto" chose per file. Empty on a cache
    #: hit -- nothing was read, so there was nothing to detect.
    detected_formats: dict = dataclass_field(default_factory=dict)
    #: How many files "auto" was allowed to probe before extrapolating. Part of
    #: the cache key, so it is kept for the recompute in set_folder_names.
    max_detect_files: int = DEFAULT_MAX_DETECT_FILES
    #: {directory name -> meaningful name} applied to ``folder``. See set_folder_names.
    folder_names: dict = dataclass_field(default_factory=dict)
    #: Whether folder_names kept the folder name as a suffix.
    keep_original_folder_name: bool = True
    #: Kept so the cache key can be recomputed when the names change.
    min_file_size: int = 0
    #: "csv" (tab-separated, drops nested columns) or "xlsx" (keeps them).
    table_format: str = "csv"
    created_at: datetime = dataclass_field(
        default_factory=lambda: datetime.now(timezone.utc)
    )
    last_used_at: datetime = dataclass_field(
        default_factory=lambda: datetime.now(timezone.utc)
    )
    #: derived column -> source column it was computed from. See ensure_content.
    content_source: dict = dataclass_field(default_factory=dict)
    #: result_id -> (analysis, table). See stash_result. In memory only: unlike
    #: the frame these were computed from, results are not worth a parquet --
    #: recomputing one takes seconds, and a stale id must fail loudly rather
    #: than resurrect a table from a previous process.
    results: "OrderedDict[str, tuple]" = dataclass_field(default_factory=OrderedDict)
    #: key -> baseline vocabulary. See cached_vocabulary. In memory only, and
    #: cleared whenever the text the tokens came from changes.
    vocabularies: "OrderedDict[tuple, pl.DataFrame]" = dataclass_field(
        default_factory=OrderedDict)
    #: key -> clean range. See cached_clean_range. Cleared with vocabularies.
    clean_ranges: "OrderedDict[tuple, pl.DataFrame]" = dataclass_field(
        default_factory=OrderedDict)
    #: key -> word counts. See cached_folder_counts. Cleared with vocabularies.
    folder_counts: "OrderedDict[tuple, tuple]" = dataclass_field(default_factory=OrderedDict)
    _folder_count_words: int = 0
    #: key -> trained sequence detectors. See cached_sequence_model. Cleared with vocabularies.
    sequence_models: "OrderedDict[tuple, dict]" = dataclass_field(default_factory=OrderedDict)
    _sequence_model_lines: int = 0
    #: key -> fitted anomaly detectors. See cached_anomaly_model. Cleared with vocabularies.
    anomaly_models: "OrderedDict[tuple, dict]" = dataclass_field(default_factory=OrderedDict)
    _dirty: bool = False

    # -- introspection ----------------------------------------------------- #

    @property
    def folders(self):
        return self.df.select("folder").unique().sort("folder").to_series().to_list()

    @property
    def root_label(self):
        """Cache-file / default-session-id stem: one root's name, or several joined."""
        return "+".join(root.name for root in self.roots)

    @property
    def enhanced_columns(self):
        """The ``e_*`` columns computed so far, i.e. what is cached and free."""
        return sorted(col for col in self.df.columns if col.startswith("e_"))

    @property
    def parsers(self):
        """Parser algorithms already applied, e.g. ``{"tip", "drain"}``."""
        return sorted(
            col[len("e_event_"):-len("_id")]
            for col in self.df.columns
            if col.startswith("e_event_") and col.endswith("_id")
        )

    def summary(self):
        return {
            "session_id": self.session_id,
            "root": str(self.roots[0]) if len(self.roots) == 1 else [str(r) for r in self.roots],
            "filename_pattern": self.filename_pattern,
            "format": self.format,
            "detected_formats": self.detected_formats,
            "n_folders": self.df.select("folder").n_unique(),
            "n_files": self.df.select("file_name").n_unique(),
            "n_rows": self.df.height,
            "masked": self.masked,
            "mask_pattern": self.mask_pattern,
            "file_name_normalizer": self.file_name_normalizer,
            "n_named_folders": len(self.folder_names),
            "table_format": self.table_format,
            "parsers": self.parsers,
            "enhanced_columns": self.enhanced_columns,
            "output_dir": str(self.output_dir),
            "result_ids": list(self.results),
            "created_at": self.created_at.isoformat(timespec="seconds"),
            "last_used_at": self.last_used_at.isoformat(timespec="seconds"),
        }

    def open_args(self):
        """The ``open_log_root`` arguments that recreate this session.

        A session does not survive the process; the frame behind it does. The
        parquet cache is keyed on the files and the preprocessing, so re-opening
        with exactly these arguments re-attaches in seconds instead of re-reading
        -- and passing the same ``session_id`` back makes the recovery invisible
        to whatever was using it. Kept as data rather than prose because the
        caller that needs it most is a crash report, which has to hand over a
        call rather than a description of one.
        """
        return {
            "path": str(self.roots[0]) if len(self.roots) == 1 else [str(r) for r in self.roots],
            "filename_pattern": self.filename_pattern,
            "format": self.format,
            "max_detect_files": self.max_detect_files,
            "mask": self.masked,
            "mask_pattern": self.mask_pattern or masking.DEFAULT_PATTERN,
            "parsers": self.parsers,
            "file_name_normalizer": self.file_name_normalizer,
            "min_file_size": self.min_file_size,
            "table_format": self.table_format,
            "session_id": self.session_id,
            "folder_names": self.folder_names,
            "keep_original_folder_name": self.keep_original_folder_name,
        }

    # -- the incremental-enhancement contract ------------------------------ #

    def touch(self):
        self.last_used_at = datetime.now(timezone.utc)

    # -- result tables ----------------------------------------------------- #

    def stash_result(self, analysis, df):
        """Keep an analysis result table so ``query_result`` can filter it.

        A tool result goes into a model's context, so an analysis returns a
        preview of a few rows and the rest of the table used to be unreachable.
        Keeping the frame here makes the follow-up question -- "every log folder
        under 5 lines", "the row for this one" -- a query rather than a rerun.

        :returns: the ``result_id`` to pass back to ``query_result``.
        """
        self.touch()
        result_id = f"{analysis}-{uuid.uuid4().hex[:8]}"
        self.results[result_id] = (analysis, df)
        # Evict oldest-used first, but never the table just stashed -- however
        # big it is, it is the one the caller is about to ask about.
        while len(self.results) > 1 and (
            len(self.results) > MAX_RESULTS
            or sum(table.height for _, table in self.results.values()) > MAX_RESULT_ROWS
        ):
            self.results.popitem(last=False)
        return result_id

    def get_result(self, result_id):
        """Look up a stashed table as ``(analysis, df)``, refreshing its place.

        Reading counts as use, so the tables a caller is working through stay
        while the ones it has moved on from age out.
        """
        self.touch()
        if result_id not in self.results:
            raise ValueError(
                f"Unknown result_id {result_id!r} in session {self.session_id!r}. "
                f"Result tables live only in this process, and only the {MAX_RESULTS} "
                "most recent are kept -- re-run the analysis to get a fresh one. "
                f"Available now: {', '.join(list(self.results)[-10:]) or 'none'}."
            )
        self.results.move_to_end(result_id)
        return self.results[result_id]

    def cached_vocabulary(self, key, build):
        """The baseline vocabulary for ``key``: kept from an earlier call, else ``build()``.

        Keeps the :data:`MAX_VOCABULARIES` most recently used. The signature is
        the ``get_vocabulary`` hook of :mod:`loglead.delta.vocabulary`.
        """
        return self._cached(self.vocabularies, MAX_VOCABULARIES, key, build)

    def cached_clean_range(self, key, build):
        """The clean range for ``key``: kept from an earlier call, else ``build()``.

        Checking targets one call at a time against the same clean runs would
        otherwise redo every pairwise distance between those runs on each call.
        """
        return self._cached(self.clean_ranges, MAX_CLEAN_RANGES, key, build)

    def cached_folder_counts(self, key, build):
        """A folder's (or file's) word counts for ``key``: kept from an earlier
        call, else ``build()``. The ``get_counts`` hook of the distance tools."""
        self.touch()
        cache = self.folder_counts
        if key in cache:
            cache.move_to_end(key)
            return cache[key]
        value = build()
        cache[key] = value
        self._folder_count_words += len(value.counts)
        while len(cache) > 1 and (len(cache) > MAX_FOLDER_COUNTS
                                  or self._folder_count_words > MAX_FOLDER_COUNT_WORDS):
            _, evicted = cache.popitem(last=False)
            self._folder_count_words -= len(evicted.counts)
        return value

    def cached_sequence_model(self, key, build):
        """A file's trained sequence detectors for ``key``: kept from an earlier call,
        else ``build()``. The ``get_model`` hook of sequence_line_event_prediction, which
        a caller checking one target per call against the same baseline log folders
        would otherwise retrain on every call."""
        self.touch()
        cache = self.sequence_models
        if key in cache:
            cache.move_to_end(key)
            return cache[key]
        value = build()
        cache[key] = value
        self._sequence_model_lines += value["n_lines"] if value else 0
        while len(cache) > 1 and (len(cache) > MAX_SEQUENCE_MODELS
                                  or self._sequence_model_lines > MAX_SEQUENCE_MODEL_LINES):
            _, evicted = cache.popitem(last=False)
            self._sequence_model_lines -= evicted["n_lines"] if evicted else 0
        return value

    def cached_anomaly_model(self, key, build):
        """A fit's vectorizers and detectors for ``key``: kept from an earlier call,
        else ``build()``. The ``get_model`` hook of the anomaly functions. A caller
        that checks targets against overlapping sets of baseline log folders would
        otherwise fit the same set many times, most of them in the clean ranges'
        leave-one-out fits."""
        return self._cached(self.anomaly_models, MAX_ANOMALY_MODELS, key, build)

    def clear_content_caches(self):
        """Drop everything computed from the text or the folder names."""
        self.vocabularies.clear()
        self.clean_ranges.clear()
        self.folder_counts.clear()
        self._folder_count_words = 0
        self.sequence_models.clear()
        self._sequence_model_lines = 0
        self.anomaly_models.clear()

    def _cached(self, cache, limit, key, build):
        self.touch()
        if key in cache:
            cache.move_to_end(key)
            return cache[key]
        value = build()
        cache[key] = value
        while len(cache) > limit:
            cache.popitem(last=False)
        return value

    def ensure_content(self, mask, content_format):
        """Guarantee the column for ``content_format`` exists, and keep it.

        :returns: ``(df, field)``. The frame is this session's own, so the
            column survives for every later call -- the whole reason sessions
            exist.

        Caching across calls needs one guard the batch tools never needed.
        ``EventLogEnhancer`` short-circuits on the *output* column ("e_words
        already found") without checking which *input* it was asked for, so a
        ``mask=True`` call followed by ``mask=False`` would silently hand back
        the masked tokens. We record what each derived column came from and
        recompute it when the source changes.
        """
        self.touch()
        if mask and not self.masked:
            raise ValueError(
                f"Session {self.session_id!r} was opened with mask=False, so there is "
                "no 'e_message_normalized' column. Re-open the log root with mask=True, "
                "or pass mask=False to this analysis."
            )

        field = "e_message_normalized" if mask else "m_message"
        derived = log_root.derived_columns(content_format)
        # Every derived column, not just the one the format is named for. A
        # format can build others as a side effect -- Prefix-<k> also produces
        # e_words -- and a column whose source was never recorded is
        # indistinguishable from one built from the current source, so it would
        # be handed back silently. Checking the whole set is also what makes
        # recording the whole set below truthful: they are all rebuilt together.
        if derived and any(self.content_source.get(col, field) != field for col in derived):
            stale = [col for col in derived if col in self.df.columns]
            self.df = self.df.drop(stale)
            self.clear_content_caches()
            self._dirty = True

        before = set(self.df.columns)
        df, resolved_field = log_root.prepare_content(self.df, mask, content_format)
        if set(df.columns) != before:
            self.df = df
            self._dirty = True
        for col in derived:
            self.content_source[col] = field
        return self.df, resolved_field

    def flush(self):
        """Rewrite the parquet cache if new columns were computed."""
        if self._dirty and self.cache_path is not None:
            self.cache_path.parent.mkdir(parents=True, exist_ok=True)
            self.df.write_parquet(self.cache_path)
            # Which source each derived column came from is not recoverable
            # from the parquet itself, so it rides alongside it.
            self.cache_path.with_suffix(".json").write_text(
                json.dumps(self.content_source)
            )
            self._dirty = False


class SessionStore:
    """Open sessions, backed by a parquet cache keyed on the logs + preprocessing."""

    def __init__(self, cache_dir=None, output_root=None):
        self.cache_dir = Path(cache_dir) if cache_dir else default_cache_dir()
        self.output_root = (
            Path(output_root) if output_root else self.cache_dir / "output"
        )
        self.mask_registry = MaskPatternRegistry(self.cache_dir / "mask_patterns")
        self._sessions = {}

    # -- cache keying ------------------------------------------------------ #

    # Bumped whenever a change to LogLead itself makes the same inputs produce a different frame,
    # since nothing else in the key would notice. 2: AutoLoader's generic text branch began folding
    # continuation lines into the event that printed them, so a log with stack traces in it now has
    # fewer rows than the cached copy of it does.
    _PREPROCESSING_VERSION = "2"

    def _resolve_mask(self, mask_pattern):
        """A mask name's patterns, plus the signature identifying them in a cache key.

        The signature carries the resolved content and not just the name,
        because a registered pattern's content can change under a name that
        does not. See :class:`MaskPatternRegistry`.

        :returns: ``(patterns, signature)``, both ``None`` when there is no mask.
        """
        if not mask_pattern:
            return None, None
        resolved = self.mask_registry.resolve(mask_pattern)
        return resolved, f"{mask_pattern}:{json.dumps(resolved)}"

    def _cache_key(self, roots, filename_pattern, mask_signature, file_name_normalizer,
                   min_file_size, folder_names=None, keep_original_folder_name=True,
                   format="auto", max_detect_files=DEFAULT_MAX_DETECT_FILES):
        n_files = total_bytes = 0
        max_mtime = 0.0
        for root in roots:
            root_files, root_bytes, root_mtime = log_root.count_log_root_files(
                root, filename_pattern, min_file_size
            )
            n_files += root_files
            total_bytes += root_bytes
            max_mtime = max(max_mtime, root_mtime)
        if n_files == 0:
            raise FileNotFoundError(
                f"No files matching {filename_pattern!r} under {list(roots)}"
            )
        # The on-disk fingerprint is cheap (stat only) but catches added, removed,
        # and rewritten files, so a stale parquet cannot be served.
        #
        # Folder names rewrite the folder column and are persisted into the
        # parquet, so they have to be in the key too: a cache hit skips
        # preprocessing entirely, and would otherwise serve a misnamed frame.
        # The format is the most load-bearing part of the key, because it
        # decides which loader read the files and so every column in the frame:
        # the same logs read as "raw" and as "json" agree on nothing but paths.
        # max_detect_files is in the key for the same reason at one remove: it
        # decides how many files "auto" looked at, and a log root where the
        # sample missed a second format is read differently at 0 than at 50.
        # mask_signature carries the *resolved* pattern content, not just its
        # name, since a custom name's patterns can be redefined (register
        # overwrite=True) between two opens that both say mask_pattern="foo".
        # sort_keys because dict order is insertion order, and two equal
        # mappings must hash the same.
        payload = "|".join([
            "\n".join(str(root) for root in roots), filename_pattern, mask_signature or "",
            file_name_normalizer,
            str(min_file_size), str(n_files), str(total_bytes), f"{max_mtime:.0f}",
            json.dumps(folder_names or {}, sort_keys=True), str(keep_original_folder_name),
            format, str(max_detect_files), self._PREPROCESSING_VERSION,
        ])
        digest = hashlib.sha256(payload.encode()).hexdigest()[:16]
        return digest, n_files

    # -- lifecycle --------------------------------------------------------- #

    def open(self, path, filename_pattern="*.log", mask=True,
             mask_pattern=masking.DEFAULT_PATTERN, parsers=(), file_name_normalizer="none",
             min_file_size=0, output_dir=None, table_format="csv", session_id=None,
             refresh=False, folder_names=None, keep_original_folder_name=True,
             format="auto", max_detect_files=DEFAULT_MAX_DETECT_FILES):
        """Load one or more log roots into a session, reusing the parquet cache when possible.

        :param path: a directory, or several. Passing several is the only way
            to compare log folders that live under different parents -- each
            root keeps its own subdirectories as its own log folders, prefixed
            with that root's directory name (``"Labeled/correct_1"``) so
            same-named folders under different roots are never pooled
            together. Their directory names must be distinct. See
            :func:`log_root.read_log_roots`.
        :param mask: run :meth:`EventLogEnhancer.mask` at open time.
            Required by every ``mask=True`` analysis and by all pre-parsing.
        :param mask_pattern: a built-in name from
            :data:`loglead.delta.masking.PATTERNS`, or a name registered via
            :attr:`mask_registry`. Never a raw regex list -- resolve it through
            :attr:`mask_registry` (which falls back to
            :func:`masking.get_pattern`), not by constructing one inline.
        :param parsers: algorithms to pre-parse, e.g. ``["tip"]``. Parsing at
            open time is optional; analyses parse on demand either way.
        :param table_format: ``"csv"`` or ``"xlsx"`` for result tables.
        :param refresh: ignore any cached parquet and re-read from disk.
        :param folder_names: ``{folder name: meaningful name}`` so output is
            readable. See :func:`log_root.apply_folder_names`.
        :param keep_original_folder_name: keep the folder name as a suffix.
        :param format: which loader reads the files -- a name from
            :func:`log_root.available_formats`. ``"auto"`` detects per file.
            Applied to every root when ``path`` is several.
        :param max_detect_files: how many files ``"auto"`` probes before
            applying their answer to the rest; 0 probes every file.
        :returns: ``(session, info)`` where ``info`` records the cache outcome.
        """
        if table_format not in export.TABLE_FORMATS:
            raise ValueError(
                f"Unknown table_format {table_format!r}. "
                f"Valid options: {list(export.TABLE_FORMATS)}"
            )
        given_paths = path if isinstance(path, (list, tuple)) else [path]
        if not given_paths:
            raise ValueError("open_log_root needs at least one path.")
        roots = tuple(Path(os.path.abspath(os.path.expanduser(str(p)))) for p in given_paths)
        for root in roots:
            if not root.is_dir():
                raise FileNotFoundError(f"Log root not found: {root}")
        if len(roots) > 1:
            names = [root.name for root in roots]
            duplicates = sorted({name for name in names if names.count(name) > 1})
            if duplicates:
                raise ValueError(
                    f"Log root directory names must be unique when opening several at once "
                    f"(each becomes a folder-name prefix) -- got repeated name(s) {duplicates} "
                    f"among {[str(root) for root in roots]}. Rename the directories, or open "
                    f"them one at a time."
                )
        root_label = "+".join(root.name for root in roots)
        # Validate everything cheap before reading a single log file.
        if session_id and session_id in self._sessions:
            raise ValueError(f"Session id {session_id!r} is already in use.")
        session_id = session_id or f"{root_label}-{uuid.uuid4().hex[:8]}"

        effective_mask_pattern = mask_pattern if mask else None
        resolved_mask, mask_signature = self._resolve_mask(effective_mask_pattern)
        if file_name_normalizer not in log_root.FILE_NAME_NORMALIZERS:
            raise ValueError(
                f"Unknown file_name_normalizer {file_name_normalizer!r}. "
                f"Valid options: {sorted(log_root.FILE_NAME_NORMALIZERS)}"
            )
        format = str(format or "auto")
        log_root.resolve_format(format)  # validate before doing any work
        parsers = [str(p).lower().replace("parse-", "") for p in (parsers or [])]
        folder_names = log_root.validate_folder_names(folder_names)

        max_detect_files = max(int(max_detect_files or 0), 0)
        digest, n_files = self._cache_key(
            roots, filename_pattern, mask_signature, file_name_normalizer,
            min_file_size, folder_names, keep_original_folder_name, format, max_detect_files,
        )
        cache_path = self.cache_dir / f"{root_label}-{digest}.parquet"

        started = time.time()
        cache_hit = cache_path.exists() and not refresh
        content_source = {}
        read_info = {}
        logger.debug("SessionStore.open: parquet cache %s for %s.",
                     "hit" if cache_hit else "miss", cache_path)
        if cache_hit:
            df = pl.read_parquet(cache_path)
            sidecar = cache_path.with_suffix(".json")
            if sidecar.exists():
                content_source = json.loads(sidecar.read_text())
        else:
            if len(roots) == 1:
                df, read_info = log_root.read_log_root(roots[0], filename_pattern, min_file_size,
                                                       format, max_detect_files)
            else:
                df, read_info = log_root.read_log_roots(roots, filename_pattern, min_file_size,
                                                        format, max_detect_files)
            if mask:
                df = EventLogEnhancer(df).mask(regexs=resolved_mask)
            df = log_root.normalize_file_names(df, file_name_normalizer)
            # Strictly after file-name normalization: strip_folder_id derives the
            # id to strip from the raw directory name, so renaming first would leave
            # file names unmatched across log folders, emptying every L3/L4 result.
            df, _ = log_root.apply_folder_names(df, folder_names, keep_original_folder_name)

        session = Session(
            session_id=session_id,
            roots=roots,
            filename_pattern=filename_pattern,
            df=df,
            masked=mask,
            mask_pattern=effective_mask_pattern,
            file_name_normalizer=file_name_normalizer,
            output_dir=Path(output_dir) if output_dir else self.output_root / session_id,
            cache_path=cache_path,
            format=format,
            detected_formats=read_info.get("detected_formats", {}),
            max_detect_files=max_detect_files,
            folder_names=folder_names,
            keep_original_folder_name=keep_original_folder_name,
            min_file_size=min_file_size,
            table_format=table_format,
            content_source=content_source,
            _dirty=not cache_hit,
        )

        for parser in parsers:
            session.ensure_content(mask, f"Parse-{parser}")
        session.flush()
        self._sessions[session_id] = session

        return session, {
            "cache_hit": cache_hit,
            "cache_path": str(cache_path),
            "n_files_on_disk": n_files,
            # Only meaningful when files were actually read: a cache hit detected nothing.
            "probed_files": read_info.get("probed_files"),
            "dropped_rows": read_info.get("dropped_rows", 0),
            "elapsed_seconds": round(time.time() - started, 2),
        }

    def remask(self, session_id, mask_pattern):
        """Replace an open session's masking with a different pattern.

        Columns derived from the old masked text -- parser event ids, words,
        trigrams -- are dropped; those derived from the raw ``m_message``
        survive. Stashed results are discarded. When this masking already has
        a cached parquet, that frame is adopted whole, with whatever columns it
        held; otherwise the masked column is recomputed over the current frame.
        The cache path is repointed either way.

        Stats the log root to compute the cache key, so it must still exist.

        :param mask_pattern: a built-in or registered pattern name. A session
            opened with ``mask=False`` can be given a mask this way.
        :returns: ``(session, info)`` naming what was dropped, discarded, or
            restored from cache.
        """
        session = self.get(session_id)
        resolved, mask_signature = self._resolve_mask(mask_pattern)  # validate first

        previous_cache_path = session.cache_path
        cache_path = None
        if previous_cache_path is not None:
            digest, _ = self._cache_key(
                session.roots, session.filename_pattern, mask_signature,
                session.file_name_normalizer, session.min_file_size, session.folder_names,
                session.keep_original_folder_name, session.format, session.max_detect_files,
            )
            cache_path = self.cache_dir / f"{session.root_label}-{digest}.parquet"

        dropped = []
        restored = cache_path is not None and cache_path.exists()
        if restored:
            session.df = pl.read_parquet(cache_path)
            sidecar = cache_path.with_suffix(".json")
            session.content_source = json.loads(sidecar.read_text()) if sidecar.exists() else {}
        else:
            # Which derived columns came from the masked text, via the same
            # bookkeeping ensure_content keeps. A column whose source was never
            # recorded is treated as masked-derived: dropping one that was not
            # only costs a recompute, while keeping one that was is a wrong answer.
            formats = (["Words", "3grams"]
                       + [f"Parse-{parser}" for parser in session.parsers])
            for content_format in formats:
                target = log_root.content_column(True, content_format)
                if session.content_source.get(target) == "m_message":
                    continue
                derived = log_root.derived_columns(content_format)
                # Formats can share a derived column, and drop() rejects a
                # repeated name.
                dropped.extend(column for column in derived
                               if column in session.df.columns and column not in dropped)
                for column in derived:
                    session.content_source.pop(column, None)
            df = session.df.drop(dropped) if dropped else session.df
            session.df = EventLogEnhancer(df).mask(regexs=resolved)

        session.masked = True
        session.mask_pattern = mask_pattern
        if cache_path is not None:
            session.cache_path = cache_path

        discarded = list(session.results)
        session.results.clear()
        session.clear_content_caches()

        # A restored frame already matches its parquet; flushing it would only
        # rewrite the file it was just read from.
        session._dirty = not restored
        session.flush()
        return session, {
            "dropped_columns": dropped,
            "discarded_results": discarded,
            "restored_from_cache": restored,
            "previous_cache_path": str(previous_cache_path) if previous_cache_path else None,
        }

    def set_folder_names(self, session_id, folder_names, keep_original=True):
        """Rename an open session's log folders in place, without re-reading.

        The mapping replaces any previous one -- it is always applied to the
        original folder names, so names never stack. Every enhanced column
        computed so far is kept; only the ``folder`` column changes.

        :returns: ``(session, info)`` with the naming counts.
        """
        session = self.get(session_id)
        folder_names = log_root.validate_folder_names(folder_names)
        df, info = log_root.apply_folder_names(session.df, folder_names, keep_original)

        # The names are part of the cache key, so a new mapping belongs in a
        # different parquet. Repoint before flushing or the old one is clobbered.
        if session.cache_path is not None:
            _, mask_signature = self._resolve_mask(session.mask_pattern)
            digest, _ = self._cache_key(
                session.roots, session.filename_pattern, mask_signature,
                session.file_name_normalizer, session.min_file_size, folder_names,
                keep_original, session.format, session.max_detect_files,
            )
            session.cache_path = self.cache_dir / f"{session.root_label}-{digest}.parquet"

        session.df = df
        session.clear_content_caches()  # keyed on folder names
        session.folder_names = folder_names
        session.keep_original_folder_name = keep_original
        session._dirty = True
        session.flush()
        return session, info

    def get(self, session_id):
        try:
            session = self._sessions[session_id]
        except KeyError:
            known = sorted(self._sessions)
            raise ValueError(
                f"No open session {session_id!r}. "
                + (f"Open sessions: {known}" if known else "Call open_log_root first.")
            ) from None
        session.touch()
        return session

    def list(self):
        return [s.summary() for s in self._sessions.values()]

    def close(self, session_id):
        session = self.get(session_id)
        session.flush()
        del self._sessions[session_id]
        logger.info("SessionStore.close: closed session %s.", session_id)
        return session.summary()

    def clear_cache(self):
        """Delete the whole parquet cache. Open sessions keep working in memory."""
        if self.cache_dir.exists():
            shutil.rmtree(self.cache_dir)
        logger.info("SessionStore.clear_cache: deleted %s.", self.cache_dir)
        return str(self.cache_dir)
