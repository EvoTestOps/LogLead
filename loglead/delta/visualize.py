"""Scatter-plot a *set* of log folders so the odd one out becomes visible.

Two views are produced per call:

* **UMAP** -- each log folder's document-term vector reduced to 2D. Answers "which
  log folder sits apart from the cluster?".
* **Scatter** -- unique terms (or file count, when describing folders by file
  name) against line count, log-y. Cruder but directly interpretable, and
  often enough on its own: LogDelta's own walkthrough separated normal from
  anomalous Hadoop log folders at ~86% accuracy with a single threshold on
  this plot.

Unlike LogDelta these functions also return the underlying coordinates as a
DataFrame, so a caller that cannot look at the picture can still reason about
the positions.
"""

import functools
import logging
import time

import numpy as np
import plotly.graph_objects as go
import polars as pl

from . import log_root, scoring

logger = logging.getLogger(__name__)

# Colors and shapes are combined, so the number of groups that stay apart is the
# count of colors times the count of shapes. The colors are picked from the
# published colour-blind safe palettes (Okabe & Ito, Paul Tol, IBM) as the five
# that stay furthest apart when simulated for protanopia, deuteranopia and
# tritanopia, while keeping enough contrast against both the light and the dark
# theme. The shape carries the difference for anyone who sees no color at all.
# Kept identical to VisualLogAnalyzer's ``dash_app/utils/plots.py`` so the same
# log folders come out the same colour in both projects.
GROUP_COLORS = [
    "#33BBEE",  # blue
    "#E69F00",  # orange
    "#117733",  # green
    "#AA3377",  # magenta
    "#785EF0",  # violet
]

GROUP_SYMBOLS = [
    "circle",
    "square",
    "diamond",
    "triangle-up",
    "triangle-down",
    "cross",
    "x",
    "star",
    "pentagon",
    "hexagram",
]

# Unlike VisualLogAnalyzer every plot here has a target log folder, drawn as a
# cross so it is findable among the others. The two shapes that would be read as
# that cross are therefore kept out of the group cycle, which still leaves
# 5 x 8 = 40 groups that stay apart.
TARGET_SYMBOL = "cross"
COMPARISON_SYMBOLS = [s for s in GROUP_SYMBOLS if s not in (TARGET_SYMBOL, "x")]

# A neutral outline keeps the palest markers visible in both themes.
MARKER_OUTLINE = {"width": 1, "color": "rgba(128, 128, 128, 0.8)"}

# A rolling mean changes slowly by construction, so a moving average *is* a path
# and is drawn as one; one marker per log line only smears it into a band. Dash
# and width carry the window, widest window solid and boldest, so a family's two
# averages stay apart for a reader who cannot tell its colour from another's.
MOVING_AVERAGE_PREFIX = "moving_avg_"
MOVING_AVERAGE_DASHES = ["solid", "dash", "dot", "longdash", "dashdot"]

#: The two figures :func:`plot_folder` and :func:`plot_file_content` can produce,
#: selectable rather than welded together because their costs are nothing alike.
#: On 5,000 HDFS log folders the UMAP layout is ~41s against ~0.7s for the whole
#: rest of the call, and the "scatter" figure does not use its output -- unique
#: terms comes off the sparse document-term matrix and lines is a Polars
#: ``group_by``. So a caller who wants only the directly interpretable view
#: should not have to pay for the other one.
PLOTS = ("umap", "scatter")

#: What you get without asking. The cheap one, because the alternative is a
#: default that costs ~40s and can only be avoided by reading a parameter's
#: documentation -- and because "unique terms against lines" is interpretable
#: from the numbers alone, while UMAP coordinates mean nothing without the
#: picture. Ask for ``PLOTS`` when you want the embedding too.
DEFAULT_PLOTS = ("scatter",)


def _validate_plots(plots):
    """Normalize the ``plots`` selector to a tuple in :data:`PLOTS` order.

    An allowlist rather than a free-form list, for the same reason
    :func:`masking.get_pattern` is one: the value frequently arrives from a
    language model driving the MCP server, and a silently ignored typo would
    look like a plot that failed to appear.
    """
    if isinstance(plots, str):
        plots = [plots]
    requested = list(plots or [])
    unknown = [name for name in requested if name not in PLOTS]
    if unknown:
        raise ValueError(f"Unknown plot(s) {unknown}. Valid options: {list(PLOTS)}")
    if not requested:
        raise ValueError(f"At least one plot must be requested. Valid options: {list(PLOTS)}")
    return tuple(name for name in PLOTS if name in requested)


def _group_marker(index, size=8, symbol_index=None):
    """Colour and shape for one group.

    The colours are cycled through first and the shape changes once they run
    out, so every combination is used before any of them comes back.
    ``symbol_index`` overrides that, for callers whose shape means something of
    its own rather than "the colours ran out".
    """
    if symbol_index is None:
        symbol_index = index // len(GROUP_COLORS)
    return {
        "color": GROUP_COLORS[index % len(GROUP_COLORS)],
        "symbol": COMPARISON_SYMBOLS[symbol_index % len(COMPARISON_SYMBOLS)],
        "size": size,
        "line": dict(MARKER_OUTLINE),
    }


def _moving_average_window(col):
    """Window of a ``moving_avg_<window>_<col>`` column, or ``None`` if it is raw."""
    if not col.startswith(MOVING_AVERAGE_PREFIX):
        return None
    window = col[len(MOVING_AVERAGE_PREFIX):].split("_", 1)[0]
    return int(window) if window.isdigit() else None


def _aggregate_folder_documents(df, field, content_format, grouped):
    """One document per log folder, plus the frame carrying its group labels."""
    cols = ["folder", field] + (["group"] if grouped else [])
    agg = [pl.col(field)] + ([pl.col("group").first()] if grouped else [])

    if content_format == "Sklearn" or content_format.startswith("Parse-"):
        folder_groups = df.select(cols).group_by("folder").agg(agg)
    elif content_format == "File":
        unique_agg = [pl.col(field).unique()] + ([pl.col("group").first()] if grouped else [])
        folder_groups = df.select(cols).group_by("folder").agg(unique_agg)
    else:
        folder_groups = df.select(cols).explode(field).group_by("folder").agg(agg)

    folder_groups = folder_groups.sort("folder")
    column_data = folder_groups.select(pl.col(field))
    if content_format == "Sklearn":
        # Sklearn mode analyses raw text, so rejoin the per-folder list of lines
        column_data = column_data.with_columns(pl.col(field).list.join(" "))
    documents = column_data.to_series().to_list()
    return folder_groups, documents


def _document_term_matrix(documents, content_format, vectorizer_type):
    """Vectorize documents into a sparse document-term matrix.

    Kept apart from :func:`_umap_2d` because both figures need this and only
    one of them needs the layout: ``(dtm > 0).sum(axis=1)`` is the "unique
    terms" axis and costs nothing.
    """
    # Pre-tokenized input (word/trigram/template-id lists) must bypass
    # sklearn's own tokenizer; raw text ("Sklearn") must not.
    params = (
        {}
        if content_format == "Sklearn"
        else {"tokenizer": lambda x: x, "preprocessor": None,
              "token_pattern": None, "lowercase": False}
    )
    vect = log_root.create_vectorizer(vectorizer_type)(**params)
    started = time.perf_counter()
    dtm = vect.fit_transform(documents)
    logger.debug("_document_term_matrix: %d document(s) in %.2fs.",
                 len(documents), time.perf_counter() - started)
    return dtm


def _umap_2d(dtm, random_seed=None):
    """Reduce a document-term matrix to 2D. The expensive half of a plot call.

    Densified on the way in deliberately: UMAP accepts the sparse matrix, but
    takes its sparse nearest-neighbour path for it and is slower there (34s
    against 13s on 5,000 HDFS log folders).

    ``umap`` is imported *here* rather than at module level. It costs ~380MB and
    ~7s of numba/llvmlite at import time, the default plot asks for no layout at
    all, and every other entry point -- ``peek_log_root`` above all, whose whole
    point is being cheap -- paid all of it merely by importing this package.
    """
    import umap

    reducer = umap.UMAP(random_state=random_seed) if isinstance(random_seed, int) else umap.UMAP()
    started = time.perf_counter()
    embeddings = reducer.fit_transform(dtm.toarray())
    logger.debug("_umap_2d: %d document(s) in %.2fs.", dtm.shape[0], time.perf_counter() - started)
    return embeddings


def _points_frame(embeddings_2d, unique_terms, line_counts, folder_groups, grouped):
    """One row per log folder.

    ``embeddings_2d`` is ``None`` when no UMAP was asked for, and then the
    coordinate columns are *absent* rather than null: a null coordinate reads as
    a layout that failed, a missing column as one that was never run.
    """
    folders = folder_groups["folder"].to_list()
    groups = (
        folder_groups.get_column("group").to_list() if grouped else ["all"] * len(folders)
    )
    columns = {"folder": folders, "group": groups}
    if embeddings_2d is not None:
        columns["umap_x"] = np.asarray(embeddings_2d)[:, 0]
        columns["umap_y"] = np.asarray(embeddings_2d)[:, 1]
    columns["unique_terms"] = np.asarray(unique_terms).ravel()
    columns["lines"] = np.asarray(line_counts).ravel()
    return pl.DataFrame(columns)


def _add_group_traces(fig, points, target_folder, x_values, y_values, hovertemplate):
    """One marker trace per group, each with its own colour and shape.

    The target log folder is drawn as a trace of its own, in its group's colour
    but with the reserved shape at a larger size, since "group" is a shared
    colour category (e.g. all log folders of one application) and cannot tell
    the target apart from the baseline folders on its own without hovering.
    """
    folders = points["folder"].to_list()
    groups = points["group"].to_list()
    unique_groups = sorted(set(groups))
    # "all" is what group_folders_by_indices writes when nothing was grouped, so
    # using it as a legend entry would label every ungrouped plot with a word
    # that says nothing.
    ungrouped = unique_groups == ["all"]

    def add(name, marker, rows, opacity):
        if not rows:
            return
        fig.add_trace(go.Scatter(
            x=[x_values[i] for i in rows],
            y=[y_values[i] for i in rows],
            mode="markers",
            text=[folders[i] for i in rows],
            hovertemplate=hovertemplate,
            name=name,
            marker=marker,
            opacity=opacity,
        ))

    for index, group in enumerate(unique_groups):
        add(
            "Log folders" if ungrouped else group,
            _group_marker(index),
            [i for i, (folder, g) in enumerate(zip(folders, groups))
             if g == group and folder != target_folder],
            0.7,
        )

    target_rows = [i for i, folder in enumerate(folders) if folder == target_folder]
    if target_rows:
        marker = _group_marker(unique_groups.index(groups[target_rows[0]]), size=14)
        marker["symbol"] = TARGET_SYMBOL
        marker["line"] = {**MARKER_OUTLINE, "width": 2}
        add(f"target: {target_folder}", marker, target_rows, 1.0)


def _figures(points, target_folder, file, title_subject, plots):
    """Build the requested figures from the points frame.

    :returns: ``(fig_umap, fig_scatter)``, either of which is ``None`` when
        ``plots`` did not ask for it.
    """
    title = f"{title_subject}<br>Target log folder (cross):<br>{target_folder}"
    # The trace name carries the group, so hover spells the log folder out
    # rather than showing a bare column name.
    legend_note = "<extra>%{fullData.name}</extra>"

    fig_umap = None
    if "umap" in plots:
        fig_umap = go.Figure()
        _add_group_traces(
            fig_umap, points, target_folder,
            points["umap_x"].to_list(), points["umap_y"].to_list(),
            hovertemplate="Log folder: %{text}" + legend_note,
        )
        fig_umap.update_layout(
            title=title, xaxis_title="UMAP1", yaxis_title="UMAP2", legend_title_text="Group",
        )

    fig_scatter = None
    if "scatter" in plots:
        x_title = "Files" if file is True else "Unique terms"
        x_values = np.asarray(points["unique_terms"].to_list(), dtype=float)
        y_values = np.asarray(points["lines"].to_list(), dtype=float)

        # Log folders frequently share an exact line/term count, so identical points would
        # hide each other. Jitter proportionally, on the log scale for the log axis.
        jitter = 0.0033
        x_range = x_values.max() - x_values.min() if len(x_values) else 0.0
        x_jittered = x_values + np.random.normal(0, jitter * x_range, size=x_values.shape)
        log_y = np.log10(y_values + 1e-10)
        log_range = log_y.max() - log_y.min() if len(log_y) else 0.0
        y_jittered = 10 ** (log_y + np.random.normal(0, jitter * log_range, size=log_y.shape))

        fig_scatter = go.Figure()
        _add_group_traces(
            fig_scatter, points, target_folder, x_jittered.tolist(), y_jittered.tolist(),
            hovertemplate=(
                "Log folder: %{text}<br>" + x_title + ": %{x:,.0f}<br>Lines: %{y:,.0f}"
                + legend_note
            ),
        )
        fig_scatter.update_layout(
            title=title, xaxis_title=x_title, yaxis_title="Lines", yaxis_type="log",
            legend_title_text="Group",
        )
    return fig_umap, fig_scatter


def plot_folder(
    df, target_folder, baseline_folders="ALL", file=True, random_seed=None,
    group_by_indices=None, mask=True, content_format="Words", vectorizer="Count",
    plots=DEFAULT_PLOTS,
):
    """Plot every log folder as one point.

    :param file: ``True`` describes a log folder by its file names (forces
        ``content_format="File"``), ``False`` by its log text.
    :param group_by_indices: underscore-separated parts of the folder name to
        colour by, e.g. ``[0, 1]``.
    :param random_seed: int makes UMAP reproducible. LogDelta accepted this
        parameter but discarded it here, so its folder-level plots moved
        between log folders.
    :param plots: which of :data:`PLOTS` to build. Defaults to
        :data:`DEFAULT_PLOTS`, the "scatter" plot alone; add ``"umap"`` for
        the embedding, which is essentially the whole cost of the call.
    :returns: ``(points_df, fig_umap, fig_scatter, df)``, with a figure that was
        not asked for as ``None``. ``points_df`` has one row per log folder:
        ``folder, group, unique_terms, lines``, plus ``umap_x, umap_y`` when the
        UMAP was built.
    """
    plots = _validate_plots(plots)
    if file:
        content_format = "File"
    grouped = bool(group_by_indices)
    if grouped:
        df = log_root.group_folders_by_indices(df, group_by_indices)

    _, baseline_folder_names = log_root.prepare_folders(df, target_folder, baseline_folders)
    included = df.filter(pl.col("folder").is_in([target_folder] + baseline_folder_names))
    included, field = log_root.prepare_content(included, mask, content_format)

    folder_groups, documents = _aggregate_folder_documents(included, field, content_format, grouped)
    dtm = _document_term_matrix(documents, content_format, vectorizer)
    unique_terms = (dtm > 0).sum(axis=1)
    embeddings_2d = _umap_2d(dtm, random_seed) if "umap" in plots else None
    line_counts = (
        included.select("folder").group_by("folder").agg(pl.len().alias("lines")).sort("folder")
        .get_column("lines").to_numpy()
    )

    points = _points_frame(embeddings_2d, unique_terms, line_counts, folder_groups, grouped)
    subject = (
        "File Name Comparison Between Log Folders" if file
        else "Log Text Comparison Between Log Folders"
    )
    fig_umap, fig_scatter = _figures(points, target_folder, file, subject, plots)
    return points, fig_umap, fig_scatter, df


def plot_file_content(
    df, target_folder, baseline_folders="ALL", target_files="ALL", random_seed=None,
    group_by_indices=None, mask=True, content_format="Words", vectorizer="Count",
    plots=DEFAULT_PLOTS,
):
    """For each target file, plot each log folder's copy of that file as one point.

    :param plots: which of :data:`PLOTS` to build, defaulting to
        :data:`DEFAULT_PLOTS`. One UMAP layout is run per file here, so adding
        ``"umap"`` costs more the more files you asked for.
    :returns: ``(per_file, df)`` where ``per_file`` is a list of
        ``(file_name, points_df, fig_umap, fig_scatter)``, with a figure that was
        not asked for as ``None``.
    """
    plots = _validate_plots(plots)
    grouped = bool(group_by_indices)
    if grouped:
        df = log_root.group_folders_by_indices(df, group_by_indices)

    target_df, baseline_folder_names = log_root.prepare_folders(df, target_folder, baseline_folders)
    file_names = log_root.prepare_files(target_df, target_files)
    included = df.filter(pl.col("folder").is_in([target_folder] + baseline_folder_names))
    included, field = log_root.prepare_content(included, mask, content_format)

    per_file = []
    for file_name in file_names:
        file_df = included.filter(pl.col("file_name") == file_name)
        if file_df.select("folder").n_unique() < 2:
            # UMAP needs more than one point to say anything
            continue
        folder_groups, documents = _aggregate_folder_documents(
            file_df, field, content_format, grouped
        )
        dtm = _document_term_matrix(documents, content_format, vectorizer)
        unique_terms = (dtm > 0).sum(axis=1)
        embeddings_2d = _umap_2d(dtm, random_seed) if "umap" in plots else None
        line_counts = (
            file_df.select("folder").group_by("folder").agg(pl.len().alias("lines"))
            .sort("folder").get_column("lines").to_numpy()
        )
        points = _points_frame(embeddings_2d, unique_terms, line_counts, folder_groups, grouped)
        fig_umap, fig_scatter = _figures(
            points, target_folder, file_name,
            f"Textual Content Comparison Between Files: {file_name}",
            plots,
        )
        per_file.append((file_name, points, fig_umap, fig_scatter))

    return per_file, df


@functools.lru_cache(maxsize=1)
def _plotly_white():
    import plotly.io as pio
    return pio.templates["plotly_white"].to_plotly_json()


def plot_line_scores(df, title, display_mode="markers"):
    """Chronological plot of anomaly_line_content's (or sequence_line_event_prediction's)
    per-line anomaly scores.

    Each detector's raw score and its two moving averages are min-max
    normalized *as a family* so they share one 0-1 axis; across families the
    shapes stay comparable even though the raw scales are not.

    One detector family is one colour, so its raw score and its averages read as
    belonging together. Within a family the raw score is a scatter -- every point
    there is a log line someone may want to hover -- and the averages are lines.
    Hover follows from that: the scatters show the log line, the averages show
    line number and score, which keeps the message text out of eight of the
    twelve traces.

    :param display_mode: how the *raw* per-line scores are drawn (``"markers"``,
        ``"lines"``, ``"lines+markers"``). The moving averages ignore it and are
        always lines.
    """
    measure_groups = {
        prefix: [col for col in df.columns if prefix in col]
        for prefix in ("kmeans", "IF", "RM", "OOVD", "NEP", "LAP")
    }
    # numpy arrays, not lists: plotly validates a list element by element, which
    # took most of the time of a plot of a few thousand lines.
    line_numbers = df["line_number"].to_numpy()
    hover_text = df.select(
        pl.format(
            "Log: {}<br>{}",
            pl.col("m_message").str.slice(0, 100),
            pl.col("m_message").str.slice(100, 105),
        )
    ).to_series().to_numpy()

    normalized = df
    for columns in measure_groups.values():
        if columns:
            normalized = normalized.with_columns(
                scoring.normalize_measure_columns(df, columns)
            )

    scatters, lines = [], []
    for family_index, columns in enumerate(measure_groups.values()):
        columns = [col for col in columns if col in normalized.columns]
        if not columns:
            continue
        color = GROUP_COLORS[family_index % len(GROUP_COLORS)]
        # Widest window first, so the smoothest trend takes the solid, boldest line.
        windows = sorted(
            {w for w in map(_moving_average_window, columns) if w is not None},
            reverse=True,
        )
        for member_index, col in enumerate(columns):
            shared = dict(
                x=line_numbers,
                y=normalized[col].to_numpy(),
                name=col,
                connectgaps=False,
                # Draw order puts every line over every scatter; legendrank keeps
                # the legend grouped by detector family regardless.
                legendrank=1000 + family_index * 10 + member_index,
            )
            window = _moving_average_window(col)
            if window is None:
                # The family's own shape, so the four scatters stay apart for a
                # reader who cannot tell their colours apart.
                marker = _group_marker(family_index, size=4, symbol_index=family_index)
                # One marker per log line, so an outline would fill the gaps
                # between them into a smear.
                marker["line"] = {"width": 0}
                scatters.append(dict(
                    type="scatter", mode=display_mode, marker=marker, line=dict(color=color),
                    # The log line itself is what a raw score is worth hovering,
                    # so only these four traces carry it. Plotly serializes each
                    # trace's `text` separately, so putting it on the averages
                    # too tripled the message text in the file for no gain: a
                    # 20,000-line file was 70 MB of HTML, against 30 MB now.
                    text=hover_text, hoverinfo="text",
                    # Subordinate to the trend lines drawn over it.
                    opacity=0.55, **shared,
                ))
            else:
                rank = windows.index(window)
                lines.append(dict(
                    type="scatter", mode="lines",
                    # A point on a rolling mean is not a log line, so its hover
                    # answers where and how much instead -- built by plotly from
                    # the trace name and the coordinates, carrying no per-line
                    # array of its own.
                    hoverinfo="x+y+name",
                    line=dict(
                        color=color,
                        dash=MOVING_AVERAGE_DASHES[rank % len(MOVING_AVERAGE_DASHES)],
                        width=round(max(1.2, 2.6 - 0.7 * rank), 2),
                    ),
                    **shared,
                ))

    # Unvalidated: plotly's validation of the traces and the template took most of
    # the time of a figure, and a call draws one per scored file. The figure is
    # fixed here and checked by the tests, so there is nothing for it to catch.
    return go.Figure({
        "data": scatters + lines,
        "layout": {
            "title": {"text": title},
            "xaxis": {"title": {"text": "Line Number"}},
            "yaxis": {"title": {"text": "Normalized Anomaly Score (0-1)"}},
            "template": _plotly_white(),
        },
    }, _validate=False)
