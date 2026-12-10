"""Combining several distance/anomaly measures into one comparable score.

The distance measures and the four anomaly detectors all live on wildly
different scales (KMeans returns a cluster distance, IsolationForest a shifted
decision function, RarityDetector and OOVDetector raw counts). Summing them raw is
meaningless, so results get combined two ways:

* ``zscore_sum`` -- per-column z-score, then summed. Sensitive to outliers.
* ``rank_sum``   -- per-column rank, then summed. Scale-free, and what
  LogDelta recommends sorting by: a measure that comes out wildly distorted
  drags a z-score sum with it, but moves a rank sum by at most one rank.

``rank_sum`` is a *within-result* ordering, not an absolute score. Rank 1 is the
least anomalous row on a measure, so over four measures the sum starts at 4 and
rises to ``4 * n_rows``; comparing one across results of different sizes, or over
different numbers of measures, is meaningless.

Ported from LogDelta's ``log_analysis_functions.py``.
"""

import warnings

import numpy as np
import polars as pl
from scipy.stats import rankdata, zscore

#: Column names produced by the distance measures.
DISTANCE_COLUMNS = ["cosine", "jaccard", "compression", "containment"]

#: Column names produced by the four anomaly detectors.
ANOMALY_COLUMNS = [
    "kmeans_pred_ano_proba",
    "IF_pred_ano_proba",
    "RM_pred_ano_proba",
    "OOVD_pred_ano_proba",
]


def _matrix(rows, columns):
    return np.array(
        [[np.nan if row.get(col) is None else row[col] for col in columns] for row in rows],
        dtype=float,
    )


def _combined(matrix, n_columns):
    """(zscore_sum, rank_sum) over the columns of ``matrix``; NaN marks a missing value."""
    if len(matrix) < 2:
        return np.zeros(len(matrix)), np.full(len(matrix), float(n_columns))
    zscore_sum = np.apply_along_axis(
        lambda col: zscore(col, nan_policy="omit"), axis=0, arr=matrix
    ).sum(axis=1)
    rank_sum = np.apply_along_axis(
        lambda col: rankdata(col, nan_policy="omit"), axis=0, arr=matrix
    ).sum(axis=1)
    return zscore_sum, rank_sum


def add_combined_scores(data, columns=None):
    """Append ``zscore_sum`` and ``rank_sum`` over ``columns``.

    :param data: a ``pl.DataFrame`` or a list of dicts.
    :param columns: measure columns to combine. Defaults to
        :data:`ANOMALY_COLUMNS` for a DataFrame and :data:`DISTANCE_COLUMNS`
        for a list, matching LogDelta's behaviour.
    :returns: the same type as ``data``, with the two extra fields.

    Columns absent from the data are skipped, so running a subset of the
    detectors still produces a usable combined score. Returns ``data``
    unchanged if it is empty or has no measure columns. A single row gets
    ``zscore_sum`` 0 and ``rank_sum`` the number of columns -- a z-score over
    one row is undefined.
    """
    if isinstance(data, pl.DataFrame):
        columns = columns if columns is not None else ANOMALY_COLUMNS
        present = [col for col in columns if col in data.columns]
        if data.height == 0 or not present:
            return data
        # Column by column, not through to_dicts(): the round trip through Python
        # dicts was nearly all the time on a frame of thousands of log lines.
        matrix = np.column_stack([
            data.get_column(col).cast(pl.Float64).fill_null(np.nan).to_numpy()
            for col in present
        ])
        zscore_sum, rank_sum = _combined(matrix, len(present))
        return data.with_columns(pl.Series("zscore_sum", zscore_sum, dtype=pl.Float64),
                                 pl.Series("rank_sum", rank_sum, dtype=pl.Float64))
    if not isinstance(data, list):
        raise ValueError(
            f"Unsupported datatype: {type(data)}. Supported: pl.DataFrame, list"
        )
    columns = columns if columns is not None else DISTANCE_COLUMNS
    present = [col for col in columns if data and col in data[0]]
    if not data or not present:
        return data
    zscore_sum, rank_sum = _combined(_matrix(data, present), len(present))
    for idx, row in enumerate(data):
        row["zscore_sum"] = float(zscore_sum[idx])
        row["rank_sum"] = float(rank_sum[idx])
    return data


def moving_averages(df, window_size):
    """Rolling mean of every numeric column, as ``moving_avg_<window>_<col>``.

    :returns: a frame of *only* the new columns, ready to ``with_columns`` onto
        the original.
    """
    numeric = [
        col
        for col, dtype in df.schema.items()
        if dtype in (pl.Float64, pl.Float32, pl.Int64, pl.Int32)
    ]
    if not numeric:
        raise ValueError("No numeric columns found in the DataFrame")
    return df.select(
        [
            pl.col(col).rolling_mean(window_size).alias(f"moving_avg_{window_size}_{col}")
            for col in numeric
        ]
    )


def normalize_measure_columns(df, columns):
    """Min-max normalize ``columns`` against a *shared* min and max.

    A detector's raw score and its 10/100-line moving averages belong to one
    measure family and must stay on a common scale so they can be plotted
    together. Nulls are filled with the column median before computing the
    range.
    """
    subset = df.select(columns)
    if subset.height == 0:
        return subset
    values = subset.to_numpy().astype(float)
    # The range in numpy, not in four polars queries: those were most of the time
    # of a small plot, and a call plots hundreds of files. numpy reads a null as
    # NaN, so it is used only when the columns have no NaN of their own: polars'
    # median counts a NaN, numpy's nanmedian skips it.
    if np.isnan(values).sum() == sum(subset.null_count().row(0)):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)  # all-null column: median NaN
            medians = np.nanmedian(values, axis=0)
        filled = np.where(np.isnan(values), medians, values)
        measure_min, measure_max = filled.min(), filled.max()
    else:
        filled = subset.with_columns(pl.all().fill_null(pl.all().median()))
        measure_min = filled.min().to_numpy().min()
        measure_max = filled.max().to_numpy().max()

    if measure_max == measure_min or not np.isfinite([measure_min, measure_max]).all():
        return subset

    return subset.select(
        [
            ((pl.col(col) - measure_min) / (measure_max - measure_min)).alias(col)
            for col in columns
        ]
    )


#: Fewest baseline log folders a clean range is formed from. With two, both
#: folders' values would be the same single distance.
MIN_CLEAN_FOLDERS = 3

#: Most baseline log folders a clean range is formed from. The range needs a
#: sample of clean-to-clean values, not all of them: 10 folders are 45 distance
#: pairs or 10 extra detector fits, while all 5,000 folders of a log root would
#: be 12.5 million pairs.
MAX_CLEAN_FOLDERS = 10


def median(values):
    values = [value for value in values if value is not None]
    return float(np.median(values)) if values else None


def clean_sample(baseline_folder_names):
    """The baseline folders a clean range is formed from: all of them up to
    MAX_CLEAN_FOLDERS, else that many evenly spaced in name order, so the same
    baseline folders always give the same sample."""
    names = sorted(baseline_folder_names)
    if len(names) <= MAX_CLEAN_FOLDERS:
        return names
    step = len(names) / MAX_CLEAN_FOLDERS
    return [names[int(i * step)] for i in range(MAX_CLEAN_FOLDERS)]


def range_row(values):
    """clean_min/clean_mid/clean_max of one measure's per-folder values."""
    values = [value for value in values if value is not None]
    return {"clean_min": min(values) if values else None,
            "clean_mid": median(values),
            "clean_max": max(values) if values else None}


def threshold_score(value, row):
    """value - clean_mid, in the measure's own units: 0 is a typical clean run,
    below 0 closer than typical, above clean_max - clean_mid beyond every one.
    Not divided by the clean spread: no scale (spread, MAD, IQR) survives clean
    runs that all score the same, which is common (identical logs, no unseen
    words), and any floor would be made up. ``value`` is a number or a Polars
    expression, so one row and a whole score column are handled the same way.
    Anchored on the median rather than clean_min because the min comes from a
    single folder and is noisy."""
    mid = row["clean_mid"]
    if value is None or mid is None:
        return None
    return value - mid


def highest_file(per_file, columns):
    """One row per target_folder: per column, the highest value over its files and,
    as ``<column>_file_name``, the file that has it. An anomaly can be in one file
    only, which a mean over the files would hide."""
    scored = {column: pl.col(column).is_not_null() for column in columns}
    return per_file.group_by("target_folder", maintain_order=True).agg(
        expr for column, keep in scored.items() for expr in (
            pl.col(column).max(),
            pl.col("file_name").filter(keep)
            .sort_by(pl.col(column).filter(keep), descending=True).first()
            .alias(f"{column}_file_name"),
        ))
