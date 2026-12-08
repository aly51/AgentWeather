from __future__ import annotations

import argparse
import logging
import math
from datetime import date, timedelta
from typing import Final

import pandas as pd

from src.features import RAW_COLUMNS, WARMUP_HOURS, build_features, with_keys
from src.fetch import fetch_history, fetch_recent
from src.hopsworks_client import (
    get_feature_store,
    get_features_feature_group,
    get_raw_feature_group,
    insert_frame,
)

logger = logging.getLogger(__name__)

FEATURE_UPDATE_HOURS: Final[int] = 48
HISTORY_MARGIN_HOURS: Final[int] = 24
HISTORY_HOURS: Final[int] = WARMUP_HOURS + FEATURE_UPDATE_HOURS + HISTORY_MARGIN_HOURS
BACKFILL_MARGIN_DAYS: Final[int] = math.ceil(WARMUP_HOURS / 24) + 1

def load_recent_history(raw_feature_group, since: pd.Timestamp) -> pd.DataFrame:
    stored = raw_feature_group.read()
    stored["timestamp"] = pd.to_datetime(stored["timestamp"], utc=True)
    history = stored.set_index("timestamp").sort_index()[RAW_COLUMNS]
    return history.loc[history.index >= since]


def merge_observations(recent: pd.DataFrame, history: pd.DataFrame) -> pd.DataFrame:
    merged = recent.combine_first(history)
    merged.index.name = "timestamp"
    return merged[RAW_COLUMNS].sort_index()


def _write(
    raw_feature_group,
    features_feature_group,
    raw_rows: pd.DataFrame,
    feature_rows: pd.DataFrame,
    dry_run: bool,
) -> None:
    logger.info(
        "Rows: %d raw (%s -> %s), %d features (%s -> %s)",
        len(raw_rows), raw_rows.index.min(), raw_rows.index.max(),
        len(feature_rows), feature_rows.index.min(), feature_rows.index.max(),
    )
    newest = feature_rows.iloc[-1]
    logger.info(
        "Newest feature row: n_imputed=%d, n_missing_after=%d",
        newest["n_imputed"], newest["n_missing_after"],
    )
    if dry_run:
        logger.info("Dry run: nothing written")
        return
    insert_frame(raw_feature_group, with_keys(raw_rows))
    insert_frame(features_feature_group, with_keys(feature_rows))


def run_hourly(dry_run: bool = False) -> None:
    recent = fetch_recent()
    if recent.empty:
        raise RuntimeError("fetch_recent() returned no rows")

    feature_store = get_feature_store()
    raw_fg = get_raw_feature_group(feature_store)
    features_fg = get_features_feature_group(feature_store)

    since = recent.index.max() - pd.Timedelta(hours=HISTORY_HOURS)
    history = load_recent_history(raw_fg, since)
    merged = merge_observations(recent, history)

    features = build_features(merged).tail(FEATURE_UPDATE_HOURS)
    if features.empty:
        raise RuntimeError(
            "Not enough raw history to build features - run the backfill first"
        )
    raw_rows = merged.loc[merged.index.isin(recent.index)]
    _write(raw_fg, features_fg, raw_rows, features, dry_run)


def run_backfill(start: date, end: date, dry_run: bool = False) -> None:
    fetch_start = start - timedelta(days=BACKFILL_MARGIN_DAYS)
    raw = fetch_history(fetch_start.isoformat(), end.isoformat())

    start_ts = pd.Timestamp(start, tz="UTC")
    features = build_features(raw)
    features = features.loc[features.index >= start_ts]
    raw_rows = raw.loc[raw.index >= start_ts]
    if features.empty:
        raise RuntimeError("No feature rows produced for the requested range")

    raw_fg = features_fg = None
    if not dry_run:
        feature_store = get_feature_store()
        raw_fg = get_raw_feature_group(feature_store)
        features_fg = get_features_feature_group(feature_store)
    _write(raw_fg, features_fg, raw_rows, features, dry_run)

def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Hourly feature pipeline with a backfill mode."
    )
    parser.add_argument(
        "--backfill", nargs=2, metavar=("START", "END"),
        type=date.fromisoformat,
        help="backfill an inclusive date range (YYYY-MM-DD YYYY-MM-DD)",
    )
    parser.add_argument(
        "--dry-run", action="store_true",
        help="build everything but do not write to Hopsworks",
    )
    return parser.parse_args()


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    args = _parse_args()
    if args.backfill:
        start, end = args.backfill
        run_backfill(start, end, dry_run=args.dry_run)
    else:
        run_hourly(dry_run=args.dry_run)


if __name__ == "__main__":
    main()