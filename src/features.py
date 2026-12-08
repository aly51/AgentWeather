from __future__ import annotations

import logging
from pathlib import Path
from typing import Final

import numpy as np
import pandas as pd

from src import config

logger = logging.getLogger(__name__)

__all__ = [
    "RAW_COLUMNS",
    "TARGET_COLUMNS",
    "WARMUP_HOURS",
    "build_features",
    "impute",
    "target_name",
    "with_keys",
]

RAW_COLUMNS: Final[list[str]] = config.WEATHER_VARS + config.AIR_VARS
WIND_DIRECTION_COLUMN: Final[str] = "wind_direction_10m"

MAX_INTERPOLATE_HOURS: Final[int] = 3
MAX_FFILL_HOURS: Final[int] = 6
FFILL_ONLY_COLUMNS: Final[tuple[str, ...]] = ("precipitation",)

BASE_FEATURE_COLUMNS: Final[tuple[str, ...]] = (
    "temperature_2m",
    "relative_humidity_2m",
    "precipitation",
    "wind_speed_10m",
    "pressure_msl",
    "us_aqi",
    "pm2_5",
    "uv_index",
)
LAG_HOURS: Final[tuple[int, ...]] = (1, 3, 6, 24)
ROLLING_MEAN_HOURS: Final[tuple[int, ...]] = (3, 6, 24, 168)
ROLLING_STATS_HOURS: Final[int] = 24  
DIFF_HOURS: Final[tuple[int, ...]] = (1, 3, 24)

WARMUP_HOURS: Final[int] = (
    max(*LAG_HOURS, *ROLLING_MEAN_HOURS, ROLLING_STATS_HOURS, *DIFF_HOURS) - 1
)

TARGET_HORIZON_HOURS: Final[int] = 24
RAIN_THRESHOLD_MM: Final[float] = 0.1
TARGET_SOURCES: Final[dict[str, str]] = {
    "aqi": "us_aqi",
    "temperature": "temperature_2m",
    "precipitation": "precipitation",
    "humidity": "relative_humidity_2m",
    "uv": "uv_index",
    "wind_speed": "wind_speed_10m",
}


def target_name(metric: str) -> str:
    return f"target_{metric}_{TARGET_HORIZON_HOURS}h"


TARGET_COLUMNS: Final[list[str]] = [
    *(target_name(metric) for metric in TARGET_SOURCES),
    target_name("rain"),
    target_name("wind_dir_sin"),
    target_name("wind_dir_cos"),
]

def _validate_raw(raw: pd.DataFrame) -> None:
    if not isinstance(raw.index, pd.DatetimeIndex):
        raise TypeError("raw must be indexed by a DatetimeIndex")
    if raw.index.tz is None:
        raise ValueError("raw index must be timezone-aware (UTC)")
    if raw.index.has_duplicates:
        raise ValueError("raw index contains duplicate timestamps")
    missing = [column for column in RAW_COLUMNS if column not in raw.columns]
    if missing:
        raise ValueError(f"raw is missing columns: {missing}")


def _gap_lengths(is_missing: pd.Series) -> pd.Series:
    run_id = (~is_missing).cumsum()
    return is_missing.groupby(run_id).transform("sum")


def _fill_series(series: pd.Series, ffill_only: bool = False) -> pd.Series:
    is_missing = series.isna()
    if not is_missing.any():
        return series

    gaps = _gap_lengths(is_missing)
    forward_filled = series.ffill()
    filled = series.copy()

    if ffill_only:
        fill_mask = is_missing & (gaps <= MAX_FFILL_HOURS)
        filled[fill_mask] = forward_filled[fill_mask]
        return filled

    interpolated = series.interpolate(method="linear", limit_area="inside")
    short_gap = is_missing & (gaps <= MAX_INTERPOLATE_HOURS)
    filled[short_gap] = interpolated[short_gap]

    still_missing = is_missing & filled.isna() & (gaps <= MAX_FFILL_HOURS)
    filled[still_missing] = forward_filled[still_missing]
    return filled


def impute(raw: pd.DataFrame) -> pd.DataFrame:
    _validate_raw(raw)

    data = raw[RAW_COLUMNS].copy()
    data.index = data.index.tz_convert("UTC")
    full_index = pd.date_range(
        data.index.min(), data.index.max(), freq="h", name="timestamp"
    )
    data = data.reindex(full_index)
    missing_before = data.isna()

    direction = data[WIND_DIRECTION_COLUMN]
    radians = np.deg2rad(direction)
    wind_sin = _fill_series(pd.Series(np.sin(radians), index=data.index))
    wind_cos = _fill_series(pd.Series(np.cos(radians), index=data.index))
    restored = pd.Series(
        np.rad2deg(np.arctan2(wind_sin, wind_cos)) % 360, index=data.index
    )

    for column in RAW_COLUMNS:
        if column == WIND_DIRECTION_COLUMN:
            continue
        data[column] = _fill_series(
            data[column], ffill_only=column in FFILL_ONLY_COLUMNS
        )
    data[WIND_DIRECTION_COLUMN] = direction.where(direction.notna(), restored)

    missing_after = data.isna()
    data["n_imputed"] = (missing_before & ~missing_after).sum(axis=1).astype("int16")
    data["n_missing_after"] = missing_after.sum(axis=1).astype("int16")

    logger.info(
        "Imputed %d values; %d values remain missing",
        int(data["n_imputed"].sum()),
        int(data["n_missing_after"].sum()),
    )
    return data


def _cyclical(values: np.ndarray, period: float, name: str) -> dict[str, np.ndarray]:
    angle = 2 * np.pi * values / period
    return {f"{name}_sin": np.sin(angle), f"{name}_cos": np.cos(angle)}


def _time_features(index: pd.DatetimeIndex) -> dict[str, pd.Series]:
    hour = index.hour.to_numpy()
    month = index.month.to_numpy()
    day_of_week = index.day_of_week.to_numpy()

    columns: dict[str, np.ndarray] = {
        "hour": hour,
        "day_of_week": day_of_week,
        "month": month,
        "day_of_year": index.day_of_year.to_numpy(),
        "is_weekend": (day_of_week >= 5).astype("int8"),
        **_cyclical(hour, 24, "hour"),
        **_cyclical(month, 12, "month"),
    }
    return {name: pd.Series(values, index=index) for name, values in columns.items()}


def _lag_features(data: pd.DataFrame) -> dict[str, pd.Series]:
    return {
        f"{column}_lag_{hours}h": data[column].shift(hours)
        for column in BASE_FEATURE_COLUMNS
        for hours in LAG_HOURS
    }


def _rolling_features(data: pd.DataFrame) -> dict[str, pd.Series]:
    features: dict[str, pd.Series] = {}
    for column in BASE_FEATURE_COLUMNS:
        for hours in ROLLING_MEAN_HOURS:
            window = data[column].rolling(hours, min_periods=hours)
            features[f"{column}_roll_mean_{hours}h"] = window.mean()
        window = data[column].rolling(ROLLING_STATS_HOURS, min_periods=ROLLING_STATS_HOURS)
        features[f"{column}_roll_std_{ROLLING_STATS_HOURS}h"] = window.std()
        features[f"{column}_roll_max_{ROLLING_STATS_HOURS}h"] = window.max()
    return features


def _diff_features(data: pd.DataFrame) -> dict[str, pd.Series]:
    return {
        f"{column}_diff_{hours}h": data[column].diff(hours)
        for column in BASE_FEATURE_COLUMNS
        for hours in DIFF_HOURS
    }


def _target_features(data: pd.DataFrame) -> pd.DataFrame:
    shift = -TARGET_HORIZON_HOURS
    targets = {
        target_name(metric): data[source].shift(shift)
        for metric, source in TARGET_SOURCES.items()
    }

    future_precipitation = data["precipitation"].shift(shift)
    targets[target_name("rain")] = (
        future_precipitation.gt(RAIN_THRESHOLD_MM)
        .astype("float64")
        .where(future_precipitation.notna())
    )

    future_direction = np.deg2rad(data[WIND_DIRECTION_COLUMN]).shift(shift)
    targets[target_name("wind_dir_sin")] = np.sin(future_direction)
    targets[target_name("wind_dir_cos")] = np.cos(future_direction)

    return pd.DataFrame(targets, index=data.index)

def build_features(
    raw: pd.DataFrame,
    include_targets: bool = True,
    drop_warmup: bool = True,
) -> pd.DataFrame:
    data = impute(raw)

    features: dict[str, pd.Series] = {
        column: data[column]
        for column in RAW_COLUMNS
        if column != WIND_DIRECTION_COLUMN
    }
    direction = np.deg2rad(data[WIND_DIRECTION_COLUMN])
    features["wind_dir_sin"] = np.sin(direction)
    features["wind_dir_cos"] = np.cos(direction)
    features.update(_time_features(data.index))
    features.update(_lag_features(data))
    features.update(_rolling_features(data))
    features.update(_diff_features(data))
    features["n_imputed"] = data["n_imputed"]
    features["n_missing_after"] = data["n_missing_after"]

    frame = pd.DataFrame(features, index=data.index)
    if include_targets:
        frame = frame.join(_target_features(data))
    if drop_warmup:
        frame = frame.iloc[WARMUP_HOURS:]

    logger.info("Built %d rows x %d columns", len(frame), frame.shape[1])
    return frame


def with_keys(frame: pd.DataFrame) -> pd.DataFrame:
    if frame.index.name != "timestamp":
        raise ValueError("frame index must be named 'timestamp'")
    out = frame.reset_index()
    epoch = pd.Timestamp("1970-01-01", tz="UTC")
    out["ts_key"] = ((out["timestamp"] - epoch) // pd.Timedelta(seconds=1)).astype(
        "int64"
    )
    return out

def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    path = Path("data/raw_history.parquet")
    raw = pd.read_parquet(path)
    features = build_features(raw)

    feature_columns = [c for c in features.columns if c not in TARGET_COLUMNS]
    print(f"shape: {features.shape}")
    print(f"range: {features.index.min()} -> {features.index.max()}")
    print(f"feature columns: {len(feature_columns)}, target columns: {len(TARGET_COLUMNS)}")

    nan_features = features[feature_columns].isna().sum()
    print("\nfeature columns with NaN:", nan_features[nan_features > 0].to_dict() or "none")
    print("rows without target (expect", TARGET_HORIZON_HOURS, "):",
          int(features[TARGET_COLUMNS].isna().any(axis=1).sum()))


if __name__ == "__main__":
    main()