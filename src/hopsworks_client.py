from __future__ import annotations

import logging
from typing import Final

import hopsworks
import pandas as pd

from src import config

logger = logging.getLogger(__name__)

RAW_FG_NAME: Final[str] = "raw_observations"
FEATURES_FG_NAME: Final[str] = "weather_features"
FG_VERSION: Final[int] = 1
PRIMARY_KEY: Final[list[str]] = ["ts_key"]
EVENT_TIME: Final[str] = "timestamp"


def get_project():
    if not config.HOPSWORKS_API_KEY:
        raise RuntimeError("HOPSWORKS_API_KEY is not set (check your .env file)")
    return hopsworks.login(
        project=config.HOPSWORKS_PROJECT,
        api_key_value=config.HOPSWORKS_API_KEY,
    )


def get_feature_store():
    return get_project().get_feature_store()


def get_raw_feature_group(feature_store):
    return feature_store.get_or_create_feature_group(
        name=RAW_FG_NAME,
        version=FG_VERSION,
        description="Hourly raw weather and air-quality observations (UTC), not imputed.",
        primary_key=PRIMARY_KEY,
        event_time=EVENT_TIME,
        online_enabled=False,
    )


def get_features_feature_group(feature_store):
    return feature_store.get_or_create_feature_group(
        name=FEATURES_FG_NAME,
        version=FG_VERSION,
        description="Hourly model features with 24h-ahead targets (UTC).",
        primary_key=PRIMARY_KEY,
        event_time=EVENT_TIME,
        online_enabled=False,
    )


def prepare_for_insert(frame: pd.DataFrame) -> pd.DataFrame:
    out = frame.copy()
    integer_columns = out.select_dtypes(include="integer").columns
    out[integer_columns] = out[integer_columns].astype("int64")
    return out


def insert_frame(feature_group, frame: pd.DataFrame) -> None:
    prepared = prepare_for_insert(frame)
    logger.info(
        "Inserting %d rows into %s v%d",
        len(prepared), feature_group.name, feature_group.version,
    )
    feature_group.insert(prepared, write_options={"wait_for_job": True})


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    project = get_project()
    feature_store = project.get_feature_store()
    print(f"project: {project.name}")
    print(f"feature store: {feature_store.name}")


if __name__ == "__main__":
    main()