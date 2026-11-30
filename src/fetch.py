import argparse
import logging
import time
from datetime import date, datetime, timedelta, timezone

import pandas as pd
import requests

from src import config

log = logging.getLogger(__name__)

ALL_COLUMNS = config.WEATHER_VARS + config.AIR_VARS
HISTORY_MODEL = "ecmwf_ifs"  
CHUNK_DAYS = 180  

def _get_json(url: str, params: dict) -> dict:
    last_err = None
    for attempt in range(1, config.MAX_RETRIES + 1):
        try:
            resp = requests.get(url, params=params, timeout=config.REQUEST_TIMEOUT)
            if 400 <= resp.status_code < 500 and resp.status_code != 429:
                raise ValueError(f"Bad request ({resp.status_code}): {resp.text[:300]}")
            resp.raise_for_status()
            data = resp.json()
            if isinstance(data, dict) and data.get("error"):
                raise ValueError(f"API error: {data.get('reason')}")
            return data
        except ValueError:
            raise  
        except requests.RequestException as err:
            last_err = err
            wait = 2 ** attempt
            log.warning("Request failed (attempt %d/%d): %s. Retrying in %ds",
                        attempt, config.MAX_RETRIES, err, wait)
            time.sleep(wait)
    raise RuntimeError(f"Failed after {config.MAX_RETRIES} attempts: {url}") from last_err


def _to_frame(data: dict, variables: list) -> pd.DataFrame:
    hourly = data.get("hourly")
    if not hourly or "time" not in hourly:
        raise ValueError("Response has no hourly data")
    missing = [v for v in variables if v not in hourly]
    if missing:
        raise ValueError(f"Response is missing variables: {missing}")

    df = pd.DataFrame({v: hourly[v] for v in variables})
    df.index = pd.to_datetime(hourly["time"], utc=True)
    df.index.name = "timestamp"
    return df


def _base_params(variables: list) -> dict:
    return {
        "latitude": config.LATITUDE,
        "longitude": config.LONGITUDE,
        "hourly": ",".join(variables),
        "timezone": config.TIMEZONE,
    }


def _merge(weather: pd.DataFrame, air: pd.DataFrame) -> pd.DataFrame:
    df = weather.join(air, how="outer").sort_index()
    df = df[~df.index.duplicated(keep="last")]
    return df[ALL_COLUMNS]


def _date_chunks(start: date, end: date):
    cur = start
    while cur <= end:
        chunk_end = min(cur + timedelta(days=CHUNK_DAYS - 1), end)
        yield cur, chunk_end
        cur = chunk_end + timedelta(days=1)

def fetch_recent() -> pd.DataFrame:
    extra = {"past_days": 2, "forecast_days": 1}

    weather_params = {**_base_params(config.WEATHER_VARS), **extra}
    air_params = {**_base_params(config.AIR_VARS), **extra}

    weather = _to_frame(_get_json(config.WEATHER_FORECAST_URL, weather_params),
                        config.WEATHER_VARS)
    air = _to_frame(_get_json(config.AIR_QUALITY_URL, air_params), config.AIR_VARS)

    df = _merge(weather, air)

    now_hour = pd.Timestamp(datetime.now(timezone.utc)).floor("h")
    df = df[df.index <= now_hour]
    return df.tail(24)


def fetch_history(start: str, end: str, model: str = HISTORY_MODEL) -> pd.DataFrame:
    start_d = date.fromisoformat(start)
    end_d = min(date.fromisoformat(end), datetime.now(timezone.utc).date())
    if start_d > end_d:
        raise ValueError("start must be on or before end")

    weather_parts, air_parts = [], []
    for s, e in _date_chunks(start_d, end_d):
        log.info("Fetching %s to %s", s, e)
        rng = {"start_date": s.isoformat(), "end_date": e.isoformat()}

        w_params = {**_base_params(config.WEATHER_VARS), **rng, "models": model}
        weather_parts.append(_to_frame(_get_json(config.WEATHER_ARCHIVE_URL, w_params),
                                       config.WEATHER_VARS))

        a_params = {**_base_params(config.AIR_VARS), **rng}
        air_parts.append(_to_frame(_get_json(config.AIR_QUALITY_URL, a_params),
                                   config.AIR_VARS))

    weather = pd.concat(weather_parts)
    air = pd.concat(air_parts)
    return _merge(weather, air)


def probe_air_quality_start(years=range(2020, 2025)) -> None:
    for year in years:
        for month in (1, 7):
            day = f"{year}-{month:02d}-01"
            try:
                data = _get_json(config.AIR_QUALITY_URL,
                                 {**_base_params(["us_aqi"]),
                                  "start_date": day, "end_date": day})
                values = data["hourly"]["us_aqi"]
                has = sum(v is not None for v in values)
                print(f"{day}: {has}/{len(values)} hours with us_aqi")
            except (ValueError, RuntimeError) as err:
                print(f"{day}: no data ({err})")


def _report(name: str, df: pd.DataFrame) -> None:
    print(f"\n=== {name} ===")
    print(f"rows: {len(df)}   range: {df.index.min()} -> {df.index.max()}")
    print(df.head(3))
    print("\nmissing values per column:")
    print(df.isna().sum()[df.isna().sum() > 0].to_string() or "none")


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    parser = argparse.ArgumentParser()
    parser.add_argument("--probe", action="store_true",
                        help="check how far back air quality data goes")
    args = parser.parse_args()

    if args.probe:
        probe_air_quality_start()
        return

    recent = fetch_recent()
    _report("fetch_recent (expect 24 rows, no future timestamps)", recent)

    end = date.today() - timedelta(days=1)
    start = end - timedelta(days=6)
    hist = fetch_history(start.isoformat(), end.isoformat())
    _report(f"fetch_history {start} -> {end} (expect 168 rows)", hist)


if __name__ == "__main__":
    main()