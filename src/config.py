import os
from dotenv import load_dotenv

load_dotenv()

CITY = "Lahore"
LATITUDE = 31.5497
LONGITUDE = 74.3436
TIMEZONE = "UTC"

WEATHER_FORECAST_URL = "https://api.open-meteo.com/v1/forecast"
WEATHER_ARCHIVE_URL = "https://archive-api.open-meteo.com/v1/archive"
AIR_QUALITY_URL = "https://air-quality-api.open-meteo.com/v1/air-quality"

WEATHER_VARS = [
    "temperature_2m",
    "relative_humidity_2m",
    "precipitation",
    "wind_speed_10m",
    "wind_direction_10m",
    "pressure_msl",
    "cloud_cover",
    "dew_point_2m",
]
AIR_VARS = [
    "us_aqi",
    "pm2_5",
    "pm10",
    "nitrogen_dioxide",
    "ozone",
    "sulphur_dioxide",
    "carbon_monoxide",
    "uv_index",
]

REQUEST_TIMEOUT = 30
MAX_RETRIES = 3

HOPSWORKS_API_KEY = os.getenv("HOPSWORKS_API_KEY")
HOPSWORKS_PROJECT = os.getenv("HOPSWORKS_PROJECT")
GROQ_API_KEY = os.getenv("GROQ_API_KEY")
AQICN_TOKEN = os.getenv("AQICN_TOKEN")