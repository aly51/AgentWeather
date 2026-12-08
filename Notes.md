## Week 1:
**City:** I chose Lahore as my target city, since I am well versed with the weather here, so finding any inconsistency would be relatively easy for me.
**Data Sources:** I am using Open Meteo since it gives me both aqi data and weather data also it allows access to historical data. So, it fulfills all my data needs at a single source.
**Backfill History:** During Data Probe I found out that open meteo started storing full range of hourly data for Lahore starting from somewhere in last half of 2022, so rather than pinpointing exact date I went with 1st Jan,2023 as starting date, and 29th Nov, 2026 as ending date.
**Data Quality:** After collecting historical data I ensured that there is no missing or duplicate data along with looking for any inconsistency in data.
**Key Decisions:** Everything was stored in UTC timezone and will only be converted into local timezone at dashboard, rain probability will come from perciptation feature where >=0.1mm will be used as threshold, wind direction will be encoded to sin cos during EDA. 

**Recap:** This week along with setting up the project structure, I created all the required accounts, such as hopsworks and groq along with that I finalized my data source. Following that I locked in my config file, than created a fetch file which has two functions one collects live data using the forecast API endpoint to collect past 24 hours of data (*The forecasts collected won't be used in dashboard the dashboard will only show model predictions these will only be used for live data as input for model*), second function collects historical data, following that I created a data_script file which collected all data starting from 1-1-2023, lastly after all data was downloaded and loaded into a parquet file I checked data consistency in EDA file which I will continue to build upon in coming weeks.



## Week 2:
**Feature Store:** I am using Hopsworks free tier for feature store. There are two feature groups, 'raw_features' contains 16 raw columns obtained from api and are not imputed, and 'weather_features' holds the model features plus targets. ts_key is used as primary key to avoid duplicating on re runs.

**Imputation:**
- upto 3 hours: Linear Interpolation
- 4-6 hours: forward fill
- longer gaps: left missing and counted as n_missing_after
- percipitation: only forward fill
- wind direction: filled through sin/cos components.
The historical data needed no backfill, so this stratergy will only be used for live data.

**Features (141 columns: 132 features + 9 targets):**
- time: hour, day of week, month, day of year, weekend flag, sin/cos of hour and month
- wind direction as sin/cos
- for 8 key columns (temperature, humidity, precipitation, wind speed, pressure, AQI, PM2.5, UV): lags (1, 3, 6, 24 h), rolling means (3, 6, 24, 168 h), rolling std and max (24 h), and rate of change (1, 3, 24 h)
- Every feature at time t only uses data up to t. I tested this by cutting the data at t and checking the features were identical.

**Targets:** Shifted 24 hours ahead: AQI, temperature, precipitation, humidity, UV, wind speed, plus a rain flag (`precipitation > 0.1 mm`) and wind direction sin/cos. The newest 24 rows have no target and are used only for forecasting.

**Hourly Pipeline (`feature_pipeline.py`):** fetch the last 24 hours, read ~10 days of recent raw history from Hopsworks, merge (a fresh API value wins, a stored value fills in when the API returns nothing), impute, build features, then upsert the new raw rows and the newest 48 feature rows. Rewriting 48 rows lets older rows receive their targets once the later observations arrive. The same script has a `--backfill START END` mode, so history and live data go through identical code.

**Verification:**
- Stored features compared with a local recomputation: same keys, same time range, maximum difference 0.0.
- Row counts after the backfill and hourly runs: raw [fill in], features [fill in], 0 duplicate keys.
- Running the hourly job twice left the counts unchanged. [fill in only if this is true]

**Known Limitations:** The historical data (reanalysis) and the live data (Forecast API recent hours) come from different datasets, so there is a small train/serve skew; the Drift Agent will monitor it. Each hourly run takes about 2.5 minutes, mostly Hopsworks writes. A harmless Hopsworks warning about timestamp precision (ns to us) appears on every write.

**Recap:** This week I built the imputation and feature code, created the two Hopsworks feature groups, loaded the full history from 1 Jan 2023, and built the hourly pipeline that also serves as the backfill script. The next step is the training pipeline.