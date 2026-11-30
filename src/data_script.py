from datetime import date, timedelta
from src.fetch import fetch_history

end = date.today() - timedelta(days=1)
df = fetch_history("2023-01-01", end.isoformat())
df.to_parquet("data/raw_history.parquet")
print(len(df))