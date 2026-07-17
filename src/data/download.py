"""生データの取得。

Divvy 乗降履歴（月次 zip）・Open-Meteo 気象データ（日次と時間別）・
GBFS ステーション容量の 3 種類をダウンロードする。生データはライセンス上
リポジトリに含めないため、クローン後に本モジュールを実行して取得する。
"""
from __future__ import annotations

import io
import json
import zipfile

import pandas as pd
import requests

from src.config import (
    CHICAGO_LAT,
    CHICAGO_LNG,
    DIVVY_BASE_URL,
    END_DATE,
    EXTERNAL_DIR,
    GBFS_STATION_INFO_URL,
    MONTHS,
    OPEN_METEO_URL,
    RAW_DIR,
    START_DATE,
)


def download_divvy_trips(months: list[str] | None = None) -> None:
    """月次 zip をダウンロードして data/raw/ に CSV を展開する。"""
    months = months or MONTHS
    for ym in months:
        name = f"{ym}-divvy-tripdata"
        dest = RAW_DIR / f"{name}.csv"
        if dest.exists():
            print(f"skip (exists): {dest.name}")
            continue
        url = f"{DIVVY_BASE_URL}/{name}.zip"
        print(f"downloading {url}")
        r = requests.get(url, timeout=120)
        r.raise_for_status()
        with zipfile.ZipFile(io.BytesIO(r.content)) as zf:
            csv_names = [n for n in zf.namelist() if n.endswith(".csv")]
            with zf.open(csv_names[0]) as f, open(dest, "wb") as out:
                out.write(f.read())
        print(f"saved: {dest.name}")


def download_weather_daily() -> pd.DataFrame:
    """日次の平均気温・降水量合計・最大風速を取得して保存する。"""
    params = {
        "latitude": CHICAGO_LAT,
        "longitude": CHICAGO_LNG,
        "start_date": START_DATE,
        "end_date": END_DATE,
        "daily": [
            "temperature_2m_mean",
            "precipitation_sum",
            "windspeed_10m_max",
        ],
        "timezone": "America/Chicago",
    }
    raw = requests.get(OPEN_METEO_URL, params=params, timeout=60).json()
    df = pd.DataFrame(
        {
            "date": raw["daily"]["time"],
            "temp": raw["daily"]["temperature_2m_mean"],
            "precip": raw["daily"]["precipitation_sum"],
            "wind": raw["daily"]["windspeed_10m_max"],
        }
    )
    df["date"] = pd.to_datetime(df["date"])
    dest = EXTERNAL_DIR / "weather_daily.csv"
    df.to_csv(dest, index=False)
    print(f"saved: {dest}")
    return df


def download_weather_hourly() -> pd.DataFrame:
    """時間別の気温・降水量・風速を取得して保存する（時間帯別予測に使う）。"""
    params = {
        "latitude": CHICAGO_LAT,
        "longitude": CHICAGO_LNG,
        "start_date": START_DATE,
        "end_date": END_DATE,
        "hourly": ["temperature_2m", "precipitation", "windspeed_10m"],
        "timezone": "America/Chicago",
    }
    raw = requests.get(OPEN_METEO_URL, params=params, timeout=120).json()
    df = pd.DataFrame(
        {
            "datetime": raw["hourly"]["time"],
            "temp": raw["hourly"]["temperature_2m"],
            "precip": raw["hourly"]["precipitation"],
            "wind": raw["hourly"]["windspeed_10m"],
        }
    )
    df["datetime"] = pd.to_datetime(df["datetime"])
    dest = EXTERNAL_DIR / "weather_hourly.csv"
    df.to_csv(dest, index=False)
    print(f"saved: {dest}")
    return df


def download_station_capacity() -> pd.DataFrame:
    """GBFS station_information からステーション容量（ドック数）を取得する。

    GBFS は現在時点のスナップショットであり分析期間中の容量変更は追えないが、
    「純流量を容量で正規化した逼迫度」の近似としては十分機能する。
    """
    raw = requests.get(GBFS_STATION_INFO_URL, timeout=60).json()
    stations = raw["data"]["stations"]
    df = pd.DataFrame(
        [
            {
                "station": s.get("name"),
                "capacity": s.get("capacity"),
                "gbfs_lat": s.get("lat"),
                "gbfs_lng": s.get("lon"),
            }
            for s in stations
        ]
    ).dropna(subset=["station", "capacity"])
    # 同名ステーションが複数エントリを持つ場合は容量の合計を採る
    df = (
        df.groupby("station", as_index=False)
        .agg(capacity=("capacity", "sum"), gbfs_lat=("gbfs_lat", "mean"), gbfs_lng=("gbfs_lng", "mean"))
    )
    dest = EXTERNAL_DIR / "station_capacity.csv"
    df.to_csv(dest, index=False)
    print(f"saved: {dest} ({len(df)} stations)")
    return df


if __name__ == "__main__":
    download_divvy_trips()
    download_weather_daily()
    download_weather_hourly()
    download_station_capacity()
