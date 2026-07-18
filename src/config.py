"""プロジェクト全体で共有する設定。

パスと分析パラメータをここに集約する。ノートブック側・スクリプト側の
どちらからも `from src.config import ...` で参照する。
"""

from pathlib import Path

# ---------------------------------------------------------------- パス
PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data"
RAW_DIR = DATA_DIR / "raw"  # Divvy 月次 CSV（zip 展開後）
PROCESSED_DIR = DATA_DIR / "processed"
EXTERNAL_DIR = DATA_DIR / "external"  # 気象・GBFS 容量など外部データ
REPORTS_DIR = PROJECT_ROOT / "reports"

for _d in (RAW_DIR, PROCESSED_DIR, EXTERNAL_DIR, REPORTS_DIR):
    _d.mkdir(parents=True, exist_ok=True)

# ---------------------------------------------------------------- 対象期間
START_DATE = "2025-05-01"
END_DATE = "2026-04-30"
# Divvy 公開データの月次 zip 名に使う年月リスト（YYYYMM）
MONTHS = [
    "202505",
    "202506",
    "202507",
    "202508",
    "202509",
    "202510",
    "202511",
    "202512",
    "202601",
    "202602",
    "202603",
    "202604",
]

# ---------------------------------------------------------------- データソース
DIVVY_BASE_URL = "https://divvy-tripdata.s3.amazonaws.com"
GBFS_STATION_INFO_URL = "https://gbfs.divvybikes.com/gbfs/en/station_information.json"
OPEN_METEO_URL = "https://archive-api.open-meteo.com/v1/archive"
CHICAGO_LAT, CHICAGO_LNG = 41.85, -87.65

# ---------------------------------------------------------------- 前処理
MIN_DURATION_MIN = 1  # これ未満は誤操作とみなし除外
MAX_DURATION_MIN = 1440  # これ超は駐輪忘れとみなし除外
MIN_STATION_TRIPS = 500  # クラスタリング・流量分析の対象とする最小総利用件数

# ---------------------------------------------------------------- クラスタリング
K_CLUSTERS = 3
CLUSTER_RANDOM_STATE = 42

# ---------------------------------------------------------------- 学期効果の同気温帯比較
# シカゴ大学（Hyde Park）周辺のステーションを囲う緯度経度ボックス
UCHICAGO_BBOX = {
    "lat_min": 41.775,
    "lat_max": 41.805,
    "lng_min": -87.615,
    "lng_max": -87.580,
}
# 比較に使う気温帯（℃）。学期中と休暇中の両方に十分な日数がある帯を選ぶ
TEMP_BANDS = [(5, 10), (10, 15), (15, 20), (20, 25)]

# ---------------------------------------------------------------- 時間帯別需要予測
FORECAST_TOP_N_STATIONS = 50  # 予測対象とする利用上位ステーション数
FORECAST_TEST_DAYS = 60  # 末尾何日分をテスト期間にするか（時系列分割）

# ---------------------------------------------------------------- 再配置最適化
REBALANCE_MIN_UNITS = 1  # この台数未満の偏在しかない駅は計画から除外
REBALANCE_TOP_N = 40  # 各時間帯で最適化対象にする偏在上位ステーション数
REBALANCE_HOURLY_CAP = 30  # 1 時間帯に運べる総台数の上限（トラック台数×積載の目安）
