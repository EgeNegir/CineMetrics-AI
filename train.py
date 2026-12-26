"""
CineMetrics AI — Sızıntısız (Leakage-Free) IMDb Puanı Tahmin Pipeline'ı.

Bu betik:
1. `temiz_film_verisi.csv` dosyasını (yoksa `tmdb_5000_movies.csv` + `tmdb_5000_credits.csv`
   dosyalarını birleştirip temizleyerek) yükler.
2. Yalnızca vizyon öncesi (pre-release) bilinen 5 özelliği seçer:
   `budget`, `runtime`, `main_genre`, `director`, `lead_actor`.
   Vizyon sonrası sızıntı oluşturan `revenue`, `vote_count`, `popularity` sütunlarını kesinlikle dışlar.
3. `budget` ve `runtime` sütunlarındaki `0` değerlerini `np.nan` olarak işaretler.
4. `release_date` / `release_year` mevcutsa zamana göre %80 eğitim / %20 test bölmesi yapar
   (aksi halde `train_test_split(..., test_size=0.20, random_state=42)` uygular).
5. IQR aykırı değer filtresini yalnızca eğitim setine (`X_train`, `y_train`) uygular.
6. Tüm ön işleme adımlarını (`SimpleImputer`, `OneHotEncoder`, `TargetEncoder`) tek bir
   `ColumnTransformer + Pipeline` içinde eğiterek veri sızıntısını tamamen engeller.
7. Baseline (`LinearRegression`, ölçekleme ile) ve ana modeli (`RandomForestRegressor`)
   test seti ve 5-fold CV metrikleriyle değerlendirir.
8. Ana pipeline'ı `artifacts/cinemetrics_pipeline.pkl` ve yalnızca `X_train`/`y_train`'den
   türetilen istatistikleri `artifacts/metadata.json` olarak kaydeder.
"""

from __future__ import annotations

import json
import warnings
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error
from sklearn.model_selection import KFold, cross_validate, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler, TargetEncoder

# TargetEncoder random_state deprecation uyarısını (sklearn 1.9+) konsolu temiz tutmak için sustur
warnings.filterwarnings(
    "ignore",
    message=".*TargetEncoder.*random_state.*",
    category=FutureWarning,
)

BASE_DIR = Path(__file__).resolve().parent
ARTIFACTS_DIR = BASE_DIR / "artifacts"
PIPELINE_PATH = ARTIFACTS_DIR / "cinemetrics_pipeline.pkl"
METADATA_PATH = ARTIFACTS_DIR / "metadata.json"

CLEAN_CSV = BASE_DIR / "temiz_film_verisi.csv"
TMDB_MOVIES_CSV = BASE_DIR / "tmdb_5000_movies.csv"
TMDB_CREDITS_CSV = BASE_DIR / "tmdb_5000_credits.csv"

FEATURES = ["budget", "runtime", "main_genre", "director", "lead_actor"]
NUMERIC_FEATURES = ["budget", "runtime"]
GENRE_FEATURES = ["main_genre"]
HIGH_CARD_FEATURES = ["director", "lead_actor"]
TARGET = "vote_average"
LEAKAGE_COLUMNS = ["revenue", "vote_count", "popularity"]
RANDOM_STATE = 42


def _extract_first_json_name(raw_value: object) -> str | float:
    """JSON listesinin ilk elemanından `name` alanını çıkarır."""
    if pd.isna(raw_value):
        return np.nan
    try:
        items = json.loads(str(raw_value))
        if isinstance(items, list) and items:
            name = items[0].get("name")
            return str(name).strip() if name else np.nan
    except (ValueError, TypeError, AttributeError):
        return np.nan
    return np.nan


def _extract_director(raw_crew: object) -> str | float:
    """Crew JSON listesinde job == 'Director' olan ilk kişinin adını döndürür."""
    if pd.isna(raw_crew):
        return np.nan
    try:
        crew_list = json.loads(str(raw_crew))
        if isinstance(crew_list, list):
            for member in crew_list:
                if member.get("job") == "Director" and member.get("name"):
                    return str(member["name"]).strip()
    except (ValueError, TypeError, AttributeError):
        return np.nan
    return np.nan


def load_and_clean_dataset() -> tuple[pd.DataFrame, str]:
    """
    Veriyi yükler ve yalnızca vizyon öncesi özellikleri + hedefi + tarih bilgisini hazırlar.
    """
    if CLEAN_CSV.exists():
        df = pd.read_csv(CLEAN_CSV)
        source_label = CLEAN_CSV.name
    elif TMDB_MOVIES_CSV.exists() and TMDB_CREDITS_CSV.exists():
        movies = pd.read_csv(TMDB_MOVIES_CSV)
        credits = pd.read_csv(TMDB_CREDITS_CSV)
        df = movies.merge(
            credits[["movie_id", "cast", "crew"]],
            left_on="id",
            right_on="movie_id",
            how="inner",
        )
        df["main_genre"] = df["genres"].apply(_extract_first_json_name)
        df["director"] = df["crew"].apply(_extract_director)
        df["lead_actor"] = df["cast"].apply(_extract_first_json_name)
        source_label = f"{TMDB_MOVIES_CSV.name} + {TMDB_CREDITS_CSV.name}"
    else:
        raise FileNotFoundError(
            "Veri dosyası bulunamadı. Klasörde `temiz_film_verisi.csv` veya "
            "`tmdb_5000_movies.csv` + `tmdb_5000_credits.csv` dosyaları bulunmalıdır."
        )

    # Sızıntı sütunlarını (varsa) açıkça dışla
    drop_cols = [col for col in LEAKAGE_COLUMNS if col in df.columns]
    if drop_cols:
        df = df.drop(columns=drop_cols)

    # Gerekli sütunların varlığını doğrula
    required_cols = FEATURES + [TARGET]
    missing_cols = [col for col in required_cols if col not in df.columns]
    if missing_cols:
        raise ValueError(f"Veri setinde eksik sütunlar var: {missing_cols}")

    # Zaman sütunlarını koru (varsa)
    keep_cols = list(required_cols)
    for time_col in ("release_date", "release_year"):
        if time_col in df.columns and time_col not in keep_cols:
            keep_cols.append(time_col)
    df = df[keep_cols].copy()

    # Sayısal sütunları dönüştür ve 0 (veya negatif) değerleri np.nan yap
    for col in NUMERIC_FEATURES:
        df[col] = pd.to_numeric(df[col], errors="coerce")
        df.loc[df[col] <= 0, col] = np.nan

    # Hedef sütununu temizle (puansız / 0.0 veya NaN kayıtları çıkar)
    df[TARGET] = pd.to_numeric(df[TARGET], errors="coerce")
    df = df[df[TARGET].notna() & (df[TARGET] > 0)].copy()

    # Kategorik sütunlardaki boşlukları temizle ve eksik temel kategorikleri çıkar
    for col in ["main_genre", "director", "lead_actor"]:
        df[col] = df[col].astype("object").where(df[col].notna(), np.nan)
        df.loc[df[col].notna(), col] = df.loc[df[col].notna(), col].astype(str).str.strip()
        df.loc[df[col] == "", col] = np.nan

    df = df.dropna(subset=["main_genre", "director", "lead_actor"]).copy()

    # Tarih bilgisi varsa standartlaştır
    if "release_date" in df.columns:
        df["release_date"] = pd.to_datetime(df["release_date"], errors="coerce")
        if "release_year" not in df.columns:
            df["release_year"] = df["release_date"].dt.year
    elif "release_year" in df.columns:
        df["release_year"] = pd.to_numeric(df["release_year"], errors="coerce")

    return df.reset_index(drop=True), source_label


def split_dataset(
    df: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series, dict]:
    """
    `release_date` veya `release_year` varsa zamana göre %80 eski (eğitim) / %20 yeni (test) böler.
    Tarih sütunu yoksa rastgele %80 / %20 böler.
    """
    split_info: dict = {}

    if "release_date" in df.columns and df["release_date"].notna().sum() >= int(len(df) * 0.8):
        df_sorted = (
            df.dropna(subset=["release_date"])
            .sort_values("release_date", kind="mergesort")
            .reset_index(drop=True)
        )
        split_idx = int(len(df_sorted) * 0.80)
        train_df = df_sorted.iloc[:split_idx]
        test_df = df_sorted.iloc[split_idx:]
        split_info = {
            "split_strategy": "Zamana Göre Bölme (release_date: Eski %80 Eğitim / Yeni %20 Test)",
            "train_date_range": [
                str(train_df["release_date"].min().date()),
                str(train_df["release_date"].max().date()),
            ],
            "test_date_range": [
                str(test_df["release_date"].min().date()),
                str(test_df["release_date"].max().date()),
            ],
        }
        return (
            train_df[FEATURES].copy(),
            test_df[FEATURES].copy(),
            train_df[TARGET].copy(),
            test_df[TARGET].copy(),
            split_info,
        )

    if "release_year" in df.columns and df["release_year"].notna().sum() >= int(len(df) * 0.8):
        df_sorted = (
            df.dropna(subset=["release_year"])
            .sort_values("release_year", kind="mergesort")
            .reset_index(drop=True)
        )
        split_idx = int(len(df_sorted) * 0.80)
        train_df = df_sorted.iloc[:split_idx]
        test_df = df_sorted.iloc[split_idx:]
        split_info = {
            "split_strategy": "Zamana Göre Bölme (release_year: Eski %80 Eğitim / Yeni %20 Test)",
            "train_date_range": [
                str(int(train_df["release_year"].min())),
                str(int(train_df["release_year"].max())),
            ],
            "test_date_range": [
                str(int(test_df["release_year"].min())),
                str(int(test_df["release_year"].max())),
            ],
        }
        return (
            train_df[FEATURES].copy(),
            test_df[FEATURES].copy(),
            train_df[TARGET].copy(),
            test_df[TARGET].copy(),
            split_info,
        )

    X_train, X_test, y_train, y_test = train_test_split(
        df[FEATURES].copy(),
        df[TARGET].copy(),
        test_size=0.20,
        random_state=RANDOM_STATE,
    )
    split_info = {
        "split_strategy": "Rastgele Bölme (train_test_split %80 Eğitim / %20 Test, random_state=42)",
        "train_date_range": None,
        "test_date_range": None,
    }
    return X_train, X_test, y_train, y_test, split_info


def apply_train_iqr_filter(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    iqr_multiplier: float = 1.5,
) -> tuple[pd.DataFrame, pd.Series, dict]:
    """
    Aykırı değer temizliğini (IQR) YALNIZCA eğitim setindeki hedef değişkene uygular.
    Test seti hiçbir şekilde filtrelenmez.
    """
    q1 = float(y_train.quantile(0.25))
    q3 = float(y_train.quantile(0.75))
    iqr = q3 - q1
    lower_bound = q1 - iqr_multiplier * iqr
    upper_bound = q3 + iqr_multiplier * iqr

    mask = y_train.between(lower_bound, upper_bound)
    removed_count = int((~mask).sum())

    iqr_info = {
        "applied_on": "y_train (yalnızca eğitim seti)",
        "lower_bound": round(lower_bound, 4),
        "upper_bound": round(upper_bound, 4),
        "removed_rows": removed_count,
    }
    return X_train.loc[mask].copy(), y_train.loc[mask].copy(), iqr_info


def build_linear_baseline_pipeline() -> Pipeline:
    """Baseline modeli: Ölçekleme + OneHotEncoder + TargetEncoder + LinearRegression."""
    preprocessor = ColumnTransformer(
        transformers=[
            (
                "num",
                Pipeline(
                    steps=[
                        ("imputer", SimpleImputer(strategy="median")),
                        ("scaler", StandardScaler()),
                    ]
                ),
                NUMERIC_FEATURES,
            ),
            (
                "genre",
                OneHotEncoder(handle_unknown="ignore"),
                GENRE_FEATURES,
            ),
            (
                "high_card",
                Pipeline(
                    steps=[
                        (
                            "target_encoder",
                            TargetEncoder(
                                target_type="continuous",
                                smooth="auto",
                                random_state=RANDOM_STATE,
                            ),
                        ),
                        ("scaler", StandardScaler()),
                    ]
                ),
                HIGH_CARD_FEATURES,
            ),
        ]
    )
    return Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("regressor", LinearRegression()),
        ]
    )


def build_random_forest_pipeline() -> Pipeline:
    """Ana model: SimpleImputer + OneHotEncoder + TargetEncoder + RandomForestRegressor."""
    preprocessor = ColumnTransformer(
        transformers=[
            (
                "num",
                SimpleImputer(strategy="median"),
                NUMERIC_FEATURES,
            ),
            (
                "genre",
                OneHotEncoder(handle_unknown="ignore"),
                GENRE_FEATURES,
            ),
            (
                "high_card",
                TargetEncoder(
                    target_type="continuous",
                    smooth="auto",
                    random_state=RANDOM_STATE,
                ),
                HIGH_CARD_FEATURES,
            ),
        ]
    )
    return Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            (
                "regressor",
                RandomForestRegressor(
                    n_estimators=200,
                    random_state=RANDOM_STATE,
                    n_jobs=-1,
                ),
            ),
        ]
    )


def evaluate_pipeline(
    pipeline: Pipeline,
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_test: pd.DataFrame,
    y_test: pd.Series,
) -> dict:
    """
    Pipeline'ı eğitim setinde 5-fold CV ile ve ardından test setinde değerlendirir.
    Tüm dönüşümler CV fold'larının içinde fit edilir (sıfır veri sızıntısı).
    """
    cv = KFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    cv_results = cross_validate(
        pipeline,
        X_train,
        y_train,
        cv=cv,
        scoring={
            "mae": "neg_mean_absolute_error",
            "rmse": "neg_root_mean_squared_error",
            "r2": "r2",
        },
        n_jobs=-1,
    )

    pipeline.fit(X_train, y_train)
    y_pred = pipeline.predict(X_test)

    metrics = {
        "test": {
            "mae": round(float(mean_absolute_error(y_test, y_pred)), 4),
            "rmse": round(float(root_mean_squared_error(y_test, y_pred)), 4),
            "r2": round(float(r2_score(y_test, y_pred)), 4),
        },
        "cv_5fold": {
            "mae": round(float(-np.mean(cv_results["test_mae"])), 4),
            "rmse": round(float(-np.mean(cv_results["test_rmse"])), 4),
            "r2": round(float(np.mean(cv_results["test_r2"])), 4),
        },
    }
    return metrics


def extract_entity_stats(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    column: str,
) -> dict[str, dict[str, float | int]]:
    """
    Yalnızca eğitim setinden (X_train, y_train) kişi bazlı ortalama puan ve film sayısını çıkarır.
    """
    stats_df = (
        pd.DataFrame({column: X_train[column].values, TARGET: y_train.values})
        .groupby(column, sort=False)[TARGET]
        .agg(["mean", "count"])
        .sort_values(by=["count", "mean"], ascending=[False, False])
    )
    return {
        str(name): {
            "mean_score": round(float(row["mean"]), 4),
            "count": int(row["count"]),
        }
        for name, row in stats_df.iterrows()
    }


def main() -> None:
    print("=" * 72)
    print("CineMetrics AI — Sızıntısız (Leakage-Free) Eğitim Pipeline'ı")
    print("=" * 72)

    # 1. Veri yükleme ve temel temizlik
    df, source_label = load_and_clean_dataset()
    all_genres = sorted(df["main_genre"].dropna().unique().tolist())
    print(f"Veri kaynağı         : {source_label}")
    print(f"Temiz satır sayısı   : {len(df):,}")
    print(f"Kullanılan özellikler: {', '.join(FEATURES)}")
    print(f"Dışlanan sızıntılar  : {', '.join(LEAKAGE_COLUMNS)}")

    # 2. Zamana göre (veya rastgele) bölme
    X_train_raw, X_test, y_train_raw, y_test, split_info = split_dataset(df)
    print(f"Bölme stratejisi     : {split_info['split_strategy']}")
    if split_info["train_date_range"]:
        print(
            f"Tarih aralıkları     : Eğitim {split_info['train_date_range'][0]} -> "
            f"{split_info['train_date_range'][1]} | Test {split_info['test_date_range'][0]} -> "
            f"{split_info['test_date_range'][1]}"
        )
    print(f"Ham bölme boyutları  : Eğitim={len(X_train_raw):,} | Test={len(X_test):,}")

    # 3. Aykırı değer temizliği (YALNIZCA eğitim setine)
    X_train, y_train, iqr_info = apply_train_iqr_filter(X_train_raw, y_train_raw)
    print(
        f"IQR filtresi (train) : [{iqr_info['lower_bound']:.2f}, {iqr_info['upper_bound']:.2f}] "
        f"| Çıkarılan={iqr_info['removed_rows']} | Kalan Eğitim={len(X_train):,}"
    )

    # 4. Baseline (LinearRegression) eğitimi ve değerlendirmesi
    print("\n[1/2] Baseline eğitiliyor: LinearRegression (StandardScaler + TargetEncoder)...")
    lr_pipeline = build_linear_baseline_pipeline()
    lr_metrics = evaluate_pipeline(lr_pipeline, X_train, y_train, X_test, y_test)
    print(
        f"  -> Test    | MAE: {lr_metrics['test']['mae']:.4f} | "
        f"RMSE: {lr_metrics['test']['rmse']:.4f} | R2: {lr_metrics['test']['r2']:.4f}"
    )
    print(
        f"  -> 5-F CV  | MAE: {lr_metrics['cv_5fold']['mae']:.4f} | "
        f"RMSE: {lr_metrics['cv_5fold']['rmse']:.4f} | R2: {lr_metrics['cv_5fold']['r2']:.4f}"
    )

    # 5. Ana model (RandomForestRegressor) eğitimi ve değerlendirmesi
    print("\n[2/2] Ana model eğitiliyor: RandomForestRegressor (n_estimators=200)...")
    rf_pipeline = build_random_forest_pipeline()
    rf_metrics = evaluate_pipeline(rf_pipeline, X_train, y_train, X_test, y_test)
    print(
        f"  -> Test    | MAE: {rf_metrics['test']['mae']:.4f} | "
        f"RMSE: {rf_metrics['test']['rmse']:.4f} | R2: {rf_metrics['test']['r2']:.4f}"
    )
    print(
        f"  -> 5-F CV  | MAE: {rf_metrics['cv_5fold']['mae']:.4f} | "
        f"RMSE: {rf_metrics['cv_5fold']['rmse']:.4f} | R2: {rf_metrics['cv_5fold']['r2']:.4f}"
    )

    # 6. Artifact kaydetme (yalnızca X_train / y_train istatistikleri)
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(rf_pipeline, PIPELINE_PATH)

    directors_stats = extract_entity_stats(X_train, y_train, "director")
    actors_stats = extract_entity_stats(X_train, y_train, "lead_actor")
    global_mean_score = round(float(y_train.mean()), 4)

    median_budget = float(X_train["budget"].median()) if X_train["budget"].notna().any() else 25_000_000.0
    median_runtime = float(X_train["runtime"].median()) if X_train["runtime"].notna().any() else 105.0

    metadata = {
        "model_name": "RandomForestRegressor (n_estimators=200)",
        "baseline_name": "LinearRegression (StandardScaler)",
        "features": FEATURES,
        "excluded_leakage_columns": LEAKAGE_COLUMNS,
        "global_mean_score": global_mean_score,
        "genres": all_genres,
        "directors": directors_stats,
        "actors": actors_stats,
        "defaults": {
            "median_budget": int(round(median_budget)),
            "median_runtime": int(round(median_runtime)),
        },
        "dataset_summary": {
            "source": source_label,
            "total_clean_rows": int(len(df)),
            "train_rows_before_iqr": int(len(X_train_raw)),
            "train_rows_after_iqr": int(len(X_train)),
            "test_rows": int(len(X_test)),
            "unique_directors_train": len(directors_stats),
            "unique_actors_train": len(actors_stats),
            "unique_genres": len(all_genres),
            "iqr_filter": iqr_info,
            **split_info,
        },
        "metrics": {
            "random_forest": rf_metrics,
            "linear_regression": lr_metrics,
        },
    }

    with METADATA_PATH.open("w", encoding="utf-8") as f:
        json.dump(metadata, f, ensure_ascii=False, indent=2)

    print("\n" + "=" * 72)
    print(f"Pipeline kaydedildi : {PIPELINE_PATH}")
    print(f"Metadata kaydedildi : {METADATA_PATH}")
    print(
        f"Global Mean (Train) : {global_mean_score:.4f} | "
        f"Yönetmen={len(directors_stats):,} | Oyuncu={len(actors_stats):,} | Tür={len(all_genres)}"
    )
    print("=" * 72)


if __name__ == "__main__":
    main()
