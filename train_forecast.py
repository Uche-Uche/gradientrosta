from __future__ import annotations

import argparse
import json
import math
import os
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd
from catboost import CatBoostRegressor, Pool


@dataclass(frozen=True)
class Config:
    train_path: Path = Path("train.csv")
    output_path: Path = Path("test.csv")
    model_dir: Path = Path("models")
    predict_month: int = 11
    min_train_month: int = 3
    iterations: int = 7000
    learning_rate: float = 0.035
    depth: int = 8
    l2_leaf_reg: float = 6.0
    random_seed: int = 42
    thread_count: int = max(1, (os.cpu_count() or 2) - 1)
    task_type: str = "CPU"
    devices: str | None = None
    early_stopping_rounds: int = 500
    save_model: bool = True


def mape(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    return float(np.mean(np.abs((y_pred - y_true) / y_true)) * 100.0)


def score_from_mape(value: float) -> float:
    return 100.0 - min(value, 100.0)


def infer_columns(df: pd.DataFrame) -> tuple[str, str, str]:
    """The Cyrillic names survive in pandas, but position inference avoids shell encoding issues."""
    id_col = "new_id" if "new_id" in df.columns else df.columns[0]
    month_col = df.columns[1]
    target_col = df.columns[-1]
    return id_col, month_col, target_col


def add_group_history_features(
    frame: pd.DataFrame,
    id_col: str,
    month_col: str,
    target_col: str,
) -> pd.DataFrame:
    frame = frame.sort_values([id_col, month_col]).copy()
    group = frame.groupby(id_col, sort=False)[target_col]

    for lag in (1, 2, 3, 4, 6, 9):
        frame[f"rto_lag_{lag}"] = group.shift(lag)

    for window in (2, 3, 4, 6, 9):
        shifted = group.shift(1)
        frame[f"rto_roll_mean_{window}"] = shifted.groupby(frame[id_col]).rolling(window).mean().reset_index(level=0, drop=True)
        frame[f"rto_roll_median_{window}"] = shifted.groupby(frame[id_col]).rolling(window).median().reset_index(level=0, drop=True)
        frame[f"rto_roll_std_{window}"] = shifted.groupby(frame[id_col]).rolling(window).std().reset_index(level=0, drop=True)

    frame["rto_lag_1_to_2"] = frame["rto_lag_1"] / frame["rto_lag_2"]
    frame["rto_lag_1_to_3mean"] = frame["rto_lag_1"] / frame["rto_roll_mean_3"]
    frame["rto_lag_3_to_6mean"] = frame["rto_roll_mean_3"] / frame["rto_roll_mean_6"]
    frame["rto_momentum_1"] = frame["rto_lag_1"] - frame["rto_lag_2"]
    frame["rto_momentum_3"] = frame["rto_lag_1"] - frame["rto_lag_4"]
    frame["rto_accel"] = frame["rto_lag_1"] - 2.0 * frame["rto_lag_2"] + frame["rto_lag_3"]

    first = group.transform("first")
    frame["rto_lag_1_to_first"] = frame["rto_lag_1"] / first
    frame["store_rto_mean_seen"] = group.shift(1).groupby(frame[id_col]).expanding().mean().reset_index(level=0, drop=True)
    frame["store_rto_max_seen"] = group.shift(1).groupby(frame[id_col]).expanding().max().reset_index(level=0, drop=True)
    frame["store_rto_min_seen"] = group.shift(1).groupby(frame[id_col]).expanding().min().reset_index(level=0, drop=True)

    return frame.replace([np.inf, -np.inf], np.nan)


def build_training_frame(df: pd.DataFrame, id_col: str, month_col: str, target_col: str) -> pd.DataFrame:
    return add_group_history_features(df, id_col, month_col, target_col)


def build_future_frame(
    df: pd.DataFrame,
    id_col: str,
    month_col: str,
    target_col: str,
    predict_month: int,
) -> pd.DataFrame:
    last_static = df.sort_values([id_col, month_col]).groupby(id_col, as_index=False).tail(1).copy()
    last_static[month_col] = predict_month
    last_static[target_col] = np.nan
    combined = pd.concat([df, last_static], ignore_index=True)
    featured = add_group_history_features(combined, id_col, month_col, target_col)
    return featured[featured[month_col].eq(predict_month)].copy()


def add_static_aggregate_features(
    train_frame: pd.DataFrame,
    future_frame: pd.DataFrame,
    id_col: str,
    month_col: str,
    target_col: str,
    cat_cols: list[str],
) -> tuple[pd.DataFrame, pd.DataFrame]:
    train_frame = train_frame.copy()
    future_frame = future_frame.copy()
    future_month = int(future_frame[month_col].iloc[0])
    for col in cat_cols:
        monthly = (
            train_frame.groupby([col, month_col], observed=True)[target_col]
            .agg(sum_rto="sum", count_rto="count")
            .reset_index()
            .sort_values([col, month_col])
        )
        monthly[f"{col}_past_sum_rto"] = monthly.groupby(col, observed=True)["sum_rto"].cumsum() - monthly["sum_rto"]
        monthly[f"{col}_past_count_rto"] = monthly.groupby(col, observed=True)["count_rto"].cumsum() - monthly["count_rto"]
        monthly[f"{col}_past_mean_rto"] = monthly[f"{col}_past_sum_rto"] / monthly[f"{col}_past_count_rto"].replace(0, np.nan)
        past_stats = monthly[[col, month_col, f"{col}_past_count_rto", f"{col}_past_mean_rto"]]
        train_frame = train_frame.merge(past_stats, on=[col, month_col], how="left")

        future_stats = (
            train_frame.groupby(col, observed=True)[target_col]
            .agg(**{f"{col}_past_sum_rto": "sum", f"{col}_past_count_rto": "count"})
            .reset_index()
        )
        future_stats[f"{col}_past_mean_rto"] = (
            future_stats[f"{col}_past_sum_rto"] / future_stats[f"{col}_past_count_rto"].replace(0, np.nan)
        )
        future_stats[month_col] = future_month
        future_frame = future_frame.merge(
            future_stats[[col, month_col, f"{col}_past_count_rto", f"{col}_past_mean_rto"]],
            on=[col, month_col],
            how="left",
        )

    return train_frame, future_frame


def month_weights(months: pd.Series) -> np.ndarray:
    max_month = int(months.max())
    return (1.0 + 0.12 * (months.astype(float) - months.min())).to_numpy() * np.where(months.eq(max_month), 1.35, 1.0)


def make_pool(
    frame: pd.DataFrame,
    features: list[str],
    target_col: str | None,
    cat_features: list[str],
    weights: Iterable[float] | None = None,
) -> Pool:
    cat_idx = [features.index(c) for c in cat_features if c in features]
    y = None if target_col is None else np.log1p(frame[target_col].to_numpy())
    return Pool(frame[features], label=y, cat_features=cat_idx, weight=weights)


def model_params(cfg: Config) -> dict:
    params = {
        "loss_function": "MAE",
        "eval_metric": "MAE",
        "iterations": cfg.iterations,
        "learning_rate": cfg.learning_rate,
        "depth": cfg.depth,
        "l2_leaf_reg": cfg.l2_leaf_reg,
        "random_seed": cfg.random_seed,
        "thread_count": cfg.thread_count,
        "bootstrap_type": "Bayesian",
        "bagging_temperature": 0.4,
        "random_strength": 0.5,
        "allow_writing_files": False,
        "verbose": 250,
        "task_type": cfg.task_type,
    }
    if cfg.task_type.upper() == "GPU":
        params["devices"] = cfg.devices or "0"
        params["bootstrap_type"] = "Bernoulli"
        params["subsample"] = 0.86
    return params


def train_one(
    train_df: pd.DataFrame,
    features: list[str],
    target_col: str,
    cat_features: list[str],
    cfg: Config,
    valid_df: pd.DataFrame | None = None,
) -> CatBoostRegressor:
    train_pool = make_pool(
        train_df,
        features,
        target_col,
        cat_features,
        weights=month_weights(train_df[train_df.columns[1]]),
    )
    valid_pool = None
    if valid_df is not None and len(valid_df):
        valid_pool = make_pool(valid_df, features, target_col, cat_features)

    model = CatBoostRegressor(**model_params(cfg))
    model.fit(
        train_pool,
        eval_set=valid_pool,
        use_best_model=valid_pool is not None,
        early_stopping_rounds=cfg.early_stopping_rounds if valid_pool is not None else None,
    )
    return model


def build_feature_lists(df: pd.DataFrame, id_col: str, target_col: str) -> tuple[list[str], list[str]]:
    cat_features = df.select_dtypes(include=["object"]).columns.tolist()
    features = [c for c in df.columns if c != target_col]
    for col in cat_features:
        df[col] = df[col].astype(str).fillna("__NA__")
    return features, cat_features


def clip_predictions(preds: np.ndarray, history: pd.DataFrame, id_col: str, target_col: str) -> np.ndarray:
    per_store = history.groupby(id_col)[target_col].agg(["min", "max", "median"]).sort_index()
    lower = (per_store["min"] * 0.45).to_numpy()
    upper = (per_store["max"] * 1.85).to_numpy()
    return np.clip(preds, lower, upper)


def latest_month_baseline(
    df: pd.DataFrame,
    id_col: str,
    month_col: str,
    target_col: str,
    source_month: int,
    ids: pd.Series,
    multiplier: float,
) -> np.ndarray:
    latest = df[df[month_col].eq(source_month)][[id_col, target_col]].set_index(id_col)[target_col]
    return ids.map(latest).to_numpy(dtype=float) * multiplier


def optimize_baseline_blend(
    y_true: np.ndarray,
    model_pred: np.ndarray,
    latest_pred_raw: np.ndarray,
) -> tuple[float, float, float, float]:
    best_mult = (float("inf"), 1.0)
    for multiplier in np.linspace(0.94, 1.12, 361):
        value = mape(y_true, latest_pred_raw * multiplier)
        if value < best_mult[0]:
            best_mult = (value, float(multiplier))

    calibrated_latest = latest_pred_raw * best_mult[1]
    best_blend = (float("inf"), 0.0)
    for model_weight in np.linspace(0.0, 0.5, 101):
        pred = model_weight * model_pred + (1.0 - model_weight) * calibrated_latest
        value = mape(y_true, pred)
        if value < best_blend[0]:
            best_blend = (value, float(model_weight))

    return best_mult[1], best_mult[0], best_blend[1], best_blend[0]


def best_multiplier(y_true: np.ndarray, latest_pred_raw: np.ndarray) -> float:
    best = (float("inf"), 1.0)
    for multiplier in np.linspace(0.94, 1.12, 361):
        value = mape(y_true, latest_pred_raw * multiplier)
        if value < best[0]:
            best = (value, float(multiplier))
    return best[1]


def fit_segment_multipliers(
    valid_frame: pd.DataFrame,
    y_true: np.ndarray,
    latest_pred_raw: np.ndarray,
    segment_col: str,
    global_multiplier: float,
    min_segment_size: int = 20,
) -> dict[str, float]:
    multipliers: dict[str, float] = {}
    for value, indices in valid_frame.groupby(segment_col, sort=False).indices.items():
        idx = np.asarray(indices)
        if len(idx) >= min_segment_size:
            multipliers[str(value)] = best_multiplier(y_true[idx], latest_pred_raw[idx])
        else:
            multipliers[str(value)] = global_multiplier
    return multipliers


def apply_segment_multipliers(
    frame: pd.DataFrame,
    raw_latest: np.ndarray,
    segment_col: str,
    multipliers: dict[str, float],
    fallback_multiplier: float,
) -> np.ndarray:
    segment_values = frame[segment_col].astype(str)
    mult = segment_values.map(multipliers).fillna(fallback_multiplier).to_numpy(dtype=float)
    return raw_latest * mult


def run(cfg: Config) -> dict:
    df = pd.read_csv(cfg.train_path)
    id_col, month_col, target_col = infer_columns(df)
    df = df.sort_values([id_col, month_col]).reset_index(drop=True)

    base_train = build_training_frame(df, id_col, month_col, target_col)
    future = build_future_frame(df, id_col, month_col, target_col, cfg.predict_month)
    cat_cols = base_train.select_dtypes(include=["object"]).columns.tolist()
    base_train, future = add_static_aggregate_features(base_train, future, id_col, month_col, target_col, cat_cols)

    train_all = base_train[base_train[month_col].ge(cfg.min_train_month)].copy()
    valid_month = int(df[month_col].max())
    train_cv = train_all[train_all[month_col].lt(valid_month)].copy()
    valid_cv = train_all[train_all[month_col].eq(valid_month)].copy()

    features, cat_features = build_feature_lists(train_all, id_col, target_col)
    for col in cat_features:
        future[col] = future[col].astype(str).fillna("__NA__")

    print(f"Rows: train={len(train_all):,}, cv_train={len(train_cv):,}, cv_valid={len(valid_cv):,}, future={len(future):,}")
    print(f"Features: {len(features)} total, {len(cat_features)} categorical")
    print(f"Validation: train months < {valid_month}, validate month {valid_month}")

    cv_model = train_one(train_cv, features, target_col, cat_features, cfg, valid_df=valid_cv)
    valid_cv_sorted = valid_cv.sort_values(id_col).copy()
    cv_pred = np.expm1(cv_model.predict(make_pool(valid_cv_sorted, features, None, cat_features)))
    cv_pred = np.maximum(cv_pred, 1.0)
    y_valid = valid_cv_sorted[target_col].to_numpy()
    cv_mape = mape(y_valid, cv_pred)
    raw_latest = latest_month_baseline(df, id_col, month_col, target_col, valid_month - 1, valid_cv_sorted[id_col], 1.0)
    baseline_multiplier, baseline_mape, blend_weight, blend_mape = optimize_baseline_blend(y_valid, cv_pred, raw_latest)
    segment_col = cat_cols[-1] if cat_cols else id_col
    segment_multipliers = fit_segment_multipliers(
        valid_cv_sorted,
        y_valid,
        raw_latest,
        segment_col,
        baseline_multiplier,
        min_segment_size=20,
    )
    segment_latest = apply_segment_multipliers(
        valid_cv_sorted,
        raw_latest,
        segment_col,
        segment_multipliers,
        baseline_multiplier,
    )
    segment_baseline_mape = mape(y_valid, segment_latest)
    segment_blend_weight = 0.0
    segment_blend_mape = segment_baseline_mape
    for model_weight in np.linspace(0.0, 0.5, 101):
        pred = model_weight * cv_pred + (1.0 - model_weight) * segment_latest
        value = mape(y_valid, pred)
        if value < segment_blend_mape:
            segment_blend_mape = value
            segment_blend_weight = float(model_weight)
    print(f"Holdout month {valid_month} model MAPE: {cv_mape:.5f}; score: {score_from_mape(cv_mape):.5f}")
    print(f"Holdout month {valid_month} calibrated latest-month MAPE: {baseline_mape:.5f}; multiplier: {baseline_multiplier:.4f}")
    print(f"Holdout month {valid_month} blend MAPE: {blend_mape:.5f}; score: {score_from_mape(blend_mape):.5f}; model_weight: {blend_weight:.3f}")
    print(
        f"Holdout month {valid_month} segment blend MAPE: {segment_blend_mape:.5f}; "
        f"score: {score_from_mape(segment_blend_mape):.5f}; segment={segment_col}; "
        f"model_weight: {segment_blend_weight:.3f}"
    )

    final_model = train_one(train_all, features, target_col, cat_features, cfg, valid_df=None)
    future_sorted = future.sort_values(id_col).copy()
    future_model_pred = np.expm1(final_model.predict(make_pool(future_sorted, features, None, cat_features)))
    future_model_pred = np.maximum(future_model_pred, 1.0)
    future_latest_pred = latest_month_baseline(
        df,
        id_col,
        month_col,
        target_col,
        int(df[month_col].max()),
        future_sorted[id_col],
        1.0,
    )
    future_segment_pred = apply_segment_multipliers(
        future_sorted,
        future_latest_pred,
        segment_col,
        segment_multipliers,
        baseline_multiplier,
    )
    future_pred = segment_blend_weight * future_model_pred + (1.0 - segment_blend_weight) * future_segment_pred
    future_pred = clip_predictions(future_pred, df.sort_values(id_col), id_col, target_col)

    submission = pd.DataFrame({"new_id": future_sorted[id_col].to_numpy(), "rto": future_pred})
    submission = submission.sort_values("new_id")
    submission.to_csv(cfg.output_path, index=False)

    cfg.model_dir.mkdir(exist_ok=True, parents=True)
    if cfg.save_model:
        cv_model.save_model(str(cfg.model_dir / "catboost_cv.cbm"))
        final_model.save_model(str(cfg.model_dir / "catboost_final.cbm"))

    report = {
        "id_col": id_col,
        "month_col": month_col,
        "target_col": target_col,
        "validation_month": valid_month,
        "cv_model_mape": cv_mape,
        "cv_model_score": score_from_mape(cv_mape),
        "cv_baseline_mape": baseline_mape,
        "cv_blend_mape": blend_mape,
        "cv_blend_score": score_from_mape(blend_mape),
        "cv_segment_baseline_mape": segment_baseline_mape,
        "cv_segment_blend_mape": segment_blend_mape,
        "cv_segment_blend_score": score_from_mape(segment_blend_mape),
        "baseline_multiplier": baseline_multiplier,
        "blend_model_weight": blend_weight,
        "segment_col": segment_col,
        "segment_blend_model_weight": segment_blend_weight,
        "segment_multipliers": segment_multipliers,
        "rows": {"train": len(train_all), "future": len(future)},
        "config": {k: str(v) if isinstance(v, Path) else v for k, v in asdict(cfg).items()},
    }
    (cfg.model_dir / "report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Wrote {cfg.output_path} with {len(submission):,} rows")
    return report


def parse_args() -> Config:
    parser = argparse.ArgumentParser(description="Retail turnover November forecaster.")
    parser.add_argument("--train-path", type=Path, default=Config.train_path)
    parser.add_argument("--output-path", type=Path, default=Config.output_path)
    parser.add_argument("--model-dir", type=Path, default=Config.model_dir)
    parser.add_argument("--predict-month", type=int, default=Config.predict_month)
    parser.add_argument("--iterations", type=int, default=Config.iterations)
    parser.add_argument("--learning-rate", type=float, default=Config.learning_rate)
    parser.add_argument("--depth", type=int, default=Config.depth)
    parser.add_argument("--l2-leaf-reg", type=float, default=Config.l2_leaf_reg)
    parser.add_argument("--seed", type=int, default=Config.random_seed)
    parser.add_argument("--threads", type=int, default=Config.thread_count)
    parser.add_argument("--task-type", choices=["CPU", "GPU"], default=Config.task_type)
    parser.add_argument("--devices", default=Config.devices)
    parser.add_argument("--no-save-model", action="store_true")
    args = parser.parse_args()
    return Config(
        train_path=args.train_path,
        output_path=args.output_path,
        model_dir=args.model_dir,
        predict_month=args.predict_month,
        iterations=args.iterations,
        learning_rate=args.learning_rate,
        depth=args.depth,
        l2_leaf_reg=args.l2_leaf_reg,
        random_seed=args.seed,
        thread_count=args.threads,
        task_type=args.task_type,
        devices=args.devices,
        save_model=not args.no_save_model,
    )


if __name__ == "__main__":
    if not math.isfinite(1.0):
        raise RuntimeError("unexpected runtime")
    run(parse_args())
