import random
from pathlib import Path

import numpy as np
import pandas as pd
from cesnet_tszoo.benchmarks import load_benchmark
from cesnet_tszoo.configs import TimeBasedConfig
from cesnet_tszoo.utils.enums import TimeFormat
from sklearn.linear_model import LinearRegression

def stats(dataset):
    clean = dataset["n_bytes"].replace([np.inf, -np.inf], np.nan)
    return clean.groupby(dataset["id_institution"]).agg(["mean", "std"])


def mean_fill(values, institutions, means):
    return values.fillna(institutions.map(means))


def forward_fill(values, institutions, means):
    filled = values.groupby(institutions).ffill()
    return mean_fill(filled, institutions, means)


def prepare_data(train, test, preprocessing, held_out):
    train_stats = stats(train)
    # The held-out institution uses pooled statistics from the training institutions.
    pooled = train["n_bytes"].replace([np.inf, -np.inf], np.nan)
    train_stats.loc[held_out] = [pooled.mean(), pooled.std()]
    train_stats["std"] = train_stats["std"].fillna(0).replace(0, 1)
    frames = pd.concat({"train": train, "test": test})
    frames = frames.sort_values(["id_institution", "datetimes"])
    institutions = frames["id_institution"]
    values = frames["n_bytes"].replace([np.inf, -np.inf], np.nan)
    processed = values
    if preprocessing["imputation"] is not None:
        impute = {"mean": mean_fill, "forward_fill": forward_fill}[preprocessing["imputation"]]
        processed = impute(values, institutions, train_stats["mean"])
    if preprocessing["standardize"]:
        processed = (processed - institutions.map(train_stats["mean"])) / institutions.map(
            train_stats["std"]
        )
    frames["n_bytes_missing"] = values.isna()
    frames["n_bytes_processed"] = processed
    return frames.loc["train"], frames.loc["test"], train_stats


def load_data(data_config, start_week):
    bench = load_benchmark(data_config["benchmark_id"], data_config["data_root"])
    dataset = bench.get_dataset()
    config: TimeBasedConfig = bench.get_config()

    ids = dataset.get_available_ts_indices()[dataset.metadata.ts_id_name]
    rng = random.Random(data_config["seed"])
    config.ts_ids = rng.sample([int(value) for value in ids], k=data_config["institution_count"])
    config.features_to_take = data_config["features"].copy()
    config.include_time = True
    config.include_ts_id = True
    config.time_format = TimeFormat.ID_TIME

    hours_per_week = 7 * 24
    start = start_week * hours_per_week
    end = start + data_config["weeks"] * hours_per_week
    config.train_time_period = range(start, end)
    config.val_time_period = None
    config.test_time_period = None
    config.set_shared_size = 0
    config.sliding_window_size = None
    config.sliding_window_prediction_size = None
    dataset.set_dataset_config_and_initialize(config, display_config_details=None, workers=0)

    info = dataset.get_data_about_set("all")
    time_to_datetime = pd.Series(
        pd.to_datetime(info[TimeFormat.DATETIME], utc=True),
        index=info[TimeFormat.ID_TIME],
    )
    frame = dataset.get_all_df(workers=0)
    frame["datetimes"] = frame["id_time"].map(time_to_datetime)
    return frame


def forecast_windows(frame, column, lookback, horizon, step):
    frame = frame.sort_values("datetimes")
    size = lookback + horizon
    windows = np.lib.stride_tricks.sliding_window_view(np.arange(len(frame)), size)
    # Anchor forecasts to the split end so different lookbacks share forecast starts.
    rows = windows[(len(windows) - 1) % step::step]
    history_rows, target_rows = rows[:, :lookback], rows[:, lookback:]
    values = frame[column].to_numpy()
    history = values[history_rows]
    actual = frame["n_bytes"].to_numpy()[target_rows]
    times = frame["datetimes"].to_numpy(dtype="datetime64[ns]")[rows]
    valid = (
        np.isfinite(history).all(axis=1)
        & np.isfinite(actual).all(axis=1)
        & (np.diff(times, axis=1) == np.timedelta64(1, "h")).all(axis=1)
    )
    target = values[target_rows]
    origins = times[:, lookback]
    return history[valid], target[valid], actual[valid], origins[valid]


def mae(errors):
    return np.abs(errors).mean()


def forecast_timestamps(origins, horizon):
    hours = np.arange(horizon).astype("timedelta64[h]")
    return pd.to_datetime((origins[:, None] + hours).ravel(), utc=True)


def evaluate_forecasts(institution, origins, actual, prediction, error_period):
    hourly = pd.DataFrame({
        "actual_bytes": actual.ravel(),
        "predicted_bytes": prediction.ravel(),
    }, index=forecast_timestamps(origins, prediction.shape[1]))
    frequency, hours = {"hourly": ("h", 1), "daily": ("D", 24)}[error_period]
    totals = hourly.resample(frequency).sum(min_count=hours).dropna()
    totals["error_bytes"] = totals.pop("predicted_bytes") - totals["actual_bytes"]
    totals["id_institution"] = institution
    return totals.rename_axis("forecast_time").reset_index()


def plot_forecast(series, institution, origins, prediction, path):
    import matplotlib.pyplot as plt

    forecast_times = forecast_timestamps(origins, prediction.shape[1])
    forecast = pd.Series(prediction.ravel(), index=forecast_times)
    end = forecast.index[-1] + pd.Timedelta(hours=1)
    start = end - pd.Timedelta(weeks=1)
    future = pd.date_range(start, end, freq="h", inclusive="left")
    timeline = pd.date_range(start - pd.Timedelta(weeks=2), end, freq="h", inclusive="left")
    observed = series.set_index("datetimes")["n_bytes"].reindex(timeline)

    fig, ax = plt.subplots(figsize=(10, 4))
    ax.plot(timeline, observed / 1e9, label="Actual", linewidth=1)
    ax.plot(future, forecast.reindex(future) / 1e9, label="Predicted", linewidth=1)
    ax.axvline(start, color="0.5", linestyle="--", linewidth=0.8)
    ax.set(title=f"Institution {int(institution)}", ylabel="GB per hour", xlabel="Date (UTC)")
    ax.legend()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150)
    plt.close(fig)


def run_experiment(config):
    results = []
    for start_week in config["data"]["period_start_weeks"]:
        data = load_data(config["data"], start_week)
        plot_path = config.get("plot_path") if not results else None
        scores = run_period(data, config, plot_path)
        scores["period_start"] = data["datetimes"].min().date()
        results.append(scores)
    return pd.concat(results, ignore_index=True)


def seasonal_naive(history, horizon):
    lookback = history.shape[1]
    season = 7 * 24 if lookback >= 7 * 24 else min(24, lookback)
    return history[:, -season:][:, np.arange(horizon) % season]


def run_period(data, config, plot_path=None):
    model_name = config["model"]
    preprocessing = config["preprocessing"]
    lookback = config["lookback"]
    horizon = config["horizon"]

    model_type = {"persistence": None, "seasonal_naive": None, "linear": LinearRegression}[model_name]
    results = []
    groups = assign_traffic_groups(data)
    for group_name in ["low", "medium", "high"]:
        group_ids = groups[groups == group_name].index
        if len(group_ids) < 2:
            continue # At least 2 institutions are needed to test an institution and to test the other
        group_data = data[data["id_institution"].isin(group_ids)]
        for institution in group_data["id_institution"].unique():
            held_out = data["id_institution"] == institution
            fold_train, fold_test, preprocessing_stats = prepare_data(
                data.loc[~held_out], data.loc[held_out], preprocessing, institution
            )
            column = "n_bytes_processed"

            model = None
            if model_type is not None:
                histories, targets = [], []
                for _, series in fold_train.groupby("id_institution"):
                    history, target, _, _ = forecast_windows(
                        series, column, lookback, horizon, step=1
                    )
                    histories.append(history)
                    targets.append(target)
                model = model_type().fit(np.concatenate(histories), np.concatenate(targets))

            history, _, actual, origins = forecast_windows(
                fold_test, column, lookback, horizon, step=horizon
            )
            if len(history) == 0:
                continue
            if model_name == "seasonal_naive":
                prediction = seasonal_naive(history, horizon)
            elif model is None:
                prediction = np.repeat(history[:, -1:], horizon, axis=1)
            else:
                prediction = model.predict(history)
            
            if preprocessing["standardize"]:
                mean, std = preprocessing_stats.loc[institution, ["mean", "std"]]
                prediction = prediction * std + mean
            if plot_path is not None and not results:
                plot_forecast(fold_test, institution, origins, prediction, plot_path)
            eval_df = evaluate_forecasts(
                institution, origins, actual, prediction, config["error_period"]
            )
            eval_df["traffic_group"] = group_name # to know from which group the score refers to
            results.append(eval_df)
    return pd.concat(results, ignore_index=True)


def compare_experiments(baseline, candidate, baseline_name, candidate_name, error_period):
    keys = ["period_start", "id_institution", "forecast_time"]
    paired = baseline.merge(candidate, on=keys, suffixes=("_baseline", "_candidate"))
    errors = paired[["error_bytes_baseline", "error_bytes_candidate"]]
    actual = paired["actual_bytes_baseline"].replace(0, np.nan)
    period = paired["period_start"]
    percentage_errors = 100 * errors.abs().div(actual, axis=0)
    return pd.DataFrame({
        f"{error_period}_mae_bytes": errors.groupby(period).agg(mae).mean().to_numpy(),
        f"{error_period}_mape_pct": percentage_errors.groupby(period).mean().mean().to_numpy(),
    }, index=[baseline_name, candidate_name])


def clean_institutions(data, max_missing_ratio = 0.2):
    # Institutions with too many missing values (NaN) are excluded
    clean = data.copy()
    clean["n_bytes"] = clean["n_bytes"].replace([np.inf, -np.inf], np.nan)
    missing_ratio = clean.groupby("id_institution")["n_bytes"].apply(lambda s: s.isna().mean)
    valids_ids = missing_ratio[missing_ratio <= max_missing_ratio].index
    return clean[clean["id_institution"].isin(valid_ids)]

def zero_fill(values, institutions, means):
    return values.fillna(0.0)

def assign_traffic_groups(data):
    # Categorize the institutions in "low", "medium" or "high" depending on the mean trafic
    clean_bytes = data["n_bytes"].replace([np.inf, -np.inf], np.nan)
    medians = clean_bytes.groupby(data["id_institution"]).median().dropna()
    groups = pd.qcut(medians, q=3, labels=["low", "medium", "high"])
    return groups




def main():
    data = {
        "benchmark_id": "871f5972109e",  # Hourly institution data.
        "data_root": "data",
        "institution_count": 60,
        "seed": 7,
        "features": ["id_institution", "id_time", "n_bytes"],
        "period_start_weeks": (0, 10, 20),
        "weeks": 10,
    }
    preprocessing = {
        "imputation": "mean",  # "forward_fill", "mean", or None.
        "standardize": False,  # True to scale using training stats, False to keep byte units.
    }
    error_period = "hourly"  # "hourly" or "daily".
    settings = [
        {
            "lookback": 24 * 7,
            "horizon": 24*7,
            "error_period": error_period,
            "data": data,
            "preprocessing": preprocessing,
        },
        {
            "lookback": 24 * 14,
            "horizon": 24*7,
            "error_period": error_period,
            "data": data,
            "preprocessing": preprocessing,
        }
    ]
    summaries = []
    for model in ("linear", "persistence", "seasonal_naive"):
        baseline_config = {**settings[0], "model": model}
        if model == "linear":
            baseline_config["plot_path"] = Path("output/forecast.png")
        baseline = run_experiment(baseline_config)
        candidate = run_experiment({**settings[1], "model": model})
        summaries.append(compare_experiments(
            baseline, candidate, f"{model} {settings[0]['lookback']}h",
            f"{model} {settings[1]['lookback']}h", error_period,
        ))
    print(pd.concat(summaries).to_string())


if __name__ == "__main__":
    main()
