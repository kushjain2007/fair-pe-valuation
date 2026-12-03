"""Train the fair P/E model and score every company-year, always using earlier data only."""

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import KFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from clean_data import NUMERIC_FEATURES
from config import (
    ACTUAL_VS_FAIR_PLOT, CROSS_FIT_FOLDS, DEFAULT_GAP_THRESHOLD, FEATURE_IMPORTANCE_PLOT,
    FOREST_PARAMS, GAP_HISTOGRAM_PLOT, GAP_THRESHOLDS, MODEL_COMPARISON_FILE, MODEL_FILE,
    OVERFIT_R2_GAP, PANEL_FILE, PE_FLOOR, PLOTS_DIR, PREDICTIONS_FILE, RANDOM_SEED, RESULTS_DIR,
)

TARGET = "current_pe"
# Columns that hold the price, the answer or anything from the future
FORBIDDEN_FEATURES = {
    "current_pe", "current_price", "fair_pe", "fair_price", "valuation_gap",
    "signal_date", "fiscal_year_end", "eps", "shares_adjusted",
}
FORBIDDEN_WORDS = ["price", "market", "yield", "dividend", "return", "future", "forward"]


def load_panel():
    panel = pd.read_csv(PANEL_FILE, parse_dates=["signal_date", "fiscal_year_end"])
    panel["signal_year"] = panel["signal_date"].dt.year
    return panel


def feature_list(panel):
    """Fundamentals only: the numeric ratios, the financial flag and the sector dummies."""
    sector_columns = [name for name in panel.columns if name.startswith("sector_")]
    features = NUMERIC_FEATURES + ["is_financial"] + sector_columns
    assert not FORBIDDEN_FEATURES & set(features), "a price, EPS or answer column is a feature"
    for name in features:
        assert not any(word in name.lower() for word in FORBIDDEN_WORDS), (
            f"feature {name} looks price-based or from the future"
        )
    return features


def make_models():
    """Each model first fills gaps with training medians, so no test information leaks in."""
    return {
        "Baseline (mean P/E)": make_pipeline(DummyRegressor(strategy="mean")),
        "Linear Regression": make_pipeline(
            SimpleImputer(strategy="median"), StandardScaler(), LinearRegression()
        ),
        "Random Forest": make_pipeline(
            SimpleImputer(strategy="median"), RandomForestRegressor(**FOREST_PARAMS)
        ),
    }


def scores(actual, predicted):
    return {
        "MAE": mean_absolute_error(actual, predicted),
        "RMSE": np.sqrt(mean_squared_error(actual, predicted)),
        "R2": r2_score(actual, predicted),
    }


def accuracy_tests(panel, features):
    """Train on earlier years, test on the next year. Returns a table of scores."""
    tests = [("train 2024 -> test 2025", [2024], 2025),
             ("train 2024+2025 -> test 2026", [2024, 2025], 2026)]
    rows = []
    for label, train_years, test_year in tests:
        train = panel[panel["signal_year"].isin(train_years)]
        test = panel[panel["signal_year"] == test_year]
        for name, model in make_models().items():
            fitted = clone(model).fit(train[features], train[TARGET])
            for part, data in [("train", train), ("test", test)]:
                result = scores(data[TARGET], fitted.predict(data[features]))
                rows.append({"test": label, "model": name, "part": part, **result})
    return pd.DataFrame(rows)


def print_accuracy(table):
    print("\n=== Accuracy (P/E points; lower MAE/RMSE and higher R2 is better) ===")
    for label, group in table.groupby("test", sort=False):
        wide = group.pivot(index="model", columns="part", values=["MAE", "RMSE", "R2"])
        wide = wide.reindex(list(make_models()))
        wide.columns = [f"{metric} {part}" for metric, part in wide.columns]
        wide = wide[["MAE train", "MAE test", "RMSE train", "RMSE test", "R2 train", "R2 test"]]
        print(f"\n{label}")
        print(wide.round(2).to_string())


def choose_model(table):
    """Pick the model with the lowest average test RMSE over both tests (baseline excluded)."""
    test_rows = table[(table["part"] == "test") & (table["model"] != "Baseline (mean P/E)")]
    average_rmse = test_rows.groupby("model")["RMSE"].mean()
    baseline_rmse = table[(table["part"] == "test") & (table["model"] == "Baseline (mean P/E)")]["RMSE"].mean()
    chosen = average_rmse.idxmin()

    print("\n=== Model choice ===")
    print("average test RMSE:", average_rmse.round(2).to_dict(), f"| baseline {baseline_rmse:.2f}")
    print(f"Chosen: {chosen}")
    return chosen, average_rmse, baseline_rmse


def honest_notes(table, chosen, average_rmse, baseline_rmse):
    """Say plainly what the numbers do and do not show."""
    print("\n=== Honest notes ===")
    print("The model learns from only 1 or 2 years (one market period), with about 370-410 companies "
          "per year. Treat Fair_PE as a rough guide, not a precise value.")
    chosen_rows = table[table["model"] == chosen].pivot(index="test", columns="part", values=["R2", "RMSE"])
    baseline_rows = table[table["model"] == "Baseline (mean P/E)"].pivot(
        index="test", columns="part", values="RMSE")
    for label in chosen_rows.index:
        train_r2, test_r2 = chosen_rows.loc[label, ("R2", "train")], chosen_rows.loc[label, ("R2", "test")]
        test_rmse = chosen_rows.loc[label, ("RMSE", "test")]
        baseline_test = baseline_rows.loc[label, "test"]
        print(f"- {label}: train R2 {train_r2:.2f}, test R2 {test_r2:.2f}, "
              f"test RMSE {test_rmse:.1f} vs baseline {baseline_test:.1f}")
        if train_r2 - test_r2 > OVERFIT_R2_GAP:
            print(f"  WARNING: overfitting - train R2 beats test R2 by {train_r2 - test_r2:.2f}")
        if test_r2 < 0.05:
            print("  WARNING: the model explains almost none of the test-year P/E differences")
        improvement = 1 - test_rmse / baseline_test
        if improvement < 0.05:
            print("  WARNING: no meaningful improvement over simply predicting the average P/E")
        else:
            print(f"  RMSE is {improvement:.0%} lower than the baseline")


def cross_fit_predictions(data, features, model):
    """Predict each company with a model that never saw it (5-fold across companies, one date)."""
    predictions = pd.Series(index=data.index, dtype=float)
    folds = KFold(n_splits=CROSS_FIT_FOLDS, shuffle=True, random_state=RANDOM_SEED)
    for train_index, test_index in folds.split(data):
        fitted = clone(model).fit(data.iloc[train_index][features], data.iloc[train_index][TARGET])
        predictions.iloc[test_index] = fitted.predict(data.iloc[test_index][features])
    return predictions


def walk_forward_fair_pe(panel, features, model):
    """Fair P/E for each signal year using only earlier years (2024 is cross-fitted)."""
    fair_pe = pd.Series(index=panel.index, dtype=float)

    first_year = panel[panel["signal_year"] == 2024]
    fair_pe.loc[first_year.index] = cross_fit_predictions(first_year, features, model)

    for test_year, train_years in [(2025, [2024]), (2026, [2024, 2025])]:
        train = panel[panel["signal_year"].isin(train_years)]
        test = panel[panel["signal_year"] == test_year]
        fitted = clone(model).fit(train[features], train[TARGET])
        fair_pe.loc[test.index] = fitted.predict(test[features])
    return fair_pe


def build_predictions(panel, fair_pe):
    clipped = int((fair_pe < PE_FLOOR).sum())
    fair_pe = fair_pe.clip(lower=PE_FLOOR)
    if clipped:
        print(f"\nFair P/E raised to the floor of {PE_FLOOR} for {clipped} rows")
    return pd.DataFrame({
        "Date": panel["signal_date"].dt.date,
        "Ticker": panel["ticker"],
        "Company": panel["company"],
        "Current_Price": panel["current_price"],
        "EPS": panel["eps"],
        "Current_PE": panel["current_pe"],
        "Fair_PE": fair_pe,
        "Fair_Price": fair_pe * panel["eps"],
        "Valuation_Gap": (fair_pe - panel["current_pe"]) / panel["current_pe"],
        "Signal_Year": panel["signal_year"],
    })


def print_gap_summary(predictions):
    print("\n=== Valuation gap per signal year (positive = looks cheap) ===")
    rows = []
    for year, group in predictions.groupby("Signal_Year"):
        gap = group["Valuation_Gap"]
        row = {"year": year, "rows": len(group), "median P/E": group["Current_PE"].median(),
               "median fair P/E": group["Fair_PE"].median(),
               "median gap": gap.median(), "mean gap": gap.mean()}
        for threshold in GAP_THRESHOLDS:
            row[f"> {threshold:.0%}"] = (gap > threshold).mean()
        rows.append(row)
    summary = pd.DataFrame(rows).set_index("year")
    shown = summary.copy()
    for column in shown.columns[3:]:
        shown[column] = shown[column].map("{:.1%}".format)
    shown[["median P/E", "median fair P/E"]] = shown[["median P/E", "median fair P/E"]].round(1)
    print(shown.to_string())

    # A year with far more or fewer candidates than the others skews any backtest
    column = f"> {DEFAULT_GAP_THRESHOLD:.0%}"
    shares = summary[column]
    if shares.max() > 1.5 * max(shares.min(), 0.01):
        print(f"\nWARNING: the share of stocks with a gap above {DEFAULT_GAP_THRESHOLD:.0%} "
              f"differs a lot between years ({shares.min():.0%} to {shares.max():.0%}). "
              "A year's average gap can be pushed up or down by the whole market's P/E moving, "
              "not only by stocks being cheap or expensive.")
    biased = summary[summary["median gap"] > 0.10]
    if len(biased):
        print(f"\nWARNING: in {list(biased.index)} the typical stock has a gap above +10%, so the model "
              "calls most stocks cheap. Two reasons: the model predicts values pulled towards the "
              "average P/E, and the gap is a ratio, so low-P/E stocks get very large gaps. "
              "Use the gap to RANK stocks within a year, not as an absolute 'cheap' label.")
    trend = summary["median gap"].diff().dropna()
    if (trend > 0.05).all():
        print("WARNING: the median gap rises every year. The market's P/E levels moved away from the "
              "level the older training years learned, so part of each year's gap is a market-wide "
              "shift, not stock-specific mispricing.")
    return summary


def make_plots(panel, predictions, chosen_model_name, final_models, features):
    PLOTS_DIR.mkdir(parents=True, exist_ok=True)
    years = sorted(predictions["Signal_Year"].unique())

    figure, axes = plt.subplots(1, len(years), figsize=(5 * len(years), 4.8), sharex=True, sharey=True)
    for axis, year in zip(axes, years):
        group = predictions[predictions["Signal_Year"] == year]
        axis.scatter(group["Current_PE"], group["Fair_PE"], s=10, alpha=0.5, color="#3b7ea1")
        top = max(group["Current_PE"].max(), group["Fair_PE"].max())
        axis.plot([0, top], [0, top], color="black", linestyle="--", linewidth=1)
        suffix = " (5-fold cross-fit)" if year == years[0] else ""
        axis.set_title(f"Signal year {year}{suffix}")
        axis.set_xlabel("Actual (market) P/E")
    axes[0].set_ylabel("Fair P/E")
    figure.suptitle(f"Actual vs fair P/E - {chosen_model_name}")
    figure.tight_layout()
    figure.savefig(ACTUAL_VS_FAIR_PLOT, dpi=150)
    plt.close(figure)

    figure, axes = plt.subplots(1, len(years), figsize=(5 * len(years), 4), sharex=True, sharey=True)
    for axis, year in zip(axes, years):
        gap = predictions.loc[predictions["Signal_Year"] == year, "Valuation_Gap"]
        axis.hist(gap.clip(-1, 3), bins=40, color="#3b7ea1")
        axis.axvline(0, color="black", linewidth=1)
        axis.set_title(f"{year}: median gap {gap.median():.0%}")
        axis.set_xlabel("Valuation gap (clipped to -100%..300%)")
    axes[0].set_ylabel("company-years")
    figure.tight_layout()
    figure.savefig(GAP_HISTOGRAM_PLOT, dpi=150)
    plt.close(figure)

    # Coefficients (linear) and importances (forest) from the models trained on 2024 + 2025
    figure, axes = plt.subplots(1, 2, figsize=(14, 7))
    for axis, (name, fitted) in zip(axes, final_models.items()):
        last_step = fitted[-1]
        if name == "Linear Regression":
            values = pd.Series(last_step.coef_, index=features)
            title = "Linear Regression coefficients (standardised features)"
        else:
            values = pd.Series(last_step.feature_importances_, index=features)
            title = "Random Forest feature importance"
        values = values.reindex(values.abs().sort_values().tail(15).index)
        axis.barh(values.index, values.values, color="#3b7ea1")
        axis.set_title(title + (" - chosen" if name == chosen_model_name else ""))
    figure.tight_layout()
    figure.savefig(FEATURE_IMPORTANCE_PLOT, dpi=150)
    plt.close(figure)


def main():
    panel = load_panel()
    features = feature_list(panel)
    print(f"{len(panel)} rows, {len(features)} features: fundamentals only")

    table = accuracy_tests(panel, features)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    table.to_csv(MODEL_COMPARISON_FILE, index=False)
    print_accuracy(table)
    chosen, average_rmse, baseline_rmse = choose_model(table)
    honest_notes(table, chosen, average_rmse, baseline_rmse)

    models = make_models()
    fair_pe = walk_forward_fair_pe(panel, features, models[chosen])
    predictions = build_predictions(panel, fair_pe)
    predictions.to_csv(PREDICTIONS_FILE, index=False)
    print_gap_summary(predictions)

    # Final models use every year available (2024 and 2025) - the chosen one is saved
    training = panel[panel["signal_year"].isin([2024, 2025])]
    final_models = {
        name: clone(models[name]).fit(training[features], training[TARGET])
        for name in ["Linear Regression", "Random Forest"]
    }
    joblib.dump({"model": final_models[chosen], "features": features, "name": chosen}, MODEL_FILE)
    make_plots(panel, predictions, chosen, final_models, features)
    print(f"\nSaved {PREDICTIONS_FILE.name}, {MODEL_FILE.name}, {MODEL_COMPARISON_FILE.name} and 3 plots")


if __name__ == "__main__":
    main()
