"""Initial Exploratory Data Analysis (EDA) for the HVAC regression dataset."""

from __future__ import annotations

from pathlib import Path
import numpy as np
import pandas as pd


DATA_DIR = Path("data/raw")
TARGETS = ["indoor_temperature", "cooling_energy", "heating_energy", "fan_energy"]
NUM_FEATURES = [
    "Indoor_CoolSetpoint",
    "Indoor_HeatSetpoint",
    "Outdoor_Temperature",
    "Outdoor_Humidity",
]


def print_section(title: str) -> None:
    """Print a formatted section header."""
    print(f"\n{'=' * 80}")
    print(f" {title}")
    print(f"{'=' * 80}")


def load_data() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Load train, test, and sample_submission CSVs with parsed UTC timestamps."""
    train = pd.read_csv(DATA_DIR / "train.csv")
    test = pd.read_csv(DATA_DIR / "test.csv")
    sub = pd.read_csv(DATA_DIR / "sample_submission.csv")
    train["timestamp"] = pd.to_datetime(train["timestamp"], utc=True)
    test["timestamp"] = pd.to_datetime(test["timestamp"], utc=True)
    return train, test, sub


def section_schema_and_integrity(
    train: pd.DataFrame, test: pd.DataFrame, sub: pd.DataFrame
) -> None:
    """Check shapes, dtypes, ID alignment, duplicates, and household overlap."""
    print_section("1. Schema & Integrity")
    print(f"train shape: {train.shape}")
    print(f"test  shape: {test.shape}")
    print(f"sub   shape: {sub.shape}")
    print("\ntrain dtypes:")
    print(train.dtypes.to_string())

    print("\nID & key checks:")
    print(f"train id unique: {train['id'].is_unique} ({train['id'].nunique():,})")
    print(f"test  id unique: {test['id'].is_unique} ({test['id'].nunique():,})")
    print(f"train/test id overlap: {len(set(train['id']).intersection(test['id']))}")
    print(f"test['id'] exact equals sub['id']: {test['id'].equals(sub['id'])}")
    print(f"sub columns: {list(sub.columns)}")

    train_dups = train.duplicated(subset=["household_id", "timestamp"]).sum()
    test_dups = test.duplicated(subset=["household_id", "timestamp"]).sum()
    print(f"train duplicate (household_id, timestamp): {train_dups}")
    print(f"test  duplicate (household_id, timestamp): {test_dups}")

    train_hh = set(train["household_id"].unique())
    test_hh = set(test["household_id"].unique())
    print(f"unique households - train: {len(train_hh)}, test: {len(test_hh)}")
    print(
        f"train == test households: {train_hh == test_hh}, "
        f"min={min(test_hh)}, max={max(test_hh)}"
    )


def _summarize_monthly(df: pd.DataFrame, label: str) -> pd.DataFrame:
    """Summarize monthly row count, active households, and expected grid ratio."""
    tmp = df[["household_id", "timestamp"]].copy()
    tmp["month"] = tmp["timestamp"].dt.tz_localize(None).dt.to_period("M")
    grouped = tmp.groupby("month").agg(
        rows=("timestamp", "size"),
        households=("household_id", "nunique"),
        min_ts=("timestamp", "min"),
        max_ts=("timestamp", "max"),
    )
    days_in_month = grouped.index.to_timestamp().days_in_month
    expected_full = days_in_month * 48 * 200
    grouped["expected_200hh"] = expected_full
    grouped["coverage_pct"] = (grouped["rows"] / expected_full * 100).round(2)
    print(f"\nMonthly summary ({label}):")
    print(grouped.to_string())
    return grouped


def section_temporal_coverage(train: pd.DataFrame, test: pd.DataFrame) -> None:
    """Inspect time span, grid completeness, household coverage, and gaps."""
    print_section("2. Temporal Coverage & Panel Completeness")
    for name, df in [("train", train), ("test", test)]:
        t_min, t_max = df["timestamp"].min(), df["timestamp"].max()
        steps = int((t_max - t_min).total_seconds() // 1800) + 1
        expected = steps * df["household_id"].nunique()
        pct = len(df) / expected * 100
        print(
            f"{name}: {t_min} -> {t_max} | grid steps={steps:,}, "
            f"expected={expected:,}, actual={len(df):,} ({pct:.2f}%)"
        )

    _summarize_monthly(train, "train")
    _summarize_monthly(test, "test")

    # Per-household train coverage & quarterly presence
    tr = train[["household_id", "timestamp"]].copy()
    tr["month"] = tr["timestamp"].dt.month
    tr["quarter"] = (tr["month"] - 1) // 3 + 1

    hh_rows = tr.groupby("household_id").size()
    hh_months = tr.groupby("household_id")["month"].nunique()
    hh_quarters = tr.groupby("household_id")["quarter"].unique()

    print("\nTrain per-household row count summary:")
    print(hh_rows.describe(percentiles=[0.05, 0.25, 0.5, 0.75, 0.95]).round(1).to_string())

    print("\nTrain active months per household value counts:")
    print(hh_months.value_counts().sort_index().to_string())

    q_patterns = hh_quarters.apply(lambda arr: ",".join(f"Q{q}" for q in sorted(arr)))
    print("\nTrain quarter presence patterns across 200 households:")
    print(q_patterns.value_counts().to_string())

    # Gap / continuity analysis in train
    tr_sorted = tr.sort_values(["household_id", "timestamp"])
    diffs_min = (
        tr_sorted.groupby("household_id")["timestamp"].diff().dt.total_seconds() / 60.0
    ).dropna()
    n_gaps = int((diffs_min > 30.0).sum())
    pct_gaps = n_gaps / len(diffs_min) * 100
    print("\nTrain consecutive timestamp delta (minutes) within household:")
    print(f"total diffs={len(diffs_min):,}, >30min gaps={n_gaps:,} ({pct_gaps:.4f}%)")
    if n_gaps > 0:
        gap_vals = diffs_min[diffs_min > 30.0]
        print("Gap duration summary (minutes, for diffs > 30):")
        print(gap_vals.describe(percentiles=[0.5, 0.9, 0.99]).round(1).to_string())
        print(f"Gap duration >= 1 day (1440 min) count: {int((gap_vals >= 1440).sum())}")
        print(f"Gap duration >= 7 days (10080 min) count: {int((gap_vals >= 10080).sum())}")


def _describe_numeric(df: pd.DataFrame, cols: list[str], label: str) -> None:
    """Print extended quantile summary for numeric columns."""
    stats = df[cols].describe(percentiles=[0.01, 0.05, 0.25, 0.5, 0.75, 0.95, 0.99]).T
    stats = stats[["count", "mean", "std", "min", "1%", "5%", "50%", "95%", "99%", "max"]]
    print(f"\nNumeric summary ({label}):")
    print(stats.round(3).to_string())


def section_missing_and_features(train: pd.DataFrame, test: pd.DataFrame) -> None:
    """Inspect missing values, numeric distributions, and physical anomalies."""
    print_section("3. Missing Values & Feature Distributions / Anomalies")
    for name, df in [("train", train), ("test", test)]:
        na_cnt = df.isna().sum()
        na_pct = (na_cnt / len(df) * 100).round(4)
        na_df = pd.DataFrame({"missing_count": na_cnt, "missing_pct": na_pct})
        print(f"\nMissing values ({name}):")
        print(na_df.to_string())

    _describe_numeric(train, NUM_FEATURES, "train")
    _describe_numeric(test, NUM_FEATURES, "test")

    print("\nPhysical anomaly checks:")
    for name, df in [("train", train), ("test", test)]:
        cool_lt_heat = int((df["Indoor_CoolSetpoint"] < df["Indoor_HeatSetpoint"]).sum())
        cool_eq_heat = int((df["Indoor_CoolSetpoint"] == df["Indoor_HeatSetpoint"]).sum())
        hum_bad = int(
            ((df["Outdoor_Humidity"] < 0) | (df["Outdoor_Humidity"] > 100)).sum()
        )
        temp_ext = int(
            ((df["Outdoor_Temperature"] < -40) | (df["Outdoor_Temperature"] > 130)).sum()
        )
        n = len(df)
        print(
            f"{name}: Cool<Heat={cool_lt_heat:,} ({cool_lt_heat / n * 100:.4f}%), "
            f"Cool==Heat={cool_eq_heat:,} ({cool_eq_heat / n * 100:.4f}%), "
            f"Hum<0|>100={hum_bad:,}, OutTemp<-40|>130={temp_ext:,}"
        )


def section_schedule_analysis(train: pd.DataFrame, test: pd.DataFrame) -> None:
    """Analyze Schedule categories, custom_* labels, and train/test overlap."""
    print_section("4. Categorical Feature (Schedule) Analysis")
    for name, df in [("train", train), ("test", test)]:
        vc = df["Schedule"].value_counts(dropna=False)
        pct = (vc / len(df) * 100).round(3)
        top = pd.DataFrame({"count": vc, "pct": pct}).head(15)
        print(f"\nTop Schedule values ({name}, unique={df['Schedule'].nunique(dropna=False)}):")
        print(top.to_string())

    tr_cats = set(train["Schedule"].dropna().unique())
    te_cats = set(test["Schedule"].dropna().unique())
    tr_custom = {c for c in tr_cats if str(c).startswith("custom_")}
    te_custom = {c for c in te_cats if str(c).startswith("custom_")}
    unseen_in_train = te_cats - tr_cats
    unseen_rows = int(test["Schedule"].isin(unseen_in_train).sum())

    print("\nSchedule category overlap:")
    print(f"train non-null unique: {len(tr_cats)} (custom_*: {len(tr_custom)})")
    print(f"test  non-null unique: {len(te_cats)} (custom_*: {len(te_custom)})")
    print(f"shared unique: {len(tr_cats & te_cats)}")
    print(
        f"test categories unseen in train: {len(unseen_in_train)} "
        f"-> {unseen_rows:,} rows ({unseen_rows / len(test) * 100:.4f}%)"
    )


def section_target_analysis(train: pd.DataFrame) -> None:
    """Analyze target distributions, zero rates, monthly trends, and correlations."""
    print_section("5. Target Variable Distributions & Physical Relationships")
    _describe_numeric(train, TARGETS, "train targets")

    print("\nTarget zero & negative rates:")
    for col in TARGETS:
        zero_cnt = int((train[col] == 0).sum())
        neg_cnt = int((train[col] < 0).sum())
        print(
            f"{col:20s}: zero={zero_cnt:,} ({zero_cnt / len(train) * 100:.2f}%), "
            f"neg={neg_cnt:,}"
        )

    tr = train.copy()
    tr["month"] = tr["timestamp"].dt.tz_localize(None).dt.to_period("M")
    monthly_mean = tr.groupby("month")[TARGETS].mean().round(4)
    monthly_zero = (
        tr.assign(
            cool_zero=tr["cooling_energy"] == 0,
            heat_zero=tr["heating_energy"] == 0,
            fan_zero=tr["fan_energy"] == 0,
        )
        .groupby("month")[["cool_zero", "heat_zero", "fan_zero"]]
        .mean()
        * 100
    ).round(2)

    print("\nMonthly target means:")
    print(monthly_mean.to_string())
    print("\nMonthly energy zero-rate (%):")
    print(monthly_zero.to_string())

    # Co-occurrence checks
    cool_pos = train["cooling_energy"] > 0
    heat_pos = train["heating_energy"] > 0
    fan_pos = train["fan_energy"] > 0
    both_ch = int((cool_pos & heat_pos).sum())
    fan_only = int((fan_pos & ~cool_pos & ~heat_pos).sum())
    ch_no_fan = int(((cool_pos | heat_pos) & ~fan_pos).sum())
    n = len(train)
    print("\nEnergy co-occurrence checks:")
    print(f"cooling > 0 & heating > 0           : {both_ch:,} ({both_ch / n * 100:.4f}%)")
    print(f"fan > 0 while cooling==0 & heat==0  : {fan_only:,} ({fan_only / n * 100:.4f}%)")
    print(f"(cooling>0 or heating>0) & fan==0   : {ch_no_fan:,} ({ch_no_fan / n * 100:.4f}%)")

    # Correlations with physical diffs
    corr_df = train[TARGETS + NUM_FEATURES].copy()
    corr_df["cool_diff"] = (
        corr_df["Outdoor_Temperature"] - corr_df["Indoor_CoolSetpoint"]
    )
    corr_df["heat_diff"] = (
        corr_df["Indoor_HeatSetpoint"] - corr_df["Outdoor_Temperature"]
    )
    print("\nPearson correlation (targets vs targets + features):")
    print(corr_df.corr(method="pearson")[TARGETS].round(4).to_string())
    print("\nSpearman correlation (targets vs targets + features):")
    print(corr_df.corr(method="spearman")[TARGETS].round(4).to_string())


def section_seasonal_shift_and_timezone(
    train: pd.DataFrame, test: pd.DataFrame
) -> None:
    """Compare Q1-Q4 feature distributions, out-of-range OOD rates, and UTC peak hours."""
    print_section("6. Seasonal Distribution Shift & Timezone Signal")
    tr_q = train[NUM_FEATURES].copy()
    tr_q["period"] = "Train_Q" + (((train["timestamp"].dt.month - 1) // 3) + 1).astype(str)
    te_q = test[NUM_FEATURES].copy()
    te_q["period"] = "Test_Q4"
    combined = pd.concat([tr_q, te_q], ignore_index=True)

    q_summary = combined.groupby("period")[NUM_FEATURES].agg(["mean", "median", "min", "max"])
    print("\nFeature summary by quarter (Train Q1-Q3 vs Test Q4):")
    print(q_summary.round(2).to_string())

    # Out-of-range check for Outdoor_Temperature
    g_min = train["Outdoor_Temperature"].min()
    g_max = train["Outdoor_Temperature"].max()
    te_temp = test["Outdoor_Temperature"]
    global_ood = int(((te_temp < g_min) | (te_temp > g_max)).sum())

    hh_bounds = train.groupby("household_id")["Outdoor_Temperature"].agg(["min", "max"])
    te_with_bounds = test[["household_id", "Outdoor_Temperature"]].join(
        hh_bounds, on="household_id"
    )
    hh_below = int((te_with_bounds["Outdoor_Temperature"] < te_with_bounds["min"]).sum())
    hh_above = int((te_with_bounds["Outdoor_Temperature"] > te_with_bounds["max"]).sum())
    hh_ood = hh_below + hh_above

    print("\nTest Outdoor_Temperature out-of-train-range rates:")
    print(
        f"Global train range [{g_min:.1f}, {g_max:.1f}]: "
        f"{global_ood:,} / {len(test):,} ({global_ood / len(test) * 100:.4f}%)"
    )
    print(
        f"Per-household train [min, max]: total OOD={hh_ood:,} ({hh_ood / len(test) * 100:.2f}%), "
        f"below_min={hh_below:,} ({hh_below / len(test) * 100:.2f}%), "
        f"above_max={hh_above:,} ({hh_above / len(test) * 100:.2f}%)"
    )

    # Peak UTC hour of Outdoor_Temperature per household (on full test set for balanced coverage)
    te_hr = test[["household_id", "Outdoor_Temperature"]].copy()
    te_hr["utc_hour"] = test["timestamp"].dt.hour
    hr_mean = te_hr.groupby(["household_id", "utc_hour"])["Outdoor_Temperature"].mean()
    peak_hr = hr_mean.groupby(level=0).idxmax().apply(lambda x: x[1])
    print("\nTest per-household UTC hour of peak mean Outdoor_Temperature:")
    print(peak_hr.value_counts().sort_index().to_string())


def main() -> None:
    """Run all EDA sections."""
    train, test, sub = load_data()
    section_schema_and_integrity(train, test, sub)
    section_temporal_coverage(train, test)
    section_missing_and_features(train, test)
    section_schedule_analysis(train, test)
    section_target_analysis(train)
    section_seasonal_shift_and_timezone(train, test)


if __name__ == "__main__":
    main()
