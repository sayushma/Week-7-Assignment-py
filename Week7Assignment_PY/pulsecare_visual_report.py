"""PulseCare Health Systems: visual health report.

Usage: python pulsecare_visual_report.py [path/to/dataset.csv]
Default path: data/patient_monitoring.csv. Charts are saved to 'figures'.
"""
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

DISEASE = "Predicted Disease"
SBP = "Systolic Blood Pressure (mmHg)"
DBP = "Diastolic Blood Pressure (mmHg)"
HR = "Heart Rate (bpm)"
BP_ALERT = "Blood Pressure Alert"
HR_ALERT = "Heart Rate Alert"

PALETTE = {"NORMAL": "#0072B2", "ABNORMAL": "#D55E00"}  # colour-blind safe
FIG_DIR = Path("figures")
DATA_PATH = "data/patient_monitoring.csv"
ORDER = ["Healthy", "Asthma", "Diabetes Mellitus", "Hypertension",
         "Heart Disease"]
SHOW = False  # the notebook sets this to True to display charts inline


def load_and_clean(path):
    """Read the CSV, tidy text labels and drop unusable rows."""
    df = pd.read_csv(path)
    df.columns = df.columns.str.strip()
    required = [DISEASE, SBP, DBP, HR, BP_ALERT, HR_ALERT]
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise KeyError(f"Missing columns: {missing}. Found: {list(df.columns)}")
    for col in (SBP, DBP, HR):
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df = df.drop_duplicates().dropna(subset=required).copy()
    df[DISEASE] = df[DISEASE].astype(str).str.strip()
    for col in (BP_ALERT, HR_ALERT):
        df[col] = df[col].astype(str).str.strip().str.upper()
    return df


def find_outliers(df):
    """Flag systolic readings beyond 1.5 x IQR within each disease group."""
    grouped = df.groupby(DISEASE)[SBP]
    q1 = grouped.transform("quantile", 0.25)
    q3 = grouped.transform("quantile", 0.75)
    fence = 1.5 * (q3 - q1)
    return df[(df[SBP] < q1 - fence) | (df[SBP] > q3 + fence)]


def save(fig, name):
    FIG_DIR.mkdir(exist_ok=True)
    fig.tight_layout()
    fig.savefig(FIG_DIR / name, dpi=200)
    if SHOW:
        plt.show()
    plt.close(fig)


def summarise(df):
    """Descriptive statistics that support the charts."""
    return {
        "systolic": df.groupby(DISEASE)[SBP].describe().reindex(ORDER).round(2),
        "bp_alert_pct": (pd.crosstab(df[DISEASE], df[BP_ALERT],
                         normalize="index").reindex(ORDER) * 100).round(1),
        "heart_rate": df.groupby([DISEASE, HR_ALERT])[HR]
                        .agg(["count", "mean"]).round(2),
        "pooled_r": round(df[SBP].corr(df[DBP]), 3),
        "within_group_r": df.groupby(DISEASE)[[SBP, DBP]]
                            .apply(lambda g: g[SBP].corr(g[DBP])).round(3),
    }


def plot_risk_overview(df):
    """Share of NORMAL and ABNORMAL blood pressure alerts per disease."""
    share = pd.crosstab(df[DISEASE], df[BP_ALERT], normalize="index") * 100
    share = share.reindex(index=ORDER, columns=list(PALETTE), fill_value=0)
    fig, ax = plt.subplots(figsize=(10, 5))
    share.plot(kind="barh", stacked=True, color=PALETTE, ax=ax)
    ax.invert_yaxis()
    ax.set(xlabel="Records (%)", ylabel="",
           title="Blood pressure alert distribution by disease")
    ax.legend(title=BP_ALERT, bbox_to_anchor=(1.02, 1), loc="upper left")
    save(fig, "risk_overview.png")


def plot_box(df):
    """Box plot of systolic pressure with outliers drawn in red."""
    outliers = find_outliers(df)
    fig, ax = plt.subplots(figsize=(10, 5))
    # showfliers=False hides the default markers so ours are not duplicated
    sns.boxplot(data=df, x=DISEASE, y=SBP, order=ORDER, color="#A6CEE3",
                showfliers=False, ax=ax)
    positions = outliers[DISEASE].map({d: i for i, d in enumerate(ORDER)})
    ax.scatter(positions, outliers[SBP], color="#D55E00", s=22, zorder=3,
               label=f"Outliers (n = {len(outliers)})")
    ax.legend(loc="upper left")
    ax.set(xlabel=DISEASE, title="Systolic blood pressure by predicted disease")
    save(fig, "boxplot_sbp.png")
    return outliers


def plot_scatter(df):
    """Systolic vs diastolic pressure, coloured by alert status."""
    fig, ax = plt.subplots(figsize=(10, 5.5))
    sns.scatterplot(data=df, x=SBP, y=DBP, hue=BP_ALERT, palette=PALETTE,
                    hue_order=list(PALETTE), s=9, alpha=0.4, linewidth=0, ax=ax)
    ax.axvline(140, color="black", linestyle="--", linewidth=1)
    ax.axhline(90, color="black", linestyle="--", linewidth=1)
    ax.set_title("Systolic vs diastolic blood pressure by alert status")
    ax.legend(title=BP_ALERT, bbox_to_anchor=(1.02, 1), loc="upper left",
              markerscale=2)
    save(fig, "scatter_bp.png")


def plot_bar(df):
    """Mean heart rate per disease, split by heart rate alert."""
    fig, ax = plt.subplots(figsize=(10, 5))
    sns.barplot(data=df, x=DISEASE, y=HR, hue=HR_ALERT, order=ORDER,
                hue_order=list(PALETTE), palette=PALETTE,
                errorbar=("ci", 95), seed=42, ax=ax)
    for bars in ax.containers:
        ax.bar_label(bars, fmt="%.1f", padding=3, fontsize=9)
    ax.set_ylim(0, 140)
    ax.set_title("Mean heart rate by disease and heart rate alert")
    ax.legend(title=HR_ALERT, bbox_to_anchor=(1.02, 1), loc="upper left")
    save(fig, "barplot_hr.png")


def main(path=DATA_PATH):
    sns.set_theme(style="whitegrid")
    df = load_and_clean(path)
    print(f"Records analysed: {len(df):,}")
    for name, table in summarise(df).items():
        print(f"\n--- {name} ---\n{table}")
    plot_risk_overview(df)
    outliers = plot_box(df)
    print("\nOutliers per disease:\n", outliers[DISEASE].value_counts())
    plot_scatter(df)
    plot_bar(df)


if __name__ == "__main__":
    main(*sys.argv[1:2])
