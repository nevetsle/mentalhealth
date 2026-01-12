import os
from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt
from sqlalchemy import create_engine, text

# -----------------------
# DB / Output Config
# -----------------------
DB_NAME = "mh_dashboard"
DB_USER = os.getenv("PGUSER") or os.getenv("USER")
DB_HOST = os.getenv("PGHOST", "localhost")
DB_PORT = int(os.getenv("PGPORT", "5432"))

# If you set a password later, use:
# DB_URI = f"postgresql+psycopg2://{DB_USER}:{password}@{DB_HOST}:{DB_PORT}/{DB_NAME}"
DB_URI = f"postgresql+psycopg2://{DB_USER}@{DB_HOST}:{DB_PORT}/{DB_NAME}"

engine = create_engine(DB_URI)

OUT_DIR = Path("charts")
OUT_DIR.mkdir(parents=True, exist_ok=True)


def query_df(sql: str) -> pd.DataFrame:
    """Run SQL and return a pandas DataFrame."""
    with engine.connect() as conn:
        return pd.read_sql(text(sql), conn)


def heatmap(
    df: pd.DataFrame,
    index: str,
    columns: str,
    values: str,
    title: str,
    filename: str,
    index_order=None,
    col_order=None,
):
    pivot = df.pivot(index=index, columns=columns, values=values)

    if index_order:
        pivot = pivot.reindex(index_order)
    if col_order:
        pivot = pivot.reindex(columns=col_order)

    plt.figure()
    plt.imshow(pivot.values, aspect="auto")
    plt.title(title)
    plt.colorbar(label=values)

    plt.xticks(range(len(pivot.columns)), pivot.columns.astype(str), rotation=25, ha="right")
    plt.yticks(range(len(pivot.index)), pivot.index.astype(str))
    plt.tight_layout()
    plt.savefig(OUT_DIR / filename, dpi=200)
    plt.close()


def bar_chart_with_labels(
    df: pd.DataFrame,
    x: str,
    y: str,
    n_col: str,
    title: str,
    filename: str,
    order=None,
):
    df_plot = df.copy()

    # Apply logical ordering if provided
    if order:
        df_plot[x] = pd.Categorical(df_plot[x], categories=order, ordered=True)
        df_plot = df_plot.sort_values(x)
    else:
        df_plot = df_plot.sort_values(y, ascending=False)

    plt.figure()
    bars = plt.bar(df_plot[x].astype(str), df_plot[y])
    plt.title(title)
    plt.ylabel(y)
    plt.xticks(rotation=25, ha="right")

    # Annotate each bar with "xx.xx% (n=12345)"
    for bar, pct, n in zip(bars, df_plot[y], df_plot[n_col]):
        height = bar.get_height()
        plt.text(
            bar.get_x() + bar.get_width() / 2,
            height + 0.3,
            f"{pct:.2f}%\n(n={int(n):,})",
            ha="center",
            va="bottom",
            fontsize=9,
        )

    plt.ylim(0, max(df_plot[y].max() + 6, 60))  # keeps labels visible
    plt.tight_layout()
    plt.savefig(OUT_DIR / filename, dpi=200)
    plt.close()


def main():
    # -----------------------
    # Overall KPI
    # -----------------------
    overall = query_df("""
        SELECT COUNT(*) AS n,
               ROUND(100.0 * AVG((treatment='Yes')::int), 2) AS treatment_rate_pct
        FROM mh.survey_responses_raw;
    """)
    overall.to_csv(OUT_DIR / "overall_kpi.csv", index=False)

    # -----------------------
    # Treatment by family history
    # -----------------------
    family = query_df("""
        SELECT family_history,
               COUNT(*) AS n,
               ROUND(100.0 * AVG((treatment='Yes')::int), 2) AS treatment_rate_pct
        FROM mh.survey_responses_raw
        GROUP BY 1;
    """)
    family.to_csv(OUT_DIR / "treatment_by_family_history.csv", index=False)

    bar_chart_with_labels(
        family,
        x="family_history",
        y="treatment_rate_pct",
        n_col="n",
        title="Treatment Rate by Family History",
        filename="treatment_by_family_history.png",
        order=["No", "Yes"],
    )

    # -----------------------
    # Treatment by growing stress
    # -----------------------
    stress = query_df("""
        SELECT growing_stress,
               COUNT(*) AS n,
               ROUND(100.0 * AVG((treatment='Yes')::int), 2) AS treatment_rate_pct
        FROM mh.survey_responses_raw
        GROUP BY 1;
    """)
    stress.to_csv(OUT_DIR / "treatment_by_stress.csv", index=False)

    bar_chart_with_labels(
        stress,
        x="growing_stress",
        y="treatment_rate_pct",
        n_col="n",
        title="Treatment Rate by Growing Stress",
        filename="treatment_by_stress.png",
        order=["No", "Maybe", "Yes"],
    )

    # -----------------------
    # Treatment by mood swings
    # -----------------------
    mood = query_df("""
        SELECT mood_swings,
               COUNT(*) AS n,
               ROUND(100.0 * AVG((treatment='Yes')::int), 2) AS treatment_rate_pct
        FROM mh.survey_responses_raw
        GROUP BY 1;
    """)
    mood.to_csv(OUT_DIR / "treatment_by_mood_swings.csv", index=False)

    bar_chart_with_labels(
        mood,
        x="mood_swings",
        y="treatment_rate_pct",
        n_col="n",
        title="Treatment Rate by Mood Swings",
        filename="treatment_by_mood_swings.png",
        order=["Low", "Medium", "High"],
    )

    # -----------------------
    # Heatmap: days indoors x stress
    # -----------------------
    heat = query_df("""
        SELECT days_indoors,
               growing_stress,
               COUNT(*) AS n,
               ROUND(100.0 * AVG((treatment='Yes')::int), 2) AS treatment_rate_pct
        FROM mh.survey_responses_raw
        GROUP BY 1,2
        ORDER BY 1,2;
    """)
    heat.to_csv(OUT_DIR / "heatmap_days_indoors_x_stress.csv", index=False)

    days_order = ["1-14 days", "15-30 days", "31-60 days", "More than 2 months", "Go out Every day"]
    stress_order = ["No", "Maybe", "Yes"]

    heatmap(
        heat,
        index="days_indoors",
        columns="growing_stress",
        values="treatment_rate_pct",
        title="Treatment Rate Heatmap: Days Indoors × Growing Stress",
        filename="heatmap_days_indoors_x_stress.png",
        index_order=days_order,
        col_order=stress_order,
    )

    # -----------------------
    # Write insights.md
    # -----------------------
    overall_rate = float(overall["treatment_rate_pct"].iloc[0])
    n_total = int(overall["n"].iloc[0])

    fh_yes = family.loc[family["family_history"] == "Yes"].iloc[0]
    fh_no = family.loc[family["family_history"] == "No"].iloc[0]
    gap = float(fh_yes["treatment_rate_pct"]) - float(fh_no["treatment_rate_pct"])
    lift = float(fh_yes["treatment_rate_pct"]) / float(fh_no["treatment_rate_pct"])

    lines = [
        f"- Dataset size: **{n_total:,}** responses.",
        f"- Overall treatment rate: **{overall_rate:.2f}%**.",
        f"- Strongest segment difference: `family_history`.",
        f"  - Family history = Yes: **{fh_yes['treatment_rate_pct']:.2f}%** (n={int(fh_yes['n']):,})",
        f"  - Family history = No: **{fh_no['treatment_rate_pct']:.2f}%** (n={int(fh_no['n']):,})",
        f"  - Gap: **{gap:.2f} pp** | Lift (Yes vs No): **{lift:.2f}×**",
        "- Stress and mood swing categories show smaller differences in treatment rate (~50% across groups), suggesting weaker separation for this target in this dataset.",
    ]
    (OUT_DIR / "insights.md").write_text("\n".join(lines))

    print("Done. Check ./charts for PNGs + insights.md")


if __name__ == "__main__":
    main()
