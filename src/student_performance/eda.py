"""Stage 4: charts of the data, plus test-set charts once models exist.

Run with:  python -m student_performance.eda
"""
import joblib
import matplotlib

matplotlib.use("Agg")  # write image files, no window needed
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

from . import data
from .config import load_config
from .evaluate import clip_grades
from .features import FEATURE_SETS, NUMERIC_RANGES

BLUE, ORANGE, GRID, INK, MUTED = "#257de0", "#f47230", "#e6e6e6", "#191919", "#666666"


def save(fig, folder, name):
    fig.savefig(folder / name, dpi=160, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def grade_distribution(df, pass_mark, folder):
    counts = df["G3"].value_counts().reindex(range(21), fill_value=0)
    fig, ax = plt.subplots(figsize=(8, 4))
    for label, color, keep in (
        (f"At risk (below {pass_mark}): {(df.G3 < pass_mark).sum()}", ORANGE, counts.index < pass_mark),
        (f"Passed: {(df.G3 >= pass_mark).sum()}", BLUE, counts.index >= pass_mark),
    ):
        ax.bar(counts.index[keep], counts[keep], color=color, width=0.8, label=label)
    ax.text(-0.4, counts[0] + 2, f"{counts[0]} students\nwith grade 0", color=MUTED)
    ax.set(title="Final grades: about one student in seven is at risk", xlabel="Final grade (G3)", ylabel="Students")
    ax.set_xticks(range(0, 21, 2))
    ax.grid(axis="x", visible=False)
    ax.legend(frameon=False, loc="upper left", bbox_to_anchor=(0.12, 1))
    save(fig, folder, "01_grade_distribution.png")


def correlations(df, folder):
    corr = df[list(NUMERIC_RANGES)].corr()["G3"].drop("G3")
    corr = corr.reindex(corr.abs().sort_values().index)
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.barh(corr.index, corr, color=BLUE, height=0.65)
    for i, value in enumerate(corr):
        if abs(value) > 0.3:
            ax.text(value + (0.02 if value > 0 else -0.02), i, f"{value:.2f}", va="center", ha="left" if value > 0 else "right")
    ax.axvline(0, color=MUTED, lw=0.8)
    ax.set(title="G2 and G1 relate to the final grade far more than anything else", xlabel="Correlation with G3", xlim=(-0.6, 1.08))
    ax.grid(axis="y", visible=False)
    save(fig, folder, "02_correlations.png")


def grade_by_group(df, folder):
    fig, axes = plt.subplots(1, 3, figsize=(11, 4), sharey=True)
    study = {1: "<2h", 2: "2-5h", 3: "5-10h", 4: ">10h"}
    panels = (
        ("Past failures", df["failures"], None),
        ("Weekly study time", df["studytime"].map(study), list(study.values())),
        ("Wants higher education", df["higher"], ["no", "yes"]),
    )
    for ax, (title, group, order) in zip(axes, panels):
        stats = df.groupby(group)["G3"].agg(["mean", "size"])
        stats = stats.loc[order] if order else stats
        ax.bar([f"{i}\nn={n}" for i, n in zip(stats.index, stats["size"])], stats["mean"], color=BLUE, width=0.6)
        for i, value in enumerate(stats["mean"]):
            ax.text(i, value + 0.2, f"{value:.1f}", ha="center")
        ax.set_title(title)
        ax.grid(axis="x", visible=False)
    axes[0].set_ylabel("Average final grade")
    fig.suptitle("Average final grade by student group", x=0.07, ha="left", fontweight="bold")
    fig.tight_layout()
    save(fig, folder, "03_grade_by_group.png")


def predicted_vs_actual(cfg, folder):
    """Held-out students only. Needs `python -m student_performance.train` first."""
    test_df = pd.read_csv(cfg["paths"]["processed_dir"] / "test.csv")
    pass_mark = cfg["data"]["pass_mark"]
    titles = {"with_grades": "With G1 and G2", "early_warning": "Without G1 and G2"}
    fig, axes = plt.subplots(1, 2, figsize=(11, 5.2), sharex=True, sharey=True)
    for ax, (name, columns) in zip(axes, FEATURE_SETS.items()):
        model = joblib.load(cfg["paths"]["models_dir"] / name / "model.joblib")
        predicted = clip_grades(model.predict(test_df[columns]))
        missed = (test_df["G3"] < pass_mark) & (predicted >= pass_mark)
        ax.plot([0, 20], [0, 20], color=MUTED, lw=1)
        ax.axhline(pass_mark, color=MUTED, lw=0.8)
        ax.axvline(pass_mark, color=MUTED, lw=0.8)
        for keep, color, marker, label in (
            (~missed, BLUE, "o", "Other students"),
            (missed, ORANGE, "X", "At-risk student missed"),
        ):
            ax.scatter(test_df["G3"][keep], predicted[keep], color=color, marker=marker, s=48, edgecolor="white", lw=0.8, label=label, zorder=3)
        ax.set(title=f"{titles[name]}: {missed.sum()} of {(test_df.G3 < pass_mark).sum()} at-risk missed", xlabel="Actual final grade", xlim=(-0.7, 20.7), ylim=(-0.7, 20.7), xticks=range(0, 21, 5), yticks=range(0, 21, 5))
    axes[0].set_ylabel("Predicted final grade")
    axes[0].legend(frameon=False, loc="upper left")
    fig.tight_layout()
    save(fig, folder, "04_predicted_vs_actual.png")


def main():
    cfg = load_config()
    sns.set_theme(style="whitegrid", rc={
        "grid.color": GRID, "axes.edgecolor": GRID, "text.color": INK, "axes.labelcolor": MUTED,
        "xtick.color": MUTED, "ytick.color": MUTED, "axes.titlelocation": "left", "axes.titleweight": "bold",
        "axes.spines.top": False, "axes.spines.right": False, "axes.axisbelow": True,
    })
    folder = cfg["paths"]["reports_dir"] / "figures"
    folder.mkdir(parents=True, exist_ok=True)
    df = data.load_raw(cfg["paths"]["raw_data"])
    data.validate(df, cfg["data"]["expected_rows"], cfg["data"]["expected_columns"])
    grade_distribution(df, cfg["data"]["pass_mark"], folder)
    correlations(df, folder)
    grade_by_group(df, folder)
    if all((cfg["paths"]["models_dir"] / n / "model.joblib").exists() for n in FEATURE_SETS):
        predicted_vs_actual(cfg, folder)
    print("Charts saved in", folder)


if __name__ == "__main__":
    main()
