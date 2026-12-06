"""Steps 2, 4, 6 and 7: look at the data, the target, box plots and missing values.

    python -m credit_lab.eda      # prints the checks and saves the plots to assets/
"""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

from credit_lab.config import ASSETS, ROOT, load_params
from credit_lab.data import TARGET, load_raw, preprocess

BOX_COLUMNS = [
    "limit_bal", "age", "pay_1", "pay_2",
    "pay_3", "pay_4", "bill_amt1", "bill_amt2",
    "pay_amt1", "pay_amt2", "pay_amt3", "education",
]


def target_plot(df, path):
    fig, ax = plt.subplots(figsize=(6, 4))
    counts = df[TARGET].value_counts().sort_index()
    sns.barplot(x=["paid (0)", "default (1)"], y=counts.values, ax=ax, color="#4c72b0")
    for i, v in enumerate(counts.values):
        ax.text(i, v, f"{v:,}\n({v / len(df):.1%})", ha="center", va="bottom")
    ax.set_ylabel("clients")
    ax.set_title("Default payment next month")
    ax.set_ylim(0, counts.max() * 1.2)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def box_plots(df, path):
    dims = (3, 4)
    f, axes = plt.subplots(dims[0], dims[1], figsize=(20, 12))
    for ax, col in zip(axes.flat, BOX_COLUMNS):
        sns.boxplot(x=df[TARGET], y=df[col], ax=ax, showfliers=False)
        ax.set_xlabel("default")
        ax.set_title(col)
    f.tight_layout()
    f.savefig(path, dpi=100)
    plt.close(f)


def main():
    params = load_params()
    df = preprocess(load_raw(ROOT / params["data"]["raw_path"]))

    print(df.head())
    print(f"\n{len(df)} clients, {df.shape[1] - 1} features")
    print(f"default rate: {df[TARGET].mean():.3f}")
    print("\nany missing values:", bool(df.isna().any().any()))

    ASSETS.mkdir(exist_ok=True)
    target_plot(df, ASSETS / "target_balance.png")
    box_plots(df, ASSETS / "eda_boxplots.png")

    # median of each feature for the two groups, the numbers behind the box plots
    print("\nmedians by group:")
    print(df.groupby(TARGET)[BOX_COLUMNS].median().T)


if __name__ == "__main__":
    main()
