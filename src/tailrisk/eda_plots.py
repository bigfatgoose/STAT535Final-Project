"""Static scientific figures for Experiment 1; all plotted observations retained."""

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

COLORS = {"US": "#245e9b", "CA": "#b14a37"}
NAMES = {"US": "US | S&P 500", "CA": "Canada | S&P/TSX Composite"}


def make_figures(result: dict, config: dict, folder: Path) -> list[Path]:
    """Use percent only for display. Tables and tests use decimal returns."""
    folder.mkdir(parents=True, exist_ok=True)
    paths = []
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10,
                         "axes.spines.top": False, "axes.spines.right": False,
                         "axes.grid": True, "grid.alpha": .18, "savefig.dpi": 160})

    def save(fig, name):
        path = folder/name
        fig.savefig(path, facecolor="white")
        plt.close(fig)
        paths.append(path)

    native = result["native"]
    fig, axes = plt.subplots(2, 1, figsize=(12, 6.6), sharex=True, sharey=True, layout="constrained")
    fig.suptitle("Historical log returns | Native observation calendars", fontsize=15)
    for ax, market in zip(axes, ["US", "CA"]):
        g = native.loc[native.market.eq(market)]
        ax.plot(g.interval_end, 100*g.log_return, color=COLORS[market], lw=.5)
        ax.set_title(f"{NAMES[market]}  |  n = {len(g):,}", loc="left", fontsize=11)
        ax.set_ylabel("Log return (%)")
        worst = g.loc[g.log_return.idxmin()]
        ax.annotate(str(worst.interval_end.date()), (worst.interval_end, 100*worst.log_return),
                    xytext=(22, 28), textcoords="offset points", fontsize=9,
                    arrowprops={"arrowstyle": "->", "color": "#555555"})
    axes[-1].set_xlabel("Interval end date | Different market histories; no annualization")
    save(fig, "01_return_series.png")

    fig, axes = plt.subplots(2, 2, figsize=(12, 7), sharex=True, layout="constrained")
    fig.suptitle("Empirical return distributions | No fitted probability distribution", fontsize=14)
    all_values = 100*native.log_return.to_numpy()
    bins = np.linspace(all_values.min(), all_values.max(), config["histogram_bins"]+1)
    for j, market in enumerate(["US", "CA"]):
        x = np.sort(100*native.loc[native.market.eq(market), "log_return"].to_numpy())
        axes[0, j].hist(x, bins=bins, density=True, color=COLORS[market], alpha=.8)
        axes[0, j].set_yscale("log")
        axes[0, j].set_title(f"{NAMES[market]} | n = {len(x):,}", loc="left", fontsize=11)
        axes[0, j].set_ylabel("Empirical density (log scale)")
        axes[1, j].step(x, np.arange(1, len(x)+1)/len(x), where="post", color=COLORS[market])
        axes[1, j].set_ylabel("Empirical cumulative probability")
        axes[1, j].set_xlabel("Log return (%) | Full observed range")
        axes[1, j].set_ylim(0, 1.01)
    save(fig, "02_empirical_distributions.png")

    joint = result["joint"]
    fig, axes = plt.subplots(1, 2, figsize=(12, 5.4), layout="constrained")
    fig.suptitle(f"Contemporaneous dependence | Both endpoints matched | n = {len(joint):,}", fontsize=14)
    for ax, kind, label in zip(axes, ["simple_return", "log_return"], ["Simple", "Log"]):
        ax.scatter(100*joint[f"{kind}_US"], 100*joint[f"{kind}_CA"], s=8, alpha=.28,
                   linewidths=0, color="#385e79")
        subset = result["correlations"].loc[result["correlations"].return_type.eq(kind)].set_index("method")
        ax.set_title(f"{label} returns | Pearson {subset.loc['pearson', 'correlation']:.3f}, "
                     f"Spearman {subset.loc['spearman', 'correlation']:.3f}", fontsize=10)
        ax.set_xlabel("US return (%)")
        ax.set_ylabel("Canada return (%)")
        ax.axhline(0, color="#777777", lw=.6)
        ax.axvline(0, color="#777777", lw=.6)
    save(fig, "03_joint_scatter.png")

    fig, axes = plt.subplots(2, 2, figsize=(12, 7), sharex=True, sharey="col", layout="constrained")
    fig.suptitle("Serial dependence | Native full samples", fontsize=15)
    for i, market in enumerate(["US", "CA"]):
        for j, transform in enumerate(["log_return", "centered_log_return_squared"]):
            ax = axes[i, j]
            g = result["acf"].loc[result["acf"].market.eq(market) & result["acf"]["transform"].eq(transform)
                                  & result["acf"].lag.gt(0)]
            ax.vlines(g.lag, 0, g.acf, color=COLORS[market], linewidth=2)
            ax.scatter(g.lag, g.acf, color=COLORS[market], s=14)
            band = g.iid_reference_halfwidth.iloc[0]
            ax.axhline(band, ls="--", color="#777777", lw=.8)
            ax.axhline(-band, ls="--", color="#777777", lw=.8)
            ax.axhline(0, color="#555555", lw=.7)
            ax.set_title(f"{market} | {'Log return' if j == 0 else 'Centered log return squared'}", loc="left")
            ax.set_ylabel("Sample ACF")
            ax.set_xticks([1, 5, 10, 15, 20])
            ax.set_xlabel("Lag in native observation steps")
    fig.supxlabel("Dashed lines: +/-1.96/sqrt(n), an IID reference only; not simultaneous or heavy-tail-robust bands.", fontsize=9)
    save(fig, "04_autocorrelation.png")
    return paths
