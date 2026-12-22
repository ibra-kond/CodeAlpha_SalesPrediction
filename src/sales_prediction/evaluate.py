"""Metrics, bootstrap intervals, regression diagnostics and report figures."""

from __future__ import annotations

from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
import statsmodels.api as sm
from matplotlib.figure import Figure
from scipy import stats
from statsmodels.stats.diagnostic import het_breuschpagan
from statsmodels.stats.outliers_influence import variance_inflation_factor

from .config import BUDGET_UNIT, CHANNELS, TARGET, UNIT

INK, MUTED, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
CHANNEL_COLOURS = dict(zip(CHANNELS, (BLUE, ORANGE, AQUA), strict=True))

STYLE = {
    "figure.facecolor": "white",
    "axes.facecolor": "white",
    "axes.edgecolor": AXIS,
    "axes.labelcolor": MUTED,
    "axes.titlecolor": INK,
    "axes.titlelocation": "left",
    "axes.titlesize": 12,
    "axes.titleweight": "bold",
    "axes.grid": True,
    "axes.axisbelow": True,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "grid.color": GRID,
    "grid.linewidth": 0.8,
    "xtick.color": MUTED,
    "ytick.color": MUTED,
    "text.color": INK,
    "legend.frameon": False,
    "font.size": 10,
}
DOTS = {"s": 42, "edgecolors": "white", "linewidths": 0.8}
DASHED = {"color": MUTED, "lw": 1.5, "ls": (0, (6, 4))}


def regression_metrics(y_true, y_pred) -> dict[str, float]:
    """MAE (main), RMSE, R2 and the median relative error."""
    y_true, y_pred = np.asarray(y_true, float), np.asarray(y_pred, float)
    error = y_pred - y_true
    total = float(((y_true - y_true.mean()) ** 2).sum())
    return {
        "mae": float(np.abs(error).mean()),
        "rmse": float(np.sqrt((error**2).mean())),
        "r2": float(1 - (error**2).sum() / total) if total > 0 else float("nan"),
        "median_ape": float(np.median(np.abs(error) / np.maximum(y_true, 1e-9))),
    }


def bootstrap_ci(y_true, y_pred, n: int, seed: int, level: float = 0.95) -> dict[str, list[float]]:
    """Percentile bootstrap of the test metrics (rows resampled with replacement)."""
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    rng = np.random.default_rng(seed)
    draws = []
    for _ in range(n):
        idx = rng.integers(0, len(y_true), len(y_true))
        draws.append(regression_metrics(y_true[idx], y_pred[idx]))
    tail = (1 - level) / 2
    table = pd.DataFrame(draws)
    return {c: [float(q) for q in table[c].quantile([tail, 1 - tail])] for c in table}


def vif(design: pd.DataFrame) -> dict[str, float]:
    """Variance inflation factor of each column; above 5 to 10, coefficients are unstable."""
    X = sm.add_constant(design).to_numpy()
    return {c: float(variance_inflation_factor(X, i + 1)) for i, c in enumerate(design)}


def ols_diagnostics(design: pd.DataFrame, y) -> dict:
    """Least squares with 95 % confidence intervals (HC3, valid with unequal variance)."""
    fit = sm.OLS(np.asarray(y, float), sm.add_constant(design)).fit(cov_type="HC3")
    intervals = fit.conf_int()
    residuals = fit.resid
    standardised = residuals / residuals.std(ddof=0)
    return {
        "coefficients": {
            name: {
                "value": float(fit.params[name]),
                "low": float(intervals.loc[name, 0]),
                "high": float(intervals.loc[name, 1]),
                "p_value": float(fit.pvalues[name]),
            }
            for name in fit.params.index
        },
        "r2": float(fit.rsquared),
        "vif": vif(design),
        "breusch_pagan_p": float(het_breuschpagan(residuals, fit.model.exog)[1]),
        "jarque_bera_p": float(stats.jarque_bera(residuals).pvalue),
        "largest_standardised_residual": float(np.abs(standardised).max()),
    }


def _axes(title: str, xlabel: str, ylabel: str, size=(7, 4.4)):
    with matplotlib.rc_context(STYLE):
        fig = Figure(figsize=size, layout="constrained")
        ax = fig.subplots()
        ax.set(xlabel=xlabel, ylabel=ylabel)
        ax.set_title(title)
        ax.tick_params(length=0)
    return fig, ax


def fig_target(frame: pd.DataFrame) -> Figure:
    fig, ax = _axes("Distribution of sales", f"Sales ({UNIT})", "Markets")
    ax.hist(frame[TARGET], bins=20, color=BLUE, edgecolor="white")
    return fig


def fig_channels(frame: pd.DataFrame) -> Figure:
    with matplotlib.rc_context(STYLE):
        fig = Figure(figsize=(11, 3.8), layout="constrained")
        axes = fig.subplots(1, 3, sharey=True)
        for ax, channel in zip(axes, CHANNELS, strict=True):
            ax.scatter(frame[channel], frame[TARGET], color=CHANNEL_COLOURS[channel], **DOTS)
            ax.set(xlabel=f"Budget ({BUDGET_UNIT})", title=channel)
        axes[0].set_ylabel(f"Sales ({UNIT})")
    return fig


def fig_correlation(frame: pd.DataFrame) -> Figure:
    corr = frame[[*CHANNELS, TARGET]].corr()
    with matplotlib.rc_context(STYLE | {"axes.grid": False}):
        fig = Figure(figsize=(5.2, 4.2), layout="constrained")
        ax = fig.subplots()
        ramp = matplotlib.colors.LinearSegmentedColormap.from_list(
            "diverging", ["#ec4647", "#efefef", "#257de0"]
        )
        ax.imshow(corr, cmap=ramp, vmin=-1, vmax=1)
        ax.set_xticks(range(len(corr)), corr.columns)
        ax.set_yticks(range(len(corr)), corr.columns)
        for (i, j), value in np.ndenumerate(corr.to_numpy()):
            colour = "white" if abs(value) > 0.7 else INK
            ax.text(j, i, f"{value:.2f}", ha="center", va="center", color=colour)
        ax.set_title("Linear correlation")
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0)
    return fig


def fig_residual_curve(frame: pd.DataFrame, residuals) -> Figure:
    """Residuals of the plain linear model against TV: a curve reveals a missing shape."""
    fig, ax = _axes(
        "Errors of the plain linear model along TV",
        f"TV budget ({BUDGET_UNIT})",
        f"Actual - predicted ({UNIT})",
    )
    ax.axhline(0, **DASHED)
    ax.scatter(frame["TV"], residuals, color=BLUE, **DOTS)
    return fig


def fig_interaction(frame: pd.DataFrame) -> Figure:
    fig, ax = _axes(
        "TV is associated with more sales when radio is high",
        f"TV budget ({BUDGET_UNIT})",
        f"Sales ({UNIT})",
    )
    median = frame["Radio"].median()
    groups = (
        (frame["Radio"] <= median, BLUE, "o", "Radio below median"),
        (frame["Radio"] > median, ORANGE, "s", "Radio above median"),
    )
    for mask, colour, marker, label in groups:
        part = frame[mask]
        ax.scatter(part["TV"], part[TARGET], color=colour, marker=marker, label=label, **DOTS)
        slope, intercept = np.polyfit(part["TV"], part[TARGET], 1)
        x = np.array([part["TV"].min(), part["TV"].max()])
        ax.plot(x, intercept + slope * x, color=colour, lw=2)
    with matplotlib.rc_context(STYLE):
        ax.legend(loc="upper left")
    return fig


def fig_model_comparison(cv: dict, selected: str) -> Figure:
    names = list(cv)[::-1]
    mean = [cv[n]["mae_mean"] for n in names]
    std = [cv[n]["mae_std"] for n in names]
    fig, ax = _axes(
        "Cross-validated error by model (mean, bar = 1 std)", f"MAE ({UNIT})", "", (7, 5.2)
    )
    ax.errorbar(mean, names, xerr=std, fmt="none", ecolor=AXIS, elinewidth=2)
    colours = [ORANGE if n == selected else BLUE for n in names]
    ax.scatter(mean, names, s=70, c=colours, edgecolors="white", zorder=3)
    for x, name in zip(mean, names, strict=True):
        suffix = "  selected" if name == selected else ""
        ax.annotate(
            f"{x:.2f}{suffix}",
            (x, name),
            xytext=(0, 8),
            textcoords="offset points",
            ha="center",
            color=INK,
        )
    ax.set_xlim(left=0)
    ax.margins(y=0.08)
    return fig


def fig_predictions(y_true, pred, low, high) -> Figure:
    fig, ax = _axes(
        "Test set: predicted against actual sales",
        f"Actual sales ({UNIT})",
        f"Predicted sales ({UNIT})",
    )
    ax.vlines(y_true, low, high, color=AXIS, lw=1.5)
    lims = [0, max(np.max(y_true), np.max(high)) * 1.05]
    ax.plot(lims, lims, **DASHED)
    ax.scatter(y_true, pred, color=BLUE, zorder=3, **DOTS)
    return fig


def fig_residuals(pred, residuals) -> Figure:
    """Residuals against fitted values, and their quantiles against a normal law."""
    with matplotlib.rc_context(STYLE):
        fig = Figure(figsize=(10, 4), layout="constrained")
        left, right = fig.subplots(1, 2)
        left.axhline(0, **DASHED)
        left.scatter(pred, residuals, color=BLUE, **DOTS)
        left.set(xlabel=f"Fitted sales ({UNIT})", ylabel=f"Residual ({UNIT})")
        left.set_title("Residuals against fitted values")
        theory, ordered = stats.probplot(residuals, fit=False)
        right.scatter(theory, ordered, color=BLUE, **DOTS)
        scale = np.std(residuals)
        right.plot(theory, np.mean(residuals) + scale * theory, **DASHED)
        right.set(xlabel="Normal quantiles", ylabel="Residual quantiles")
        right.set_title("Normality of residuals")
    return fig


def fig_importance(importance: dict[str, dict[str, float]]) -> Figure:
    items = sorted(importance.items(), key=lambda kv: kv[1]["mean"])
    fig, ax = _axes(
        "Permutation importance on held-out folds", f"MAE increase ({UNIT})", "", (7, 3)
    )
    bars = ax.barh([k for k, _ in items], [v["mean"] for _, v in items], height=0.5, color=BLUE)
    ax.bar_label(bars, fmt="%.2f", padding=4, color=INK)
    ax.grid(axis="y", visible=False)
    ax.margins(x=0.12)
    return fig


def fig_response(curves: pd.DataFrame) -> Figure:
    """Predicted sales when one budget varies and the others stay at their median."""
    with matplotlib.rc_context(STYLE):
        fig = Figure(figsize=(11, 3.8), layout="constrained")
        axes = fig.subplots(1, 3, sharey=True)
        for ax, channel in zip(axes, CHANNELS, strict=True):
            part = curves[curves["channel"] == channel]
            colour = CHANNEL_COLOURS[channel]
            ax.fill_between(
                part["budget"], part["low"], part["high"], color=colour, alpha=0.12, lw=0
            )
            ax.plot(part["budget"], part["sales"], color=colour, lw=2)
            ax.set(xlabel=f"Budget ({BUDGET_UNIT})", title=channel)
        axes[0].set_ylabel(f"Predicted sales ({UNIT})")
        axes[0].set_ylim(bottom=0)
    return fig


def save_figure(fig: Figure, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=130, metadata={"Software": None})
