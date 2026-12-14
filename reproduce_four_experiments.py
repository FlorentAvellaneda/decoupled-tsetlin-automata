#!/usr/bin/env python3

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path
from statistics import NormalDist
from typing import Callable, Sequence

import matplotlib.pyplot as plt
import numpy as np


@dataclass(frozen=True)
class Estimate:
    x: float
    p: float
    lo: float
    hi: float


def wilson_interval(successes: int, total: int, confidence: float = 0.95) -> tuple[float, float]:
    """Wilson score interval for a binomial proportion."""
    if total <= 0:
        raise ValueError("total must be positive")
    z = NormalDist().inv_cdf(0.5 + confidence / 2.0)
    phat = successes / total
    denom = 1.0 + z * z / total
    center = (phat + z * z / (2.0 * total)) / denom
    half = z * np.sqrt(phat * (1.0 - phat) / total + z * z / (4.0 * total * total)) / denom
    return max(0.0, center - half), min(1.0, center + half)


def rule13(m: int) -> tuple[float, float, float, float]:
    """Equation (13), normalized so M=max(a+b,c+d)=1."""
    pi1 = 2.0 ** (-m)
    return pi1 / 2.0, 1.0 - pi1 / 2.0, 3.0 * pi1 / 2.0, 1.0 - 3.0 * pi1 / 2.0


def paper_horizon(m: int, N: int) -> int:
    """T=20N/mu with mu=pi1/2 for rule (13)."""
    mu = 2.0 ** (-(m + 1))
    return int(np.ceil(20.0 * N / mu))


def normalized_pcl_rule(p: float) -> tuple[float, float, float, float]:
    """Netted PCL rule, scaled to M=1 (scale does not change stationarity)."""
    kappa = 2.0 * p - 1.0
    raw = np.array([kappa, 1.0, kappa, kappa], dtype=float)
    M = max(raw[0] + raw[1], raw[2] + raw[3])
    return tuple((raw / M).tolist())


def draw_uniform_conjunction(
    rng: np.random.Generator, trials: int, n: int, m: int, noise: float = 0.0
) -> tuple[np.ndarray, np.ndarray]:
    X = rng.integers(0, 2, size=(trials, n), dtype=np.int8)
    y = np.all(X[:, :m] == 1, axis=1).astype(np.int8)
    if noise > 0.0:
        y ^= (rng.random(trials) < noise).astype(np.int8)
    return X, y


def draw_proxy(
    rng: np.random.Generator, trials: int, delta: float
) -> tuple[np.ndarray, np.ndarray]:
    # C*=x1 AND x2, n=6, x3=x1 XOR epsilon.
    X = rng.integers(0, 2, size=(trials, 6), dtype=np.int8)
    eps = (rng.random(trials) < delta).astype(np.int8)
    X[:, 2] = X[:, 0] ^ eps
    y = (X[:, 0] & X[:, 1]).astype(np.int8)
    return X, y


def draw_balanced_beta_class(
    rng: np.random.Generator,
    trials: int,
    required: int,
    irrelevant: int,
    beta: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Distribution used for Figure 1(d).

    Y is balanced. Required literals are all 1 for Y=1. For Y=0 they are
    Bernoulli(beta), conditioned on not all being 1. Irrelevant features are
    independent Bernoulli(1/2).
    """
    y = rng.integers(0, 2, size=trials, dtype=np.int8)
    req = np.ones((trials, required), dtype=np.int8)
    neg_rows = np.flatnonzero(y == 0)
    if neg_rows.size:
        block = (rng.random((neg_rows.size, required)) < beta).astype(np.int8)
        all_one = np.all(block == 1, axis=1)
        # Exact rejection sampling for the conditioning event.
        while np.any(all_one):
            block[all_one] = (rng.random((int(all_one.sum()), required)) < beta).astype(np.int8)
            all_one = np.all(block == 1, axis=1)
        req[neg_rows] = block
    irr = rng.integers(0, 2, size=(trials, irrelevant), dtype=np.int8)
    return np.concatenate([req, irr], axis=1), y


def simulate_terminal_recovery(
    rng: np.random.Generator,
    trials: int,
    n: int,
    target_positive: Sequence[int],
    rates: tuple[float, float, float, float],
    N: int,
    T: int,
    sampler: Callable[[np.random.Generator, int], tuple[np.ndarray, np.ndarray]],
) -> int:
    """Return number of trials with exact displayed-literal-set recovery at T.

    Each automaton starts independently and uniformly in one of the two central
    states N and N+1. This avoids coupling every automaton in a trial through the
    same initial state and implements an unbiased "two central states" start.
    """
    if T < 1:
        raise ValueError("T must be >= 1")
    a, b, c, d = rates
    rates_arr = np.array([a, b, c, d], dtype=float)
    if np.any(rates_arr < 0.0) or np.any(rates_arr > 1.0):
        raise ValueError(f"invalid rates {rates}: each must lie in [0,1]")

    # Literals are ordered x1..xn, not-x1..not-xn.
    state_dtype = np.int16 if 2 * N < 32767 else np.int32
    states = (N + rng.integers(0, 2, size=(trials, 2 * n), dtype=np.int8)).astype(state_dtype)

    for _ in range(T):
        X, y = sampler(rng, trials)
        L = np.concatenate([X, 1 - X], axis=1)
        Y = y[:, None]
        upward_prob = np.where(L == 0, np.where(Y == 0, a, 0.0), np.where(Y == 1, d, 0.0))
        downward_prob = np.where(L == 0, np.where(Y == 1, b, 0.0), np.where(Y == 0, c, 0.0))
        r = rng.random(states.shape)
        states += (r < upward_prob).astype(states.dtype)
        states -= ((r >= upward_prob) & (r < upward_prob + downward_prob)).astype(states.dtype)
        np.clip(states, 1, 2 * N, out=states)

    wanted = np.zeros(2 * n, dtype=bool)
    wanted[np.asarray(target_positive, dtype=int)] = True
    recovered = np.all((states > N) == wanted[None, :], axis=1)
    return int(recovered.sum())


def estimate_grid(
    xs: Sequence[float],
    trials: int,
    run_one: Callable[[float], int],
) -> list[Estimate]:
    out: list[Estimate] = []
    for x in xs:
        successes = run_one(float(x))
        lo, hi = wilson_interval(successes, trials)
        out.append(Estimate(float(x), successes / trials, lo, hi))
        print(f"  x={x:.5g}: {successes}/{trials} = {successes/trials:.3f}")
    return out


def plot_estimates(ax: plt.Axes, estimates: Sequence[Estimate], label: str | None = None, marker: str = "o") -> None:
    x = np.array([e.x for e in estimates])
    p = np.array([e.p for e in estimates])
    lo = np.array([e.lo for e in estimates])
    hi = np.array([e.hi for e in estimates])
    ax.errorbar(x, p, yerr=np.vstack([p - lo, hi - p]), marker=marker, capsize=2.5, lw=1.4, label=label)
    ax.set_ylim(-0.04, 1.04)
    ax.set_ylabel("Exact recovery probability")
    ax.grid(alpha=0.25)


def figure_a(rng, trials, N, max_steps, points):
    xs = np.linspace(0.0, 0.5, points)
    rates = rule13(2)
    T = min(paper_horizon(2, N), max_steps)
    print(f"Figure 1(a): N={N}, T={T}, trials={trials}")
    est = estimate_grid(xs, trials, lambda delta: simulate_terminal_recovery(
        rng, trials, 6, [0, 1], rates, N, T,
        lambda rr, q: draw_proxy(rr, q, delta)))
    return est


def figure_b(rng, trials, N, max_steps, points):
    xs = np.linspace(0.0, 0.40, points)
    all_est = {}
    print("Figure 1(b)")
    for m, marker in zip((4, 6, 8), ("o", "s", "^")):
        n = m + 2
        rates = rule13(m)
        T = min(paper_horizon(m, N), max_steps)
        print(f" m={m}: N={N}, T={T}, trials={trials}")
        est = estimate_grid(xs, trials, lambda eta, m=m, n=n, rates=rates, T=T: simulate_terminal_recovery(
            rng, trials, n, range(m), rates, N, T,
            lambda rr, q: draw_uniform_conjunction(rr, q, n, m, eta)))
        all_est[(m, marker)] = est
    return all_est


def figure_c(rng, trials, N, max_steps, points):
    m, n = 6, 8
    # Avoid the singular endpoints p=1/2 and p=1, where the signed margin is zero.
    # Include the analytically predicted optimum exactly, regardless of grid size.
    ps = np.unique(np.concatenate([np.linspace(0.51, 0.99, points), [0.60]]))
    pi1 = 2.0 ** (-m)

    def run_pcl(p: float) -> int:
        kappa = 2.0 * p - 1.0
        # Manuscript: raw margin pi1*min(2*kappa,(1-kappa)/2).
        # Normalization M=1 divides all rates, and therefore the drift, by 1+kappa.
        mu = pi1 * min(2.0 * kappa, (1.0 - kappa) / 2.0) / (1.0 + kappa)
        T = min(int(np.ceil(20.0 * N / mu)), max_steps)
        print(f"    p={p:.5g}: mu={mu:.6g}, T={T}")
        return simulate_terminal_recovery(
            rng, trials, n, range(m), normalized_pcl_rule(p), N, T,
            lambda rr, q: draw_uniform_conjunction(rr, q, n, m))

    print(f"Figure 1(c): N={N}, trials={trials}; parameter-specific T=20N/mu(p)")
    pcl = estimate_grid(ps, trials, run_pcl)
    baseline_rates = rule13(m)
    baseline_success = simulate_terminal_recovery(
        rng, trials, n, range(m), baseline_rates, N,
        min(paper_horizon(m, N), max_steps),
        lambda rr, q: draw_uniform_conjunction(rr, q, n, m))
    baseline = baseline_success / trials
    print(f" rule (13) baseline: {baseline_success}/{trials} = {baseline:.3f}")
    return pcl, baseline


def figure_d(rng, trials, N, max_steps, points):
    beta = 0.3
    ratios = np.linspace(0.7, 7.0, points)
    # At optimum, V=(1-beta)/4 and T=20N/V.
    T = min(int(np.ceil(20.0 * N / ((1.0 - beta) / 4.0))), max_steps)
    print(f"Figure 1(d): N={N}, T={T}, trials={trials}")
    def run(ratio: float) -> int:
        a = 1.0 / (1.0 + ratio)
        b = ratio / (1.0 + ratio)
        rates = (a, b, b, a)  # a=d, b=c, a+b=1
        return simulate_terminal_recovery(
            rng, trials, 100, range(50), rates, N, T,
            lambda rr, q: draw_balanced_beta_class(rr, q, 50, 50, beta))
    return estimate_grid(ratios, trials, run)


def render(results, outdir: Path) -> None:
    """Render a compact 1x4 panel optimized for a two-column paper width."""
    est_a, est_b, (est_c, baseline_c), est_d = results
    outdir.mkdir(parents=True, exist_ok=True)

    FIG_WIDTH = 15.8
    FIG_HEIGHT = 3.65
    TITLE_SIZE = 10
    LABEL_SIZE = 9
    TICK_SIZE = 8
    LEGEND_SIZE = 7.2

    with plt.rc_context({
        "font.size": TICK_SIZE,
        "axes.titlesize": TITLE_SIZE,
        "axes.labelsize": LABEL_SIZE,
        "xtick.labelsize": TICK_SIZE,
        "ytick.labelsize": TICK_SIZE,
        "legend.fontsize": LEGEND_SIZE,
        "lines.linewidth": 1.35,
        "lines.markersize": 4.5,
        "errorbar.capsize": 2.0,
        "axes.titlepad": 5.0,
        "axes.labelpad": 3.0,
    }):
        fig, axes = plt.subplots(
            1, 4,
            figsize=(FIG_WIDTH, FIG_HEIGHT),
            sharey=True,
            constrained_layout=True,
            gridspec_kw={"wspace": 0.04},
        )

        # (a) Proxy feature
        plot_estimates(axes[0], est_a)
        axes[0].axvline(0.25, ls="--", color="black", label=r"$\delta^*=1/4$")
        axes[0].set(xlabel=r"Proxy strength $\delta$", title="(a) Proxy")
        axes[0].legend(loc="upper left", frameon=False, handlelength=1.8)

        # (b) Label noise
        for (m, marker), est in est_b.items():
            plot_estimates(axes[1], est, label=f"m={m}", marker=marker)
            axes[1].axvline(2.0 ** (-(m + 1)), ls=":", lw=1.0, alpha=0.55)
        axes[1].axvline(0.25, ls="--", color="black", label=r"$\eta_{crit}=1/4$")
        axes[1].set(xlabel=r"Label noise $\eta$", title="(b) Noise")
        axes[1].legend(
            loc="upper right", frameon=False, ncol=2,
            columnspacing=0.8, handlelength=1.6, borderaxespad=0.3,
        )

        # (c) PCL comparison
        plot_estimates(axes[2], est_c, label="PCL")
        axes[2].axvline(0.6, ls="--", color="black", label=r"$p^*=0.6$")
        axes[2].axhline(baseline_c, ls="-.", color="tab:red", label="Rule (13)")
        axes[2].set(xlabel="PCL parameter p", title="(c) PCL")
        axes[2].legend(loc="center right", frameon=False, handlelength=1.8)

        # (d) Symmetric design: linear scale, ordinary decimal tick labels.
        plot_estimates(axes[3], est_d)
        axes[3].set_xscale("linear")
        axes[3].set_xlim(0.65, 7.05)
        axes[3].set_xticks([1, 2, 3, 4, 5, 6, 7])
        axes[3].axvspan(1.0, 17.0 / 3.0, color="0.5", alpha=0.08, label="ID window")
        axes[3].axvline(1.0, ls=":", lw=1.0, color="gray")
        axes[3].axvline(17.0 / 3.0, ls=":", lw=1.0, color="gray")
        axes[3].axvline(2.08, ls="--", color="black", label=r"Opt. $b/a=2.08$")
        axes[3].set(xlabel="Rate ratio b/a", title="(d) Design")
        axes[3].legend(loc="upper right", frameon=False, handlelength=1.7)

        # Common formatting. Only the first panel carries the y-axis label.
        axes[0].set_ylabel("Exact recovery probability")
        for i, ax in enumerate(axes):
            ax.set_ylim(-0.035, 1.035)
            ax.set_yticks(np.linspace(0, 1, 6))
            ax.grid(True, alpha=0.20, linewidth=0.6)
            ax.tick_params(direction="out", length=3, width=0.8)
            ax.margins(x=0.025)
            if i > 0:
                ax.set_ylabel("")
                ax.tick_params(labelleft=False)

        combined = outdir / "figure_1_horizontal.png"
        fig.savefig(combined, dpi=300, bbox_inches="tight", pad_inches=0.03)
        fig.savefig(outdir / "figure_1_horizontal.pdf", bbox_inches="tight", pad_inches=0.03)

        # Export each panel separately from the same layout.
        fig.canvas.draw()
        names = [
            "figure_1a_proxy_features.png",
            "figure_1b_label_noise.png",
            "figure_1c_pcl_comparison.png",
            "figure_1d_optimal_design.png",
        ]
        renderer = fig.canvas.get_renderer()
        for ax, name in zip(axes, names):
            extent = ax.get_tightbbox(renderer).transformed(fig.dpi_scale_trans.inverted())
            fig.savefig(outdir / name, dpi=300, bbox_inches=extent.expanded(1.04, 1.08), pad_inches=0.02)

        plt.close(fig)
    print(f"Figures written to: {outdir.resolve()}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--mode", choices=("paper", "diagnostic"), default="paper",
                        help="paper generates experimental curves; diagnostic only tests the code")
    parser.add_argument("--trials", type=int, default=None)
    parser.add_argument("--N", type=int, default=None, help="automaton half-memory")
    parser.add_argument("--points", type=int, default=None, help="grid points per curve")
    parser.add_argument("--max-steps", type=int, default=None,
                        help="cap on T; paper mode has no cap unless supplied")
    parser.add_argument("--seed", type=int, default=20260728)
    parser.add_argument("--output-dir", type=Path, default=Path("figures"))
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.mode == "paper":
        trials = args.trials or 100
        N = args.N or 100
        points = args.points or 17
        max_steps = args.max_steps if args.max_steps is not None else 10**18
    else:
        # Diagnostic mode deliberately does not render scientific figures.
        trials = args.trials or 8
        N = args.N or 10
        points = args.points or 5
        max_steps = args.max_steps or 5_000
        print("DIAGNOSTIC MODE: these settings cannot reproduce Figure 1.")

    if trials < 1 or N < 1 or points < 3 or max_steps < 1:
        raise SystemExit("trials, N, max-steps must be positive and points >= 3")
    print(f"CONFIGURATION: mode={args.mode}, trials={trials}, N={N}, points={points}, max_steps={max_steps}")
    if args.mode == "paper" and (trials < 50 or N < 50):
        print("WARNING: fewer than 50 trials or N<50 gives visibly coarse/non-paper curves.")
    if max_steps < 10**18:
        print("WARNING: --max-steps caps T. If the cap binds, curves measure finite-budget behavior, not the paper protocol.")

    children = np.random.SeedSequence(args.seed).spawn(4)
    rngs = [np.random.default_rng(s) for s in children]
    results = (
        figure_a(rngs[0], trials, N, max_steps, points),
        figure_b(rngs[1], trials, N, max_steps, points),
        figure_c(rngs[2], trials, N, max_steps, points),
        figure_d(rngs[3], trials, N, max_steps, points),
    )
    render(results, args.output_dir)


if __name__ == "__main__":
    main()
