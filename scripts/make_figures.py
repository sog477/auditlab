"""Figures for the report.  Reads only the JSON the experiment wrote.

    python -u scripts/make_figures.py

Every figure is derived from a file another script produced, so there is no
path by which a chart can show something the experiment did not measure.
"""

import json
import os
import sys
import warnings

warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
REPORTS = os.path.join(ROOT, "reports")
FIGS = os.path.join(REPORTS, "figures")

# A muted, print-safe palette.  Colour carries exactly one meaning per figure.
INK = "#1b1b1f"
MUTED = "#8a8a94"
GRID = "#e4e4e8"
ACCENT = "#2f6f8f"
WARN = "#b4472e"
GOOD = "#3f7d4e"


def _mpl():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({
        "figure.dpi": 160, "savefig.dpi": 160,
        "font.size": 9, "axes.edgecolor": GRID, "axes.labelcolor": INK,
        "axes.titlesize": 10, "axes.titleweight": "semibold",
        "axes.titlecolor": INK, "axes.facecolor": "white",
        "figure.facecolor": "white", "xtick.color": MUTED, "ytick.color": MUTED,
        "grid.color": GRID, "grid.linewidth": 0.6,
        "axes.spines.top": False, "axes.spines.right": False,
        "legend.frameon": False,
        # Without a CJK face the Chinese labels render as tofu boxes, which
        # silently turns a readable chart into an unreadable one.
        "font.sans-serif": ["Microsoft YaHei", "SimHei", "DejaVu Sans"],
        "font.family": "sans-serif",
        "axes.unicode_minus": False,
    })
    return plt


def fig_probe_quality(plt):
    """Recall vs false-positive rate for each probe.  The good corner is
    top-left: catches everything, accuses nothing."""
    path = os.path.join(REPORTS, "probe_quality.json")
    if not os.path.exists(path):
        return None
    q = json.load(open(path, encoding="utf-8"))
    fig, ax = plt.subplots(figsize=(5.4, 4.0))
    for name, v in q.items():
        x, y = v["fpr"], v["recall"]
        free = v["cost"] if "cost" in v else 0
        ax.scatter(x, y, s=70, color=ACCENT if y >= 0.3 else MUTED,
                   edgecolor="white", linewidth=0.8, zorder=3)
        ax.annotate(name, (x, y), textcoords="offset points", xytext=(6, 4),
                    fontsize=7.5, color=INK)
    ax.set_xlim(-0.03, 1.0)
    ax.set_ylim(-0.03, 1.05)
    ax.set_xlabel("对干净对照的误报率")
    ax.set_ylabel("对注入故障的命中率")
    ax.set_title("每个探针，对着动物园真值打分")
    ax.grid(True, axis="both", alpha=0.7)
    ax.axhline(0, color=GRID, lw=0.8)
    fig.tight_layout()
    out = os.path.join(FIGS, "probe_quality.png")
    fig.savefig(out)
    plt.close(fig)
    return out


def fig_evolution(plt):
    """Utility per generation, with the matched random-search control drawn as
    a band.  If the evolved line stays inside the band, the loop bought
    nothing."""
    path = os.path.join(REPORTS, "evolution.json")
    if not os.path.exists(path):
        return None
    ev = json.load(open(path, encoding="utf-8"))
    hist = ev.get("evolution", [])
    if not hist:
        return None
    gens = [h["generation"] for h in hist]
    best = [h["best_utility"] for h in hist]

    fig, ax = plt.subplots(figsize=(5.6, 3.6))
    rc = ev.get("random_control", {})
    if rc:
        ax.axhspan(rc["min"], rc["max"], color=MUTED, alpha=0.15, lw=0,
                   label=f"随机搜索的取值范围（n={rc['n_draw']}）")
        ax.axhline(rc["median"], color=MUTED, lw=1, ls="--",
                   label="随机搜索中位数")
    ax.plot(gens, best, color=ACCENT, lw=2, marker="o", ms=3.5,
            label="进化策略（每代精英）")
    for k, v in ev.get("arms", {}).items():
        ax.axhline(v["utility"], color=GOOD if k.startswith("E") else GRID,
                   lw=1.2 if k.startswith("E") else 0.9,
                   ls="-." if k.startswith("E") else ":",
                   label=k if k.startswith("E") else None)
    ax.set_xlabel("代数")
    ax.set_ylabel("J = 召回 − 0.5·误报 − 成本")
    ax.set_title("固定评估预算下的审计器进化")
    ax.grid(True, alpha=0.7)
    ax.legend(fontsize=7.5, loc="lower right")
    fig.tight_layout()
    out = os.path.join(FIGS, "evolution.png")
    fig.savefig(out)
    plt.close(fig)
    return out


def fig_arms(plt):
    """The zoo arms side by side: what each buys in recall for what it spends."""
    path = os.path.join(REPORTS, "evolution.json")
    if not os.path.exists(path):
        return None
    ev = json.load(open(path, encoding="utf-8"))
    arms = ev.get("arms", {})
    if not arms:
        return None
    names = list(arms)
    rec = [arms[k]["recall"] for k in names]
    fpr = [arms[k]["fpr"] for k in names]
    cost = [arms[k]["cost_per_case"] for k in names]

    fig, axes = plt.subplots(1, 3, figsize=(7.6, 2.9))
    for ax, vals, title, colour in zip(
            axes, (rec, fpr, cost),
            ("召回（越高越好）", "误报率（越低越好）",
             "每用例重建次数"),
            (ACCENT, WARN, MUTED)):
        y = np.arange(len(names))
        bars = ax.barh(y, vals, color=colour, height=0.62)
        ax.set_yticks(y)
        ax.set_yticklabels(names, fontsize=7.5)
        ax.invert_yaxis()
        ax.set_title(title, fontsize=8.5)
        ax.grid(True, axis="x", alpha=0.7)
        ax.set_axisbelow(True)
        for b, v in zip(bars, vals):
            ax.text(v, b.get_y() + b.get_height() / 2, f" {v:.2f}",
                    va="center", fontsize=7, color=INK)
    fig.suptitle("五个审计组，同一张证据表，同一个预算",
                 fontsize=10, fontweight="semibold", color=INK)
    fig.tight_layout()
    out = os.path.join(FIGS, "arms.png")
    fig.savefig(out)
    plt.close(fig)
    return out


def fig_research(plt):
    """Out-of-sample NAV of each arm's admitted book, against the benchmark."""
    path = os.path.join(REPORTS, "research.json")
    if not os.path.exists(path):
        return None
    r = json.load(open(path, encoding="utf-8"))
    fig, ax = plt.subplots(figsize=(6.6, 4.0))
    drew_bench = False

    # A_none == B_struct and C_handbuilt == E_evolved to the last digit: the
    # gates that differ in principle reject exactly the same candidates here.
    # Drawing them as separate lines would hide two of the four curves under
    # the other two, so identical arms are grouped into a single labelled line.
    groups: list[tuple[list[str], dict]] = []
    for k, v in r.get("arms", {}).items():
        a = v.get("account") or {}
        if a.get("empty") or not a.get("nav"):
            continue
        nav = np.asarray(a["nav"], float)
        nav = nav / nav[0]
        for names, g in groups:
            if np.allclose(g["nav"], nav, rtol=0, atol=1e-12):
                names.append(k)
                break
        else:
            groups.append(([k], {"nav": nav, "acc": a, "v": v}))

    role = {
        "A_none": ("#c8c8d0", "--", "不审计"),
        "B_struct": ("#c8c8d0", "--", "只查执行声明"),
        "C_handbuilt": (GOOD, "-", "手写审计"),
        "E_evolved": (GOOD, "-", "进化审计"),
    }
    for names, g in groups:
        head = names[0]
        colour, ls, plain = role.get(head, (MUTED, "-", ""))
        n_adm = g["v"]["n_admitted"]
        excess = g["acc"].get("excess_total", float("nan"))
        if len(names) > 1:
            label = f"{' = '.join(names)}  （{plain}）\n{n_adm} 个因子，OOS 超额 {excess:+.2f}"
        else:
            label = f"{head}  （{plain}）\n{n_adm} 个因子，OOS 超额 {excess:+.2f}"
        ax.plot(g["nav"], color=colour, ls=ls, lw=1.9,
                label=label, zorder=3)
        if not drew_bench and g["acc"].get("bench_nav"):
            b = np.asarray(g["acc"]["bench_nav"], float)
            ax.plot(b / b[0], color=INK, lw=1.3, ls=":",
                    label="同池等权基准", zorder=4)
            drew_bench = True

    ax.axhline(1.0, color=GRID, lw=0.8)
    ax.set_xlabel("验证段交易日（2026-01-05 起）")
    ax.set_ylabel("净值（起点 = 1，已扣全部成本）")
    ax.set_title("样本外：每一道审计门放进来的是什么")
    ax.grid(True, alpha=0.7)
    ax.legend(fontsize=7.5, loc="upper left")
    fig.tight_layout()
    out = os.path.join(FIGS, "research_nav.png")
    fig.savefig(out)
    plt.close(fig)
    return out


def fig_fault_matrix(plt):
    """Case x probe verdicts, drawn as a matrix.  The picture the whole project
    is about: which checks see which bugs."""
    path = os.path.join(REPORTS, "evidence.json")
    if not os.path.exists(path):
        return None
    m = json.load(open(path, encoding="utf-8"))
    cells = m["cells"]
    cases = list(cells)
    probes = list(next(iter(cells.values())))
    grid = np.array([[0.0 if cells[c][p]["passed"] else 1.0 for p in probes]
                     for c in cases])

    fig, ax = plt.subplots(figsize=(7.4, 4.6))
    ax.imshow(grid, cmap="Blues", vmin=0, vmax=1.25, aspect="auto")
    ax.set_xticks(range(len(probes)))
    ax.set_xticklabels(probes, rotation=55, ha="right", fontsize=7.5)
    ax.set_yticks(range(len(cases)))
    ax.set_yticklabels(cases, fontsize=7.5)
    for i in range(len(cases)):
        for j in range(len(probes)):
            if grid[i, j] > 0:
                ax.text(j, i, "×", ha="center", va="center",
                        color=WARN, fontsize=10, fontweight="bold")
    ax.set_title("故障动物园：× 表示探针开火（对照行上的 × 就是误报）")
    ax.set_xticks(np.arange(-.5, len(probes), 1), minor=True)
    ax.set_yticks(np.arange(-.5, len(cases), 1), minor=True)
    ax.grid(which="minor", color="white", lw=1.4)
    ax.tick_params(which="minor", length=0)
    fig.tight_layout()
    out = os.path.join(FIGS, "fault_matrix.png")
    fig.savefig(out)
    plt.close(fig)
    return out


def main() -> int:
    os.makedirs(FIGS, exist_ok=True)
    plt = _mpl()
    made = []
    for fn in (fig_fault_matrix, fig_probe_quality, fig_evolution, fig_arms,
               fig_research):
        try:
            out = fn(plt)
        except Exception as exc:
            print(f"  {fn.__name__}: {type(exc).__name__}: {exc}")
            continue
        if out:
            made.append(out)
            print(f"  wrote {os.path.relpath(out, ROOT)}")
    print(f"{len(made)} figures")
    return 0 if made else 1


if __name__ == "__main__":
    raise SystemExit(main())
