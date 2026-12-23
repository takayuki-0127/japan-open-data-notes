"""3377 ぶれ3割の100個のうち先頭の点1個だけが同じ向きに進み続けるのと、5個が進み続けるのとで、残りの点が先頭の向きにそろう度合いは何倍違うのか？（群れの動き）

共通の場（場の種3369）を使う。場面の乱数は使わない。先頭の点は向きを合わせず、ぶれもせず、ずっと右へ進む。
"""
import csv, json, math
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, Wedge, Circle
from common import *

SRC = "出典：作成者が置いた架空の広場と点（乱数の種 3369）"
REMAKES = (336901, 336902, 336903, 336904, 336905)
_done = {}


def R(noise, close=0.0, **kw):
    """1つの置き方の、回ごとの値（同じ置き方は1度だけ計算する）"""
    key = json.dumps([noise, close, sorted(kw.items())])
    if key not in _done:
        o = flock(noise, mates=True, close=close, **kw); f = o["order"]
        blocks = lambda v: np.stack([v[:, i:i + 50].mean(1) for i in range(0, v.shape[1], 50)], 1)
        _done[key] = {"order": tail(f), "lead": tail(o["lead"]), "mates": tail(o["mates"]), "close": tail(o["close"]),
                      "block": blocks(f), "block_lead": blocks(o["lead"])}
    return _done[key]


def write(path, rows):
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, lineterminator="\n"); w.writerow(rows[0].keys())
        for r in rows:
            w.writerow([f"{v:.6f}" if isinstance(v, float) else v for v in r.values()])


def checked():
    got = rounded(field_check())
    return {"field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}}


def dump(out, name):
    with open(RES / name, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)


def M(a, k="order"): return list(mean_band(a[k]))


def D(a, b, k="order"):
    """同じ回どうしの差 a−b の平均と幅（回の数が違うときは、頭からそろう回だけ）"""
    n = min(len(a[k]), len(b[k])); return list(mean_band(a[k][:n] - b[k][:n]))


def Q(a, b, k="order"):
    """平均どうしの比 a÷b と幅"""
    n = min(len(a[k]), len(b[k])); return list(boot_band(lambda x, y: x / y, a[k][:n], b[k][:n]))


def drop(new, old, k="order"):
    """old から new へ何%下がるかと幅"""
    v, lo, hi = Q(new, old, k); return [100 * (1 - v), 100 * (1 - hi), 100 * (1 - lo)]


def span(v): return [float(min(v)), float(max(v))]


def t(v, nd=4): return f"{round_half_up(v, nd):.{nd}f}".rstrip("0").rstrip(".") if nd > 2 else f"{round_half_up(v, nd):.{nd}f}"


def whisk(ax, x, b): ax.vlines(x, b[1], b[2], color=INK, lw=1.3, zorder=5)


def arrows(ax, end, colors, side=SIDE, n=POINTS):
    """広場の見本：点の場所と向きの矢"""
    x, y, h = (np.asarray(v[:n], float) for v in end)
    ax.quiver(x, y, np.cos(h), np.sin(h), color=colors, angles="xy", scale_units="xy", scale=2.3, width=0.006, pivot="mid", zorder=3)
    ax.set_xlim(0, side); ax.set_ylim(0, side); ax.set_aspect("equal"); ax.set_xticks([]); ax.set_yticks([])
    for s in ax.spines.values(): s.set_visible(True); s.set_color(INK); s.set_linewidth(0.8)


def one(noise, runs, **kw):
    a, b = (R(noise, leaders=m, runs=runs, **kw) for m in (1, 5))
    return {"noise": noise, "runs": runs, "lead_1": M(a, "lead"), "lead_5": M(b, "lead"), "times": Q(b, a, "lead"), "difference": D(b, a, "lead"),
            "order_1": M(a), "order_5": M(b), "over_half_pct_1": float(100 * (a["lead"] > .5).mean()), "over_half_pct_5": float(100 * (b["lead"] > .5).mean()),
            "below_zero_pct_1": float(100 * (a["lead"] < 0).mean()), "below_zero_pct_5": float(100 * (b["lead"] < 0).mean()),
            "run_sd_1": float(a["lead"].std(ddof=1)), "run_sd_5": float(b["lead"].std(ddof=1))}


def main():
    out = checked()
    out["main"] = main_ = one(.3, 200); none = R(.3)
    p, q = (R(.3, leaders=m, runs=200) for m in (1, 5)); out["lead_1_higher_runs"] = int((p["lead"] > q["lead"]).sum())
    out["inside_301_600"] = {f"gain_{m}": list(mean_band(v["block_lead"][:, 9:12].mean(1) - v["block_lead"][:, 6:9].mean(1))) for m, v in ((1, p), (5, q))}   # 主な200回の、451〜600刻み目−301〜450刻み目
    out["no_leader"] = {"lead": M(none, "lead"), "order": M(none), "runs": RUNS}
    out["ceiling"] = {str(q): ceiling(q) for q in (.1, .3, .4, .5)}
    out["by_leaders"] = {str(m): M(R(.3, leaders=m, runs=50), "lead") for m in (2, 10)}
    out["by_noise"] = [one(q, 50) for q in (.1, .4, .5)]
    out["points_50"] = one(.3, 50, n=50)
    out["steps_1200"] = one(.3, 50, steps=1200)
    a, b = (R(.3, leaders=m, runs=50, steps=1200)["block_lead"] for m in (1, 5))   # 同じ50回の、301〜600刻み目
    a6, b6 = a[:, 6:12].mean(1), b[:, 6:12].mean(1)
    out["steps_1200_at_301_600"] = {"lead_1": list(mean_band(a6)), "lead_5": list(mean_band(b6)), "times": list(boot_band(lambda x, y: x / y, b6, a6)),
                                    "gain_1": list(mean_band(a[:, 18:].mean(1) - a6)), "gain_5": list(mean_band(b[:, 18:].mean(1) - b6))}
    rows = []
    for sd in REMAKES:
        p, q = (float(R(.3, leaders=m, runs=200, seed=sd)["lead"].mean()) for m in (1, 5)); rows.append({"seed": sd, "lead_1": p, "lead_5": q, "times": q / p})
    out["remake"] = {"rows": rows, "range": {k: span([r[k] for r in rows]) for k in ("lead_1", "lead_5", "times")}}
    dump(out, "a3377_main.json")
    sw = [("主な場（ぶれ3割・100個・600刻み）", main_)] + [(f"ぶれ{int(10 * r['noise'])}割", r) for r in out["by_noise"]] + [("50個", out["points_50"]), ("1200刻み", out["steps_1200"])]
    write(RES / "sweeps.csv", [{"setting": n, "runs": r["runs"], "lead_1": r["lead_1"][0], "lead_5": r["lead_5"][0], "times": r["times"][0], "times_low": r["times"][1], "times_high": r["times"][2],
                                "order_1": r["order_1"][0], "order_5": r["order_5"][0]} for n, r in sw])
    v1, v5 = (R(.3, leaders=m, runs=200)["lead"] for m in (1, 5))
    write(DATA / "lead_per_run.csv", [{"run": i + 1, "lead_1": float(p), "lead_5": float(q)} for i, (p, q) in enumerate(zip(v1, v5))])
    write(DATA / "lead_by_50_steps.csv", [{"from_step": 50 * i + 1, "to_step": 50 * i + 50, "lead_1": float(a[:, i].mean()), "lead_5": float(b[:, i].mean())} for i in range(a.shape[1])])

    # 図1：最後の刻みの見本（1回目）
    fig, axes = plt.subplots(1, 2, figsize=(9.6, 5.0))
    for ax, m in zip(axes, (1, 5)):
        end = flock(.3, leaders=m, runs=1, keep=True)["end"][0]
        arrows(ax, end, [GREEN if i < m else BLUE for i in range(POINTS)])
        ax.plot(end[0][:m], end[1][:m], "o", mfc="none", mec=GREEN, ms=20, mew=1.8, zorder=4); ax.set_title(f"先頭{m}個（右へ進み続ける）", fontsize=12)
    fig.legend(handles=[Line2D([], [], color=GREEN, lw=3, marker="o", mfc="none", ms=11, label="先頭の点"), Line2D([], [], color=BLUE, lw=3, label="残りの点")], loc="lower center", ncol=2, frameon=False, bbox_to_anchor=(.5, -0.01))
    fig.suptitle("600刻み目の広場（ぶれ3割・100個、1回目の回）", y=0.98); save(fig, "a3377_square.png", SRC, y=-0.03)

    # 図2：回ごとのそろう度合い
    fig, axes = plt.subplots(2, 1, figsize=(8.4, 5.6), sharex=True, sharey=True); bins = np.arange(-1, 1.0001, .05)
    for ax, v, m, k in ((axes[0], v1, 1, dict(facecolor="white", edgecolor=GREEN, lw=1.6)), (axes[1], v5, 5, dict(facecolor=GREEN, edgecolor="white", lw=.6))):
        ax.hist(v, bins=bins, label=f"先頭{m}個", **k); ax.axvline(v.mean(), color=INK, lw=1.4, label=f"200回の平均 {t(v.mean())}"); ax.axvline(0, color=INK, lw=1, ls=":")
        ax.set_ylabel("回の数（200回のうち）"); ax.legend(frameon=False, loc="upper left")
    axes[1].set_xlabel("先頭の向きにそろう度合い（1＝先頭と同じ、0＝どちらでもない、−1＝逆）"); axes[1].set_xlim(-1, 1)
    axes[0].set_title("先頭1個では、回ごとの差が大きい（ぶれ3割・100個）"); save(fig, "a3377_per_run.png", SRC)

    # 図3：ぶれと刻み
    fig, axes = plt.subplots(1, 2, figsize=(10.6, 4.5), sharey=True); ax = axes[0]
    rs = sorted([main_] + out["by_noise"], key=lambda r: r["noise"]); x = np.array([10 * r["noise"] for r in rs])
    ax.plot(x, [ceiling(r["noise"]) for r in rs], color=GRAY, ls="--", label="天井（式）")
    ax.plot(x, [r["lead_5"][0] for r in rs], "-o", color=GREEN, ms=8, label="先頭5個"); ax.plot(x, [r["lead_1"][0] for r in rs], "-o", color=GREEN, mfc="white", mew=1.8, ms=8, label="先頭1個")
    for xx, r in zip(x, rs):
        whisk(ax, xx, r["lead_1"]); whisk(ax, xx, r["lead_5"]); ax.text(xx, .035, f"{t(r['times'][0], 2)}倍", ha="center", fontsize=10)
    ax.set_xticks([1, 3, 4, 5]); ax.set_xticklabels(["1割", "3割", "4割", "5割"]); ax.set_xlim(.6, 5.4); ax.set_ylim(0, 1); ax.set_xlabel("向きのぶれ（下の数は、5個が1個の何倍か）"); ax.set_ylabel("先頭の向きにそろう度合い"); ax.set_title("ぶれが大きいと、差が開く")
    ax.legend(handles=ax.get_legend_handles_labels()[0] + [Line2D([], [], color=INK, lw=1.3, label="95%の幅")], frameon=False, fontsize=9, loc="upper right"); ax = axes[1]; x = 50 * np.arange(a.shape[1]) + 25
    ax.axvspan(300, 600, color=LIGHT, alpha=.35, lw=0, label="主な値で測る所（301〜600）")
    ax.plot(x, b.mean(0), "-o", color=GREEN, ms=4, label="先頭5個"); ax.plot(x, a.mean(0), "-o", color=GREEN, mfc="white", ms=5, label="先頭1個")
    ax.set_xlim(0, 1200); ax.set_xticks(range(0, 1201, 200)); ax.set_xlabel("刻み（50刻みごとの平均、50回）"); ax.set_title("先頭1個は、落ち着くまでが長い（ぶれ3割）"); ax.legend(frameon=False, fontsize=9, loc="lower right")
    save(fig, "a3377_noise_steps.png", SRC)


if __name__ == "__main__":
    main()
