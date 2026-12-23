"""3379 ぶれ4割の群れに、0.2より近い仲間からはなれる決まりを足すと、0.2より近い組の数は何分の1になり、そろい具合は何%下がるのか？（群れの動き）

共通の場（場の種3369）を使う。場面の乱数は使わない。0.2より近い仲間がいる点は、向きを合わせずに、その仲間からはなれる向きへ向く。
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

RANDOM_PAIRS = 100 * 99 / 2 * math.pi * .04 / 49        # でたらめな置き方の、0.2より近い組の数（式）


def one(name, noise, runs, apart=.2, **kw):
    a, b = R(noise, close=.2, runs=runs, **kw), R(noise, close=.2, runs=runs, apart=apart, **kw)
    return {"setting": name, "runs": runs, "pairs_without": M(a, "close"), "pairs_with": M(b, "close"), "one_nth": Q(a, b, "close"), "order_without": M(a), "order_with": M(b),
            "drop": drop(b, a), "minus": D(b, a), "mates": [M(a, "mates")[0], M(b, "mates")[0]], "higher_runs_pct": float(100 * (b["order"] > a["order"]).mean())}


def main():
    out = checked()
    out["main"] = m = one("主な場（ぶれ4割・100個・はなれる距離0.2）", .4, 100)
    out["random_pairs_formula"] = RANDOM_PAIRS
    out["pairs_vs_random"] = [m["pairs_without"][0] / RANDOM_PAIRS, m["pairs_with"][0] / RANDOM_PAIRS]
    out["by_noise"] = [one(f"ぶれ{int(round(10 * q))}割", q, 50) for q in (.1, .2, .3, .5)]
    out["by_apart"] = [one(f"はなれる距離{d}", .4, 50, apart=d) for d in (.1, .3)]
    out["by_points"] = [one("50個", .4, 50, n=50), one("200個", .4, 40, n=200)]
    rows = []
    for sd in REMAKES:
        a, b = (R(.4, close=.2, runs=100, seed=sd, **k) for k in ({}, {"apart": .2})); f = lambda z, k: float(z[k].mean())
        rows.append({"seed": sd, "pairs_without": f(a, "close"), "pairs_with": f(b, "close"), "one_nth": f(a, "close") / f(b, "close"), "order_without": f(a, "order"), "order_with": f(b, "order"), "drop": 100 * (1 - f(b, "order") / f(a, "order"))})
    out["remake"] = {"rows": rows, "range": {k: span([r[k] for r in rows]) for k in rows[0] if k != "seed"}}
    dump(out, "a3379_main.json")
    allr = [m] + out["by_noise"] + out["by_apart"] + out["by_points"]
    write(RES / "sweeps.csv", [{"setting": r["setting"], "runs": r["runs"], "pairs_without": r["pairs_without"][0], "pairs_with": r["pairs_with"][0], "one_nth": r["one_nth"][0], "one_nth_low": r["one_nth"][1], "one_nth_high": r["one_nth"][2],
                                "order_without": r["order_without"][0], "order_with": r["order_with"][0], "drop": r["drop"][0], "drop_low": r["drop"][1], "drop_high": r["drop"][2]} for r in allr])
    a, b = R(.4, close=.2, runs=100), R(.4, close=.2, runs=100, apart=.2)
    write(DATA / "pairs_and_order_per_run.csv", [{"run": i + 1, "pairs_without": float(p), "pairs_with": float(q), "order_without": float(r), "order_with": float(s)} for i, (p, q, r, s) in enumerate(zip(a["close"], b["close"], a["order"], b["order"]))])

    # 図1：最後の刻みの見本（1回目）
    fig, axes = plt.subplots(1, 2, figsize=(9.6, 5.0)); out1 = []
    for ax, d, col, ti in zip(axes, (0., .2), (BLUE, ORANGE), ("はなれる決まりなし", "0.2より近い仲間からはなれる")):
        o = flock(.4, runs=1, keep=True, apart=d); end = [np.asarray(v[:POINTS], float) for v in o["end"][0]]; arrows(ax, end, col); k = 0
        for i in range(POINTS):
            for j in range(i):
                g = [end[z][i] - end[z][j] for z in (0, 1)]; g = [v - SIDE * round(v / SIDE) for v in g]
                if math.hypot(*g) < .2:
                    k += 1; ax.plot((end[0][j] + g[0] / 2) % SIDE, (end[1][j] + g[1] / 2) % SIDE, "o", mfc="none", mec=INK, ms=13, mew=1.2, zorder=4)
        ax.set_title(f"{ti}\n0.2より近い組：{k}組", fontsize=12); out1.append(k)
    fig.legend(handles=[Line2D([], [], color=BLUE, lw=3, label="決まりなしの点"), Line2D([], [], color=ORANGE, lw=3, label="決まりありの点"), Line2D([], [], color=INK, marker="o", mfc="none", ms=10, lw=0, label="0.2より近い組")], loc="lower center", ncol=3, frameon=False, bbox_to_anchor=(.5, -0.02))
    fig.suptitle("600刻み目の広場（ぶれ4割・100個、1回目の回）", y=1.03); save(fig, "a3379_square.png", SRC, y=-0.04)
    out["example_pairs_at_step_600"] = out1; dump(out, "a3379_main.json")

    # 図2：組の数とそろい具合
    fig, axes = plt.subplots(1, 2, figsize=(9.6, 4.4))
    for ax, k, up in zip(axes, ("pairs", "order"), (.4, .012)):
        for x, w, col in ((0, "without", BLUE), (1, "with", ORANGE)):
            v = m[f"{k}_{w}"]; ax.bar(x, v[0], color=col, width=.55); whisk(ax, x, v); ax.text(x, v[2] + up, t(v[0]), ha="center", va="bottom", fontsize=11)
        ax.set_xticks([0, 1]); ax.set_xticklabels(["はなれる決まり\nなし", "0.2より近い仲間\nからはなれる"]); ax.set_xlim(-.5, 1.5)
    axes[0].axhline(RANDOM_PAIRS, color=GRAY, ls="--", label=f"でたらめな置き方（式）{t(RANDOM_PAIRS)}組"); axes[0].set_ylim(0, 25); axes[0].legend(frameon=False, fontsize=9, loc="upper right"); axes[0].set_ylabel("0.2より近い組の数（1刻みの平均）"); axes[0].set_title(f"近い組は{t(m['one_nth'][0], 2)}分の1")
    axes[1].axhline(ceiling(.4), color=GRAY, ls="--", label=f"天井（式）{t(ceiling(.4))}"); axes[1].set_ylim(0, 1); axes[1].legend(frameon=False, fontsize=9, loc="upper right"); axes[1].set_ylabel("そろい具合"); axes[1].set_title(f"そろい具合は{t(m['drop'][0], 2)}%下がる")
    fig.suptitle("ぶれ4割・100個・範囲1（100回の平均）", y=1.02); fig.tight_layout(); save(fig, "a3379_pairs_and_order.png", SRC)

    # 図3：ぶれごと
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.4)); rs = out["by_noise"][:3] + [m] + out["by_noise"][3:]; lab = ["1割", "2割", "3割", "4割", "5割"]
    ax = axes[0]
    for w, col, mk in (("without", BLUE, "o"), ("with", ORANGE, "s")): ax.plot(range(5), [r[f"pairs_{w}"][0] for r in rs], "-" + mk, color=col, ms=7, label="決まりなし" if w == "without" else "はなれる決まりあり")
    for x, r in enumerate(rs): ax.text(x, r["pairs_without"][0] + 1.6, f"{t(r['one_nth'][0], 1)}\n分の1", ha="center", va="bottom", fontsize=9)
    ax.axhline(RANDOM_PAIRS, color=GRAY, ls="--", label="でたらめな置き方（式）"); ax.set_ylim(0, 1.7 * max(r["pairs_without"][0] for r in rs)); ax.set_ylabel("0.2より近い組の数"); ax.set_title("近い組の減り"); ax.legend(frameon=False, fontsize=9, loc="upper right")
    ax = axes[1]
    for x, r in enumerate(rs): ax.bar(x, r["drop"][0], facecolor="white", edgecolor=INK, lw=1.4, width=.6); whisk(ax, x, r["drop"]); ax.text(x, max(r["drop"][2], 0) + .5, f"{t(r['drop'][0], 2)}%", ha="center", fontsize=9.5)
    ax.set_ylim(0, 28); ax.set_ylabel("そろい具合の下がり（%）"); ax.set_title("そろい具合の下がり"); ax.legend(handles=[Patch(facecolor="white", edgecolor=INK, label="決まりなしからの下がり"), Line2D([], [], color=INK, lw=1.3, label="95%の幅")], frameon=False, fontsize=9, loc="upper left")
    for ax in axes: ax.set_xticks(range(5)); ax.set_xticklabels(lab); ax.set_xlabel("向きのぶれ")
    fig.tight_layout(); save(fig, "a3379_by_noise.png", SRC)


if __name__ == "__main__":
    main()
