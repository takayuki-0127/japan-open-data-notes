"""3378 後ろの90度が見えない決まりと後ろの180度が見えない決まりとで、ぶれ4割のそろい具合は、全部見えるときよりそれぞれ何%下がるのか？（群れの動き）

共通の場（場の種3369）を使う。場面の乱数は使わない。今の向きの真後ろを真ん中にして、決めた角度の中の仲間を見ない。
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


def one(name, noise, runs, **kw):
    a, b, c = (R(noise, runs=runs, blind=z, **kw) for z in (0, 90, 180))
    d, e = drop(b, a), drop(c, a)
    return {"setting": name, "runs": runs, "order_0": M(a), "order_90": M(b), "order_180": M(c), "drop_90": d, "drop_180": e, "drop_ratio": e[0] / d[0],
            "mates": [M(z, "mates")[0] for z in (a, b, c)], "minus_90": D(b, a), "minus_180": D(c, a),
            "higher_runs_pct_90": float(100 * (b["order"] > a["order"]).mean()), "higher_runs_pct_180": float(100 * (c["order"] > a["order"]).mean())}


def main():
    out = checked()
    out["main"] = m = one("主な場（ぶれ4割・100個・範囲1）", .4, 100)
    a, b, c, d = R(.4, runs=100, blind=0), R(.4, runs=100, blind=90), R(.4, runs=100, blind=180), R(.4, runs=50, blind=270)
    out["drop_ratio_band"] = list(boot_band(lambda x, y, z: (x - z) / (x - y), a["order"], b["order"], c["order"]))
    out["blind_270"] = {"order": M(d), "drop": drop(d, a), "mates": M(d, "mates"), "runs": 50}
    out["mates_drop_pct"] = [drop(b, a, "mates"), drop(c, a, "mates")]
    out["ceiling"] = {"0.4": ceiling(.4)}
    out["others"] = [one("ぶれ2割", .2, 50), one("ぶれ3割", .3, 50), one("ぶれ5割", .5, 50), one("50個", .4, 50, n=50), one("200個", .4, 40, n=200), one("範囲2", .4, 50, sight=2.)]
    rows = []
    for sd in REMAKES:
        p, q, r = (float(R(.4, runs=100, blind=z, seed=sd)["order"].mean()) for z in (0, 90, 180))
        rows.append({"seed": sd, "order_0": p, "order_90": q, "order_180": r, "drop_90": 100 * (1 - q / p), "drop_180": 100 * (1 - r / p), "drop_ratio": (p - r) / (p - q)})
    out["remake"] = {"rows": rows, "range": {k: span([r[k] for r in rows]) for k in rows[0] if k != "seed"}}
    dump(out, "a3378_main.json")
    allr = [m] + out["others"]
    write(RES / "sweeps.csv", [{"setting": r["setting"], "runs": r["runs"], **{f"order_{z}": r[f"order_{z}"][0] for z in (0, 90, 180)}, "drop_90": r["drop_90"][0], "drop_90_low": r["drop_90"][1], "drop_90_high": r["drop_90"][2],
                                "drop_180": r["drop_180"][0], "drop_180_low": r["drop_180"][1], "drop_180_high": r["drop_180"][2], "mates_0": r["mates"][0], "mates_90": r["mates"][1], "mates_180": r["mates"][2]} for r in allr])
    write(DATA / "order_per_run.csv", [{"run": i + 1, "all_seen": float(p), "blind_90": float(q), "blind_180": float(r)} for i, (p, q, r) in enumerate(zip(a["order"], b["order"], c["order"]))])

    # 図1：見える所の決まり
    fig, axes = plt.subplots(1, 3, figsize=(10.2, 3.9))
    for ax, z, col, ti in zip(axes, (0, 90, 180), (BLUE, ORANGE, ORANGE), ("全部見える", "後ろの90度が見えない", "後ろの180度が見えない")):
        ax.add_patch(Wedge((0, 0), 1, -180 + z / 2, 180 - z / 2, facecolor=col, alpha=.35, lw=0)); ax.add_patch(Circle((0, 0), 1, fill=False, ec=INK, lw=.9, ls="--"))
        ax.annotate("", (.62, 0), (0, 0), arrowprops=dict(arrowstyle="-|>", color=INK, lw=2)); ax.plot(0, 0, "o", color=INK, ms=7)
        ax.text(.36, .09, "今の向き", ha="center", fontsize=9)
        if z: ax.text(-.62, 0, "見えない", ha="center", va="center", fontsize=9.5)
        ax.set_xlim(-1.08, 1.08); ax.set_ylim(-1.08, 1.08); ax.set_aspect("equal"); ax.axis("off"); ax.set_title(ti, fontsize=12)
    fig.legend(handles=[Patch(facecolor="#bdbcb6", label="色の付いた所の仲間を見る"), Line2D([], [], color=INK, lw=.9, ls="--", label="見る範囲（距離1）")], loc="lower center", ncol=2, frameon=False, fontsize=10, bbox_to_anchor=(.5, -.06))
    save(fig, "a3378_seen_area.png", SRC, y=-0.08)

    # 図2：見えない角度とそろい具合・相手の数
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.4)); xs = range(4); lab = ["0度\n（全部見える）", "90度", "180度", "270度"]; cols = [BLUE] + [ORANGE] * 3
    for ax, k in zip(axes, ("order", "mates")):
        for x, z, col in zip(xs, (a, b, c, d), cols):
            v = M(z, k); ax.bar(x, v[0], color=col, width=.6); whisk(ax, x, v); ax.text(x, v[2] + (.012 if k == "order" else .15), t(v[0]), ha="center", va="bottom", fontsize=10)
        ax.set_xticks(list(xs)); ax.set_xticklabels(lab); ax.set_xlabel("後ろの見えない角度")
    axes[0].axhline(ceiling(.4), color=GRAY, ls="--", label=f"天井（式）{t(ceiling(.4))}"); axes[0].set_ylim(0, 1); axes[0].set_ylabel("そろい具合"); axes[0].set_title("そろい具合"); axes[0].legend(frameon=False, loc="upper right", fontsize=9)
    axes[1].set_ylim(0, 11); axes[1].set_ylabel("相手の数（自分は入れない）"); axes[1].set_title("見ている相手の数")
    fig.suptitle("ぶれ4割・100個・範囲1（270度だけ50回、ほかは100回）", y=1.02); fig.tight_layout(); save(fig, "a3378_by_angle.png", SRC)

    # 図3：置き方ごとの下がり
    fig, ax = plt.subplots(figsize=(8.8, 4.8)); order = [allr[i] for i in (1, 2, 0, 3, 4, 5, 6)]; names = ["ぶれ2割", "ぶれ3割", "ぶれ4割（主な場）", "ぶれ5割", "4割・50個", "4割・200個", "4割・範囲2"]
    for y, r in enumerate(order):
        p, q = r["drop_90"], r["drop_180"]; ax.hlines([y - .14, y + .14], [p[1], q[1]], [p[2], q[2]], color=INK, lw=1.3)
        ax.plot(p[0], y - .14, "o", color=ORANGE, mfc="white", mew=1.8, ms=8, zorder=6); ax.plot(q[0], y + .14, "s", color=ORANGE, ms=8, zorder=6)
        ax.text(max(p[2], p[0]) + .9, y - .14, f"{t(p[0], 2)}%", va="center", fontsize=9); ax.text(q[2] + .9, y + .14, f"{t(q[0], 2)}%", va="center", fontsize=9)
    ax.axvline(0, color=INK, lw=1, ls=":"); ax.set_yticks(range(7)); ax.set_yticklabels(names); ax.invert_yaxis(); ax.set_xlim(-1, 46); ax.set_xlabel("全部見えるときからの、そろい具合の下がり（%）")
    ax.legend(handles=[Line2D([], [], color=ORANGE, marker="o", mfc="white", mew=1.8, ms=8, lw=0, label="後ろの90度が見えない"), Line2D([], [], color=ORANGE, marker="s", ms=8, lw=0, label="後ろの180度が見えない"), Line2D([], [], color=INK, lw=1.3, label="95%の幅")], frameon=False, fontsize=9, loc="lower right")
    ax.set_title("範囲2や200個では、後ろが見えなくても下がりが小さい"); save(fig, "a3378_by_setting.png", SRC)


if __name__ == "__main__":
    main()
