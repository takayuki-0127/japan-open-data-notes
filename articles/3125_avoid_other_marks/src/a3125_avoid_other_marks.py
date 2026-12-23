"""3125 名前がほかの点の印にもかからない決まりを足すと、かたまって散らばる200個の点で、入る名前の割合は何ポイント下がるのか（地図の文字）

同じ点・同じ順で、名前どうしだけを避ける置き方と、ほかの点の印（正方形）も避ける置き方を比べる。
印の大きさ、点の数と散らばり方、置ける位置の数を変えた場合も数える。
"""
import json
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Patch, Rectangle
from matplotlib.lines import Line2D
from common import *


SRC = "出典：作成者が置いた架空の図（乱数の種 3117）。"
REMAKE = (311701, 311702, 311703, 311704, 311705)      # 場を作り直すときの種


def show(v, nd=1):
    """図の数字（四捨五入）"""
    return f"{round_half_up(v, nd):.{nd}f}"


def cnt(m):
    """図ごとの本数"""
    return m.sum(1).astype(float)


def band(v):
    """図ごとの値の［平均, 幅の下, 幅の上］"""
    return list(mean_band(v))


def rate(a, c):
    """a の平均が c の平均の何%か。［値, 幅の下, 幅の上］（幅は図を束にした引き直し）"""
    return list(boot_band(lambda p, q: 100 * p / q, a, c))


def swing(v):
    """1枚ごとの10%点と90%点"""
    return [float(q_inv(v, .1)), float(q_inv(v, .9))]


def flat(name, m):
    """［値, 下, 上］を csv の3列に広げる"""
    return {name: m[0], name + "_lo": m[1], name + "_hi": m[2]}


def write_csv(path, rows):
    ks = list(rows[0])
    with open(path, "w", encoding="utf-8") as h:
        h.write(",".join(ks) + "\n")
        for r in rows:
            h.write(",".join(f"{r[k]:.6f}" if isinstance(r[k], float) else str(r[k]) for k in ks) + "\n")


def check_field():
    """共通の場の確かめの値と照らす"""
    raw = field_check(); got = rounded(raw)
    return {"expected": FIELD_EXPECTED, "got": got, "got_raw": raw, "all_equal": got == FIELD_EXPECTED}


def field(kind, n, seed=FIELD_SEED):
    """点の場所と入れる順の値。初めの n 個を使う"""
    x, y = (make_even if kind == "even" else make_cluster)(seed)
    return x[:, :n], y[:, :n], make_rank(seed)[:, :n]


def err(rows, key):
    """棒や点に付ける幅の線（下と上の長さ）"""
    return np.array([[r[key] - r[key + "_lo"] for r in rows], [r[key + "_hi"] - r[key] for r in rows]])


def names(ax, bx, by, who, color, fill=True, hatch=None):
    """名前の四角を描く"""
    for a, c in zip(bx[who], by[who]):
        if fill:
            ax.add_patch(Rectangle((a, c), W, H, fc=color, ec="none", alpha=.3))
        ax.add_patch(Rectangle((a, c), W, H, fc="none", ec=color, lw=.8, hatch=hatch))


def frame(ax, size=SIZE):
    """図の枠"""
    ax.set_xlim(0, size); ax.set_ylim(0, size); ax.set_aspect("equal"); ax.set_xticks([]); ax.set_yticks([])
    for s in ax.spines.values():
        s.set_visible(True)


def save_json(out, name):
    with open(RES / name, "w", encoding="utf-8") as h:
        json.dump(out, h, ensure_ascii=False, indent=1)


MARK = 1.0                                   # 印の1辺（点を真ん中にした正方形）
KIND = {"even": "でたらめ", "cluster": "かたまる"}


def on_marks(x, y, bx, by, mark=MARK):
    """置いた名前が、ほかの点の印にかかっているか［図×点］"""
    h = np.zeros(x.shape, bool); m = mark / 2
    for j in range(x.shape[1]):
        a, c = x[:, j, None], y[:, j, None]
        t = (bx < a + m) & (a - m < bx + W) & (by < c + m) & (c - m < by + H); t[:, j] = False; h |= t
    return h


def compare(kind, n, mark=MARK, dirs=4, seed=FIELD_SEED):
    """決まりがないとき・足したときの入る割合と、その差"""
    x, y, k = field(kind, n, seed); a, c = share_in(place(x, y, k, dirs=dirs)), share_in(place(x, y, k, dirs=dirs, mark=mark)); d = a - c
    return {"kind": kind, "points": n, "places": dirs, "mark": mark, **flat("before", band(a)), **flat("after", band(c)), **flat("drop", band(d)),
            "drop_q10": swing(d)[0], "drop_q90": swing(d)[1], "maps_down": int((d > 1e-9).sum()), "maps_same": int((np.abs(d) <= 1e-9).sum()), "maps_up": int((d < -1e-9).sum())}


def main():
    out = {"field_check": check_field()}; x, y, k = field("cluster", 200)
    p, q = place(x, y, k), place(x, y, k, mark=MARK); bx, by = boxes(x, y, p); cx, cy = boxes(x, y, q)
    out["main"] = compare("cluster", 200)
    out["names_on_other_marks_pct"] = rate(cnt(on_marks(x, y, bx, by)), cnt(p >= 0)); out["names_on_other_marks_after"] = int(on_marks(x, y, cx, cy).sum())
    by_mark = [compare("cluster", 200, m) for m in (.01, .5, 1., 1.5, 2.)]
    by_points = [compare(t, n) for t, n in (("even", 100), ("even", 200), ("even", 300), ("cluster", 100), ("cluster", 200))]
    by_places = [compare("cluster", 200, dirs=d) for d in (1, 4, 8)]
    remake = [{"seed": s, **{t + str(n) + "_" + a: v for t, n in (("cluster", 200), ("even", 100)) for a, v in compare(t, n, seed=s).items() if a.startswith("drop")}} for s in REMAKE]
    out.update(by_mark=by_mark, by_points=by_points, by_places=by_places, remake=remake); save_json(out, "a3125_main.json")
    write_csv(RES / "by_mark.csv", by_mark); write_csv(RES / "by_points.csv", by_points); write_csv(RES / "by_places.csv", by_places); write_csv(RES / "remake.csv", remake)
    a, c = share_in(p), share_in(q); write_csv(DATA / "maps_cluster200.csv", [{"map": i + 1, "in_before": int(round(2 * a[i])), "in_after": int(round(2 * c[i]))} for i in range(RUNS)])

    # ---- 図1：1枚目の図 ----
    fig, axes = plt.subplots(1, 2, figsize=(11.2, 6))
    for ax, z, u, v, col, t in ((axes[0], p, bx, by, ORANGE, "名前どうしだけを避ける"), (axes[1], q, cx, cy, GREEN, "ほかの点の印も避ける")):
        g = z[0] >= 0; names(ax, u[0], v[0], g, col)
        for i in range(200):
            ax.add_patch(Rectangle((x[0, i] - .5, y[0, i] - .5), 1, 1, fc=INK if g[i] else GRAY, ec="none"))
        frame(ax); ax.set_title(f"{t}：200個のうち{int(g.sum())}本", fontsize=12)
    fig.legend(handles=[Patch(fc=ORANGE, alpha=.5, label="名前（名前どうしだけを避ける）"), Patch(fc=GREEN, alpha=.5, label="名前（印も避ける）"), Patch(fc=INK, label="名前が入った点の印"), Patch(fc=GRAY, label="名前が抜けた点の印")], loc="lower center", ncol=4, frameon=False, fontsize=9.5, bbox_to_anchor=(.5, .0))
    fig.tight_layout(rect=(0, .05, 1, 1)); save(fig, "a3125_example_map.png", SRC + "かたまって散らばる200個の1枚目。印は1辺1の正方形")

    # ---- 図2：印の大きさ ----
    fig, ax = plt.subplots(figsize=(8.6, 4.5)); X = [r["mark"] for r in by_mark]
    ax.axhline(out["main"]["before"], color=ORANGE, lw=1.9, label="名前どうしだけを避ける")
    ax.errorbar(X, [r["after"] for r in by_mark], yerr=err(by_mark, "after"), color=GREEN, marker="o", ms=6, lw=1.9, ecolor=INK, elinewidth=1, label="ほかの点の印も避ける")
    for r in by_mark:
        ax.text(r["mark"], r["after"] - 2.2, f"{show(r['after'])}%\n（−{show(r['drop'])}）", ha="center", va="top", fontsize=9.5)
    ax.text(2.12, out["main"]["before"] + 1, show(out["main"]["before"]) + "%", ha="right", fontsize=9.5)
    ax.set_xlim(-.15, 2.15); ax.set_ylim(0, 65); ax.set_xticks(X); ax.set_xticklabels(["0.01", "0.5", "1（主）", "1.5", "2"]); ax.set_xlabel("印の1辺（名前の高さは2）"); ax.set_ylabel("入る名前の割合（%）")
    ax.set_title("印が大きいほど、入る名前は減る（かたまる200個）", fontsize=12.5); ax.legend(frameon=False, fontsize=9.5, loc="lower left")
    save(fig, "a3125_by_mark.png", SRC + "500枚の平均。（　）は印を避けない置き方からの下がり（ポイント）")

    # ---- 図3：点の数と散らばり方 ----
    fig, ax = plt.subplots(figsize=(9, 4.7)); X = np.arange(5)
    ax.bar(X - .2, [r["before"] for r in by_points], width=.37, color=[BLUE] * 3 + [ORANGE] * 2, yerr=err(by_points, "before"), ecolor=INK, error_kw={"elinewidth": 1})
    ax.bar(X + .2, [r["after"] for r in by_points], width=.37, color=GREEN, yerr=err(by_points, "after"), ecolor=INK, error_kw={"elinewidth": 1})
    for i, r in enumerate(by_points):
        ax.text(i - .2, r["before_hi"] + 1, show(r["before"]), ha="center", fontsize=9.5); ax.text(i + .2, r["after_hi"] + 1, show(r["after"]), ha="center", fontsize=9.5)
    f = lambda r: "下がるとは言えない" if r["drop_lo"] <= 0 else f"{show(r['drop'])}ポイント下がる"
    ax.set_xticks(X); ax.set_xticklabels([f"{KIND[r['kind']]}{r['points']}個\n{f(r)}" for r in by_points], fontsize=9.5); ax.set_ylim(0, 116); ax.set_yticks(range(0, 101, 20)); ax.set_ylabel("入る名前の割合（%）")
    ax.set_title("でたらめに散らばる100個では、印を避けても下がるとは言えない", fontsize=12.5)
    ax.legend(handles=[Patch(color=BLUE, label="名前どうしだけ（でたらめ）"), Patch(color=ORANGE, label="名前どうしだけ（かたまる）"), Patch(color=GREEN, label="ほかの点の印も避ける")], frameon=False, fontsize=9.3, ncol=3, loc="upper center")
    save(fig, "a3125_by_points.png", SRC + "500枚の平均。印の1辺は1。細い線は平均の幅", y=-0.05)


if __name__ == "__main__":
    main()
