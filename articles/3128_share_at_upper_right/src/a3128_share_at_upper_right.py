"""3128 右上を先に試して、だめならほかの3か所を試す決まりで、入った名前のうち右上に置けたのは何%で、点が100個から300個に増えるとどう変わるのか（地図の文字）

入った名前を、置いた位置（右上・左上・右下・左下）で分けて数える。
入れる順の早い遅い、散らばり方、図の端・順・印の決まりを変えた場合も数える。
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


KIND = {"even": "でたらめ", "cluster": "かたまる"}
PLACES = ("右上", "左上", "右下", "左下")
KEYS = ("upper_right", "upper_left", "lower_right", "lower_left")


def one(kind, n, seed=FIELD_SEED, setting="主な決まり", **kw):
    """位置ごとの割合。割る数は入った名前。of_points は点の数で割った右上。返り値：1行と、図ごとの右上の割合、置いた位置、順の値"""
    x, y, k = field(kind, n, seed); p = place(x, y, k, **kw); m = cnt(p >= 0); v = 100 * cnt(p == 0) / m; row = {"setting": setting, "kind": kind, "points": n, **flat("names_in", band(m))}
    for j, key in enumerate(KEYS):
        row.update(flat(key, rate(cnt(p == j), m)))
    return {**row, **flat("of_points", band(100. * (p == 0).mean(1))), "q10": swing(v)[0], "q90": swing(v)[1]}, v, p, k


def main():
    out = {"field_check": check_field()}; rows, keep = [], {}
    for t, n in (("even", 50), ("even", 100), ("even", 200), ("even", 300), ("cluster", 100), ("cluster", 200), ("cluster", 300)):
        r, v, p, k = one(t, n); rows.append(r); keep[t, n] = (v, p, k)
    a, c = keep["even", 100][0], keep["even", 300][0]; out["diff_300_100"] = {"diff": band(c - a), "maps_down": int((c < a).sum()), "of_points": band(100. * ((keep["even", 300][1] == 0).mean(1) - (keep["even", 100][1] == 0).mean(1)))}
    out["maps_under_half"] = {str(n): int((keep["even", n][0] < 50).sum()) for n in (100, 200, 300)}
    first = []                                   # 入れる順の4等分ごと
    for n in (100, 300):
        _, p, k = keep["even", n]; o = np.argsort(np.argsort(k, 1), 1) * 4 // n
        first += [{"points": n, "quarter": j + 1, **flat("upper_right", rate(cnt((p == 0) & (o == j)), cnt((p >= 0) & (o == j)))), **flat("in_pct", band(100. * ((p >= 0) & (o == j)).sum(1) / (n // 4)))} for j in range(4)]
    others = [one("even", n, setting=s, **kw)[0] for s, kw in (("図の外へ出てよい", {"keep_in": False}), ("残りの少ない順", {"how": "fewest"}), ("ほかの点の印も避ける", {"mark": 1.})) for n in (100, 300)]
    remake = []
    for s in REMAKE:
        a, c = one("even", 100, s), one("even", 300, s); remake.append({"seed": s, **flat("n100", [a[0]["upper_right" + e] for e in ("", "_lo", "_hi")]), **flat("n300", [c[0]["upper_right" + e] for e in ("", "_lo", "_hi")]), **flat("diff", band(c[1] - a[1]))})
    out.update(by_points=rows, by_entry_order=first, other_rules=others, remake=remake); save_json(out, "a3128_main.json")
    write_csv(RES / "by_points.csv", rows); write_csv(RES / "by_entry_order.csv", first); write_csv(RES / "other_rules.csv", others); write_csv(RES / "remake.csv", remake)
    write_csv(DATA / "maps_even.csv", [{"map": i + 1, **{f"n{n}_{s}": int(z) for n in (100, 200, 300) for s, z in (("in", (keep["even", n][1][i] >= 0).sum()), ("upper_right", (keep["even", n][1][i] == 0).sum()))}} for i in range(RUNS)])

    # ---- 図1：1枚目の図 ----
    fig, axes = plt.subplots(1, 2, figsize=(11.6, 6.3))
    for ax, n in zip(axes, (100, 300)):
        x, y, _ = field("even", n); p = keep["even", n][1]; bx, by = boxes(x, y, p); g = p[0] >= 0; names(ax, bx[0], by[0], p[0] == 0, BLUE); names(ax, bx[0], by[0], p[0] > 0, BLUE, fill=False)
        ax.scatter(x[0], y[0], s=6, c=[INK if q else GRAY for q in g], zorder=3); frame(ax); ax.set_title(f"点{n}個：入った{int(g.sum())}本のうち右上{int((p[0] == 0).sum())}本", fontsize=12)
    fig.legend(handles=[Patch(fc="#bed6f3", ec=BLUE, label="右上に置いた名前"), Patch(fc="white", ec=BLUE, label="ほかの3か所に置いた名前"), Line2D([], [], color=INK, marker="o", ls="", ms=4, label="名前が入った点"), Line2D([], [], color=GRAY, marker="o", ls="", ms=4, label="名前が抜けた点")], loc="lower center", ncol=4, frameon=False, fontsize=9.8, bbox_to_anchor=(.5, .0))
    fig.tight_layout(rect=(0, .05, 1, 1)); save(fig, "a3128_example_map.png", SRC + "でたらめに散らばる点の1枚目")

    # ---- 図2：位置ごとの割合 ----
    fig, axes = plt.subplots(1, 3, figsize=(11.4, 4.3), sharey=True)
    for ax, n in zip(axes, (100, 200, 300)):
        r = next(r for r in rows if r["kind"] == "even" and r["points"] == n); v = [r[k] for k in KEYS]
        ax.bar(range(4), v, width=.62, color=BLUE, yerr=[[r[k] - r[k + "_lo"] for k in KEYS], [r[k + "_hi"] - r[k] for k in KEYS]], ecolor=INK, error_kw={"elinewidth": 1}, label="入った名前のうちの割合")
        for i, a in enumerate(v):
            ax.text(i, a + 1.5, show(a), ha="center", fontsize=10)
        ax.axhline(50, color=INK, lw=1, ls=":", label="半分"); ax.set_xticks(range(4)); ax.set_xticklabels(PLACES); ax.set_ylim(0, 84); ax.set_title(f"点{n}個（入った名前 平均{show(r['names_in'])}本）", fontsize=11.5)
    axes[0].set_ylabel("入った名前のうちの割合（%）"); axes[2].legend(frameon=False, fontsize=9.3, loc="upper right"); fig.tight_layout()
    save(fig, "a3128_by_place.png", SRC + "でたらめに散らばる点、500枚の平均どうしの割合。試す順は右上・左上・右下・左下")

    # ---- 図3：入れる順の4等分ごと ----
    fig, ax = plt.subplots(figsize=(8.6, 4.5))
    for n, ls, mk in ((100, "-", "o"), (300, "--", "s")):
        t = [r for r in first if r["points"] == n]; ax.errorbar(range(4), [r["upper_right"] for r in t], yerr=err(t, "upper_right"), color=BLUE, ls=ls, marker=mk, ms=6, lw=1.9, mfc=BLUE if n == 100 else "white", ecolor=INK, elinewidth=1, label=f"点{n}個")
        for i, r in enumerate(t):
            ax.text(i, r["upper_right"] + 2.5, show(r["upper_right"]), ha="center", va="bottom", fontsize=9.8)
    ax.axhline(50, color=INK, lw=1, ls=":", label="半分"); ax.set_xticks(range(4)); ax.set_xticklabels(["初めの4分の1", "2番目", "3番目", "終わりの4分の1"]); ax.set_xlim(-.4, 3.4); ax.set_ylim(0, 100); ax.set_xlabel("名前を入れる順"); ax.set_ylabel("入った名前のうち右上の割合（%）")
    ax.set_title("あとから入れた名前ほど、右上に置けた割合が低い", fontsize=12.5); ax.legend(frameon=False, fontsize=9.5, loc="lower left")
    save(fig, "a3128_by_entry_order.png", SRC + "でたらめに散らばる点、500枚の平均どうしの割合", y=-0.05)


if __name__ == "__main__":
    main()
