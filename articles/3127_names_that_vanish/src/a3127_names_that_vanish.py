"""3127 図を縦横1.5倍に広げて名前を置き直すと、前の図で入っていた名前の何%が消え、入れる順を引き直すと何倍に増えるのか（地図の文字）

点の場所と図の1辺を同じ倍率で広げ、名前の大きさとすき間はそのままにして、初めから置き直す。
同じ順で置き直したときと、順を引き直したときに消えた名前を、広げ方・点の数・散らばり方を変えて数える。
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


def new_rank(shape, j=0, seed=FIELD_SEED):
    """入れる順の引き直し（この場面の乱数）"""
    return np.random.default_rng([3127, 4 + j] if seed == FIELD_SEED else [3127, 4 + j, seed]).random(shape)


def one(kind, n, m, j=0, seed=FIELD_SEED, keep=False):
    """m 倍に広げて置き直したとき、前の図で入っていた名前のうち消えた割合"""
    x, y, k = field(kind, n, seed); q = new_rank(k.shape, j, seed)
    p, s, d = place(x, y, k), place(m * x, m * y, k, size=m * SIZE), place(m * x, m * y, q, size=m * SIZE)
    a = p >= 0; c, u, v = cnt(a), cnt(a & (s < 0)), cnt(a & (d < 0))
    row = {"kind": kind, "points": n, "widen": m, **flat("in_before", band(c)), **flat("in_after_same", band(cnt(s >= 0))), **flat("in_after_new", band(cnt(d >= 0))), **flat("gone_same", band(u)), **flat("gone_new", band(v)), **flat("gone_same_pct", rate(u, c)), **flat("gone_new_pct", rate(v, c)),
           **flat("times", list(boot_band(lambda f, g: f / g, v, u)) if u.sum() else [float("nan")] * 3), "maps_none_gone_same": int((u == 0).sum()), "maps_none_gone_new": int((v == 0).sum()), "maps_fewer_names_same": int((cnt(s >= 0) < c).sum())}
    return (row, x, y, p, s, d, u, v) if keep else row


def clean_nan(rows):
    """0で割る所（広げず同じ順）は値なしにする"""
    return [{k: (None if isinstance(v, float) and np.isnan(v) else v) for k, v in r.items()} for r in rows]


def main():
    out = {"field_check": check_field()}; row, x, y, p, s, d, u, v = one("even", 200, 1.5, keep=True)
    out["main"] = row; out["other_new_orders"] = [{k: r[k] for k in r if k.startswith(("gone_new", "times"))} for r in (one("even", 200, 1.5, j) for j in (1, 2))]
    widen = [one("even", 200, m) for m in (1., 1.25, 1.5, 2., 3.)]; kinds = [one(t, n, 1.5) for t, n in (("even", 100), ("even", 200), ("even", 300), ("cluster", 200))]
    remake = [{"seed": z, **{a: b for a, b in one("even", 200, 1.5, seed=z).items() if a.startswith(("gone_same_pct", "gone_new_pct", "times"))}} for z in REMAKE]
    out.update(by_widening=clean_nan(widen), by_points=kinds, remake=remake); save_json(out, "a3127_main.json")
    write_csv(RES / "by_widening.csv", [{k: "" if v is None else v for k, v in r.items()} for r in clean_nan(widen)]); write_csv(RES / "by_points.csv", kinds); write_csv(RES / "remake.csv", remake)
    write_csv(DATA / "maps_even200.csv", [{"map": i + 1, "in_before": int((p[i] >= 0).sum()), "in_after_same": int((s[i] >= 0).sum()), "in_after_new": int((d[i] >= 0).sum()), "gone_same": int(u[i]), "gone_new": int(v[i])} for i in range(RUNS)])

    # ---- 図1：1枚目の図 ----
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 6.1))
    for ax, z, m, col, t in ((axes[0], p, 1., BLUE, "前の図"), (axes[1], s, 1.5, BLUE, "1.5倍・同じ順"), (axes[2], d, 1.5, GREEN, "1.5倍・順を引き直す")):
        a = z[0] >= 0; g = (p[0] >= 0) & ~a; X, Y = m * x, m * y; bx, by = boxes(X, Y, z); names(ax, bx[0], by[0], a, col)
        ax.scatter(X[0], Y[0], s=5, c=[INK if q else GRAY for q in a], zorder=3); ax.scatter(X[0][g], Y[0][g], s=75, marker="x", color=INK, lw=2, zorder=4); frame(ax, m * SIZE)
        ax.set_title(f"{t}：{int(a.sum())}本" + ("" if m == 1 else f"（消えた名前{int(g.sum())}本）"), fontsize=12.5)
    fig.legend(handles=[Patch(fc=BLUE, alpha=.5, label="名前（もとの順）"), Patch(fc=GREEN, alpha=.5, label="名前（順を引き直す）"), Line2D([], [], color=INK, marker="x", mew=2, ls="", ms=8, label="前の図で入っていて、消えた名前の点"), Line2D([], [], color=GRAY, marker="o", ls="", ms=4, label="名前のない点")], loc="lower center", ncol=4, frameon=False, fontsize=10.5, bbox_to_anchor=(.5, .0))
    fig.tight_layout(rect=(0, .06, 1, 1)); save(fig, "a3127_example_map.png", SRC + "でたらめに散らばる200個の1枚目。広げた2枚は同じ大きさに縮めて描いたので、名前が小さく見える")

    # ---- 図2：広げ方 ----
    fig, ax = plt.subplots(figsize=(8.8, 4.5)); X = [r["widen"] for r in widen]
    for key, col, mk, lab, dy, va in (("gone_new_pct", GREEN, "s", "順を引き直す", .7, "bottom"), ("gone_same_pct", BLUE, "o", "同じ順", -.7, "top")):
        ax.errorbar(X, [r[key] for r in widen], yerr=err(widen, key), color=col, marker=mk, ms=6, lw=1.9, ecolor=INK, elinewidth=1, label=lab)
        for r in widen:
            ax.text(r["widen"] + .03, r[key] + dy, (show(r[key]) if r[key] else "0") + "%", ha="left" if key == "gone_new_pct" else "center", va=va, fontsize=9.5)
    ax.set_xticks(X); ax.set_xticklabels(["1倍\n（広げない）", "1.25倍", "1.5倍", "2倍", "3倍"]); ax.set_ylim(-2.4, 19); ax.set_yticks(range(0, 19, 3)); ax.set_xlabel("図の縦横の広げ方"); ax.set_ylabel("入っていた名前のうち消えた割合（%）")
    ax.set_title("広げなくても、順を引き直すだけで名前が入れかわる", fontsize=12.5); ax.legend(frameon=False, fontsize=9.5)
    save(fig, "a3127_by_widening.png", SRC + "でたらめに散らばる200個、500枚の平均どうしの割合", y=-0.06)

    # ---- 図3：点の数と散らばり方 ----
    fig, ax = plt.subplots(figsize=(8.8, 4.6)); X = np.arange(4)
    ax.bar(X - .2, [r["gone_same_pct"] for r in kinds], width=.37, color=[BLUE] * 3 + [ORANGE], yerr=err(kinds, "gone_same_pct"), ecolor=INK, error_kw={"elinewidth": 1}); ax.bar(X + .2, [r["gone_new_pct"] for r in kinds], width=.37, color=GREEN, yerr=err(kinds, "gone_new_pct"), ecolor=INK, error_kw={"elinewidth": 1})
    for i, r in enumerate(kinds):
        ax.text(i - .2, r["gone_same_pct_hi"] + .3, show(r["gone_same_pct"]), ha="center", fontsize=9.5); ax.text(i + .2, r["gone_new_pct_hi"] + .3, show(r["gone_new_pct"]), ha="center", fontsize=9.5)
    ax.set_xticks(X); ax.set_xticklabels([f"{KIND[r['kind']]}{r['points']}個\n（{show(r['times'])}倍）" for r in kinds]); ax.set_ylim(0, 21); ax.set_yticks(range(0, 21, 5)); ax.set_ylabel("入っていた名前のうち消えた割合（%）"); ax.set_title("縦横1.5倍に広げて置き直したとき、消える名前", fontsize=12.5)
    ax.legend(handles=[Patch(color=BLUE, label="同じ順（でたらめ）"), Patch(color=ORANGE, label="同じ順（かたまる）"), Patch(color=GREEN, label="順を引き直す")], frameon=False, fontsize=9.5, loc="upper left")
    save(fig, "a3127_by_points.png", SRC + "500枚の平均どうしの割合。（　）は引き直しが同じ順の何倍か", y=-0.05)


if __name__ == "__main__":
    main()
