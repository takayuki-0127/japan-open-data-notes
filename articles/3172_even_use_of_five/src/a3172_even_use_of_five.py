"""3172 色の使われ方をそろえるため、5色のうちいちばん使われていない色から選ぶと、使う色の数は平均何色増えるのか？（塗り分けの色の数）

番号の小さい色から塗った場合と、それまでに使った区画のいちばん少ない色を選ぶ場合とで、同じ図・同じ順のまま、使う色の数を比べる。
場面の種（3172）は使っていない。
"""
import csv, json, time
import numpy as np
import matplotlib.pyplot as plt
from common import *

NO = 3172
JP = {"random": "でたらめな順", "many": "隣の多い順", "last": "後回しの順"}
SRC = "出典：作成者が置いた架空の場（乱数の種 3165）。"
REMAKE = [FIELD_SEED * 100 + k for k in range(1, 6)]
KINDS = (("空き地2割", dict(kind="blank")), ("形のそろった区画", dict(kind="even")), ("短い境は隣としない", dict(shortest=0.02)))
PALE = {1: "#f6d9a8", 2: "#cfe3c4", 3: "#d9d2ea", 4: "#f3c9cf", 5: "#c5e4ea", 6: "#e3dccb", 7: "#ffffff"}


def check_field():
    got = rounded(field_check()); return {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}


def neighbor_mean(F): return float(np.mean([2 * len(e) / F["n"] for e in F["E"]]))
def show(x, nd=2): return f"{round_half_up(x, nd):.{nd}f}"
def dist(u): return {str(int(a)): float(100 * (np.asarray(u) == a).mean()) for a in np.unique(u)}


def write_csv(path, head, rows):
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, lineterminator="\n"); w.writerow(head)
        w.writerows([[f"{x:.6f}" if isinstance(x, (float, np.floating)) else x for x in r] for r in rows])


def draw_map(ax, F, i, c, title, bold=(), ring=()):
    """図 i を色番号 c で塗った絵。0は塗れずに残った区画（白にハッチ）。bold の組の境は太い線、ring の区画は番号を四角で囲む"""
    P, n = F["P"][i], F["n"]; t = (np.arange(500) + .5) / 500
    who = ((t[:, None, None] - P[None, None, :, 1]) ** 2 + (t[None, :, None] - P[None, None, :, 0]) ** 2).argmin(2); c = np.asarray(c)
    rgb = np.array([matplotlib.colors.to_rgb(PALE.get(int(k), "#ffffff")) for k in c]); ax.imshow(rgb[who], extent=(0, 1, 0, 1), origin="lower", interpolation="nearest")
    for v in np.nonzero(c == 0)[0]: ax.contourf(t, t, (who == v).astype(float), levels=[.5, 1.5], colors="none", hatches=["////"])
    for e, s in zip(F["E"][i].tolist(), F["S"][i]):
        thick = tuple(e) in bold; ax.plot(s[[0, 2]], s[[1, 3]], color=INK, lw=3.4 if thick else .9, ls="-" if thick else ":", solid_capstyle="butt")
    s = (np.arange(140) + .5) / 140; X = np.stack(np.meshgrid(s, s), 2).reshape(-1, 2); D = ((X[:, None] - P[None]) ** 2).sum(2); w = D.argmin(1)      # 番号は、区画の境からいちばん遠い所に書く
    L = np.sqrt(((P[:, None] - P[None]) ** 2).sum(2)); L[np.arange(n), np.arange(n)] = np.inf; G = (D - D[np.arange(len(X)), w][:, None]) / (2 * L[w]); G[np.arange(len(X)), w] = np.inf
    room = np.minimum(G.min(1), np.minimum(X, 1 - X).min(1)); P = np.array([X[np.where(w == v, room, -1).argmax()] for v in range(n)])
    for v in range(n):
        if c[v] or v in ring: ax.text(P[v, 0], P[v, 1], str(int(c[v])) if c[v] else "×", ha="center", va="center", fontsize=9, color=INK, bbox=dict(boxstyle="square,pad=.18", fc="white", ec=INK, lw=1.3) if v in ring else None)
    ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.set_xticks([]); ax.set_yticks([]); ax.spines[["top", "right"]].set_visible(True); ax.set_title(title, fontsize=11.5)


def compare(F, base=5, o="random"):
    f = ORDERS[o]; a = colors_of(F, o); b = np.array([paint_even(nb, f(nb, r), base) for nb, r in zip(F["nb"], F["rank"])]); ua, ub = a.max(1), b.max(1)
    q = lambda C: np.stack([(C == k).sum(1) for k in range(1, max(base, 8) + 1)], 1); g = lambda C: (lambda x: x.max(1) - x.min(1))(q(C)[:, :base])
    share = lambda C: {str(k + 1): [100 * x / F["n"] for x in mean_band(q(C)[:, k])] for k in range(q(C).shape[1]) if q(C)[:, k].any()}
    return {"neighbors": neighbor_mean(F), "before": mean_band(ua), "after": mean_band(ub), "increase": mean_band(ub - ua), "more_pct": [100 * x for x in mean_band(ub > ua)], "fewer_pct": [100 * x for x in mean_band(ub < ua)],
            "gap_before": mean_band(g(a)), "gap_after": mean_band(g(b)), "share_before": share(a), "share_after": share(b)}, a, b


def main():
    t0 = time.time(); out = {"field_check": check_field()}; F = make_field(); v, a, b = compare(F); ua, ub = a.max(1), b.max(1); d = ub - ua
    out["main"] = {**v, "colors_before": dist(ua), "colors_after": dist(ub), "increase_dist": dist(d), "by_first_colors": {str(k): {"maps": int((ua == k).sum()), "increase": mean_band(d[ua == k])} for k in np.unique(ua)},
                   "same_color_neighbors": int(sum((c[e[:, 0]] == c[e[:, 1]]).sum() for c, e in zip(b, F["E"]))), "four_is_enough_of_first_1000": int(sum(can_paint(nb, 4) for nb in F["nb"][:1000])),
                   "over_four_after_pct": float(100 * (ub > 4).mean()), "fewest_after": int(ub.min())}
    S = {("random", 5): v}; out["by_rule"] = {}
    for o, base in (("random", 4), ("random", 5), ("random", 6), ("random", 7), ("many", 4), ("many", 5), ("last", 4), ("last", 5)):
        x = S.get((o, base)) or compare(F, base, o)[0]; out["by_rule"][f"{JP[o]}・{base}色でそろえる"] = {k: x[k] for k in ("before", "after", "increase", "more_pct", "fewer_pct", "gap_before", "gap_after")}
    out["by_field"] = {"主な場（50区画）": v, "20区画": compare(make_field(20))[0], "200区画": compare(make_field(200))[0], **{k: compare(make_field(**kw))[0] for k, kw in KINDS}}
    out["remake"] = {str(s): compare(make_field(seed=s))[0] for s in REMAKE}
    json.dump(out, open(RES / f"a{NO}_main.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    write_csv(RES / "by_setting.csv", ["setting", "before", "after", "increase", "increase_lo", "increase_hi", "gap_before", "gap_after"], [[k, x["before"][0], x["after"][0], *x["increase"], x["gap_before"][0], x["gap_after"][0]] for k, x in list(out["by_field"].items()) + list(out["by_rule"].items()) + [("作り直し " + k, x) for k, x in out["remake"].items()]])
    write_csv(DATA / "maps_colors_used.csv", ["map", "colors_before", "colors_after"], [[i + 1, int(ua[i]), int(ub[i])] for i in range(len(d))])

    # ---- 図1：見本の1枚（使う色が1色増える初めの図） ----
    i = int(np.nonzero(d == 1)[0][0]); fig, ax = plt.subplots(1, 2, figsize=(11, 5.7)); cnt = lambda c: "・".join(str(int((c == k).sum())) for k in range(1, c.max() + 1))
    for x, c, nm in ((ax[0], a[i], "番号の小さい色から"), (ax[1], b[i], "いちばん使われていない色から")): draw_map(x, F, i, c, f"{nm}：{c.max()}色\n1番から順に {cnt(c)}区画")
    fig.tight_layout(); save(fig, f"a{NO}_sample_map.png", SRC + f"{i + 1}枚目の図（50区画）。図の中の数字は色の番号、点線は区画の境", y=-.01)

    # ---- 図2：色の番号別の割合と、使う色の数 ----
    fig, axes = plt.subplots(1, 2, figsize=(12.4, 4.7)); M = out["main"]
    for dx, s, u, col, nm in ((-.2, "share_before", "colors_before", ORANGE, "番号の小さい色から"), (.2, "share_after", "colors_after", PURPLE, "5色をそろえる")):
        for ax, z, ks in ((axes[0], {k: x[0] for k, x in M[s].items()}, range(1, 8)), (axes[1], M[u], range(4, 9))):
            for k in ks: y = z.get(str(k), 0); ax.bar(k + dx, y, .38, color=col, label=nm if k == ks[0] else None); ax.text(k + dx, y + (.5 if ax is axes[0] else 1.4), show(y, 1) if y >= .05 else (show(y, 2) if y else "0"), ha="center", fontsize=8.5)
    axes[0].set_xlabel("色の番号"); axes[0].set_ylabel("塗られた区画の割合（%）"); axes[0].set_ylim(0, 32); axes[0].set_xticks(range(1, 8)); axes[0].set_title("1〜5番の使われ方はそろう", fontsize=12); axes[1].set_xlabel("1枚の図で使う色の数"); axes[1].set_ylabel("図の割合（%）"); axes[1].set_ylim(0, 100); axes[1].set_xticks(range(4, 9)); axes[1].set_title("使う色の数は増える（もとの図は4色で足りる）", fontsize=12)
    [ax.legend(frameon=False, fontsize=9.5, loc="upper right") for ax in axes]; fig.tight_layout(); save(fig, f"a{NO}_share_and_colors.png", SRC + "でたらめな順、50区画の図4,000枚", y=-.02)

    # ---- 図3：増える色の数（図の作り方・そろえ方） ----
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.9))
    for ax, rows, top, tt in ((axes[0], out["by_field"], 1.0, "図の作り方を変える（でたらめな順・5色）"), (axes[1], out["by_rule"], 2.15, "塗る順と、そろえる色の数を変える（50区画）")):
        for j, (k, x) in enumerate(rows.items()): y = x["increase"]; ax.barh(j, y[0], .56, color="white", edgecolor=INK); ax.plot(y[1:], [j, j], color=INK, lw=1.5); ax.text(max(y[2], 0) + top * .02, j, show(y[0], 3), va="center", fontsize=10)
        ax.set_yticks(range(len(rows))); ax.set_yticklabels([k.replace("でそろえる", "") for k in rows], fontsize=10); ax.invert_yaxis(); ax.set_xlim(0, top); ax.set_xlabel("増えた色の数の平均（そろえる−番号の小さい色から）"); ax.set_title(tt, fontsize=12)
    fig.tight_layout(); save(fig, f"a{NO}_increase_by_setting.png", SRC + "20・50区画は4,000枚、200区画は1,000枚。細い横線は95%の幅", y=-.02)
    print("done", round(time.time() - t0, 1), out["field_check"]["all_equal"])


if __name__ == "__main__":
    main()
