"""3169 塗れない区画が出るたびに、まわりの2色をつながりに沿って入れかえる直しをすると、残る区画は何分の1になるのか？（塗り分けの色の数）

色を4色に決めて図を順に塗る。塗れない区画を残して進む塗り方と、出るたびに2色の入れかえを1回試す塗り方で、残る区画を数える。
場面の種（3169）は使っていない。
"""
import csv, json, time
import numpy as np
import matplotlib.pyplot as plt
from common import *

NO = 3169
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


def fix_all(F, o="random"):
    """入れかえの直しをしながら塗った色［図×区画］と、直しを試した回数［図］"""
    R = [paint_swap(nb, ORDERS[o](nb, r)) for nb, r in zip(F["nb"], F["rank"])]
    return np.array([c for c, _ in R]), np.array([t for _, t in R])


def compare(F, o="random"):
    a = (colors_of(F, o, limit=4) == 0).sum(1); C, tried = fix_all(F, o); b = (C == 0).sum(1)
    v = {"neighbors": neighbor_mean(F), "before": mean_band(a), "after": mean_band(b), "before_pct": 100 * float(a.mean()) / F["n"], "after_pct": 100 * float(b.mean()) / F["n"],
         "drop": mean_band(a - b), "none_before_pct": [100 * x for x in mean_band(a == 0)], "none_after_pct": [100 * x for x in mean_band(b == 0)],
         "tried": int(tried.sum()), "worked_pct": float(100 * (1 - b.sum() / tried.sum())) if tried.sum() else None}
    v["times"] = boot_band(lambda x, y: x / y, a, b) if b.sum() >= 20 else None       # 残る区画が合わせて20個より少ないときは、倍率を出さない
    return v, a, b, C


def again(F, C):
    """塗り終わった後に、残った区画をもう1周ずつ直す。1つも減らない周が出たら止める。周ごとの残る区画の数［図］"""
    C = C.tolist(); out = []
    while True:
        for nb, c in zip(F["nb"], C):
            for i in range(len(c)):
                if c[i] == 0:
                    used = {c[j] for j in nb[i]}; free = [k for k in range(1, 5) if k not in used]; c[i] = free[0] if free else swap_free(nb, c, i)
        out.append(np.array([c.count(0) for c in C]))
        if len(out) > 1 and out[-1].sum() == out[-2].sum(): return out, C


def same_side(F, C): return int(sum((np.asarray(c)[e[:, 0]] == np.asarray(c)[e[:, 1]])[np.asarray(c)[e[:, 0]] > 0].any() for c, e in zip(C, F["E"])))


def main():
    t0 = time.time(); out = {"field_check": check_field()}; F = make_field(); v, a, b, C = compare(F)
    out["main"] = {**v, "left_before": dist(a), "left_after": dist(b), "maps_with_same_color_neighbors": same_side(F, C)}
    A, C2 = again(F, C); out["again"] = {"left_by_round": [mean_band(x) for x in A], "none_left_pct": [100 * x for x in mean_band(A[-1] == 0)], "maps_with_same_color_neighbors": same_side(F, C2)}
    out["by_order"] = {"random": v, **{o: compare(F, o)[0] for o in ("many", "last")}}
    out["by_field"] = {"主な場（50区画）": v, "20区画": compare(make_field(20))[0], "200区画": compare(make_field(200))[0], **{k: compare(make_field(**kw))[0] for k, kw in KINDS}}
    out["remake"] = {str(s): compare(make_field(seed=s))[0] for s in REMAKE}
    json.dump(out, open(RES / f"a{NO}_main.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    row = lambda k, x: [k, x["neighbors"], *x["before"], *x["after"], *(x["times"] or ["", "", ""]), x["none_before_pct"][0], x["none_after_pct"][0]]
    write_csv(RES / "by_setting.csv", ["setting", "neighbors", "before", "before_lo", "before_hi", "after", "after_lo", "after_hi", "times", "times_lo", "times_hi", "none_left_before_pct", "none_left_after_pct"],
              [row(k, x) for k, x in out["by_field"].items()] + [row(JP[o], out["by_order"][o]) for o in ("many", "last")] + [row("作り直し " + k, x) for k, x in out["remake"].items()])
    write_csv(DATA / "maps_left.csv", ["map", "left_before", "left_after", "left_after_again"], [[i + 1, int(a[i]), int(b[i]), int(A[-1][i])] for i in range(len(a))])

    # ---- 図1：入れかえの見本（残る区画が1つで、それを最後に塗る図のうち、2〜5区画の入れかえで済む初めの1枚） ----
    for i in range(len(a)):
        last = int(F["rank"][i].argmax())
        if a[i] != 1 or b[i]: continue
        c0 = paint(F["nb"][i], order_random(F["nb"][i], F["rank"][i]), 4); ch = [j for j in range(50) if c0[j] != C[i][j] and j != last]
        if c0[last] == 0 and 2 <= len(ch) <= 5: break
    out["sample"] = {"map": i + 1, "swapped": len(ch), "color": int(C[i][last])}
    json.dump(out, open(RES / f"a{NO}_main.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    fig, ax = plt.subplots(1, 2, figsize=(11, 5.7)); draw_map(ax[0], F, i, c0, "直す前：最後の1区画（×）は、まわりに4色が全部ある", ring=[last])
    draw_map(ax[1], F, i, C[i], f"入れかえた後：{len(ch)}区画の2色を入れかえると、{C[i][last]}番が空く", ring=ch + [last]); fig.tight_layout()
    save(fig, f"a{NO}_swap_sample.png", SRC + f"{i + 1:,}枚目の図（50区画）。四角で囲んだ番号は、色の変わった区画と最後に塗った区画。点線は区画の境", y=-.01)

    # ---- 図2：残る区画の数の分かれ方 ----
    fig, ax = plt.subplots(figsize=(8.6, 4.6)); x = np.arange(max(a.max(), b.max()) + 1)
    for d, q, col, nm in ((-.2, a, ORANGE, "直さない（でたらめな順）"), (.2, b, PURPLE, "2色を入れかえて直す")):
        y = np.array([100 * (q == k).mean() for k in x]); ax.bar(x + d, y, .38, color=col, label=nm)
        for k, z in zip(x, y):
            if z > 0: ax.text(k + d, z + 1.2, show(z, 1) if z >= .05 else show(z, 2), ha="center", fontsize=9)
    ax.set_xticks(x); ax.set_ylim(0, 100); ax.set_xlabel("4色で塗って残る区画の数（1枚あたり）"); ax.set_ylabel("図の割合（%）"); ax.legend(frameon=False)
    ax.set_title("直すと、残る区画が0個の図は9割近くになる"); save(fig, f"a{NO}_left_per_map.png", SRC + "50区画の図4,000枚", y=-.03)

    # ---- 図3：置き方ごとの残る数と、何分の1か ----
    rows = list(out["by_field"].items()); fig, axes = plt.subplots(1, 2, figsize=(12, 5), sharey=True, gridspec_kw={"width_ratios": [1.25, 1]})
    for i, (k, x) in enumerate(rows):
        for d, key, col, nm in ((-.19, "before", ORANGE, "直さない"), (.19, "after", PURPLE, "2色を入れかえて直す")):
            q = [z / (50 if "区画" not in k or k[0] not in "2" else int(k[:-2])) * 100 for z in x[key]]
            axes[0].barh(i + d, q[0], .36, color=col, label=nm if i == 0 else None); axes[0].plot(q[1:], [i + d] * 2, color=INK, lw=1.3); axes[0].text(max(q[2], q[0]) + .15, i + d, show(q[0]), va="center", fontsize=9.5)
        t = x["times"]; axes[1].barh(i, t[0], .5, color="white", edgecolor=INK); axes[1].plot(t[1:], [i, i], color=INK, lw=1.3); axes[1].text(t[2] + 3, i, show(t[0], 1), va="center", fontsize=9.5)
    axes[0].set_yticks(range(len(rows))); axes[0].set_yticklabels([k for k, _ in rows]); axes[0].invert_yaxis(); axes[0].set_xlim(0, 11.8); axes[0].set_xlabel("4色で塗って残る区画（%）"); axes[0].legend(frameon=False, loc="lower right"); axes[0].set_title("残る区画の割合", fontsize=12)
    axes[1].set_xlim(0, 235); axes[1].set_xlabel("直さない÷直す（倍）"); axes[1].set_title("「何分の1」は、置き方で大きく変わる", fontsize=12); fig.tight_layout()
    save(fig, f"a{NO}_by_field.png", SRC + "20・50区画は4,000枚、200区画は1,000枚。細い線は95%の幅", y=-.01)
    print("done", round(time.time() - t0, 1), out["field_check"]["all_equal"])


if __name__ == "__main__":
    main()
