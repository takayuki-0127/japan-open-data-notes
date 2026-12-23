"""3220 色のずれを平均で比べるか、いちばん外れた1%のマスで比べるかで、4つの選び方の良い順が入れかわる絵は30枚のうち何枚なのか？（色数を減らす絵）

30枚の架空の絵（場の種3213）を、選んだ16色・等しい64色・手持ち200色から16色・手持ち50色から16色で塗り、
絵ごとに、色のずれの平均と、ずれの大きい1%のマスの平均で、小さい順に並べて比べる。場面の種は使わない。
"""
import os
for _k in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_k] = "1"            # 足す順を決めて、流し直しの値をそろえる
import json
import time
import numpy as np
import matplotlib.pyplot as plt
from common import (make_field, make_hand, picked_colors, equal_colors, hand_colors, paint_near, gap, mean_band, field_check, rounded, round_half_up, FIELD_EXPECTED, FIELD_SEED,
                    IMAGES, SIDE, FLAT, RES, DATA, save, BLUE, ORANGE, GREEN, GRAY, INK)

SRC = "出典：作成者が置いた架空の絵30枚（乱数の種 3213）"
REMAKE = tuple(range(321301, 321306))       # 種を変えた作り直し5通り
VARY = [("ざらつき0.05", dict(noise=.05)), ("ざらつき0.15", dict(noise=.15)), ("区切り60", dict(patches=60)),
        ("区切り400", dict(patches=400)), ("色の幅半分", dict(span=.5)), ("なだらか2割", dict(flat=26)),
        ("なだらか8割", dict(flat=102))]


def tidy_num(z):
    """書き出す値を四捨五入で小数4桁にする（中の入れ物もたどる）"""
    if isinstance(z, dict):
        return {k: tidy_num(v) for k, v in z.items()}
    if isinstance(z, (list, tuple, np.ndarray)):
        return [tidy_num(v) for v in z]
    if isinstance(z, (bool, np.bool_)):
        return bool(z)
    if isinstance(z, (int, np.integer)):
        return int(z)
    return round_half_up(z, 4) if isinstance(z, (float, np.floating)) else z


def fmt(v, nd=4):
    return f"{round_half_up(v, nd):.{nd}f}"


def share_band(v):
    """割合（%）の平均と幅。幅は0%と100%で止める"""
    m, lo, hi = mean_band(v)
    return m, max(lo, 0.0), min(hi, 100.0)


def write_csv(path, head, rows):
    with open(path, "w", encoding="utf-8") as f:
        f.write(",".join(head) + "\n")
        for r in rows:
            f.write(",".join(fmt(x) if isinstance(x, (float, np.floating)) else str(x) for x in r) + "\n")


def check():
    got = rounded(field_check())
    return {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}


def picked(F, k, seed=FIELD_SEED):
    """絵ごとに、絵の色から選んだ k 色"""
    return np.stack([picked_colors(F[i].reshape(-1, 3), k, i, seed) for i in range(len(F))])


def picture(ax, img, title):
    ax.imshow(np.clip(img, 0, 1), interpolation="nearest"); ax.set_xticks([]); ax.set_yticks([]); ax.set_title(title, fontsize=11)
    for s in ax.spines.values():
        s.set_visible(True)


def dots(ax, L, title):
    """マスの場所を、黒い点と白だけで描く"""
    ax.imshow(np.where(L, 0.04, 1.0), cmap="gray", vmin=0, vmax=1, interpolation="nearest"); ax.set_xticks([]); ax.set_yticks([]); ax.set_title(title, fontsize=11)
    for s in ax.spines.values():
        s.set_visible(True)


def save_json(name, out):
    with open(RES / name, "w", encoding="utf-8") as f:
        json.dump(tidy_num(out), f, ensure_ascii=False, indent=1)


NAMES = ("選んだ16色", "等しい64色", "手持ち200色から16色", "手持ち50色から16色")
STYLE = (dict(facecolor=BLUE, edgecolor=BLUE), dict(facecolor=ORANGE, edgecolor=ORANGE), dict(facecolor="white", edgecolor=GREEN, hatch="///"), dict(facecolor=GREEN, edgecolor=GREEN))


def even(F, m):
    return np.stack([equal_colors(m)] * len(F))


def from_hand(F, H, n):
    """手持ちの頭の n 色から選んだ16色"""
    return np.stack([H[i, hand_colors(F[i].reshape(-1, 3), H[i, :n])] for i in range(len(F))])


def gaps(F, P):
    """近い色で塗ったときの色のずれ［枚×行×列］"""
    return np.stack([gap(F[i], P[i][paint_near(F[i], P[i])]) for i in range(len(F))])


def worst(e, share=.01):
    """1枚の中でずれの大きい share のマスの、ずれの平均（1%なら164マス）"""
    n = int(round_half_up(e[0].size * share, 0)); return np.sort(e.reshape(len(e), -1), 1)[:, -n:].mean(1)


def order(v):
    """小さい順（良い順）に並べた選び方の番号［枚×選び方］"""
    return np.argsort(v, 1, kind="stable")


def changed(a, b):
    """良い順が1か所でも違う絵の枚数"""
    return int((order(a) != order(b)).any(1).sum())


def four(F, H, seed=FIELD_SEED):
    return [gaps(F, P) for P in (picked(F, 16, seed), even(F, 4), from_hand(F, H, 200), from_hand(F, H, 50))]


def table(E, fn):
    return np.stack([fn(e) for e in E], 1)


def mean1(e):
    return e.mean((1, 2))


def summary(E):
    a, w = table(E, mean1), table(E, worst); three = [0, 2, 3]
    return (changed(a, w), changed(a[:, three], w[:, three]), int((order(a)[:, 0] != order(w)[:, 0]).sum()), int((order(a)[:, 0] == 0).sum()), int((order(a)[:, 0] == 1).sum()), int((order(w)[:, 0] == 1).sum()))


def main():
    t0 = time.time(); out = {"field_check": check()}
    F, H = make_field(), make_hand(); E = four(F, H); a, w = table(E, mean1), table(E, worst); oa, ow = order(a), order(w)
    out["choices"] = {nm: {"mean": mean_band(a[:, j]), "worst1": mean_band(w[:, j]), "max": mean_band(E[j].max((1, 2))), "largest_of_all": E[j].max(),
                           "first_by_mean": int((oa[:, 0] == j).sum()), "first_by_worst1": int((ow[:, 0] == j).sum()), "last_by_mean": int((oa[:, 3] == j).sum()), "last_by_worst1": int((ow[:, 3] == j).sum()),
                           "worst1_in_fine_pct": share_band(100 * (np.argsort(E[j].reshape(IMAGES, -1), 1, kind="stable")[:, -164:] // SIDE >= FLAT).mean(1))} for j, nm in enumerate(NAMES)}
    out["changed_images"] = changed(a, w); out["first_changed_images"] = int((oa[:, 0] != ow[:, 0]).sum()); out["unchanged_image_numbers"] = [int(i) + 1 for i in np.flatnonzero((oa == ow).all(1))]
    out["pairs"] = [{"pair": NAMES[x] + "と" + NAMES[y], "changed_images": int(((a[:, x] < a[:, y]) != (w[:, x] < w[:, y])).sum())} for x in range(4) for y in range(x + 1, 4)]
    write_csv(DATA / "per_image.csv", ["image"] + [f"{m}_{k}" for m in ("mean", "worst1") for k in ("picked16", "equal64", "hand200", "hand50")] + ["changed"],
              [(i + 1,) + tuple(a[i]) + tuple(w[i]) + (int((oa[i] != ow[i]).any()),) for i in range(IMAGES)])
    print("主な値", round(time.time() - t0, 1), flush=True)
    three = [0, 2, 3]; sets = [("主な4つ", changed(a, w)), ("等しい64色を外した3つ", changed(a[:, three], w[:, three]))]; other = {}
    for nm, P in (("等しい64色のかわりに等しい27色", even(F, 3)), ("等しい64色のかわりに等しい125色", even(F, 5)), ("等しい64色のかわりに選んだ12色", picked(F, 12))):
        e = gaps(F, P); a2, w2 = a.copy(), w.copy(); a2[:, 1], w2[:, 1] = mean1(e), worst(e); sets.append((nm, changed(a2, w2))); other[nm.split("かわりに")[1]] = {"mean": mean_band(a2[:, 1]), "worst1": mean_band(w2[:, 1])}
    out["other_choices"] = other; ways = []
    for nm, fn in (("外れた0.1%", lambda e: worst(e, .001)), ("外れた1%", worst), ("外れた5%", lambda e: worst(e, .05)), ("外れた10%", lambda e: worst(e, .1)), ("ずれの2乗の平均", lambda e: (e ** 2).mean((1, 2)))):
        z = table(E, fn); ways.append((nm, changed(a, z), changed(a[:, three], z[:, three])))
    out["sets"] = [dict(zip(("set", "changed_images"), s)) for s in sets]; out["ways"] = [dict(zip(("measure", "changed_images", "changed_without_equal64"), s)) for s in ways]
    write_csv(RES / "sets.csv", ["set", "changed_images"], sets); write_csv(RES / "ways.csv", ["measure", "changed_images", "changed_without_equal64"], ways)
    head = ["changed_images", "changed_without_equal64", "first_changed", "picked16_first_by_mean", "equal64_first_by_mean", "equal64_first_by_worst1"]
    kinds = [("主な絵",) + summary(E)]
    for nm, kw in VARY:
        kinds.append((nm,) + summary(four(make_field(**kw), H)))
    out["kinds"] = [dict(zip(["name"] + head, k)) for k in kinds]; write_csv(RES / "kinds.csv", ["name"] + head, kinds); print("絵の作り方", round(time.time() - t0, 1), flush=True)
    re, vals = [], []
    for s in REMAKE:
        G = four(make_field(s), make_hand(s), s); re.append((s,) + summary(G)); vals.append((s,) + tuple(table(G, mean1).mean(0)) + tuple(table(G, worst).mean(0)))
    vh = ["seed"] + [f"{m}_{k}" for m in ("mean", "worst1") for k in ("picked16", "equal64", "hand200", "hand50")]
    out["remake"] = [{**dict(zip(["seed"] + head, r)), **dict(zip(vh[1:], v[1:]))} for r, v in zip(re, vals)]; write_csv(RES / "remake.csv", ["seed"] + head + vh[1:], [r + v[1:] for r, v in zip(re, vals)])
    save_json("a3220_main.json", out); print("計算", round(time.time() - t0, 1), flush=True)

    # ---- 図1：平均と外れた1% ----
    fig, axs = plt.subplots(1, 2, figsize=(11.4, 4.6), gridspec_kw={"wspace": .2})
    for ax, k, tt, top in ((axs[0], "mean", "全部のマスの平均", .2), (axs[1], "worst1", "いちばん外れた1%のマスの平均", .46)):
        for x, nm in enumerate(NAMES):
            z = out["choices"][nm][k]; ax.bar(x, z[0], .62, lw=1.4, **STYLE[x]); ax.errorbar(x, z[0], [[z[0] - z[1]], [z[2] - z[0]]], fmt="none", ecolor=INK, lw=1, capsize=3); ax.text(x, z[2] + top * .015, fmt(z[0]), ha="center", fontsize=10)
        ax.set_xticks(range(4)); ax.set_xticklabels(["選んだ\n16色", "等しい\n64色", "手持ち200色\nから16色", "手持ち50色\nから16色"], fontsize=10); ax.set_ylim(0, top); ax.set_title(tt, fontsize=12); ax.set_ylabel("色のずれ（小さいほど良い）")
    fig.suptitle("主な絵では、平均は選んだ16色、外れた1%は等しい64色がいちばん小さい", y=1.01, fontsize=13); save(fig, "a3220_mean_and_worst.png", SRC + "。どれも近い色で塗る。細い線は平均の95%の幅")

    # ---- 図2：絵ごとの順 ----
    fig, axs = plt.subplots(2, 1, figsize=(11, 5), sharex=True, gridspec_kw={"hspace": .3})
    for ax, o, tt in ((axs[0], oa, "全部のマスの平均で並べた順"), (axs[1], ow, "いちばん外れた1%のマスで並べた順")):
        for i in range(IMAGES):
            for r in range(4):
                ax.bar(i + 1, .84, .84, bottom=r + .58, lw=1, **STYLE[o[i, r]])
        ax.set_ylim(4.6, .4); ax.set_yticks([1, 2, 3, 4]); ax.set_yticklabels(["1位", "2位", "3位", "4位"]); ax.set_xlim(.3, IMAGES + .7); ax.set_title(tt, fontsize=12)
    axs[1].set_xticks(range(1, IMAGES + 1)); axs[1].tick_params(axis="x", labelsize=9); axs[1].set_xlabel("絵の番号")
    fig.legend([plt.Rectangle((0, 0), 1, 1, **s) for s in STYLE], NAMES, frameon=False, fontsize=9.5, ncol=4, loc="upper center", bbox_to_anchor=(.5, .02))
    fig.suptitle(f"30枚のうち{out['changed_images']}枚で順が入れかわる（変わらないのは{'・'.join(map(str, out['unchanged_image_numbers']))}枚目）", y=.99, fontsize=13); save(fig, "a3220_order_by_image.png", SRC + "。小さいほど上の順", y=-.07)

    # ---- 図3：組み方と絵で変わる枚数 ----
    fig, axs = plt.subplots(1, 3, figsize=(13.4, 4.4), gridspec_kw={"wspace": .75, "width_ratios": [1, 1, 1]})
    for ax, L, tt in ((axs[0], sets, "比べる選び方を変える"), (axs[1], [(n, c) for n, c, _ in ways], "平均と比べる相手を変える（4つ）"), (axs[2], [k[:2] for k in kinds], "絵の作り方を変える（4つ）")):
        y = np.arange(len(L))[::-1]; c = [z[1] for z in L]; ax.hlines(y, 0, c, color=GRAY, lw=2); ax.plot(c, y, "o", color=INK, ms=7)
        for yi, v in zip(y, c):
            ax.text(v + 1, yi, f"{v}枚", fontsize=9.5, va="center")
        ax.set_yticks(y); ax.set_yticklabels([z[0].replace("のかわりに", "の\nかわりに").replace("を外した", "を\n外した") for z in L], fontsize=9.5); ax.set_xlim(0, 36); ax.set_xticks([0, 10, 20, 30]); ax.set_ylim(-.6, len(L) - .4); ax.set_title(tt, fontsize=11.5); ax.set_xlabel("順が入れかわる絵（30枚のうち）")
    fig.suptitle("順が入れかわる枚数は、何を並べて比べるかで大きく変わる", y=1.03, fontsize=13); save(fig, "a3220_tests.png", SRC, y=-.06)

    # ---- 図4：見本 ----
    fig, axs = plt.subplots(2, 3, figsize=(9.6, 6.7), gridspec_kw={"hspace": .16, "wspace": .06}); Q = (picked(F[:1], 16)[0], equal_colors(4)); picture(axs[0, 0], F[0], "元の絵"); axs[1, 0].axis("off")
    for j, nm in enumerate(NAMES[:2]):
        e = E[j][0]; L = np.zeros(e.size, bool); L[np.argsort(e.ravel(), kind="stable")[-164:]] = True; picture(axs[0, j + 1], Q[j][paint_near(F[0], Q[j])], nm); dots(axs[1, j + 1], L.reshape(e.shape), "いちばん外れた1%のマス")
    save(fig, "a3220_sample.png", SRC + "。1枚目の絵。黒い点は、その塗り方で色のずれがいちばん大きい164マス", y=.06)
    print("done", round(time.time() - t0, 1))


if __name__ == "__main__":
    main()
