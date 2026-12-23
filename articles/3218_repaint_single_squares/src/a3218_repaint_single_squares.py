"""3218 1マスだけの色をまわりの色に塗りかえると、1マスだけの色は何分の1に減り、色のずれは何%増え、塗りかえた後にも何%残るのか？（色数を減らす絵）

30枚の架空の絵（場の種3213）を「選んだ16色」で塗り、1マスだけの色を全部同時に1回、上下左右でいちばん多い色に塗りかえる。
近い色で塗った絵を主にし、ずれを隣へ分けた絵でも同じことをする。場面の種は使わない。
"""
import os
for _k in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_k] = "1"            # 足す順を決めて、流し直しの値をそろえる
import json
import time
import numpy as np
import matplotlib.pyplot as plt
from common import (make_field, picked_colors, paint_near, paint_spread, lone, gap, block_mean, boot_band, mean_band, field_check, rounded, round_half_up, FIELD_EXPECTED, FIELD_SEED,
                    IMAGES, RES, DATA, save, BLUE, PURPLE, LIGHT, INK)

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


def times(a, b):
    """30枚の平均どうしの割り算と、絵を選び直した幅"""
    return boot_band(lambda x, y: x / y, a, b)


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


def near(F, P):
    """近い色で塗る"""
    return np.stack([paint_near(F[i], P[i]) for i in range(len(F))])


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


def repaint(img, pal, a, turn=False):
    """1マスだけの色を、上下左右でいちばん多い色に塗りかえる（同じ数なら元の色に近い方）。
    turn=False は全部を同時に、True は左上から順に、塗りかえた後の色を見ながら決める"""
    L = lone(a); src = a.copy(); out = a.copy(); H, W = a.shape
    for y, x in zip(*np.nonzero(L)):
        look = out if turn else src
        nb = [look[y + dy, x + dx] for dy, dx in ((-1, 0), (1, 0), (0, -1), (0, 1)) if 0 <= y + dy < H and 0 <= x + dx < W]
        if turn and look[y, x] in nb:
            continue
        n = np.bincount(nb, minlength=len(pal)); t = np.flatnonzero(n == n.max()); out[y, x] = t[((pal[t] - img[y, x]) ** 2).sum(1).argmin()]
    return out


def all_repaint(F, P, A, turn=False):
    return np.stack([repaint(F[i], P[i], A[i], turn) for i in range(len(F))])


def pct(X):
    return np.array([100 * lone(a).mean() for a in X])


def seen(F, P, A, b):
    """b×b マスの平均どうしの色のずれ（絵ごとの平均）。b=1 は1マスごと"""
    return np.array([gap(block_mean(F[i], b), block_mean(P[i][A[i]], b)).mean() for i in range(len(F))])


def compare(F, P, A, B):
    """塗りかえる前 A と後 B の、1マスだけの色・1マスのずれ・4×4の平均のずれ"""
    r = {}
    for nm, x, y, band in (("single_pct", pct(A), pct(B), share_band), ("gap", seen(F, P, A, 1), seen(F, P, B, 1), mean_band), ("gap4", seen(F, P, A, 4), seen(F, P, B, 4), mean_band)):
        r[nm] = {"before": band(x), "after": band(y), "ratio": times(y, x), "images_increased": int((y > x).sum()), "ratio_per_image_min_max": [(y / x).min(), (y / x).max()]}
    return r


def main():
    t0 = time.time(); out = {"field_check": check()}
    F = make_field(); P = picked(F, 16); A, D = near(F, P), paint_spread(F, P); B, E = all_repaint(F, P, A), all_repaint(F, P, D)
    out["near"] = compare(F, P, A, B); out["spread"] = compare(F, P, D, E)
    for nm, X, Y in (("near", A, B), ("spread", D, E)):
        L, M = np.stack([lone(a) for a in X]), np.stack([lone(a) for a in Y]); e, f = (np.stack([gap(F[i], P[i][Z[i]]) for i in range(IMAGES)]) for Z in (X, Y))
        out[nm]["repainted_cells"] = {"gap_before": mean_band([e[i][L[i]].mean() for i in range(IMAGES)]), "gap_after": mean_band([f[i][L[i]].mean() for i in range(IMAGES)])}
        out[nm]["cells"] = {"before": int(L.sum()), "left": int(M.sum()), "newly_made": int((M & ~L).sum())}
    out["spread4_after_over_near4_before"] = times(seen(F, P, E, 4), seen(F, P, A, 4))
    print("主な値", round(time.time() - t0, 1), flush=True)
    again = [("塗りかえる前", pct(A), seen(F, P, A, 1)), ("同時に1回", pct(B), seen(F, P, B, 1))]; C = B
    for n in (2, 3):
        C = all_repaint(F, P, C); again.append((f"同時に{n}回", pct(C), seen(F, P, C, 1)))
    for nm, X in (("左上から順に1回", A), ("ずれを隣へ分けた絵：左上から順に1回", D)):
        T = all_repaint(F, P, X, True); again.append((nm, pct(T), seen(F, P, T, 1)))
    head = ["way", "single_pct", "low", "high", "gap", "gap_low", "gap_high"]
    ways = [(nm,) + share_band(x) + mean_band(y) for nm, x, y in again]; out["ways"] = [dict(zip(head, w)) for w in ways]; write_csv(RES / "ways.csv", head, ways)
    v = [pct(A), pct(B), seen(F, P, A, 1), seen(F, P, B, 1), pct(D), pct(E), seen(F, P, D, 1), seen(F, P, E, 1), seen(F, P, D, 4), seen(F, P, E, 4)]
    write_csv(DATA / "per_image.csv", ["image", "near_single_before", "near_single_after", "near_gap_before", "near_gap_after", "spread_single_before", "spread_single_after", "spread_gap_before", "spread_gap_after", "spread_gap4_before", "spread_gap4_after"],
              [(i + 1,) + tuple(z[i] for z in v) for i in range(IMAGES)])
    tests = []
    head = ["name", "paint"] + [k + s for k in ("single_before", "single_after") for s in ("", "_low", "_high")] + [k + s for k in ("single_ratio", "gap_ratio", "gap4_ratio") for s in ("", "_low", "_high")]
    def add(rows, nm, paint, r):
        rows.append((nm, paint) + tuple(r["single_pct"]["before"]) + tuple(r["single_pct"]["after"]) + tuple(z for k in ("single_pct", "gap", "gap4") for z in r[k]["ratio"]))
    def both(rows, nm, X, Q):
        a, d = near(X, Q), paint_spread(X, Q); x, y = compare(X, Q, a, all_repaint(X, Q, a)), compare(X, Q, d, all_repaint(X, Q, d))
        add(rows, nm, "near", x); add(rows, nm, "spread", y); return x, y
    add(tests, "主な置き方", "near", out["near"]); add(tests, "主な置き方", "spread", out["spread"])
    for k in (8, 32):
        both(tests, f"選んだ{k}色", F, picked(F, k))
    for nm, kw in VARY:
        X = make_field(**kw); both(tests, nm, X, picked(X, 16))
    out["tests"] = [dict(zip(head, t)) for t in tests]; write_csv(RES / "tests.csv", head, tests); print("確かめ", round(time.time() - t0, 1), flush=True)
    re = []
    for s in REMAKE:
        X = make_field(s); x, y = both([], "", X, picked(X, 16, s))
        re.append((s,) + tuple(r[k][w][0] for r in (x, y) for k in ("single_pct", "gap", "gap4") for w in ("before", "after", "ratio")))
    head = ["seed"] + [f"{p}_{k}_{w}" for p in ("near", "spread") for k in ("single", "gap", "gap4") for w in ("before", "after", "ratio")]
    out["remake"] = [dict(zip(head, t)) for t in re]; out["remake_min_max"] = {h: [min(c), max(c)] for h, c in list(zip(head, zip(*re)))[1:]}; write_csv(RES / "remake.csv", head, re)
    save_json("a3218_main.json", out); print("計算", round(time.time() - t0, 1), flush=True)

    # ---- 図1・図2：塗りかえる前と後 ----
    def before_after(nm, name, c0, st, title):
        fig, axs = plt.subplots(1, 3, figsize=(11, 4.3), gridspec_kw={"wspace": .38})
        for ax, k, tt, unit in zip(axs, ("single_pct", "gap", "gap4"), ("1マスだけの色の割合（%）", "色のずれ（1マスごと）", "色のずれ（4×4マスの平均どうし）"), ("%", "", "")):
            top = max(out[nm][k][w][2] for w in ("before", "after"))
            for x, w, kw in ((0, "before", dict(color=c0)), (1, "after", st)):
                z = out[nm][k][w]; ax.bar(x, z[0], .6, label="塗りかえる前" if x == 0 else "塗りかえた後", **kw); ax.errorbar(x, z[0], [[z[0] - z[1]], [z[2] - z[0]]], fmt="none", ecolor=INK, lw=1, capsize=3)
                ax.text(x, z[2] + top * .02, fmt(z[0]) + unit + (f"\n（{fmt(out[nm][k]['ratio'][0])}倍）" if x else ""), ha="center", fontsize=9.5)
            ax.set_xticks([0, 1]); ax.set_xticklabels(["前", "後"]); ax.set_xlim(-.6, 1.6); ax.set_ylim(0, top * 1.24); ax.set_title(tt, fontsize=11)
        axs[1].legend(frameon=False, fontsize=9.5, loc="upper center", bbox_to_anchor=(.5, -.09), ncol=2); fig.suptitle(title, y=1.02, fontsize=13)
        save(fig, name, SRC + "。1マスだけの色を全部同時に1回塗りかえる。細い線は平均の95%の幅", y=-.08)
    before_after("near", "a3218_near.png", BLUE, dict(facecolor=LIGHT, edgecolor=INK, lw=.8, hatch="//"), "近い色で塗った絵：1マスだけの色は大きく減り、ずれは少し増える")
    before_after("spread", "a3218_spread.png", PURPLE, dict(facecolor="white", edgecolor=PURPLE, lw=1.6), "ずれを隣へ分けた絵（主な置き方）：1マスのずれは減り、4×4の平均のずれは増える")

    # ---- 図3：確かめ（近い色で塗った絵） ----
    T = [t for t in tests if t[1] == "near"]; fig, axs = plt.subplots(1, 2, figsize=(11, 5), sharey=True, gridspec_kw={"wspace": .08}); y = np.arange(len(T))[::-1]
    for ax, c, tt, lim in ((axs[0], 8, "1マスだけの色は何倍か", (0, 1.1)), (axs[1], 11, "色のずれ（1マスごと）は何倍か", (.98, 1.32))):
        z = np.array([t[c:c + 3] for t in T], float); ax.errorbar(z[:, 0], y, xerr=[z[:, 0] - z[:, 1], z[:, 2] - z[:, 0]], fmt="o", ms=8, mfc=LIGHT, mec=INK, ecolor=INK, elinewidth=1, capsize=3, label="塗りかえた後÷塗りかえる前（近い色で塗った絵）")
        for yi, t in zip(y, z):
            ax.text(t[2] + (lim[1] - lim[0]) * .02, yi, fmt(t[0]), fontsize=9, va="center")
        ax.axvline(1, color=INK, ls=":", lw=1.2); ax.set_xlim(*lim); ax.set_title(tt, fontsize=12); ax.set_xlabel("倍率（点線は1倍）")
    axs[0].set_yticks(y); axs[0].set_yticklabels([t[0] for t in T]); axs[0].legend(frameon=False, fontsize=9.5, loc="upper center", bbox_to_anchor=(1.03, -.12))
    fig.suptitle("絵や色の数を変えると、残り方もずれの増え方も動く", y=.98, fontsize=13); save(fig, "a3218_tests.png", SRC + "。細い線は95%の幅", y=-.06)

    # ---- 図4：見本 ----
    fig, axs = plt.subplots(2, 4, figsize=(12.4, 6.7), gridspec_kw={"hspace": .16, "wspace": .06}); s = (slice(60, 108), slice(32, 80))
    for r, (nm, X, Y) in enumerate((("近い色で塗る", A, B), ("ずれを隣へ分ける", D, E))):
        picture(axs[r, 0], P[0][X[0]][s], nm + "（前）"); dots(axs[r, 1], lone(X[0])[s], "前の1マスだけの色"); picture(axs[r, 2], P[0][Y[0]][s], nm + "（後）"); dots(axs[r, 3], lone(Y[0])[s], "後に残った1マスだけの色")
    save(fig, "a3218_sample.png", SRC + "。1枚目の、なだらかな所と細かい所の境のあたりの48×48マス。黒が1マスだけの色", y=.06)
    print("done", round(time.time() - t0, 1))


if __name__ == "__main__":
    main()
