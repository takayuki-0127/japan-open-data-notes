"""3216 ずれを隣へ分ける塗り方にすると、1マスごとの色のずれは何割増え、4×4マスの平均で見たずれは何割減るのか？（色数を減らす絵）

30枚の架空の絵（場の種3213）を、同じ「選んだ16色」で、近い色で塗る・ずれを隣へ分ける、の2通りに塗る。
1マスごとと、b×bマスの平均どうしの色のずれを比べる。場面の種は使わない。
"""
import os
for _k in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_k] = "1"            # 足す順を決めて、流し直しの値をそろえる
import json
import time
import numpy as np
import matplotlib.pyplot as plt
from common import (make_field, picked_colors, paint_near, paint_spread, block_mean, gap, SPREAD, boot_band, mean_band, field_check, rounded, round_half_up, FIELD_EXPECTED, FIELD_SEED,
                    IMAGES, RES, DATA, save, BLUE, PURPLE, INK)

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


def write_csv(path, head, rows):
    with open(path, "w", encoding="utf-8") as f:
        f.write(",".join(head) + "\n")
        for r in rows:
            f.write(",".join(fmt(x) if isinstance(x, (float, np.floating)) else str(x) for x in r) + "\n")


def check():
    got = rounded(field_check())
    return {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}


def picked(F, k, seed=FIELD_SEED, turn=0, rounds=30):
    """絵ごとに、絵の色から選んだ k 色"""
    return np.stack([picked_colors(F[i].reshape(-1, 3), k, i, seed, turn, rounds) for i in range(len(F))])


def picture(ax, img, title):
    ax.imshow(np.clip(img, 0, 1), interpolation="nearest"); ax.set_xticks([]); ax.set_yticks([]); ax.set_title(title, fontsize=11)
    for s in ax.spines.values():
        s.set_visible(True)


HALF = ((0, 1, 8), (1, 0, 8))                                   # 右と下へ半分ずつ
LESS = tuple((a, b, s / 2) for a, b, s in SPREAD)               # ずれの半分だけ渡す


def light(v):
    """色の値（0〜1）を光の量にする"""
    return np.where(v <= .04045, v / 12.92, ((np.maximum(v, 0) + .055) / 1.055) ** 2.4)


def seen(F, P, A, b, rows=slice(None), fn=lambda v: v):
    """b×b マスの平均どうしの色のずれ（絵ごとの平均）。b=1 は1マスごと"""
    return np.array([gap(block_mean(fn(F[i][rows]), b), block_mean(fn(P[i][A[i]][rows]), b)).mean() for i in range(len(F))])


def near(F, P):
    return np.stack([paint_near(F[i], P[i]) for i in range(len(F))])


def main():
    t0 = time.time(); out = {"field_check": check()}
    F = make_field(); P = picked(F, 16); A, D = near(F, P), paint_spread(F, P)
    wide = {b: (seen(F, P, A, b), seen(F, P, D, b)) for b in (1, 2, 4, 8, 16)}
    for b, nm in ((1, "one_cell"), (4, "four_by_four")):
        x, y = wide[b]; r = y / x
        out[nm] = {"near": mean_band(x), "spread": mean_band(y), "difference": mean_band(y - x), "ratio": times(y, x), "images_spread_larger": int((y > x).sum()), "ratio_per_image_min_max": [r.min(), r.max()]}
    rows = [(b, x.mean(), y.mean()) + times(y, x) + (int((y > x).sum()),) for b, (x, y) in wide.items()]
    head = ["block", "near", "spread", "ratio", "low", "high", "images_spread_larger"]
    out["by_block"] = [dict(zip(head, z)) for z in rows]; write_csv(RES / "by_block.csv", head, rows)
    out["ratio16_minus_ratio8"] = boot_band(lambda a, b, c, d: b / a - d / c, wide[16][0], wide[16][1], wide[8][0], wide[8][1])
    write_csv(DATA / "per_image.csv", ["image", "near_1", "spread_1", "near_4", "spread_4"], [(i + 1, wide[1][0][i], wide[1][1][i], wide[4][0][i], wide[4][1][i]) for i in range(IMAGES)])
    place = []
    for nm, s in (("なだらかな所", slice(0, 76)), ("細かい所", slice(80, 128))):
        for b in (1, 2, 4):
            x, y = seen(F, P, A, b, s), seen(F, P, D, b, s); place.append((nm, b, x.mean(), y.mean()) + times(y, x))
    head = ["place", "block", "near", "spread", "ratio", "low", "high"]
    out["by_place"] = [dict(zip(head, z)) for z in place]; write_csv(RES / "by_place.csv", head, place)
    print("主な値", round(time.time() - t0, 1), flush=True)
    # 渡し方・色の数・平均のしかた・絵の作り方
    tests = []
    def add(group, nm, X, Q, a, d, fn=lambda v: v):
        x1, y1, x4, y4 = seen(X, Q, a, 1, fn=fn), seen(X, Q, d, 1, fn=fn), seen(X, Q, a, 4, fn=fn), seen(X, Q, d, 4, fn=fn)
        tests.append((group, nm) + times(y1, x1) + times(y4, x4) + (int((y1 > x1).sum()), int((y4 < x4).sum())))
    add("main", "主な置き方", F, P, A, D)
    add("rule", "右と下へ半分ずつ", F, P, A, paint_spread(F, P, HALF)); add("rule", "ずれの半分だけ渡す", F, P, A, paint_spread(F, P, LESS)); add("rule", "0〜1に切らない", F, P, A, paint_spread(F, P, clip=False))
    for k in (8, 32):
        Q = picked(F, k); add("colors", f"選んだ{k}色", F, Q, near(F, Q), paint_spread(F, Q))
    add("light", "光の量にして平均", F, P, A, D, light)
    print("渡し方", round(time.time() - t0, 1), flush=True)
    for nm, kw in VARY:
        X = make_field(**kw); Q = picked(X, 16); add("kind", nm, X, Q, near(X, Q), paint_spread(X, Q))
    head = ["group", "name", "ratio1", "low1", "high1", "ratio4", "low4", "high4", "images_larger_1", "images_smaller_4"]
    out["tests"] = [dict(zip(head, z)) for z in tests]; write_csv(RES / "tests.csv", head, tests)
    print("絵の作り方", round(time.time() - t0, 1), flush=True)
    re = []
    for s in REMAKE:
        X = make_field(s); Q = picked(X, 16, s); a, d = near(X, Q), paint_spread(X, Q); x1, y1, x4, y4 = seen(X, Q, a, 1), seen(X, Q, d, 1), seen(X, Q, a, 4), seen(X, Q, d, 4)
        re.append((s, x1.mean(), y1.mean(), y1.mean() / x1.mean(), x4.mean(), y4.mean(), y4.mean() / x4.mean(), int((y1 > x1).sum()), int((y4 < x4).sum())))
    head = ["seed", "near_1", "spread_1", "ratio1", "near_4", "spread_4", "ratio4", "images_larger_1", "images_smaller_4"]
    out["remake"] = [dict(zip(head, z)) for z in re]; write_csv(RES / "remake.csv", head, re)
    with open(RES / "a3216_main.json", "w", encoding="utf-8") as f:
        json.dump(tidy_num(out), f, ensure_ascii=False, indent=1)
    print("計算", round(time.time() - t0, 1), flush=True)

    # ---- 図1：1マスと4×4マス ----
    fig, ax = plt.subplots(figsize=(8.4, 4.4))
    for j, (key, c, lab) in enumerate((("near", BLUE, "近い色で塗る"), ("spread", PURPLE, "ずれを隣へ分ける"))):
        for i, nm in enumerate(("one_cell", "four_by_four")):
            z = out[nm][key]; x = i + (j - .5) * .36; ax.bar(x, z[0], .34, color=c, label=lab if i == 0 else None)
            ax.errorbar(x, z[0], [[z[0] - z[1]], [z[2] - z[0]]], fmt="none", ecolor=INK, lw=1, capsize=3)
            ax.text(x, z[2] + .003, fmt(z[0]) + (f"\n（{fmt(out[nm]['ratio'][0])}倍）" if j else ""), ha="center", fontsize=9.5)
    ax.set_xticks([0, 1]); ax.set_xticklabels(["1マスごと", "4×4マスの平均どうし"]); ax.set_ylim(0, .165); ax.set_ylabel("色のずれの平均"); ax.legend(frameon=False, fontsize=9.5)
    ax.set_title("ずれを隣へ分けると、1マスでは増え、4×4マスの平均では減る")
    save(fig, "a3216_one_and_four.png", SRC + "。どちらも同じ「選んだ16色」。細い線は平均の95%の幅")

    # ---- 図2：見る広さ ----
    fig, ax = plt.subplots(figsize=(8.8, 4.7)); v = np.array(rows, float); x = np.arange(5)
    ax.errorbar(x, v[:, 3], [v[:, 3] - v[:, 4], v[:, 5] - v[:, 3]], color=PURPLE, marker="o", ecolor=INK, elinewidth=1, capsize=3, label="絵の全体")
    for nm, ls, mk, dy in (("なだらかな所", "--", "^", -15), ("細かい所", ":", "s", 8)):
        z = np.array([t[4] for t in place if t[0] == nm]); ax.plot(x[:3], z, color=PURPLE, ls=ls, marker=mk, mfc="white", label=nm + "（1・2・4マスだけ）")
    for xi, z in zip(x, v):
        ax.annotate(fmt(z[3]), (xi, z[3]), xytext=(-9, -3) if xi == 0 else (9, 4), textcoords="offset points", fontsize=9, ha="right" if xi == 0 else "left",
                    bbox=dict(facecolor="white", edgecolor="none", pad=1), zorder=6)
    ax.axhline(1, color=INK, ls=":", lw=1.2); ax.text(4.35, 1.012, "1倍（同じ）", ha="right", fontsize=9)
    ax.set_xticks(x); ax.set_xticklabels(["1マス", "2×2", "4×4", "8×8", "16×16"]); ax.set_xlim(-.45, 4.5); ax.set_ylim(0, 1.6); ax.set_xlabel("平均を取る四方の広さ"); ax.set_ylabel("ずれを隣へ分けたときの倍率"); ax.legend(frameon=False, fontsize=9.5)
    ax.set_title("この場で増えるのは1マスごとのときだけで、2×2マスからは減る")
    save(fig, "a3216_by_block.png", SRC + "。近い色で塗った値を1倍とする。細い線は95%の幅")

    # ---- 図3：確かめ ----
    fig, axs = plt.subplots(1, 2, figsize=(11, 5.6), sharey=True, gridspec_kw={"wspace": .1}); y = np.arange(len(tests))[::-1]
    for ax, c, tt, lim in ((axs[0], 2, "1マスごと", (.9, 1.5)), (axs[1], 5, "4×4マスの平均どうし", (.5, 1.1))):
        z = np.array([t[c:c + 3] for t in tests], float); ax.errorbar(z[:, 0], y, xerr=[z[:, 0] - z[:, 1], z[:, 2] - z[:, 0]], fmt="o", color=PURPLE, ecolor=INK, elinewidth=1, capsize=3, label="ずれを隣へ分ける÷近い色で塗る")
        for yi, t in zip(y, z):
            ax.text(t[2] + .012, yi, fmt(t[0]), fontsize=9, va="center")
        ax.axvline(1, color=INK, ls=":", lw=1.2); ax.set_xlim(*lim); ax.set_title(tt, fontsize=12); ax.set_xlabel("ずれを隣へ分けたときの倍率（点線は1倍）")
    axs[0].legend(frameon=False, fontsize=9.5, loc="upper center", bbox_to_anchor=(1.05, -.1))
    axs[0].set_yticks(y); axs[0].set_yticklabels([t[1] for t in tests]); fig.suptitle("渡し方や絵を変えても、置いた範囲では1マスで増え、4×4で減る", y=.97, fontsize=13)
    save(fig, "a3216_tests.png", SRC + "。細い線は95%の幅", y=-.05)

    # ---- 図4：見本（細かさが見えるよう一部を大きくする） ----
    fig, axs = plt.subplots(2, 3, figsize=(9.6, 6.6), gridspec_kw={"hspace": .16, "wspace": .06}); s = (slice(28, 92), slice(32, 96))
    for j, (X, tt) in enumerate(((F[0], "元の絵"), (P[0][A[0]], "近い色で塗る"), (P[0][D[0]], "ずれを隣へ分ける"))):
        picture(axs[0, j], X[s], tt); picture(axs[1, j], block_mean(X[s], 4), tt + "（4×4の平均）")
    save(fig, "a3216_sample.png", SRC + "。1枚目の真ん中あたりの64×64マス")
    print("done", round(time.time() - t0, 1))


if __name__ == "__main__":
    main()
