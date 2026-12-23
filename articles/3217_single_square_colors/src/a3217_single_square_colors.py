"""3217 ずれを隣へ分ける塗り方にすると、上下左右のどこにも同じ色のない1マスだけの色は、全体の何%から何%に増えるのか？（色数を減らす絵）

30枚の架空の絵（場の種3213）を、同じ「選んだ16色」で、近い色で塗る・ずれを隣へ分ける、の2通りに塗り、
1マスだけの色の割合を数える。場面の種は、16色をでたらめに置いた絵にだけ使う。
"""
import os
for _k in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_k] = "1"            # 足す順を決めて、流し直しの値をそろえる
import json
import time
import numpy as np
import matplotlib.pyplot as plt
from common import (make_field, picked_colors, paint_near, paint_spread, lone, SPREAD, boot_band, mean_band, field_check, rounded, round_half_up, FIELD_EXPECTED, FIELD_SEED,
                    IMAGES, SIDE, FLAT, RES, DATA, save, BLUE, PURPLE, GRAY, INK)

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


HALF = ((0, 1, 8), (1, 0, 8))                                   # 右と下へ半分ずつ
LESS = tuple((a, b, s / 2) for a, b, s in SPREAD)               # ずれの半分だけ渡す


def lone8(a):
    """ななめも入れた8つの隣に同じ色がないか"""
    h, w = a.shape; p = np.pad(a, 1, constant_values=-1)
    return ~np.any([p[1 + y:h + 1 + y, 1 + x:w + 1 + x] == a for y in (-1, 0, 1) for x in (-1, 0, 1) if y or x], 0)


def pct(X, fn=lone, rows=slice(None)):
    """1マスだけの色の割合（%）。隣は絵の全体で見て、数える行だけを選ぶ"""
    return np.array([100 * fn(a)[rows].mean() for a in X])


def pair(x, y):
    """近い色で塗る x と、ずれを隣へ分ける y の割合・差・倍率"""
    return {"near": share_band(x), "spread": share_band(y), "difference": mean_band(y - x), "ratio": times(y, x), "images_increased": int((y > x).sum())}


def main():
    t0 = time.time(); out = {"field_check": check()}
    F = make_field(); P = picked(F, 16); A, D = near(F, P), paint_spread(F, P); a, d = pct(A), pct(D)
    out["whole"] = pair(a, d); r = d / a
    out["whole"]["ratio_per_image_min_max"] = [r.min(), r.max()]; out["whole"]["difference_per_image_min_max"] = [(d - a).min(), (d - a).max()]
    place = {}
    for nm, s in (("flat", slice(0, FLAT)), ("fine", slice(FLAT, None))):
        place[nm] = (pct(A, rows=s), pct(D, rows=s)); out[nm] = pair(*place[nm])
    del out["flat"]["ratio"]            # 元の割合が0に近く、倍率は意味を持たない
    out["flat"]["images_with_no_single_near"] = int((place["flat"][0] == 0).sum())
    out["increase_from_flat_pct"] = boot_band(lambda x, y, u, v: 100 * FLAT / SIDE * (y - x) / (v - u), *place["flat"], a, d)
    out["cells_near_spread"] = [int(sum(lone(z).sum() for z in A)), int(sum(lone(z).sum() for z in D))]
    write_csv(DATA / "per_image.csv", ["image", "near", "spread", "near_flat", "spread_flat", "near_fine", "spread_fine"],
              [(i + 1, a[i], d[i], place["flat"][0][i], place["flat"][1][i], place["fine"][0][i], place["fine"][1][i]) for i in range(IMAGES)])
    z = np.random.default_rng([3217, 0]).integers(0, 16, (IMAGES, SIDE, SIDE)); out["random_16"] = share_band(pct(z))
    q = 15 / 16; out["random_16_formula"] = 100 * ((SIDE - 2) ** 2 * q ** 4 + 4 * (SIDE - 2) * q ** 3 + 4 * q ** 2) / SIDE ** 2      # 中・ふち・角のマス
    tests = []
    def add(group, nm, x, y):
        tests.append((group, nm) + share_band(x) + share_band(y) + mean_band(y - x) + times(y, x) + (int((y > x).sum()),))
    add("main", "主な置き方", a, d)
    add("rule", "ずれの半分だけ渡す", a, pct(paint_spread(F, P, LESS))); add("rule", "右と下へ半分ずつ", a, pct(paint_spread(F, P, HALF)))
    add("count", "ななめの隣も見る", pct(A, lone8), pct(D, lone8))
    for k in (8, 32):
        Q = picked(F, k); add("colors", f"選んだ{k}色", pct(near(F, Q)), pct(paint_spread(F, Q)))
    for nm, kw in VARY:
        X = make_field(**kw); Q = picked(X, 16); add("kind", nm, pct(near(X, Q)), pct(paint_spread(X, Q)))
    head = ["group", "name", "near", "near_low", "near_high", "spread", "spread_low", "spread_high", "difference", "difference_low", "difference_high", "ratio", "ratio_low", "ratio_high", "images_increased"]
    out["tests"] = [dict(zip(head, t)) for t in tests]; write_csv(RES / "tests.csv", head, tests)
    print("確かめ", round(time.time() - t0, 1), flush=True)
    re = []
    for s in REMAKE:
        X = make_field(s); Q = picked(X, 16, s); x, y = pct(near(X, Q)), pct(paint_spread(X, Q)); re.append((s, x.mean(), y.mean(), (y - x).mean(), y.mean() / x.mean(), int((y > x).sum())))
    head = ["seed", "near", "spread", "difference", "ratio", "images_increased"]
    out["remake"] = [dict(zip(head, t)) for t in re]; write_csv(RES / "remake.csv", head, re)
    save_json("a3217_main.json", out); print("計算", round(time.time() - t0, 1), flush=True)

    # ---- 図1：全体と場所ごと ----
    fig, ax = plt.subplots(figsize=(9, 4.7))
    for j, (key, c, lab) in enumerate((("near", BLUE, "近い色で塗る"), ("spread", PURPLE, "ずれを隣へ分ける"))):
        for i, nm in enumerate(("whole", "flat", "fine")):
            z = out[nm][key]; x = i + (j - .5) * .38; ax.bar(x, z[0], .36, color=c, label=lab if i == 0 else None)
            ax.errorbar(x, z[0], [[z[0] - z[1]], [z[2] - z[0]]], fmt="none", ecolor=INK, lw=1, capsize=3); ax.text(x, z[2] + .5, fmt(z[0]) + "%", ha="center", fontsize=9.5)
    ax.set_xticks([0, 1, 2]); ax.set_xticklabels(["絵の全体", "なだらかな所（上の77行）", "細かい所（下の51行）"]); ax.set_ylim(0, 33); ax.set_ylabel("1マスだけの色の割合（%）"); ax.legend(frameon=False, fontsize=9.5, loc="upper right", ncol=2)
    ax.set_title("ずれを隣へ分けて増えた1マスだけの色は、多くがなだらかな所にある")
    save(fig, "a3217_whole_and_place.png", SRC + "。どちらも同じ「選んだ16色」。細い線は平均の95%の幅")

    # ---- 図2：確かめ ----
    fig, ax = plt.subplots(figsize=(9.6, 6)); y = np.arange(len(tests))[::-1]; v = np.array([t[2:14] for t in tests], float)
    ax.hlines(y, v[:, 0], v[:, 3], color=GRAY, lw=1, zorder=1)
    for c, col, mk, lab in ((0, BLUE, "o", "近い色で塗る"), (3, PURPLE, "D", "ずれを隣へ分ける")):
        ax.errorbar(v[:, c], y, xerr=[v[:, c] - v[:, c + 1], v[:, c + 2] - v[:, c]], fmt=mk, color=col, ecolor=INK, elinewidth=1, capsize=3, label=lab)
    for yi, t in zip(y, v):
        ax.text(33.5, yi, f"{fmt(t[9], 2)}倍", fontsize=9.5, va="center", ha="right"); ax.text(39.5, yi, f"＋{fmt(t[6], 2)}", fontsize=9.5, va="center", ha="right")
    ax.text(33.5, len(tests) - .3, "倍率", fontsize=9.5, ha="right"); ax.text(39.5, len(tests) - .3, "差（ポイント）", fontsize=9.5, ha="right")
    ax.set_yticks(y); ax.set_yticklabels([t[1] for t in tests]); ax.set_xlim(0, 40); ax.set_xticks(range(0, 31, 5)); ax.set_ylim(-.6, len(tests) + .3); ax.set_xlabel("1マスだけの色の割合（%）")
    ax.legend(frameon=False, fontsize=9.5, loc="upper center", bbox_to_anchor=(.4, -.1), ncol=2); ax.set_title(f"置いた範囲ではどれも増えるが、倍率は{fmt(v[:, 9].min(), 2)}〜{fmt(v[:, 9].max(), 2)}倍と大きく動く")
    save(fig, "a3217_tests.png", SRC + "。細い線は95%の幅", y=-.03)

    # ---- 図3：見本 ----
    fig, axs = plt.subplots(2, 3, figsize=(9.6, 6.6), gridspec_kw={"hspace": .16, "wspace": .06}); s = (slice(28, 92), slice(32, 96))
    picture(axs[0, 0], F[0][s], "元の絵"); picture(axs[0, 1], P[0][A[0]][s], "近い色で塗る"); picture(axs[0, 2], P[0][D[0]][s], "ずれを隣へ分ける")
    picture(axs[1, 0], P[0].reshape(4, 4, 3), "使った16色"); dots(axs[1, 1], lone(A[0])[s], "1マスだけの色（近い色で塗る）"); dots(axs[1, 2], lone(D[0])[s], "1マスだけの色（隣へ分ける）")
    save(fig, "a3217_sample.png", SRC + "。1枚目の真ん中あたりの64×64マス。黒が1マスだけの色", y=.06)
    print("done", round(time.time() - t0, 1))


if __name__ == "__main__":
    main()
