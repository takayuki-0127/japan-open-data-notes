"""3213 絵の色の集まりから選んだ16色と、色を等しく区切った64色とでは、色のずれの平均はどちらがどれだけ小さいのか？（色数を減らす絵）

30枚の架空の絵（場の種3213）を、選んだ16色と等しい64色の近い色で塗り、色のずれの平均を絵ごとに比べる。
場所（なだらかな所・細かい所）、色の数、絵の作り方、種を変えた作り直しでも数える。場面の種は使わない。
全部のマスがでたらめな色の絵だけは、種 [3213, 9] で引く。
"""
import os
for _k in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_k] = "1"            # 足す順を決めて、流し直しの値をそろえる
import json
import time
import numpy as np
import matplotlib.pyplot as plt
from common import (make_field, equal_colors, picked_colors, paint_near, gap, boot_band, mean_band, field_check, rounded, round_half_up, FIELD_EXPECTED, FIELD_SEED,
                    IMAGES, SIDE, FLAT, RES, DATA, save, BLUE, ORANGE, GRAY, INK)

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


def near_gaps(F, P):
    """近い色で塗ったときの色のずれ［枚×行×列］。P は色の束［枚×色の数×3］"""
    return np.stack([gap(F[i], P[i][paint_near(F[i], P[i])]) for i in range(len(F))])


def picked(F, k, seed=FIELD_SEED, turn=0, rounds=30):
    """絵ごとに、絵の色から選んだ k 色"""
    return np.stack([picked_colors(F[i].reshape(-1, 3), k, i, seed, turn, rounds) for i in range(len(F))])


def even(F, m):
    """等しく区切った m×m×m 色を、絵の枚数だけ並べる"""
    return np.stack([equal_colors(m)] * len(F))


def swatch(ax, pal):
    """使う色の小さな列"""
    n = len(pal); w = 16 if n > 16 else n; h = -(-n // w); g = np.ones((h, w, 3)); g.reshape(-1, 3)[:n] = pal
    ax.imshow(g, interpolation="nearest", aspect="auto"); ax.set_xticks([]); ax.set_yticks([])
    for s in ax.spines.values():
        s.set_visible(False)


def picture(ax, img, title):
    ax.imshow(np.clip(img, 0, 1), interpolation="nearest"); ax.set_xticks([]); ax.set_yticks([]); ax.set_title(title, fontsize=11)
    for s in ax.spines.values():
        s.set_visible(True)


def main():
    t0 = time.time(); out = {"field_check": check()}
    F = make_field(); P16, E64 = picked(F, 16), even(F, 4)
    a, b = near_gaps(F, P16), near_gaps(F, E64); A, B = a.mean((1, 2)), b.mean((1, 2))
    out["main"] = {"picked16": mean_band(A), "even64": mean_band(B), "difference": mean_band(A - B), "ratio": times(A, B),
                   "images_picked_smaller": int((A < B).sum()), "ratio_per_image_min_max": [(A / B).min(), (A / B).max()]}
    out["formula"] = {"even64_mean_if_uniform": (np.sqrt(3) / 4 + np.log(2 + np.sqrt(3)) / 2 - np.pi / 24) / 2 / 4,
                      "even64_max": np.sqrt(3) / 8}
    place = {}
    for nm, s in (("smooth", slice(0, FLAT)), ("fine", slice(FLAT, SIDE))):
        x, y = a[:, s].mean((1, 2)), b[:, s].mean((1, 2))
        place[nm] = {"picked16": mean_band(x), "even64": mean_band(y), "ratio": times(x, y), "images_picked_smaller": int((x < y).sum())}
    out["by_place"] = place
    used = np.array([len(np.unique(paint_near(F[i], E64[i]))) for i in range(IMAGES)])
    out["even64_colors_used"] = mean_band(used); out["even64_colors_used_min_max"] = [int(used.min()), int(used.max())]
    write_csv(DATA / "per_image.csv", ["image", "picked16", "even64", "picked16_smooth", "even64_smooth", "picked16_fine", "even64_fine", "even64_colors_used"],
              [(i + 1, A[i], B[i], a[i, :FLAT].mean(), b[i, :FLAT].mean(), a[i, FLAT:].mean(), b[i, FLAT:].mean(), used[i]) for i in range(IMAGES)])
    # 色の数を変える
    line = []
    for k in (4, 8, 16, 32, 64):
        line.append(("picked", k) + mean_band(A if k == 16 else near_gaps(F, picked(F, k)).mean((1, 2))))
    for m in (2, 3, 4, 5, 6):
        line.append(("even", m ** 3) + mean_band(near_gaps(F, even(F, m)).mean((1, 2))))
    out["by_colors"] = [dict(way=w, colors=k, gap=[x, lo, hi]) for w, k, x, lo, hi in line]
    write_csv(RES / "by_colors.csv", ["way", "colors", "gap", "low", "high"], line)
    print("色の数", round(time.time() - t0, 1), flush=True)

    # 絵の作り方を変える
    def pair(G, seed=FIELD_SEED):
        x, y = near_gaps(G, picked(G, 16, seed)).mean((1, 2)), near_gaps(G, even(G, 4)).mean((1, 2))
        return x, y
    kinds = [("主な絵", A, B)]
    for nm, kw in VARY:
        kinds.append((nm,) + pair(make_field(**kw)))
    kinds.append(("全部でたらめな色",) + pair(np.random.default_rng([3213, 9]).random((IMAGES, SIDE, SIDE, 3))))
    rows = [(nm, x.mean(), y.mean()) + times(x, y) + (int((x < y).sum()),) for nm, x, y in kinds]
    out["by_kind"] = [dict(kind=r[0], picked16=r[1], even64=r[2], ratio=r[3:6], images_picked_smaller=r[6]) for r in rows]
    write_csv(RES / "by_kind.csv", ["kind", "picked16", "even64", "ratio", "low", "high", "images_picked_smaller"], rows)
    print("絵の作り方", round(time.time() - t0, 1), flush=True)
    # 作り直し5通り
    re = []
    for s in REMAKE:
        G = make_field(s); x, y = near_gaps(G, picked(G, 16, s)), near_gaps(G, even(G, 4)); u, v = x.mean((1, 2)), y.mean((1, 2))
        re.append((s, u.mean(), v.mean(), u.mean() / v.mean(), int((u < v).sum()), x[:, :FLAT].mean() / y[:, :FLAT].mean(), x[:, FLAT:].mean() / y[:, FLAT:].mean()))
    out["remake"] = [dict(zip(("seed", "picked16", "even64", "ratio", "images_picked_smaller", "ratio_smooth", "ratio_fine"), r)) for r in re]
    write_csv(RES / "remake.csv", ["seed", "picked16", "even64", "ratio", "images_picked_smaller", "ratio_smooth", "ratio_fine"], re)
    # 選び方の手順で動く分
    out["start_changed"] = [near_gaps(F, picked(F, 16, turn=t)).mean() for t in range(1, 6)]
    out["rounds_changed"] = {str(r): near_gaps(F, picked(F, 16, rounds=r)).mean() for r in (10, 30, 200)}
    with open(RES / "a3213_main.json", "w", encoding="utf-8") as f:
        json.dump(tidy_num(out), f, ensure_ascii=False, indent=1)
    print("計算", round(time.time() - t0, 1), flush=True)

    # ---- 図1：全体と場所ごと ----
    fig, ax = plt.subplots(figsize=(8.4, 4.4)); g = [out["main"], place["smooth"], place["fine"]]
    for j, (key, c, lab) in enumerate((("picked16", BLUE, "絵の色から選んだ16色"), ("even64", ORANGE, "等しく区切った64色"))):
        v = np.array([z[key] for z in g]); x = np.arange(3) + (j - .5) * .36
        ax.bar(x, v[:, 0], .34, color=c, label=lab)
        ax.errorbar(x, v[:, 0], [v[:, 0] - v[:, 1], v[:, 2] - v[:, 0]], fmt="none", ecolor=INK, lw=1, capsize=3)
        for xi, z in zip(x, v):
            ax.text(xi, z[2] + .003, fmt(z[0]), ha="center", fontsize=9.5)
    ax.set_xticks(range(3)); ax.set_xticklabels(["絵の全体", "なだらかな所\n（上の77行）", "細かい所\n（下の51行）"]); ax.set_ylim(0, .2)
    ax.set_ylabel("色のずれの平均"); ax.legend(frameon=False, fontsize=9.5, loc="upper left")
    ax.set_title("全体では選んだ16色、細かい所では等しい64色のずれが小さい")
    save(fig, "a3213_whole_and_place.png", SRC + "。細い線は平均の95%の幅")

    # ---- 図2：絵の作り方 ----
    fig, ax = plt.subplots(figsize=(9, 5)); od = sorted(rows, key=lambda r: r[3]); y = np.arange(len(od))
    for yi, r in zip(y, od):
        ax.plot([r[1], r[2]], [yi, yi], color=GRAY, lw=1.5, zorder=1)
        ax.text(.212, yi, f"{fmt(r[3])}倍", va="center", fontsize=9.5, color=INK, fontweight="bold" if r[3] > 1 else "normal")
    ax.scatter([r[1] for r in od], y, s=60, color=BLUE, label="絵の色から選んだ16色", zorder=3)
    ax.scatter([r[2] for r in od], y, s=60, color=ORANGE, marker="s", label="等しく区切った64色", zorder=2)
    ax.set_yticks(y); ax.set_yticklabels([r[0] for r in od]); ax.set_xlim(0, .235); ax.set_ylim(-.6, len(od) + .15)
    ax.text(.212, len(od) - .35, "選んだ16色÷\n等しい64色", fontsize=8.5, va="center")
    ax.set_xlabel("色のずれの平均"); ax.legend(frameon=False, fontsize=9.5, loc="upper center", bbox_to_anchor=(.45, -.13), ncol=2)
    ax.set_title("絵の作り方しだいで、どちらのずれが小さいかは入れかわる")
    save(fig, "a3213_by_kind.png", SRC + "。どの作り方も30枚の平均", y=-.08)

    # ---- 図3：色の数 ----
    fig, ax = plt.subplots(figsize=(8.4, 4.6))
    for w, c, mk, lab in (("picked", BLUE, "o", "絵の色から選んだ色"), ("even", ORANGE, "s", "等しく区切った色")):
        v = np.array([r[1:] for r in line if r[0] == w], float)
        ax.errorbar(v[:, 0], v[:, 1], [v[:, 1] - v[:, 2], v[:, 3] - v[:, 1]], color=c, marker=mk, ecolor=INK, elinewidth=1, capsize=3, label=lab)
        for z in v:
            ax.annotate(f"{int(z[0])}色 {fmt(z[1])}", (z[0], z[1]), xytext=(0, -20) if w == "picked" else (4, 11), textcoords="offset points", fontsize=8.5, ha="center" if w == "picked" else "left")
    ax.axhline(A.mean(), color=INK, ls=":", lw=1); ax.text(3.2, A.mean() + .003, "選んだ16色のずれ", fontsize=8.5, ha="left")
    ax.set_xscale("log", base=2); ax.set_xticks([4, 8, 16, 32, 64, 128, 256]); ax.set_xticklabels([4, 8, 16, 32, 64, 128, 256]); ax.set_xlim(3, 340); ax.set_ylim(0, .27)
    ax.set_xlabel("色の数（目盛りは2倍ずつ）"); ax.set_ylabel("色のずれの平均"); ax.legend(frameon=False, fontsize=9.5)
    ax.set_title("この場の選んだ16色のずれは、等しい64色と125色の間")
    save(fig, "a3213_by_colors.png", SRC + "。細い線は平均の95%の幅")

    # ---- 図4：見本 ----
    fig, axs = plt.subplots(2, 3, figsize=(10, 4.3), gridspec_kw={"height_ratios": [6, 1], "hspace": .08}); e = equal_colors(4)
    u64 = e[np.unique(paint_near(F[0], e))]
    picture(axs[0, 0], F[0], "元の絵（1枚目）"); axs[1, 0].axis("off")
    for j, (p, tt, sw) in enumerate(((P16[0], f"選んだ16色（ずれ{fmt(A[0])}）", P16[0]), (e, f"等しい64色（ずれ{fmt(B[0])}）", u64)), 1):
        picture(axs[0, j], p[paint_near(F[0], p)], tt); swatch(axs[1, j], sw)
        axs[1, j].set_xlabel("使った16色" if j == 1 else f"64色のうち、この絵で使われた{len(u64)}色", fontsize=9)
    save(fig, "a3213_sample.png", SRC)
    print("done", round(time.time() - t0, 1))


if __name__ == "__main__":
    main()
