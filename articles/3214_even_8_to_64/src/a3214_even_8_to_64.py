"""3214 色を等しく区切るとき、色の数を8色から64色へ8倍にすると、色のずれの平均は半分になるのか？（色数を減らす絵）

30枚の架空の絵（場の種3213）を、等しく区切った8・27・64・125・216・512色で塗り、式の値と並べる。
絵の色から選んだ8色と64色でも同じ倍率を数える。場面の種は使わない。
式の確かめに使う、全部のマスがでたらめな色の絵は、種 [3213, 9] で引く。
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


def picture(ax, img, title):
    ax.imshow(np.clip(img, 0, 1), interpolation="nearest"); ax.set_xticks([]); ax.set_yticks([]); ax.set_title(title, fontsize=11)
    for s in ax.spines.values():
        s.set_visible(True)


def main():
    t0 = time.time(); out = {"field_check": check()}
    unit = (np.sqrt(3) / 4 + np.log(2 + np.sqrt(3)) / 2 - np.pi / 24) / 2      # 1辺1の立方体の真ん中からの平均
    F = make_field(); E = {m: near_gaps(F, even(F, m)) for m in (2, 3, 4, 5, 6, 8)}; G = {m: E[m].mean((1, 2)) for m in E}
    out["formula"] = {"unit_mean": unit, "mean": {str(m ** 3): unit / m for m in E}, "max": {str(m ** 3): np.sqrt(3) / 2 / m for m in E}, "ratio_8_to_64": .5}
    r = G[4] / G[2]
    out["main"] = {"even8": mean_band(G[2]), "even64": mean_band(G[4]), "ratio": times(G[4], G[2]), "half_or_less_images": int((r <= .5).sum()),
                   "ratio_per_image_min_max": [r.min(), r.max()], "gap_from_half": mean_band(G[4] - G[2] / 2),
                   "largest_gap_seen": {"8": E[2].max(), "64": E[4].max()}}
    line = [(m ** 3,) + mean_band(G[m]) + (unit / m,) for m in E]
    out["by_colors"] = [dict(colors=z[0], gap=z[1:4], formula=z[4]) for z in line]; out["ratio_64_to_512"] = times(G[8], G[4])
    write_csv(RES / "by_colors.csv", ["colors", "gap", "low", "high", "formula"], line)
    out["by_place"] = {nm: {"even8": mean_band(E[2][:, s].mean((1, 2))), "even64": mean_band(E[4][:, s].mean((1, 2))), "ratio": times(E[4][:, s].mean((1, 2)), E[2][:, s].mean((1, 2)))}
                       for nm, s in (("smooth", slice(0, FLAT)), ("fine", slice(FLAT, SIDE)))}
    # 絵の色から選ぶとき
    def pick(X, seed=FIELD_SEED):
        return near_gaps(X, picked(X, 8, seed)).mean((1, 2)), near_gaps(X, picked(X, 64, seed)).mean((1, 2))
    p8, p64 = pick(F); q = p64 / p8
    out["picked"] = {"picked8": mean_band(p8), "picked64": mean_band(p64), "ratio": times(p64, p8), "half_or_less_images": int((q <= .5).sum()), "ratio_per_image_min_max": [q.min(), q.max()]}
    write_csv(DATA / "per_image.csv", ["image", "even8", "even64", "even_ratio", "picked8", "picked64", "picked_ratio"],
              [(i + 1, G[2][i], G[4][i], r[i], p8[i], p64[i], q[i]) for i in range(IMAGES)])
    print("主な値", round(time.time() - t0, 1), flush=True)
    # 絵の作り方を変える（全部でたらめな色は、式の確かめ）
    kinds = [("主な絵", G[2], G[4], p8, p64)]
    for nm, kw in VARY + [("全部でたらめな色", None)]:
        X = make_field(**kw) if kw is not None else np.random.default_rng([3213, 9]).random((IMAGES, SIDE, SIDE, 3))
        kinds.append((nm, near_gaps(X, even(X, 2)).mean((1, 2)), near_gaps(X, even(X, 4)).mean((1, 2))) + pick(X))
    rows = [(k[0], k[1].mean(), k[2].mean()) + times(k[2], k[1]) + (int((k[2] / k[1] <= .5).sum()), k[3].mean(), k[4].mean()) + times(k[4], k[3]) for k in kinds]
    head = ["kind", "even8", "even64", "even_ratio", "even_low", "even_high", "even_half_or_less_images", "picked8", "picked64", "picked_ratio", "picked_low", "picked_high"]
    out["by_kind"] = [dict(zip(head, z)) for z in rows]; write_csv(RES / "by_kind.csv", head, rows)
    print("絵の作り方", round(time.time() - t0, 1), flush=True)
    re = []
    for s in REMAKE:
        X = make_field(s); a, b = (near_gaps(X, even(X, m)).mean((1, 2)) for m in (2, 4)); c, d = pick(X, s)
        re.append((s, a.mean(), b.mean(), b.mean() / a.mean(), int((b / a <= .5).sum()), c.mean(), d.mean(), d.mean() / c.mean()))
    head = ["seed", "even8", "even64", "even_ratio", "even_half_or_less_images", "picked8", "picked64", "picked_ratio"]
    out["remake"] = [dict(zip(head, z)) for z in re]; write_csv(RES / "remake.csv", head, re)
    with open(RES / "a3214_main.json", "w", encoding="utf-8") as f:
        json.dump(tidy_num(out), f, ensure_ascii=False, indent=1)
    print("計算", round(time.time() - t0, 1), flush=True)

    # ---- 図1：色の数とずれ、式 ----
    fig, ax = plt.subplots(figsize=(8.4, 4.6)); v = np.array(line)
    ax.plot(v[:, 0], v[:, 4], color=GRAY, marker="D", ms=6, ls="--", label="式の値（色がどこも同じ割合で散らばるとき）")
    ax.errorbar(v[:, 0], v[:, 1], [v[:, 1] - v[:, 2], v[:, 3] - v[:, 1]], color=ORANGE, marker="s", ms=5, ecolor=INK, elinewidth=1, capsize=3, label="等しく区切った色（30枚の平均）")
    for z in v:
        ax.annotate(f"{int(z[0])}色 {fmt(z[1])}", (z[0], z[1]), xytext=(6, 7), textcoords="offset points", fontsize=9)
    ax.set_xscale("log", base=2); ax.set_xticks([8, 16, 32, 64, 128, 256, 512]); ax.set_xticklabels([8, 16, 32, 64, 128, 256, 512]); ax.set_xlim(6.5, 900); ax.set_ylim(0, .28)
    ax.set_xlabel("色の数（目盛りは2倍ずつ）"); ax.set_ylabel("色のずれの平均"); ax.legend(frameon=False, fontsize=9.5)
    ax.set_title("8倍にすると、式ではちょうど半分、この場ではほぼ半分")
    save(fig, "a3214_even_and_formula.png", SRC + "。細い線は平均の95%の幅")

    # ---- 図2：1枚ごと ----
    fig, ax = plt.subplots(figsize=(8.4, 3.9)); g = np.random.default_rng(1)
    for y0, z, c, mk, k in ((1, r, ORANGE, "s", "ratio"), (0, q, BLUE, "o", "ratio")):
        ax.scatter(z, y0 + g.uniform(-.16, .16, IMAGES), s=26, color=c, marker=mk, alpha=.75, edgecolor="none", label=("等しく区切った色" if y0 else "絵の色から選んだ色") + "（点は1枚）")
        m, lo, hi = out["main" if y0 else "picked"][k]; ax.plot([lo, hi], [y0 + .29] * 2, color=INK, lw=1.4); ax.plot(m, y0 + .29, "|", color=INK, ms=10)
        ax.text(m, y0 + .36, f"{fmt(m)}倍", ha="center", fontsize=9.5)
    ax.axvline(.5, color=INK, ls=":", lw=1.2); ax.text(.503, -.42, "半分", fontsize=9.5)
    ax.set_yticks([0, 1]); ax.set_yticklabels(["選んだ\n8→64色", "等しい\n8→64色"]); ax.set_ylim(-.5, 1.62); ax.set_xlim(.33, .67)
    ax.set_xlabel("色の数を8倍にしたときの、色のずれの倍率"); ax.legend(frameon=False, fontsize=9, loc="upper center", bbox_to_anchor=(.5, -.18), ncol=2)
    ax.set_title("1枚ごとに見ると、半分ちょうどとは限らない")
    save(fig, "a3214_per_image.png", SRC + "。横の細い線は30枚の平均どうしの倍率の95%の幅。点の上下は重なりを避けるためのずらし", y=-.13)

    # ---- 図3：絵の作り方 ----
    fig, ax = plt.subplots(figsize=(9, 4.9)); y = np.arange(len(rows))[::-1]; w = np.array([z[3:6] for z in rows]); u = np.array([z[9:12] for z in rows])
    ax.errorbar(w[:, 0], y + .13, xerr=[w[:, 0] - w[:, 1], w[:, 2] - w[:, 0]], fmt="s", color=ORANGE, ecolor=INK, elinewidth=1, capsize=3, label="等しく区切った色")
    ax.errorbar(u[:, 0], y - .13, xerr=[u[:, 0] - u[:, 1], u[:, 2] - u[:, 0]], fmt="o", color=BLUE, ecolor=INK, elinewidth=1, capsize=3, label="絵の色から選んだ色")
    for yi, a, b in zip(y, w, u):
        ax.text(.595, yi + .15, fmt(a[0]), fontsize=9, va="center", color=INK); ax.text(.595, yi - .2, fmt(b[0]), fontsize=9, va="center", color=INK)
    ax.axvline(.5, color=INK, ls=":", lw=1.2); ax.text(.502, -.75, "半分", fontsize=9.5); ax.set_yticks(y); ax.set_yticklabels([z[0] for z in rows]); ax.set_xlim(.3, .64); ax.set_ylim(-.9, len(rows) - .4)
    ax.set_xlabel("8色から64色にしたときの、色のずれの倍率（右の数字は、上が等しく区切った色、下が選んだ色）"); ax.legend(frameon=False, fontsize=9.5, loc="upper center", bbox_to_anchor=(.45, -.13), ncol=2)
    ax.set_title("等しく区切ると多くの作り方で半分の近く、色の幅が半分の絵は別")
    save(fig, "a3214_by_kind.png", SRC + "。細い線は95%の幅", y=-.08)

    # ---- 図4：見本 ----
    fig, axs = plt.subplots(1, 3, figsize=(10, 3.6)); picture(axs[0], F[0], "元の絵（1枚目）")
    for a, m in ((axs[1], 2), (axs[2], 4)):
        e = equal_colors(m); picture(a, e[paint_near(F[0], e)], f"等しい{m ** 3}色（ずれ{fmt(G[m][0])}）")
    save(fig, "a3214_sample.png", SRC)
    print("done", round(time.time() - t0, 1))


if __name__ == "__main__":
    main()
