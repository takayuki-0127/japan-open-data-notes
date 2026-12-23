"""3221 30枚の絵を1組の同じ16色で塗ると、1枚ごとに16色を選ぶより、色のずれは何倍になるか（色数を減らす絵）

30枚の全部のマスをまとめて16色を選び、1枚ごとに選んだ16色と比べる。まとめる枚数、1組の色の数、絵の作り方も変える。
場面の乱数は使わない（共通の場の乱数だけ）。
"""
import json
import numpy as np
import matplotlib.pyplot as plt
from common import (make_field, picked_colors, equal_colors, paint_near, gap, mean_band, boot_band, round_half_up, field_check, rounded, save,
                    FIELD_EXPECTED, FIELD_SEED, COLORS, IMAGES, DATA, RES, BLUE, LIGHT, ORANGE, INK)

NO = 3221
SRC = f"出典：作成者が置いた架空の絵（乱数の種 3213。記事{NO}）。"
TURN = 9                                               # まとめて選ぶときの、始めの色の回
CASES = [("主な置き方", {}), ("ざらつき0.05", dict(noise=.05)), ("ざらつき0.15", dict(noise=.15)), ("区切り60", dict(patches=60)), ("区切り400", dict(patches=400)),
         ("色の幅半分", dict(span=.5)), ("なだらか2割", dict(flat=26)), ("なだらか8割", dict(flat=102))]
REMAKE = (321301, 321302, 321303, 321304, 321305)      # 絵を作り直すときの種


def show(v, nd=4):
    """図の数字（四捨五入。割り算で出る小数の端の誤差は、先に9桁で丸めて消す）"""
    return f"{round_half_up(round(float(v), 9), nd):.{nd}f}".replace("-", "−")


def flat3(name, m):
    """［値, 下, 上］を csv の3列に広げる"""
    return {name: m[0], name + "_lo": m[1], name + "_hi": m[2]}


def write_csv(path, rows):
    ks = list(rows[0])
    with open(path, "w", encoding="utf-8") as h:
        h.write(",".join(ks) + "\n")
        for r in rows:
            h.write(",".join(f"{r[k]:.6f}" if isinstance(r[k], float) else str(r[k]) for k in ks) + "\n")


def check_field():
    """共通の場の確かめの値（場の種3213）と照らす"""
    raw = field_check(); got = rounded(raw)
    return {"expected": FIELD_EXPECTED, "got": got, "got_raw": raw, "all_equal": got == FIELD_EXPECTED}


def band(v):
    """絵ごとの値の平均［値, 下, 上］"""
    return list(mean_band(v))


def times(a, b):
    """30枚の平均どうしの割り算 a÷b［値, 下, 上］（絵を選び直した幅）"""
    return list(boot_band(lambda x, y: x / y, a, b))


def span(rows, keys):
    """作り直した通りの最小と最大"""
    return {k: [min(r[k] for r in rows), max(r[k] for r in rows)] for k in keys}


def flatten(a):
    return a.reshape(-1, 3)


def painted_gap(img, pal):
    """1枚の絵を、近い色で塗ったときの色のずれの平均"""
    return float(gap(img, pal[paint_near(img, pal)]).mean())


def bar(ax, x, m, text, up=.0, width=.62, **k):
    """縦の棒と、幅の線、数字"""
    ax.bar(x, m[0], width=width, **k); ax.plot([x, x], m[1:], color=INK, lw=1.3)
    ax.text(x, m[2] + up, text, ha="center", va="bottom", fontsize=9)


def picture(ax, img, title, pal=None):
    """絵をマスのまま（ぼかさずに）出し、下に使った色の列を添える"""
    ax.imshow(img, interpolation="nearest", vmin=0, vmax=1); ax.set_xticks([]); ax.set_yticks([]); ax.set_title(title, fontsize=10.5)
    for s in ax.spines.values():
        s.set_visible(False)
    if pal is not None:
        q = ax.inset_axes([0, -.1, 1, .07]); p = pal[np.argsort(pal.sum(1), kind="stable")]
        q.imshow(p[None], aspect="auto", interpolation="nearest", vmin=0, vmax=1); q.set_xticks([]); q.set_yticks([]); q.spines[:].set_visible(False)


def own_sets(F, seed=FIELD_SEED):
    """1枚ごとに選んだ16色"""
    return [picked_colors(flatten(F[i]), COLORS, i, seed) for i in range(len(F))]


def one_set(F, k=COLORS, seed=FIELD_SEED):
    """絵の束の全部のマスをまとめて選んだ1組の k 色"""
    return picked_colors(flatten(F), k, 0, seed, TURN)


def gaps(F, pals):
    return np.array([painted_gap(f, p) for f, p in zip(F, pals)])


def pair(seed=FIELD_SEED, **k):
    F = make_field(seed, **k); return gaps(F, own_sets(F, seed)), gaps(F, [one_set(F, seed=seed)] * len(F))


def main():
    out = {"field_check": check_field()}; F = make_field(); P = own_sets(F); own = gaps(F, P); S = one_set(F); one = gaps(F, [S] * IMAGES); r = one / own
    used = np.array([len(np.unique(paint_near(f, S))) for f in F], float)
    out["main"] = {"own16": band(own), "one16": band(one), "times": times(one, own), "times_by_picture_min_max": [float(r.min()), float(r.max())],
                   "pictures_better_with_one_set": int((one < own).sum()), "colors_used_in_one_picture": band(used), "cells_together": int(F[..., 0].size)}
    out["by_together"] = [{"together": 1, "gap": band(own), "times": [1.0, 1.0, 1.0]}]
    for m in (2, 5, 10, 30):
        v = np.concatenate([gaps(F[s:s + m], [one_set(F[s:s + m])] * m) for s in range(0, IMAGES, m)]); out["by_together"].append({"together": m, "gap": band(v), "times": times(v, own)})
    out["by_colors"] = [{"way": "1枚ごとの16色", "gap": band(own), "times": [1.0, 1.0, 1.0]}, {"way": "1組の16色", "gap": band(one), "times": times(one, own)}]
    for k in (32, 64):
        v = gaps(F, [one_set(F, k)] * IMAGES); out["by_colors"].append({"way": f"1組の{k}色", "gap": band(v), "times": times(v, own)})
    v = gaps(F, [equal_colors(4)] * IMAGES); out["by_colors"].append({"way": "等しい64色", "gap": band(v), "times": times(v, own)})
    out["cases"] = [{"case": CASES[0][0], "own16": band(own), "one16": band(one), "times": times(one, own)}]
    for n, k in CASES[1:]:
        a, b = pair(**k); out["cases"].append({"case": n, "own16": band(a), "one16": band(b), "times": times(b, a)})
    out["remake"] = [{"seed": s, "own16": float(a.mean()), "one16": float(b.mean()), "times": float(b.mean() / a.mean())} for s in REMAKE for a, b in [pair(s)]]
    out["remake_range"] = span(out["remake"], ("own16", "one16", "times"))
    (RES / f"a{NO}_main.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    for name, key in (("by_together", "together"), ("by_colors", "way")):
        write_csv(RES / f"{name}.csv", [{key: q[key], **flat3("gap", q["gap"]), **flat3("times", q["times"])} for q in out[name]])
    write_csv(RES / "cases.csv", [{"case": q["case"], **flat3("own16", q["own16"]), **flat3("one16", q["one16"]), **flat3("times", q["times"])} for q in out["cases"]])
    write_csv(DATA / "gap_by_picture.csv", [{"picture": i + 1, "own16": float(own[i]), "one16": float(one[i]), "times": float(r[i]), "colors_used": int(used[i])} for i in range(IMAGES)])

    light = dict(color=LIGHT, edgecolor=INK, lw=.8, hatch="//")
    # 図1：絵の見本（1枚目と2枚目）
    fig, axs = plt.subplots(2, 3, figsize=(9, 7.4))
    for i in (0, 1):
        for ax, img, t, p in zip(axs[i], (F[i], P[i][paint_near(F[i], P[i])], S[paint_near(F[i], S)]), (f"{i + 1}枚目：元の絵", f"1枚ごとの16色（ずれ{show(own[i])}）", f"30枚で1組の16色（ずれ{show(one[i])}）"), (None, P[i], S)):
            picture(ax, img, t, p)
    fig.suptitle("同じ絵を、1枚ごとの16色と、30枚で1組の16色で塗る", fontsize=12.5); fig.tight_layout(h_pad=3.2); save(fig, f"a{NO}_two_pictures.png", SRC + "絵の下の列は、塗るのに用意した16色")

    # 図2：まとめる枚数と、1組の色の数
    fig, axs = plt.subplots(1, 2, figsize=(11.4, 4.5), sharey=True); b = out["by_together"]
    for i, q in enumerate(b):
        bar(axs[0], i, q["gap"], show(q["gap"][0]) + (f"\n{show(q['times'][0])}倍" if i else ""), .003, **(light if i else dict(color=BLUE)), label="1枚ごとに選んだ16色" if i == 0 else "まとめて選んだ1組の16色" if i == 1 else None)
    axs[0].set_xticks(range(5)); axs[0].set_xticklabels(["1枚ごと", "2枚ずつ", "5枚ずつ", "10枚ずつ", "30枚"]); axs[0].set_xlabel("16色を1組にまとめる絵の枚数"); axs[0].set_ylabel("色のずれの平均"); axs[0].set_title("まとめる枚数を変える", fontsize=11.5)
    for i, q in enumerate(out["by_colors"][1:]):
        bar(axs[1], i, q["gap"], f"{show(q['gap'][0])}\n{show(q['times'][0])}倍", .003, **(light if i < 3 else dict(color=ORANGE)), label="30枚で1組の色" if i == 0 else "等しく区切った64色" if i == 3 else None)
    axs[1].axhline(own.mean(), color=BLUE, lw=1.6, ls="--", label="1枚ごとの16色の平均"); axs[1].set_xticks(range(4)); axs[1].set_xticklabels(["1組の16色", "1組の32色", "1組の64色", "等しい64色"]); axs[1].set_xlabel("30枚に使う色"); axs[1].set_title("1組の色の数を増やす", fontsize=11.5)
    axs[0].set_ylim(0, .245)
    for ax in axs:
        ax.legend(frameon=False, fontsize=9, loc="upper left", ncol=2)
    fig.suptitle("2枚まとめるだけでずれは増え、1組の64色でようやく1枚ごとの16色に近づく", fontsize=12.5); fig.tight_layout(); save(fig, f"a{NO}_together_and_colors.png", SRC + "細い縦の線は幅。何倍かは、1枚ごとの16色と比べた値")

    # 図3：絵ごとの倍
    fig, ax = plt.subplots(figsize=(8.8, 4.3)); o = np.argsort(r, kind="stable"); x = np.arange(IMAGES)
    ax.bar(x, one[o], width=.72, label="30枚で1組の16色", **light); ax.bar(x, own[o], width=.42, color=BLUE, label="1枚ごとの16色")
    for j in (0, IMAGES - 1):
        ax.annotate(show(r[o][j]) + "倍", (j, one[o][j]), (j, .207), ha="center", fontsize=9, arrowprops=dict(arrowstyle="-", color=INK, lw=.8))
    ax.set_ylim(0, .25); ax.set_xticks([]); ax.set_xlabel("30枚の絵（左から、何倍かの小さい順）"); ax.set_ylabel("色のずれの平均"); ax.legend(frameon=False, fontsize=9, loc="upper left", ncol=2)
    ax.set_title("30枚のどの絵でも、1組の16色の方がずれが大きい", fontsize=12); save(fig, f"a{NO}_by_picture.png", SRC + "棒は重ねて描いた（どちらも0から）")


if __name__ == "__main__":
    main()
