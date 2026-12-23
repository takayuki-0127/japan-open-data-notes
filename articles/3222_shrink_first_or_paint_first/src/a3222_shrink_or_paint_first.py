"""3222 縦横を半分に縮めてから16色を選ぶのと、16色に塗ってから4マスを1マスに縮めるのとで、色のずれは何割違うか（色数を減らす絵）

縮める＝2×2マスの色の平均。どちらも、縮めた元の絵と比べる。塗ってから縮めた絵の色の数と、16色に戻したときのずれも数える。
場面の乱数は使わない（共通の場の乱数だけ）。
"""
import json
import numpy as np
import matplotlib.pyplot as plt
from common import (make_field, picked_colors, paint_near, paint_spread, block_mean, gap, mean_band, boot_band, round_half_up, field_check, rounded, save,
                    FIELD_EXPECTED, FIELD_SEED, COLORS, IMAGES, DATA, RES, BLUE, LIGHT, PURPLE, INK)

NO = 3222
SRC = f"出典：作成者が置いた架空の絵（乱数の種 3213。記事{NO}）。"
TURN = 5                                               # 縮めた絵から選ぶときの、始めの色の回
CASES = [("主な置き方", {}), ("ざらつき0.05", dict(noise=.05)), ("ざらつき0.15", dict(noise=.15)), ("区切り60", dict(patches=60)), ("区切り400", dict(patches=400)),
         ("色の幅半分", dict(span=.5)), ("なだらか2割", dict(flat=26)), ("なだらか8割", dict(flat=102))]
KEYS = ("shrink_first", "paint_first", "back_to_16", "same_16_on_small", "colors_after")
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


def light(v):
    """色の値（0〜1）を光の量にする"""
    return np.where(v <= .04045, v / 12.92, ((np.maximum(v, 0) + .055) / 1.055) ** 2.4)


def back(v):
    """光の量を色の値（0〜1）に戻す"""
    return np.where(v <= .0031308, 12.92 * v, 1.055 * np.maximum(v, 1e-12) ** (1 / 2.4) - .055)


def steps(img, i, pal, seed=FIELD_SEED, b=2, k=COLORS):
    """1枚の絵の、縮めた元の絵・先に縮めて塗った絵・塗ってから縮めた絵・それを元の色に戻した絵"""
    small = block_mean(img, b); q = picked_colors(flatten(small), k, i, seed, TURN); late = block_mean(pal[paint_near(img, pal)], b)
    return small, q[paint_near(small, q)], late, pal[paint_near(late, pal)]


def count(F, P, seed=FIELD_SEED, b=2, k=COLORS):
    """30枚ぶんの、縮めた元の絵からのずれと、塗ってから縮めた絵の色の数"""
    o = {n: [] for n in KEYS}
    for i, f in enumerate(F):
        s, a, m, z = steps(f, i, P[i], seed, b, k)
        for n, v in zip(KEYS, (gap(s, a).mean(), gap(s, m).mean(), gap(s, z).mean(), painted_gap(s, P[i]), len(np.unique(np.round(flatten(m), 9), axis=0)))):
            o[n].append(float(v))
    return {n: np.array(v) for n, v in o.items()}


def look(o):
    return {**{n: band(o[n]) for n in KEYS}, "times_paint_first": times(o["paint_first"], o["shrink_first"]), "times_back_to_16": times(o["back_to_16"], o["shrink_first"]),
            "pictures_paint_first_smaller": int((o["paint_first"] < o["shrink_first"]).sum()), "pictures_back_to_16_larger": int((o["back_to_16"] > o["shrink_first"]).sum())}


def pick_all(F, k=COLORS, seed=FIELD_SEED):
    return np.stack([picked_colors(flatten(f), k, i, seed) for i, f in enumerate(F)])


def main():
    out = {"field_check": check_field()}; F = make_field(); P = pick_all(F); o = count(F, P); out["main"] = look(o)
    out["main"]["cells_after"] = (F.shape[1] // 2) ** 2; out["main"]["times_same_16_on_small"] = times(o["same_16_on_small"], o["shrink_first"])
    q = count(F, P, b=4); out["quarter"] = look(q)
    # 光の量で平均する・ずれを隣へ分けて塗る
    a, d = [], []
    for i, f in enumerate(F):
        s = back(block_mean(light(f), 2)); p = picked_colors(flatten(s), COLORS, i, FIELD_SEED, TURN); a.append(painted_gap(s, p)); d.append(float(gap(s, back(block_mean(light(P[i][paint_near(f, P[i])]), 2))).mean()))
    out["mean_by_light"] = {"shrink_first": band(a), "paint_first": band(d), "times": times(d, a)}
    D = paint_spread(F, P); s = np.array([gap(block_mean(F[i], 2), block_mean(P[i][D[i]], 2)).mean() for i in range(IMAGES)])
    out["spread_paint_first"] = {"gap": band(s), "times": times(s, o["shrink_first"])}
    out["by_colors"] = []
    for k in (8, 16, 32):
        r = look(o if k == COLORS else count(F, pick_all(F, k), k=k)); out["by_colors"].append({"colors": k, **r})
    out["cases"] = [{"case": CASES[0][0], **look(o)}]
    for n, k in CASES[1:]:
        G = make_field(**k); out["cases"].append({"case": n, **look(count(G, pick_all(G)))})
    out["remake"] = []
    for s in REMAKE:
        G = make_field(s); r = look(count(G, pick_all(G, seed=s), s))
        out["remake"].append({"seed": s, **{n: r[n][0] for n in KEYS + ("times_paint_first", "times_back_to_16")}, **{n: r[n] for n in ("pictures_paint_first_smaller", "pictures_back_to_16_larger")}})
    out["remake_range"] = span(out["remake"], list(out["remake"][0])[1:])
    (RES / f"a{NO}_main.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    row = lambda r: {**{c: w for n in KEYS + ("times_paint_first", "times_back_to_16") for c, w in flat3(n, r[n]).items()}}
    write_csv(RES / "cases.csv", [{"case": r["case"], **row(r)} for r in out["cases"]]); write_csv(RES / "by_colors.csv", [{"colors": r["colors"], **row(r)} for r in out["by_colors"]])
    write_csv(DATA / "gap_by_picture.csv", [{"picture": i + 1, **{n: float(o[n][i]) for n in KEYS[:4]}, "colors_after": int(o["colors_after"][i])} for i in range(IMAGES)])

    late = dict(color=LIGHT, edgecolor=INK, lw=.8, hatch="//"); redo = dict(color="white", edgecolor=BLUE, lw=1.6)
    # 図1：1枚目の絵の、縮めた後（なだらかな所と細かい所の境のあたりを大きく出す）
    A = steps(F[0], 0, P[0]); y, x = 28, 16; n = [len(np.unique(np.round(flatten(v), 9), axis=0)) for v in A]
    fig, axs = plt.subplots(2, 4, figsize=(11.4, 6.9))
    for j, (v, t) in enumerate(zip(A, ("縮めた元の絵", "先に縮めて16色で塗る", "16色で塗ってから縮める", "それを16色に戻す"))):
        g = "" if j == 0 else f"\nずれ{show(gap(A[0], v).mean())}・{n[j]}色"; picture(axs[0, j], v, t + (g or "\n（比べるもと）")); picture(axs[1, j], v[y:y + 24, x:x + 24], "一部を拡大")
    fig.suptitle("縮める順で、残る色の数が違う（1枚目の絵、64×64マス）", fontsize=12.5); fig.tight_layout(h_pad=1.6); save(fig, f"a{NO}_picture_steps.png", SRC + "下の段は縦横24マスの拡大")

    # 図2：ずれと色の数
    fig, axs = plt.subplots(1, 2, figsize=(11, 4.6)); m = out["main"]
    names = ["先に縮めて\n16色を選ぶ", "16色で塗って\nから縮める", "それを16色に\n戻す"]
    for i, (k, st, u) in enumerate((("shrink_first", dict(color=BLUE), ""), ("paint_first", late, "times_paint_first"), ("back_to_16", redo, "times_back_to_16"))):
        bar(axs[0], i, m[k], show(m[k][0]) + (f"\n{show(m[u][0])}倍" if u else ""), .002, **st, label=names[i].replace("\n", ""))
    c = [[16, 16, 16], m["colors_after"], [16, 16, 16]]
    for i, (v, st) in enumerate(zip(c, (dict(color=BLUE), late, redo))):
        bar(axs[1], i, v, ("16色まで" if i != 1 else show(v[0]) + "色"), 6, **st)
    for ax in axs:
        ax.set_xticks(range(3)); ax.set_xticklabels(names)
    axs[0].set_ylim(0, .135); axs[0].set_ylabel("縮めた元の絵からの、色のずれの平均"); axs[0].set_title("ずれ", fontsize=11.5); axs[0].legend(frameon=False, fontsize=9, loc="upper left", ncol=3, columnspacing=1, handlelength=1.4)
    axs[1].set_ylim(0, 530); axs[1].set_ylabel("1枚の絵の色の数"); axs[1].set_title("色の数（30枚の平均）", fontsize=11.5)
    fig.suptitle("塗ってから縮めるとずれは小さいが、色が増える。16色に戻すと逆に大きい", fontsize=12.5); fig.tight_layout(); save(fig, f"a{NO}_gap_and_colors.png", SRC + "細い縦の線は幅。何倍かは、先に縮めた値と比べた値")

    # 図3：置き方を変える
    rows = [(r["case"], r) for r in out["cases"]] + [("縦横4分の1に縮める", out["quarter"])] + [(f"{r['colors']}色", r) for r in out["by_colors"] if r["colors"] != COLORS]
    fig, ax = plt.subplots(figsize=(9, 5.6))
    for i, (_, r) in enumerate(rows):
        yy = len(rows) - 1 - i
        for k, st, t in (("times_paint_first", dict(marker="s", mfc=LIGHT, mec=INK), "塗ってから縮める"), ("times_back_to_16", dict(marker="o", mfc="white", mec=BLUE, mew=1.8), "それを16色（その色の数）に戻す")):
            v = r[k]; ax.plot(v[1:], [yy, yy], color=INK, lw=1.2); ax.plot(v[0], yy, ms=8, lw=0, label=t if i == 0 else None, **st); ax.text(v[0], yy + .2, show(v[0]), ha="center", va="bottom", fontsize=8.5)
    ax.axvline(1, color=INK, lw=1, ls=":"); ax.set_yticks(range(len(rows))); ax.set_yticklabels([n for n, _ in rows][::-1], fontsize=9.5); ax.set_ylim(-.6, len(rows) + .5); ax.set_xlim(.6, 1.3)
    ax.set_xlabel("先に縮めたときのずれの何倍か（点線は1倍。軸は0.6倍から）"); ax.legend(frameon=False, fontsize=9, loc="upper left", ncol=2); ax.set_title("絵や縮め方を変えても、2つの向きは変わらない", fontsize=12); save(fig, f"a{NO}_settings.png", SRC + "細い横の線は幅")


if __name__ == "__main__":
    main()
