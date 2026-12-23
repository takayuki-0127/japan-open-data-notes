"""3223 16色のうち使うマスの少ない4色は全体の何%を塗っていて、その4色をやめて12色にすると、色のずれは何割増えるか（色数を減らす絵）

選んだ16色から使うマスの少ない4色をやめ、残りの12色のいちばん近い色で塗り直す。12色を選び直した値、やめる色の選び方を変えた値と並べる。
場面の乱数は使わない（共通の場の乱数だけ）。
"""
import json
import numpy as np
import matplotlib.pyplot as plt
from common import (make_field, picked_colors, paint_near, dist2, gap, mean_band, boot_band, round_half_up, field_check, rounded, save,
                    FIELD_EXPECTED, FIELD_SEED, COLORS, IMAGES, DATA, RES, BLUE, LIGHT, INK)

NO = 3223
SRC = f"出典：作成者が置いた架空の絵（乱数の種 3213。記事{NO}）。"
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


def pick_all(F, k, seed=FIELD_SEED):
    return np.stack([picked_colors(flatten(f), k, i, seed) for i, f in enumerate(F)])


def gaps(F, P):
    return np.array([painted_gap(f, p) for f, p in zip(F, P)])


def usage(F, P):
    """色ごとのマスの数と、少ない順に並べた色の番号"""
    N = np.stack([np.bincount(paint_near(f, p).ravel(), minlength=len(p)) for f, p in zip(F, P)]); return N, np.argsort(N, 1, kind="stable")


def drop(F, k=COLORS, m=4, seed=FIELD_SEED):
    """k 色のうち少ない m 色をやめる。割合（%）・元のずれ・やめた後・選び直した後（絵ごと）"""
    P = pick_all(F, k, seed); N, od = usage(F, P); cells = F[0, ..., 0].size
    return {"share_pct": 100 * np.take_along_axis(N, od[:, :m], 1).sum(1) / cells, "before": gaps(F, P), "dropped": gaps(F, [p[o[m:]] for p, o in zip(P, od)]), "repicked": gaps(F, pick_all(F, k - m, seed))}


def look(o):
    return {**{n: band(v) for n, v in o.items()}, "times_dropped": times(o["dropped"], o["before"]), "times_repicked": times(o["repicked"], o["before"]), "pictures_repicked_smaller": int((o["repicked"] < o["dropped"]).sum())}


def least_harm(img, pal, m=4):
    """やめたときのずれの増えがいちばん小さい色を、1色ずつ m 色やめる。残す色の番号を返す"""
    d = np.sqrt(dist2(flatten(img), pal)); keep = list(range(len(pal)))
    for _ in range(m):
        keep.pop(int(np.argmin([d[:, [z for z in keep if z != j]].min(1).mean() for j in keep])))
    return keep


def main():
    out = {"field_check": check_field()}; F = make_field(); P = pick_all(F, COLORS); N, od = usage(F, P); cells = F[0, ..., 0].size
    o = drop(F); out["main"] = look(o); share = 100 * np.take_along_axis(N, od, 1) / cells
    out["share_by_rank"] = [{"rank": j + 1, "share_pct": band(share[:, j])} for j in range(COLORS)]; out["main"]["most4_share_pct"] = band(share[:, -4:].sum(1)); out["main"]["equal_share_pct"] = 100 * 4 / COLORS
    # 塗り直したマスだけのずれ
    a, b = [], []
    for i, f in enumerate(F):
        n = paint_near(f, P[i]); r = np.isin(n, od[i, :4]); q = P[i][od[i, 4:]]; a.append(gap(f, P[i][n])[r].mean()); b.append(gap(f, q[paint_near(f, q)])[r].mean())
    out["repainted_cells"] = {"before": band(a), "after": band(b), "times": times(b, a)}
    # やめる色の選び方を変える
    K = [least_harm(f, p) for f, p in zip(F, P)]; h = gaps(F, [p[k] for p, k in zip(P, K)]); same = [len(set(range(COLORS)) - set(k) - set(od[i, 4:].tolist())) for i, k in enumerate(K)]; most = gaps(F, [p[z[:-4]] for p, z in zip(P, od)])
    hs = [100 * (cells - N[i][k].sum()) / cells for i, k in enumerate(K)]
    out["least_harm4"] = {"gap": band(h), "times": times(h, o["before"]), "same_as_small4": band(same), "share_pct": band(hs), "pictures_smaller_than_small4": int((h < o["dropped"]).sum()), "pictures_smaller_than_repicked": int((h < o["repicked"]).sum())}
    out["most4"] = {"gap": band(most), "times": times(most, o["before"])}
    out["by_colors"] = [{"way": f"{k}→{k - m}色", **look(o if k == COLORS else drop(F, k, m))} for k, m in ((8, 2), (16, 4), (32, 8))]
    out["cases"] = [{"case": CASES[0][0], **look(o)}] + [{"case": n, **look(drop(make_field(**k)))} for n, k in CASES[1:]]
    out["remake"] = []
    for s in REMAKE:
        r = look(drop(make_field(s), seed=s)); out["remake"].append({"seed": s, **{n: r[n][0] for n in ("share_pct", "before", "dropped", "repicked", "times_dropped", "times_repicked")}, "pictures_repicked_smaller": r["pictures_repicked_smaller"]})
    out["remake_range"] = span(out["remake"], list(out["remake"][0])[1:])
    (RES / f"a{NO}_main.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    row = lambda r: {c: w for n in ("share_pct", "before", "dropped", "repicked", "times_dropped", "times_repicked") for c, w in flat3(n, r[n]).items()}
    write_csv(RES / "cases.csv", [{"case": r["case"], **row(r)} for r in out["cases"]]); write_csv(RES / "by_colors.csv", [{"way": r["way"], **row(r)} for r in out["by_colors"]])
    write_csv(DATA / "share_by_rank.csv", [{"rank": r["rank"], **flat3("share_pct", r["share_pct"])} for r in out["share_by_rank"]])
    write_csv(DATA / "drop_by_picture.csv", [{"picture": i + 1, **{n: float(v[i]) for n, v in o.items()}, "least_harm4": float(h[i]), "most4": float(most[i]), "same_as_small4": same[i]} for i in range(IMAGES)])

    light = dict(color=LIGHT, edgecolor=INK, lw=.8, hatch="//"); redo = dict(color="white", edgecolor=BLUE, lw=1.6)
    # 図1：絵の見本（1枚目）
    f = F[0]; p = P[0]; Q = (None, p, p[od[0, 4:]], picked_colors(flatten(f), 12, 0)); T = ("元の絵", "選んだ16色", "少ない4色をやめる", "12色を選び直す")
    fig, axs = plt.subplots(1, 4, figsize=(12, 3.9))
    for ax, q, t in zip(axs, Q, T):
        picture(ax, f if q is None else q[paint_near(f, q)], t + ("" if q is None else f"\nずれ{show(painted_gap(f, q))}"), q)
    fig.suptitle("16色から4色をやめた絵と、12色を選び直した絵（1枚目の絵）", fontsize=12.5); fig.tight_layout(); save(fig, f"a{NO}_picture.png", SRC + "絵の下の列は、塗るのに使った色")

    # 図2：色ごとに塗っている割合
    fig, ax = plt.subplots(figsize=(9, 4.4))
    for j, r in enumerate(out["share_by_rank"]):
        bar(ax, j + 1, r["share_pct"], show(r["share_pct"][0], 2), .15, width=.74, **(light if j < 4 else dict(color=BLUE)), label="やめる4色" if j == 0 else "残す12色" if j == 4 else None)
    for t in ax.texts:
        t.set_bbox(dict(facecolor="white", edgecolor="none", pad=.6))
    ax.axhline(100 / COLORS, color=INK, lw=1, ls=":", label="どの色も同じなら6.25%"); ax.set_xticks(range(1, 17)); ax.set_xlabel("絵ごとに、使うマスの少ない順（1がいちばん少ない色）"); ax.set_ylabel("塗っているマスの割合（%）"); ax.legend(frameon=False, fontsize=9, loc="upper left")
    ax.set_title(f"少ない4色を合わせると{show(out['main']['share_pct'][0], 2)}%を塗っている（30枚の平均）", fontsize=12); save(fig, f"a{NO}_share_by_rank.png", SRC + "細い縦の線は幅")

    # 図3：4色の減らし方とずれ
    fig, ax = plt.subplots(figsize=(9.4, 4.7)); m = out["main"]
    bars = (("選んだ16色\nのまま", m["before"], None, dict(color=BLUE)), ("12色を\n選び直す", m["repicked"], m["times_repicked"], redo), ("ずれの増えない\n順に4色やめる", out["least_harm4"]["gap"], out["least_harm4"]["times"], {**light, "hatch": "\\\\"}),
            ("使うマスの少ない\n4色をやめる", m["dropped"], m["times_dropped"], light), ("使うマスの多い\n4色をやめる", out["most4"]["gap"], out["most4"]["times"], {**light, "hatch": "xx"}))
    for i, (n, g, t, st) in enumerate(bars):
        bar(ax, i, g, show(g[0]) + (f"\n{show(t[0])}倍" if t else ""), .003, **st, label=n.replace("\n", ""))
    ax.set_xticks(range(5)); ax.set_xticklabels([b[0] for b in bars], fontsize=9.5); ax.set_ylim(0, .22); ax.set_ylabel("色のずれの平均"); ax.legend(frameon=False, fontsize=8.5, loc="upper left", ncol=2)
    ax.set_title("同じ12色でも、どの4色をなくすかでずれの増えは違う", fontsize=12); save(fig, f"a{NO}_ways_to_drop.png", SRC + "細い縦の線は幅。何倍かは、選んだ16色と比べた値")

    # 図4：絵の作り方と色の数を変える
    rows = [(r["case"], r) for r in out["cases"]] + [(r["way"], r) for r in out["by_colors"] if not r["way"].startswith("16")]
    fig, ax = plt.subplots(figsize=(9, 5.2))
    for i, (_, r) in enumerate(rows):
        yy = len(rows) - 1 - i
        for k, st, t in (("times_dropped", dict(marker="s", mfc=LIGHT, mec=INK), "使うマスの少ない色をやめる"), ("times_repicked", dict(marker="o", mfc="white", mec=BLUE, mew=1.8), "減らした数の色を選び直す")):
            v = r[k]; ax.plot(v[1:], [yy, yy], color=INK, lw=1.2); ax.plot(v[0], yy, ms=8, lw=0, label=t if i == 0 else None, **st); ax.text(v[0], yy + .2, show(v[0]), ha="center", va="bottom", fontsize=8.5)
    ax.axvline(1, color=INK, lw=1, ls=":"); ax.set_yticks(range(len(rows))); ax.set_yticklabels([n for n, _ in rows][::-1], fontsize=9.5); ax.set_ylim(-.6, len(rows) + .5); ax.set_xlim(.98, 1.4)
    ax.set_xlabel("減らす前のずれの何倍か（点線は1倍。軸は0.98倍から）"); ax.legend(frameon=False, fontsize=9, loc="upper center", ncol=2); ax.set_title("絵や色の数を変えても、選び直す方がずれの増えは小さい", fontsize=12); save(fig, f"a{NO}_settings.png", SRC + "細い横の線は幅")


if __name__ == "__main__":
    main()
