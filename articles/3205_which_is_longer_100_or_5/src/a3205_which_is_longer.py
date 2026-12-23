"""3205 2本の線のどちらが長いかを、物差し100で測るのと5で測るのとで、順が入れかわる組は何%なのか（曲がった線の長さ）

2,000本の線から選べる全部の2本の組で、2つの物差しの順が入れかわる組を数える。
長さの近さ・物差しの組・線の置き方を変えた場合も数える。場面の種は使わない。
"""
import json
import numpy as np
import matplotlib.pyplot as plt
from common import *

NO = 3205
SRC = "出典：作成者が置いた架空の曲がった線（乱数の種 3201）。"
REMAKE = (320101, 320102, 320103, 320104, 320105)      # 線を作り直すときの種
LAYS = (("主な線（強さ0.22・11段）", {}), ("弱い線（強さ0.12）", dict(strength=WEAK)), ("細かいほど弱い線", dict(fade=FADE)),
        ("強さ0.17", dict(strength=.17)), ("強さ0.27", dict(strength=.27)), ("10段", dict(levels=10)),
        ("12段（1,000本）", dict(levels=12, lines=1000)), ("11段の同じ1,000本", dict(lines=1000)))


def show(v, nd=1):
    """図の数字（四捨五入）"""
    return f"{round_half_up(round(v, 9), nd):.{nd}f}"


def pct(t):
    """割合の［値, 下, 上］を%にする"""
    return [100 * float(v) for v in t]


def share(t):
    """組の割合の［値, 下, 上］を%にする。幅は0と100で止める"""
    return [100 * float(t[0]), max(100 * float(t[1]), 0.0), min(100 * float(t[2]), 100.0)]


def flat(name, m):
    """［値, 下, 上］を csv の3列に広げる"""
    return {name: m[0], name + "_lo": m[1], name + "_hi": m[2]}


def write_csv(path, rows):
    ks = list(rows[0])
    with open(path, "w", encoding="utf-8") as h:
        h.write(",".join(ks) + "\n")
        for r in rows:
            h.write(",".join(f"{r[k]:.6f}" if isinstance(r[k], float) else str(r[k]) for k in ks) + "\n")


def check_field():
    """共通の場の確かめの値と照らす"""
    raw = field_check(); got = rounded(raw)
    return {"expected": FIELD_EXPECTED, "got": got, "got_raw": raw, "all_equal": got == FIELD_EXPECTED}


def err(rows, key):
    """棒や点に付ける幅の線（下と上の長さ）"""
    return np.maximum(np.array([[r[key] - r[key + "_lo"] for r in rows], [r[key + "_hi"] - r[key] for r in rows]]), 0)


def self_cross(X):
    """線が自分と交わる所の数（線ごと）。となり合わない2つの線分の組を全部調べる"""
    out = []
    for P in X:
        a, d = P[:-1], np.diff(P, axis=0); n = len(a); k = 0
        for s in range(0, n, 256):
            w = a[None] - a[s:s + 256, None]; e = d[s:s + 256, None]
            den = e[..., 0] * d[:, 1] - e[..., 1] * d[:, 0]
            with np.errstate(all="ignore"):
                t = (w[..., 0] * d[:, 1] - w[..., 1] * d[:, 0]) / den; u = (w[..., 0] * e[..., 1] - w[..., 1] * e[..., 0]) / den
            far = np.arange(n)[None] >= np.arange(s, min(s + 256, n))[:, None] + 2
            k += int(((t > 0) & (t < 1) & (u > 0) & (u < 1) & far).sum())
        out.append(k)
    return np.array(out)


def crossing_rows():
    """最初の30本で、自分と交わる線の数と、1本あたりの交わりの数"""
    out = []
    for name, v in LAYS[:3]:
        c = self_cross(make_lines(lines=30, **v)); out.append({"lay": name, "lines": 30, "crossing_lines": int((c > 0).sum()), "mean_crossings": float(c.mean())})
    c = self_cross(make_lines(lines=30)[:, ::16])
    out.append({"lay": "主な線を16個に1個の点で見る", "lines": 30, "crossing_lines": int((c > 0).sum()), "mean_crossings": float(c.mean())})
    return out


def jack(a, b):
    """組の割合 Σa÷Σb と幅。a・b は［線×線］の数。線1本を抜いた値の散らばりから出す"""
    n = len(a); A, B = int(a.sum()), int(b.sum())
    v = (A - a.sum(1) - a.sum(0)) / (B - b.sum(1) - b.sum(0)); r = A / B
    h = 1.96 * np.sqrt((n - 1) / n * ((v - v.mean()) ** 2).sum())
    return r, r - h, r + h


def order(p):
    """線 i が線 j より長いか短いか（＋1・0・−1）"""
    return np.sign(p[:, None] - p).astype(np.int8)


def upper(n):
    """2本の組を1回ずつ数えるための印"""
    return np.triu(np.ones((n, n), bool), 1)


def swap(p, q, where=None):
    """線の長さ p と q で、2本の順が入れかわる組の割合"""
    o = upper(len(p)); o = o if where is None else o & where
    return share(jack((order(p) != order(q)) & o, o))


def without_each(p, q):
    """入れかわる組の割合と、線を1本ずつ抜いた値"""
    o = upper(len(p)); s = (order(p) != order(q)) & o; A, B = int(s.sum()), int(o.sum())
    return A / B, (A - s.sum(1) - s.sum(0)) / (B - o.sum(1) - o.sum(0))


def swap_gap(first, second):
    """同じ乱数で作った2つの置き方の、入れかわる組の割合の差（後−前、ポイント）。同じ番号の線を対にして幅を付ける"""
    (a, u), (b, v) = without_each(*first), without_each(*second); n = len(u); w = v - u
    h = 1.96 * np.sqrt((n - 1) / n * ((w - w.mean()) ** 2).sum())
    return [100 * float(b - a), 100 * float(b - a - h), 100 * float(b - a + h)]


def main():
    out = {"field_check": check_field()}
    X = make_lines(); T = length(X); L = {r: ruler(X, r) for r in RULERS}; n = len(T); o = upper(n)
    s = (order(L[100]) != order(L[5])) & o
    out["main"] = {"pairs": int(o.sum()), "swapped_pairs": int(s.sum()), "swap_pct": swap(L[100], L[5]),
                   "corr_100_5": float(np.corrcoef(L[100], L[5])[0, 1])}
    P = X[:200]; a, b = ruler(P, 100).tolist(), ruler(P, 5).tolist()            # 組を1つずつ数える素朴な数え方
    k = sum((a[i] > a[j]) != (b[i] > b[j]) for i in range(200) for j in range(i))
    out["check_naive_200"] = {"naive": k, "fast": int(((order(L[100][:200]) != order(L[5][:200])) & upper(200)).sum())}

    # ---- 長さの近さごと ----
    m = np.maximum(L[5][:, None], L[5]) / np.minimum(L[5][:, None], L[5]); near = []
    for lab, lo, hi in (("5%未満", 1, 1.05), ("5〜10%", 1.05, 1.1), ("1〜2割", 1.1, 1.2), ("2〜5割", 1.2, 1.5), ("5割以上", 1.5, 99)):
        w = o & (m >= lo) & (m < hi)
        near.append({"gap": lab, "pairs": int(w.sum()), "of_all_pct": float(100 * w.sum() / o.sum()), "swapped": int((s & w).sum()),
                     "of_swapped_pct": float(100 * (s & w).sum() / s.sum()), **flat("swap_pct", share(jack(s & w, w)))})
    out["near"] = near

    # ---- 物差しの組 ----
    out["rulers"] = [{"pair": f"{p}と{q}", **flat("swap_pct", swap(L[p], L[q]))} for p, q in ((100, 5), (50, 5), (20, 5), (10, 5), (100, 50), (100, 20))]
    out["true"] = [{"ruler": r, **flat("swap_pct", swap(L[r], T))} for r in RULERS]

    # ---- 置き方 ----
    rob = []
    for name, v in LAYS:
        Y = make_lines(**v); rob.append({"lay": name, "lines": len(Y), **flat("swap_pct", swap(ruler(Y, 100), ruler(Y, 5)))})
    for name, v in (("半分が弱い線（強さ0.12）", WEAK), ("半分が強さ0.17", .17)):
        Y = np.concatenate([X[:1000], make_lines(strength=v)[1000:]]); rob.append({"lay": name, "lines": len(Y), **flat("swap_pct", swap(ruler(Y, 100), ruler(Y, 5)))})
    out["robust"] = rob; out["gap_from_main"] = []
    for name, v in LAYS[1:3]:
        Y = make_lines(**v); out["gap_from_main"].append({"lay": name, **flat("points", swap_gap((L[100], L[5]), (ruler(Y, 100), ruler(Y, 5))))})
    rem = []
    for z in REMAKE:
        Y = make_lines(z); rem.append({"seed": z, **flat("swap_pct", swap(ruler(Y, 100), ruler(Y, 5)))})
    out["remake"] = rem; out["crossing"] = crossing_rows()

    # ---- 例の組：物差し5では長いのに、物差し100では短い（最初の60本の中で、長さ5での差がいちばん大きい組） ----
    a, b = L[100][:60], L[5][:60]; g = np.where((b[:, None] > b) & (a[:, None] < a), b[:, None] / b, 0); i, j = np.unravel_index(g.argmax(), g.shape)
    out["example"] = {"line_a": int(i) + 1, "line_b": int(j) + 1, "a_100": float(a[i]), "b_100": float(a[j]), "a_5": float(b[i]), "b_5": float(b[j])}

    with open(RES / "a3205_main.json", "w", encoding="utf-8") as h:
        json.dump(out, h, ensure_ascii=False, indent=1)
    for k in ("near", "rulers", "true", "robust", "remake"):
        write_csv(RES / f"{k}.csv", out[k])
    write_csv(DATA / "line_lengths.csv", [{"line": i + 1, "true": float(T[i]), **{f"r{r}": float(L[r][i]) for r in RULERS}} for i in range(n)])

    # ---- 図1：例の2本 ----
    fig, axes = plt.subplots(2, 1, figsize=(8.6, 6.4), sharex=True, sharey=True)
    e = out["example"]
    for ax, i, tag, u, w in ((axes[0], i, "A", e["a_100"], e["a_5"]), (axes[1], j, "B", e["b_100"], e["b_5"])):
        P = walk(X[i:i + 1], 100, True)[2][0]
        ax.plot(*X[i].T, color=INK, lw=.7, label="元の線"); ax.plot(*P.T, "o-", color=BLUE, lw=1.6, ms=4, label="長さ100の物差しを当てた所")
        ax.set_aspect("equal"); ax.set_title(f"線{tag}：物差し100で{show(u)}、物差し5で{show(w)}", fontsize=11.5)
    axes[0].legend(frameon=False, fontsize=9, loc="upper left", bbox_to_anchor=(1.0, 1.0)); axes[1].set_xlabel("横の場所")
    fig.suptitle("物差し5では線Aが、物差し100では線Bが長い", y=.99)
    save(fig, "a3205_example.png", SRC + "最初の60本の中で、入れかわって物差し5での差がいちばん大きい2本", y=.01)

    # ---- 図2：近さごと ----
    fig, ax = plt.subplots(figsize=(8, 4.4)); x = np.arange(len(near)); v = [r["swap_pct"] for r in near]
    ax.bar(x, v, color=BLUE, width=.6, label="順が入れかわる組の割合"); ax.errorbar(x, v, err(near, "swap_pct"), fmt="none", ecolor=INK, lw=1, capsize=3, label="値の幅")
    for a, r in zip(x, near): ax.text(a, r["swap_pct_hi"] + .8, show(r["swap_pct"], 2 if r["swap_pct"] > .1 else 4) + "%", ha="center", fontsize=9.5)
    ax.set_xticks(x); ax.set_xticklabels([f"{r['gap']}\n（全部の組の{show(r['of_all_pct'])}%）" for r in near], fontsize=9)
    ax.set_xlabel("物差し5で測ったときの、2本の長さの差"); ax.set_ylabel("入れかわる組（%）"); ax.set_ylim(0, 48); ax.legend(frameon=False, fontsize=9)
    ax.set_title("入れかわるのは、長さの近い2本に多い"); save(fig, "a3205_by_gap.png", SRC + "物差し100と物差し5、2,000本の全部の組", y=-.06)

    # ---- 図3：置き方 ----
    fig, ax = plt.subplots(figsize=(8, 4.8)); q = [r for r in rob if not r["lay"].startswith("11段の")]; y = np.arange(len(q))[::-1]
    ax.barh(y, [r["swap_pct"] for r in q], color=BLUE, height=.6, label="順が入れかわる組の割合")
    ax.errorbar([r["swap_pct"] for r in q], y, xerr=err(q, "swap_pct"), fmt="none", ecolor=INK, lw=1, capsize=3, label="値の幅")
    for a, r in zip(y, q): ax.text(r["swap_pct_hi"] + .3, a, show(r["swap_pct"], 2) + "%", va="center", fontsize=9.5)
    ax.set_yticks(y); ax.set_yticklabels([r["lay"] for r in q], fontsize=9.5); ax.set_xlim(0, 20); ax.set_xlabel("物差し100と5で順が入れかわる組（%）")
    ax.legend(frameon=False, fontsize=9, loc="upper left", bbox_to_anchor=(1.0, 1.0)); ax.set_title("線の置き方を変えたときの、入れかわる組")
    save(fig, "a3205_settings.png", SRC + "12段は1,000本、ほかは2,000本")


if __name__ == "__main__":
    main()
