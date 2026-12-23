"""3207 前後5点の平均で線を滑らかにすると長さは何%短くなり、3回くり返すと何%短くなるのか（曲がった線の長さ）

自分と前後5点ずつの11点の平均で点を置き直し、点を結んだ長さを元の線と比べる。
くり返す回数・平均する点の数・線の置き方を変えた場合も数える。場面の種は使わない。
"""
import json
import numpy as np
import matplotlib.pyplot as plt
from common import *

NO = 3207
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


def smooth(X, half=5, times=1):
    """前後 half 点の平均。端に近い点は、前後で同じ数だけ取れる所まで狭める（両端は動かない）"""
    n = X.shape[1]; i = np.arange(n); h = np.minimum(half, np.minimum(i, n - 1 - i))
    for _ in range(times):
        c = np.concatenate([np.zeros((len(X), 1, 2)), np.cumsum(X, 1)], 1)
        X = (c[:, i + h + 1] - c[:, i - h]) / (2 * h + 1)[None, :, None]
    return X


def cut(a, T):
    """短くなった割合（%）の［値, 下, 上］"""
    r, lo, hi = ratio_band(a, T); return [100 * (1 - r), 100 * (1 - hi), 100 * (1 - lo)]


def one_three(X):
    T = length(X); Y = smooth(X); a = length(Y); b = length(smooth(Y, 5, 2))
    return {**flat("once_pct", cut(a, T)), **flat("three_pct", cut(b, T)), **flat("three_over_once", ratio_band(T - b, T - a))}


def main():
    out = {"field_check": check_field()}
    X = make_lines(); T = length(X); m = one_three(X); rep = []; Y = X; move = []
    for t in range(1, 21):
        Y = smooth(Y)
        if t in (1, 2, 3, 5, 10, 20): rep.append({"times": t, **flat("cut_pct", cut(length(Y), T))})
        if t in (1, 3):
            d = np.hypot(*np.moveaxis(Y - X, 2, 0)); move.append({"times": t, **flat("mean", mean_band(d.mean(1))), **flat("largest", mean_band(d.max(1)))})
            if t == 1: one = length(Y)
            else: three = length(Y); keep3 = Y[0].copy()
    q1, q3 = 100 * (1 - one / T), 100 * (1 - three / T)
    out["main"] = {**m, "times3_if_added_pct": 3 * m["once_pct"], "per_line_once": [float(q_inv(q1, v)) for v in (.1, .5, .9)], "per_line_three": [float(q_inv(q3, v)) for v in (.1, .5, .9)],
                   "true_mean": float(T.mean()), "once_mean": float(one.mean()), "three_mean": float(three.mean()),
                   "end_to_end_kept": bool(np.allclose(keep3[[0, -1]], X[0, [0, -1]], atol=1e-6))}
    out["repeat"] = rep; out["move"] = move
    w = [min(5, j, 2048 - j) for j in range(2049)]        # 1点ずつ平均する素朴な計算（3本）
    out["check_naive"] = float(max(np.abs(smooth(X[:3])[i, j] - X[i, j - w[j]:j + w[j] + 1].mean(0)).max() for i in range(3) for j in range(2049)))
    out["half"] = [{"half": h, "points": 2 * h + 1, **flat("cut_pct", cut(length(smooth(X, h)), T))} for h in (1, 2, 3, 5, 8, 9, 10, 15, 20)]
    out["robust"] = [{"lay": name, "lines": v.get("lines", LINES), **one_three(make_lines(**v))} for name, v in LAYS]
    out["remake"] = [{"seed": z, **one_three(make_lines(z))} for z in REMAKE]; out["crossing"] = crossing_rows()

    with open(RES / "a3207_main.json", "w", encoding="utf-8") as h:
        json.dump(out, h, ensure_ascii=False, indent=1)
    for k in ("repeat", "half", "move", "robust", "remake"):
        write_csv(RES / f"{k}.csv", out[k])
    write_csv(DATA / "line_lengths.csv", [{"line": i + 1, "true": float(T[i]), "once": float(one[i]), "three": float(three[i])} for i in range(len(T))])

    # ---- 図1：線の一部 ----
    fig, axes = plt.subplots(2, 1, figsize=(8.6, 5.6), sharex=True, sharey=True); s = slice(900, 1101)
    for ax, t in zip(axes, (1, 3)):
        Z = smooth(X[:1], 5, t)[0]; ax.plot(*X[0, s].T, color=INK, lw=.7, label="元の線"); ax.plot(*Z[s].T, color=PURPLE, lw=2, label="滑らかにした線")
        ax.set_title(f"{t}回かけた線", fontsize=12); ax.set_aspect("equal"); ax.set_ylabel("縦の場所")
    axes[1].set_xlabel("横の場所"); axes[0].legend(frameon=False, fontsize=9, loc="best"); fig.suptitle("前後5点の平均で、細かい曲がりが消える", y=.99)
    save(fig, "a3207_example.png", SRC + "1本目の線の901〜1,101番目の点", y=.01)
    # ---- 図2：くり返し ----
    fig, ax = plt.subplots(figsize=(8, 4.6)); t = [r["times"] for r in rep]; v = [r["cut_pct"] for r in rep]; x = np.arange(len(t))
    ax.bar(x, v, color=PURPLE, width=.6, hatch=["//" if a == 3 else "" for a in t], edgecolor="white", label="短くなった割合（斜線は3回）")
    ax.errorbar(x, v, err(rep, "cut_pct"), fmt="none", ecolor=INK, lw=1, capsize=3, label="値の幅")
    for a, b in zip(x, v): ax.text(a, b + 1, show(b, 2) + "%", ha="center", fontsize=9.5)
    ax.set_xticks(x); ax.set_xticklabels([f"{a}回" for a in t]); ax.set_ylim(0, 52); ax.set_xlabel("前後5点の平均をかけた回数"); ax.set_ylabel("元の長さより短い分（%）")
    ax.legend(frameon=False, fontsize=9, loc="upper left"); ax.set_title("最初の1回で大きく減り、あとは少しずつ減り続ける"); save(fig, "a3207_repeat.png", SRC + "2,000本の長さの合計どうしの割合")
    # ---- 図3：置き方 ----
    q = [r for r in out["robust"] if not r["lay"].startswith("11段の")]; fig, ax = plt.subplots(figsize=(8.4, 4.8)); y = np.arange(len(q))[::-1]
    ax.barh(y + .2, [r["once_pct"] for r in q], height=.36, color=PURPLE, label="1回"); ax.barh(y - .2, [r["three_pct"] for r in q], height=.36, color=PURPLE, hatch="//", edgecolor="white", label="3回")
    for a, r in zip(y, q):
        ax.text(r["once_pct"] + .5, a + .2, show(r["once_pct"], 2) + "%", va="center", fontsize=9); ax.text(r["three_pct"] + .5, a - .2, show(r["three_pct"], 2) + "%", va="center", fontsize=9)
    ax.set_yticks(y); ax.set_yticklabels([r["lay"] for r in q], fontsize=9.5); ax.set_xlim(0, 52); ax.set_xlabel("元の長さより短い分（%）")
    ax.legend(frameon=False, fontsize=9.5, loc="upper left", bbox_to_anchor=(1.0, 1.0)); ax.set_title("短くなる割合は、線の曲がり方で大きく変わる"); save(fig, "a3207_settings.png", SRC + "前後5点の平均。12段は1,000本、ほかは2,000本")


if __name__ == "__main__":
    main()
