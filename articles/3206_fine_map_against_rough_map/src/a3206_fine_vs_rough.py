"""3206 細かい図（物差し10）で測った線と粗い図（物差し50）で測った線を比べると、本当は1割以上長い線の方が短く出る組は何%なのか（曲がった線の長さ）

長い方の線を粗い図、短い方の線を細かい図で測る。本当の長さの比が1.1倍以上の組だけを数える。
本当の長さの比・図の組・線の置き方を変えた場合も数える。場面の種は使わない。
"""
import json
import numpy as np
import matplotlib.pyplot as plt
from common import *

NO = 3206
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


def cross(coarse, fine, T, lo=1.1, hi=np.inf):
    """本当の長さの比（長い方÷短い方）が lo 以上 hi 未満の組で、長い方を粗い図（coarse）、短い方を細かい図（fine）で測ると、長い方が短く出る組"""
    m = T[:, None] / T[None]; o = (m >= lo) & (m < hi); w = (coarse[:, None] < fine[None]) & o
    return {"pairs": int(o.sum()), "reversed": int(w.sum()), **flat("rev_pct", share(jack(w, o)))}


def main():
    out = {"field_check": check_field()}
    X = make_lines(); T = length(X); L = {r: ruler(X, r) for r in RULERS}; n = len(T)
    m = cross(L[50], L[10], T); out["main"] = {**m, "of_all_ordered_pct": 100 * m["pairs"] / (n * (n - 1)), "fine_over_rough": list(ratio_band(L[10], L[50]))}
    a, b, t = L[50][:200].tolist(), L[10][:200].tolist(), T[:200].tolist()      # 組を1つずつ数える素朴な数え方
    q = [(a[i] < b[j]) for i in range(200) for j in range(200) if t[i] >= 1.1 * t[j]]; c = cross(L[50][:200], L[10][:200], T[:200])
    out["check_naive_200"] = {"naive": [len(q), sum(q)], "fast": [c["pairs"], c["reversed"]]}

    # ---- 本当の長さの比ごと ----
    out["by_ratio"] = [{"ratio": lab, **cross(L[50], L[10], T, lo, hi)} for lab, lo, hi in
                       (("1.1〜1.2倍", 1.1, 1.2), ("1.2〜1.3倍", 1.2, 1.3), ("1.3〜1.5倍", 1.3, 1.5), ("1.5倍以上", 1.5, np.inf))]
    # ---- 図の組 ----
    out["maps"] = [{"rough": p, "fine": q, "fine_over_rough": float(L[q].sum() / L[p].sum()), **cross(L[p], L[q], T)}
                   for p, q in ((50, 50), (10, 10), (20, 10), (100, 50), (50, 20), (50, 10), (50, 5), (100, 10), (100, 5))]
    # ---- 置き方 ----
    rob = []
    for name, v in LAYS:
        Y = make_lines(**v); a, b = ruler(Y, 50), ruler(Y, 10); rob.append({"lay": name, "lines": len(Y), "fine_over_rough": float(b.sum() / a.sum()), **cross(a, b, length(Y))})
    out["robust"] = rob; rem = []
    for z in REMAKE:
        Y = make_lines(z); rem.append({"seed": z, **cross(ruler(Y, 50), ruler(Y, 10), length(Y))})
    out["remake"] = rem; out["crossing"] = crossing_rows()

    # ---- 本当の長さごとの、測った長さの平均 ----
    e = np.arange(1700, 3700, 100); curve = []
    for lo in e:
        w = (T >= lo) & (T < lo + 100)
        if w.sum() >= 20: curve.append({"true_from": int(lo), "lines": int(w.sum()), "true": float(T[w].mean()), "r50": float(L[50][w].mean()), "r10": float(L[10][w].mean())})
    with open(RES / "a3206_main.json", "w", encoding="utf-8") as h:
        json.dump(out, h, ensure_ascii=False, indent=1)
    for k in ("by_ratio", "maps", "robust", "remake"):
        write_csv(RES / f"{k}.csv", out[k])
    write_csv(DATA / "measured_by_true_length.csv", curve)
    write_csv(DATA / "line_lengths.csv", [{"line": i + 1, "true": float(T[i]), "r50": float(L[50][i]), "r10": float(L[10][i])} for i in range(n)])

    def bars(rows, labels, name, title, xl, note, xlim, low=-.02):
        fig, ax = plt.subplots(figsize=(8, .5 * len(rows) + 1.6)); y = np.arange(len(rows))[::-1]; v = [r["rev_pct"] for r in rows]
        ax.barh(y, v, color=BLUE, height=.6, label="長い方が短く出る組の割合"); ax.errorbar(v, y, xerr=err(rows, "rev_pct"), fmt="none", ecolor=INK, lw=1, capsize=3, label="値の幅")
        for a, r in zip(y, rows): ax.text(r["rev_pct_hi"] + 1.2, a, show(r["rev_pct"], 2) + "%" if r["reversed"] else "0組", va="center", fontsize=9.5)
        ax.set_yticks(y); ax.set_yticklabels(labels, fontsize=9.5); ax.set_xlim(0, xlim); ax.set_xlabel(xl); ax.set_title(title)
        ax.legend(frameon=False, fontsize=9, loc="upper left", bbox_to_anchor=(1.0, 1.0)); save(fig, name, SRC + note, y=low)

    # ---- 図1：置き方 ----
    q = [r for r in rob if not r["lay"].startswith("11段の")]
    bars(q, [r["lay"] for r in q], "a3206_settings.png", "約半分になるのは主な線での値で、置き方で大きく変わる", "1割以上長い方の線が短く出る組（%）",
         "粗い図は物差し50、細かい図は物差し10。12段は1,000本、ほかは2,000本", 75)
    # ---- 図2：本当の長さと測った長さ ----
    fig, ax = plt.subplots(figsize=(8, 5)); x = [r["true"] for r in curve]; r50, r10 = [r["r50"] for r in curve], [r["r10"] for r in curve]
    ax.plot(x, r10, "o--", color=BLUE, mfc="white", label="細かい図（物差し10）で測った長さ"); ax.plot(x, r50, "o-", color=BLUE, label="粗い図（物差し50）で測った長さ")
    s, z = 2300., 2300 * 1.2; h = np.interp(s, x, r10); k = np.interp(z, x, r50)
    ax.plot([s, z], [h, k], "s", color=INK, ms=7, zorder=5); ax.annotate("", (z, h), (s, h), arrowprops=dict(arrowstyle="->", color=INK, lw=1.2)); ax.plot([z, z], [h, k], ":", color=INK)
    ax.text((s + z) / 2, h + 25, "本当は2割長い", ha="center", fontsize=10); ax.text(z + 20, k - 45, "それでも短く出る", va="center", fontsize=10)
    ax.set_xlabel("本当の長さ（100ごとにまとめた平均）"); ax.set_ylabel("測った長さの平均"); ax.legend(frameon=False, fontsize=9.5, loc="upper left")
    ax.set_title("同じ線でも、粗い図の長さは細かい図より短く出る"); save(fig, "a3206_measured_length.png", SRC + "20本以上ある区切りだけを描いた。縦の軸は0から始めていない")
    # ---- 図3：本当の長さの比と、図の組 ----
    bars(out["by_ratio"], [r["ratio"] for r in out["by_ratio"]], "a3206_by_ratio.png", "本当の長さの差が大きいほど、逆には出にくい", "長い方の線が短く出る組（%）", "粗い図は物差し50、細かい図は物差し10", 108, low=-.07)
    bars(out["maps"], [f"粗い{r['rough']}・細かい{r['fine']}" if r["rough"] != r["fine"] else f"どちらも{r['rough']}" for r in out["maps"]], "a3206_map_pairs.png",
         "2つの図の物差しが離れるほど、逆に出る組が増える", "1割以上長い方の線が短く出る組（%）", "長い方の線を粗い図、短い方の線を細かい図で測る", 108)


if __name__ == "__main__":
    main()
