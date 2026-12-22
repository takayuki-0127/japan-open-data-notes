"""3001 3本のうちいちばん近い2本を、違う語の少なさと、同じ間違いの多さで決めたときの取り違え（写しの系統）

残った8本から3本を採る56通りのうち、いちばん近い2本が1つに決まるものを使う。
いちばん近い2本＝分かれる前に一緒に通った写しの数がいちばん多い2本。主な場は先頭の200語。
「どれが間違いか見分けられる」と置いた値と、見分けられず8本の多数決の文と比べた値を、必ず組で出す。
"""
import csv
import json
from itertools import combinations
import numpy as np
import matplotlib.pyplot as plt
from common import (make_field, kept, vote, common_steps, depth, field_check, rounded, mean_band, boot_band, round_half_up,
                    FIELD_EXPECTED, FIELD_SEED, KEEP, RES, DATA, save, RED, BROWN, GRAY, INK)

REMAKE = (299701, 299702, 299703, 299704, 299705)      # 場を作り直す確かめの種
SRC = "出典：作成者が置いた架空の写しの系統（乱数の種 2997）"


def band(v):
    m, lo, hi = mean_band(v)
    return {"mean": m, "low": lo, "high": hi}


def bband(fn, *c):
    m, lo, hi = boot_band(fn, *c)
    return {"mean": m, "low": lo, "high": hi}


def write_csv(path, rows):
    """入れ子（mean・low・high）は 列名・列名_low・列名_high に開いて書く"""
    flat = []
    for r in rows:
        o = {}
        for k, v in r.items():
            if isinstance(v, dict):
                o[k], o[k + "_low"], o[k + "_high"] = v["mean"], v["low"], v["high"]
            else:
                o[k] = v
        flat.append({k: round_half_up(v, 6) if isinstance(v, float) else v for k, v in o.items()})
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, list(flat[0]), lineterminator="\n"); w.writeheader(); w.writerows(flat)


def bars(ax, x, vals, color, width, label=None, hatch=None, nd=1, unit="%", fs=9, clip=100):
    """棒と幅（細い線）と値"""
    m = np.array([v["mean"] for v in vals]); lo = np.array([max(v["low"], 0) for v in vals])
    hi = np.array([v["high"] if clip is None else min(v["high"], clip) for v in vals])
    ax.bar(x, m, width, color=color, label=label, hatch=hatch, edgecolor="white" if hatch else color, linewidth=0.6)
    ax.errorbar(x, m, yerr=[np.maximum(m - lo, 0), np.maximum(hi - m, 0)], fmt="none", ecolor=INK, elinewidth=1, capsize=3)
    for a, b, h in zip(np.atleast_1d(x), m, hi):
        ax.annotate(f"{round_half_up(b, nd):.{nd}f}{unit}", (a, max(b, h)), xytext=(0, 3), textcoords="offset points", ha="center", fontsize=fs)


def checked():
    got = rounded(field_check())
    return {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}


def dump(out, no):
    with open(RES / f"a{no}_main.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)


def count(F, words=200, m=KEEP):
    """1回ごとの、外れの数（違う語の少なさ・同じ間違いの多さ・同じ間違い〔多数決の文と比べる〕・写した回数の道のり）と、使った3本の数"""
    X = kept(F, m); W = F["order"][:, :m]; S = common_steps(F["par"], W); Z = X[:, :, :words]; R = len(X)
    U = (Z - vote(X, F["tie"], F["alt"])[:, None, :words]) % (F["alt"] + 1)
    d = np.take_along_axis(depth(F["par"]), W, 1); A = np.zeros((4, R, m, m))
    for i, j in combinations(range(m), 2):
        A[0, :, i, j] = -(Z[:, i] != Z[:, j]).sum(1)
        A[1, :, i, j] = ((Z[:, i] == Z[:, j]) & (Z[:, i] > 0)).sum(1)
        A[2, :, i, j] = ((U[:, i] == U[:, j]) & (U[:, i] > 0)).sum(1)
        A[3, :, i, j] = -(d[:, i] + d[:, j] - 2 * S[:, i, j])        # 木の上で2本のあいだにある写しの回数
    miss = np.zeros((4, R)); tie = np.zeros((4, R)); n = np.zeros(R); near = np.zeros((2, R)); near_miss = np.zeros((2, R))
    for i, j, k in combinations(range(m), 3):
        pick = lambda M: np.stack([M[:, i, j], M[:, i, k], M[:, j, k]], 1)
        s = pick(S); top = s == s.max(1, keepdims=True); ok = top.sum(1) == 1; n += ok; ms = []
        for q in range(4):
            a = pick(A[q]); t = a == a.max(1, keepdims=True); v = 1 - (t & top).any(1) / t.sum(1)
            ms.append(v); miss[q] += ok * v; tie[q] += ok * (t.sum(1) > 1)
        for g, c in enumerate((ms[3] == 0, ms[3] > 0)):              # いちばん近い2本が、道のりでも1番に短い・そうでない
            near[g] += ok * c; near_miss[g] += ok * c * ms[0]
    return miss, tie, n, near, near_miss


def row(F, words=200, m=KEEP):
    miss, tie, n, _, _ = count(F, words, m)
    p = lambda x, y: 100 * x / y; g = lambda x, y, z: 100 * (x - y) / z
    return {"triples": band(n), "diff_miss": bband(p, miss[0], n), "same_miss": bband(p, miss[1], n), "gap": bband(g, miss[0], miss[1], n),
            "unknown_same_miss": bband(p, miss[2], n), "unknown_gap": bband(g, miss[0], miss[2], n),
            "diff_tie": bband(p, tie[0], n), "same_tie": bband(p, tie[1], n), "unknown_same_tie": bband(p, tie[2], n)}


def main():
    out = {"field_check": checked()}
    F = make_field(); LEN = (100, 200, 400, 1000)
    by = [{"words": w, **row(F, w)} for w in LEN]; out["by_words"] = by; out["main"] = by[1]
    # 違う語の少なさの外れを、木の形で分ける
    p = lambda x, y: 100 * x / y; why = {}
    for w in (200, 1000):
        miss, _, n, near, nm = count(F, w)
        why[str(w)] = {"path_miss": bband(p, miss[3], n), "near_share": bband(p, near[0], n), "miss_when_near": bband(p, nm[0], near[0]),
                       "miss_when_not_near": bband(p, nm[1], near[1]), "part_of_miss_not_near": bband(lambda a, b: 100 * a / b, nm[1], miss[0])}
        if w == 200:
            with open(DATA / "miss_per_run.csv", "w", encoding="utf-8") as f:
                f.write("run,triples,miss_fewest_diff,miss_shared_error,miss_shared_error_unknown\n")
                for r in range(len(n)):
                    f.write(f"{r + 1},{int(n[r])},{miss[0, r]:.6f},{miss[1, r]:.6f},{miss[2, r]:.6f}\n")
    out["why_diff"] = why
    var = [{"name": "主な場", **by[1]}, {"name": "残った写しが3本だけ", **row(F, 200, 3)}]
    for nm, k in (("間違い0.5%", {"p": .005}), ("間違い3%", {"p": .03}), ("直に写したもの2本", {"first": 2}), ("直に写したもの5本", {"first": 5}),
                  ("直前の3本からだけ写す木", {"recent": 3})):
        var.append({"name": nm, **row(make_field(**k))})
    out["variants"] = var
    rem = []
    for sd in REMAKE:
        G = make_field(sd); rem += [{"seed": sd, "words": w, **row(G, w)} for w in (200, 1000)]
    out["remade_fields"] = rem
    dump(out, 3001); write_csv(RES / "by_words.csv", by); write_csv(RES / "variants.csv", var); write_csv(RES / "remade_fields.csv", rem)

    # 図1：見分けられる・見分けられない
    fig, axes = plt.subplots(1, 2, figsize=(9.6, 4.5), sharey=True)
    for ax, k, t in ((axes[0], "same_miss", "どれが間違いか見分けられると置く"), (axes[1], "unknown_same_miss", "見分けられず、8本の多数決の文と比べる")):
        for x, w in enumerate((by[1], by[3])):
            bars(ax, [x - .19], [w["diff_miss"]], BROWN, .36, "違う語の少なさで決める" if x == 0 else None)
            bars(ax, [x + .19], [w[k]], RED, .36, "同じ間違いの多さで決める" if x == 0 else None)
        ax.set_xticks([0, 1]); ax.set_xticklabels(["200語の切れ端", "1,000語"]); ax.set_title(t, fontsize=11.5)
    axes[0].set_ylim(0, 37); axes[0].set_ylabel("近い2本を取り違えた割合（%）"); axes[0].legend(frameon=False, fontsize=9, loc="upper left")
    fig.suptitle("主な場では、間違いを見分けられないと、同じ間違いで決める有利は消える", y=1.0)
    save(fig, "a3001_known_vs_unknown.png", SRC + "。1,000回。細い線は平均の幅")

    # 図2：語の数
    fig, ax = plt.subplots(figsize=(8.4, 4.6)); x = np.arange(4)
    for k, c, ls, mk, lb in (("diff_miss", BROWN, "-", "o", "違う語の少なさ"), ("same_miss", RED, "-", "s", "同じ間違いの多さ（間違いを見分けられる）"),
                             ("unknown_same_miss", RED, "--", "^", "同じ間違いの多さ（多数決の文と比べる）")):
        m = np.array([v[k]["mean"] for v in by]); lo = np.array([v[k]["low"] for v in by]); hi = np.array([v[k]["high"] for v in by])
        ax.errorbar(x, m, yerr=[m - lo, hi - m], color=c, ls=ls, marker=mk, ecolor=INK, elinewidth=.9, capsize=3, label=lb)
    ax.set_xticks(x); ax.set_xticklabels([f"{w:,}語" for w in LEN]); ax.set_ylim(0, 48); ax.set_ylabel("近い2本を取り違えた割合（%）")
    ax.set_xlabel("使った語の数"); ax.legend(frameon=False, fontsize=9, loc="upper right")
    ax.set_title("語を増やしても、違う語の少なさの取り違えは残る")
    save(fig, "a3001_by_words.png", SRC + "。1,000回。細い線は平均の幅")

    # 図3：置き方
    fig, axes = plt.subplots(1, 2, figsize=(10.4, 4.6), sharey=True); y = np.arange(len(var))[::-1]
    for ax, k, t in ((axes[0], "gap", "間違いを見分けられると置く"), (axes[1], "unknown_gap", "多数決の文と比べる")):
        m = np.array([v[k]["mean"] for v in var]); lo = np.array([v[k]["low"] for v in var]); hi = np.array([v[k]["high"] for v in var])
        ax.errorbar(m, y, xerr=[m - lo, hi - m], fmt="s" if k == "gap" else "^", color=RED, ecolor=INK, elinewidth=1, capsize=3)
        for a, b in zip(m, y):
            ax.annotate(f"{round_half_up(a, 1):.1f}".replace("-", "−"), (a, b), xytext=(0, 8), textcoords="offset points", ha="center", fontsize=9,
                        bbox={"fc": "white", "ec": "none", "pad": .5})
        ax.axvline(0, color=INK, ls=":", lw=1); ax.set_xlim(-50, 45); ax.set_title(t, fontsize=11.5); ax.set_xlabel("取り違えの差（ポイント）\n右ほど、同じ間違いで決める方が少ない", fontsize=9.5)
    axes[0].set_yticks(y); axes[0].set_yticklabels([v["name"] for v in var]); axes[0].set_ylim(-.6, len(var) - .3)
    fig.suptitle("置き方を変えたときの、2つの決め方の差（200語）", y=1.0)
    save(fig, "a3001_variants.png", SRC + "。1,000回。細い線は平均の幅", y=-0.07)


if __name__ == "__main__":
    main()
