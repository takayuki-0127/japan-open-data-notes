"""3098 物を4つの型に大きく分けるのと16の型に細かく分けるのとで、1か所10個しか出ないとき、並びの相関はどれだけ違うか（出土品の並べ方）

16の型から物を出し、同じ物を山の年の近い型どうしでまとめて8つ・4つの型にして、並びの相関を比べる。
出た数・型の長さ・山の置き方・まとめ方を変えた場合と、型の山の年を知っている並べ方も数える。
"""
import json
import numpy as np
import matplotlib.pyplot as plt
from common import (make_field, type_share, draw_types, arrange, to_place, rank_corr, peaks, mean_band, q_inv, round_half_up, field_check, rounded, turn, save,
                    FIELD_EXPECTED, FIELD_SEED, RUNS, SITES, LENGTH, DATA, RES, BLUE, GRAY, PURPLE, INK)

NO = 3098
MAIN = 10                                   # 1か所で出た数
FINE = 16                                   # もとの型の数
KINDS = (4, 8, 16)
FINDS = (5, 10, 20, 30, 100, 300)
SRC = "出典：作成者が置いた架空の場（乱数の種 3093）。"
REMAKE = (309301, 309302, 309303, 309304, 309305)      # 場を作り直すときの種
PEAKSETS = (("山を外まで（−20〜120年）", (-20.0, 120.0)), ("山を内側だけ（10〜90年）", (10.0, 90.0)))


def show(v, nd=1):
    """図の数字（四捨五入）"""
    return f"{round_half_up(v, nd):.{nd}f}"


def band(v):
    """回ごとの値の［平均, 幅の下, 幅の上］"""
    return list(mean_band(v))


def swing(v):
    """1回ごとの10%点と90%点"""
    return [float(q_inv(v, .1)), float(q_inv(v, .9))]


def write_csv(path, rows):
    ks = list(rows[0])
    with open(path, "w", encoding="utf-8") as h:
        h.write(",".join(ks) + "\n")
        for r in rows:
            h.write(",".join(f"{r[k]:.6f}" if isinstance(r[k], float) else str(r[k]) for k in ks) + "\n")


def flat(name, m):
    """［値, 下, 上］を csv の3列に広げる"""
    return {name: m[0], name + "_lo": m[1], name + "_hi": m[2]}


def check_field():
    """共通の場の確かめの値と照らす"""
    raw = field_check(); got = rounded(raw)
    return {"expected": FIELD_EXPECTED, "got": got, "got_raw": raw, "all_equal": got == FIELD_EXPECTED}


def random_corr():
    """でたらめに並べて、向きだけをそろえたときの相関（手がかりがないときの値）"""
    z = np.argsort(np.random.default_rng([FIELD_SEED, 5]).random((RUNS, SITES)), 1) + 1
    return band(rank_corr(turn(z)))


def err(rows, key):
    """棒や点に付ける幅の線（下と上の長さ）"""
    return np.array([[r[key] - r[key + "_lo"] for r in rows], [r[key + "_hi"] - r[key] for r in rows]])


def group(X, k):
    """16の型を、並んでいる順に等しい数ずつまとめて k の型にする"""
    return X.reshape(X.shape[:2] + (k, -1)).sum(3)


def by_peak(F, X, c):
    """型の山の年を知っているときの並べ方：出た物の山の年の平均が小さい順"""
    return turn(to_place((X * c).sum(2) / X.sum(2), F["key"]))


def compare(F, Xs):
    """4・8・16の型の数の表を並べ、相関と、4つの型−16の型の差"""
    c = {k: rank_corr(arrange(F, X)) for k, X in zip(KINDS, Xs)}; d = c[4] - c[16]
    return c, {**flat("corr4", band(c[4])), **flat("corr8", band(c[8])), **flat("corr16", band(c[16])), **flat("diff4_16", band(d)), **flat("higher4_pct", band(100. * (d > 0)))}


def line(F, n, length=LENGTH, lo=0.0, hi=100.0, order=None):
    X = draw_types(F, type_share(F["t"], peaks(FINE, lo, hi), length), n)
    Y = X if order is None else X[:, :, order]
    c, m = compare(F, [group(Y, 4), group(Y, 8), X])
    return X, c, m


def main():
    out = {"field_check": check_field(), "random_corr": random_corr()}; F = make_field()
    # ---- 主な値 ----
    X, c, m = line(F, MAIN); p = peaks(FINE)
    out["main"] = {"finds": MAIN, "length": LENGTH, **{k: m[k] for k in m}, "swing": {str(k): swing(c[k]) for k in KINDS}, "diff_swing": swing(c[4] - c[16]),
                   "higher16_pct": band(100. * (c[4] < c[16])), "same_pct": band(100. * (c[4] == c[16]))}
    known = {k: rank_corr(by_peak(F, group(X, k), p.reshape(k, -1).mean(1))) for k in KINDS}
    out["known_peaks"] = {**{str(k): band(known[k]) for k in KINDS}, "diff4_16": band(known[4] - known[16])}
    # ---- 出た数と型の長さ ----
    table = []
    for L in (40.0, 18.0, 60.0):
        for n in FINDS:
            table.append({"length": int(L), "finds": n, **line(F, n, L)[2]})
    # ---- 置き方 ----
    rob = [{"setting": "主な場（10個）", **m}]
    for s, b in PEAKSETS:
        rob.append({"setting": s, **line(F, MAIN, LENGTH, *b)[2]})
    for n in (10, 30):
        rob.append({"setting": "型の数ごとに山を置き直す（どれも40年、%d個）" % n, **compare(F, [draw_types(F, type_share(F["t"], peaks(k)), n) for k in KINDS])[1]})
    one = np.random.default_rng([NO, 4]).permutation(FINE); rob.append({"setting": "山の年と関係なくまとめる（主な1通り）", **line(F, MAIN, order=one)[2]})
    g = np.random.default_rng([NO, 5]); mixed = []
    for i in range(20):
        o = g.permutation(FINE); y = line(F, MAIN, order=o)[2]; mixed.append({"way": i + 1, "order": " ".join(str(v + 1) for v in o), **flat("corr4", [y["corr4"], y["corr4_lo"], y["corr4_hi"]]), **flat("diff4_16", [y["diff4_16"], y["diff4_16_lo"], y["diff4_16_hi"]])})
    v = [w["corr4"] for w in mixed]
    out["mixed_ways"] = {"main_way": " ".join(str(z + 1) for z in one), "ways": 20, "corr4_min": min(v), "corr4_median": float(q_inv(v, .5)), "corr4_max": max(v), "ways_below_16types": int(sum(w["diff4_16_hi"] < 0 for w in mixed))}
    remake = []
    for s in REMAKE:
        H = make_field(s); remake.append({"seed": s, **line(H, MAIN)[2], **{"len18_" + a: b for a, b in line(H, MAIN, 18.0)[2].items() if a.startswith("diff")}})
    out.update(by_finds=table, robust=rob, remake=remake)
    with open(RES / "a3098_main.json", "w", encoding="utf-8") as h:
        json.dump(out, h, ensure_ascii=False, indent=1)
    write_csv(RES / "by_length_and_finds.csv", table); write_csv(RES / "robust.csv", rob); write_csv(RES / "mixed_ways.csv", mixed)
    write_csv(DATA / "runs_corr_4_8_16.csv", [{"run": i + 1, **{"corr%d" % k: float(c[k][i]) for k in KINDS}} for i in range(RUNS)])

    # ---- 図1：出た数と相関（長さ40年と18年） ----
    rnd = out["random_corr"][0]; fig, axes = plt.subplots(1, 2, figsize=(10, 4.4), sharey=True); x = np.arange(len(FINDS))
    for ax, L in zip(axes, (40, 18)):
        t = [r for r in table if r["length"] == L]
        for k, ls, mk in ((4, "-", "o"), (8, "--", "s"), (16, ":", "^")):
            ax.plot(x, [r["corr%d" % k] for r in t], color=BLUE, ls=ls, marker=mk, ms=6, lw=1.8, mfc="white" if k == 16 else BLUE, label=f"{k}つの型" if k < 10 else f"{k}の型")
        ax.axhline(rnd, color=GRAY, lw=1.4, ls="--", label="でたらめに並べた値（%s）" % show(rnd, 2))
        ax.set_xticks(x); ax.set_xticklabels([f"{n}個" for n in FINDS]); ax.set_ylim(0, 1.05); ax.set_xlabel("1か所で出た数"); ax.set_title(f"型の長さ{L}年", fontsize=12)
        a, b = t[1]["corr4"], t[1]["corr16"]
        ax.annotate(f"10個：4つの型 {show(a, 4)}\n　　　16の型 {show(b, 4)}", (1, min(a, b)), (1.5, .52), fontsize=9.5, arrowprops={"arrowstyle": "-", "color": INK, "lw": .8})
    axes[0].set_ylabel("並びの相関（0〜1）"); axes[0].legend(frameon=False, fontsize=8.5, loc="lower right", bbox_to_anchor=(1, .16)); fig.tight_layout()
    save(fig, "a3098_corr_by_finds.png", SRC + "同じ物を4つ・8つ・16の型に分けた、5,000回の平均")

    # ---- 図2：4つの型−16の型 ----
    fig, axes = plt.subplots(1, 3, figsize=(10.4, 4.1))
    for ax, L in zip(axes, (18, 40, 60)):
        t = [r for r in table if r["length"] == L and r["finds"] in (10, 30, 100)]; y = [r["diff4_16"] for r in t]; w = max(max(y), 0) - min(min(y), 0)
        ax.bar(range(3), y, color=BLUE, width=.58, yerr=err(t, "diff4_16"), ecolor=INK, error_kw={"elinewidth": 1}, label="4つの型−16の型")
        for i, r in enumerate(t):
            up = r["diff4_16"] >= 0; e = r["diff4_16_hi"] if up else r["diff4_16_lo"]
            ax.text(i, e + (.03 if up else -.03) * w, ("+" if up else "−") + show(abs(r["diff4_16"]), 4), ha="center", va="bottom" if up else "top", fontsize=9.5)
        ax.axhline(0, color=INK, ls=":", lw=1.2, label="差0"); ax.set_xticks(range(3)); ax.set_xticklabels(["10個", "30個", "100個"]); ax.set_xlabel("1か所で出た数"); ax.set_title(f"型の長さ{L}年", fontsize=12)
        lo, hi = min(min(y), 0), max(max(y), 0); ax.set_ylim(lo - .18 * w, hi + .32 * w)
    axes[0].set_ylabel("相関の差（0より上なら4つの型が高い）"); axes[2].legend(frameon=False, fontsize=8.5, loc="upper right"); fig.tight_layout()
    save(fig, "a3098_diff_by_length.png", SRC + "5,000回の平均。縦の目盛りは3つの図で違う。細い線は平均の幅")

    # ---- 図3：まとめ方と、山の年を知っている並べ方 ----
    fig, ax = plt.subplots(figsize=(8.8, 4.3)); k3 = out["known_peaks"]; mx = rob[-1]
    items = [("4つの型\n近い年でまとめる", [m["corr4"], m["corr4_lo"], m["corr4_hi"]], BLUE, None), ("16の型", [m["corr16"], m["corr16_lo"], m["corr16_hi"]], BLUE, None),
             ("4つの型\n年と関係なく\nまとめる（1通り）", [mx["corr4"], mx["corr4_lo"], mx["corr4_hi"]], BLUE, "//"), ("4つの型\n山の年を知って\n並べる", k3["4"], PURPLE, None), ("16の型\n山の年を知って\n並べる", k3["16"], PURPLE, None)]
    for i, (_, v, col, hat) in enumerate(items):
        ax.bar(i, v[0], color=col, width=.6, hatch=hat, edgecolor="white" if hat else col, yerr=[[v[0] - v[1]], [v[2] - v[0]]], ecolor=INK, error_kw={"elinewidth": 1}, label={0: "割合の表だけで並べる", 3: "型の山の年を知って並べる"}.get(i))
        ax.text(i, v[2] + .015, show(v[0], 4), ha="center", fontsize=10)
    ax.axhline(rnd, color=GRAY, lw=1.4, ls="--", label="でたらめに並べた値（%s）" % show(rnd, 2)); ax.set_xticks(range(5)); ax.set_xticklabels([a for a, *_ in items], fontsize=9.5)
    ax.set_ylim(0, 1.12); ax.set_yticks(np.arange(0, 1.01, .2)); ax.set_ylabel("並びの相関（0〜1）"); ax.set_title("1か所10個、型の長さ40年のとき", fontsize=12); ax.legend(frameon=False, fontsize=9, loc="upper center", ncol=3)
    save(fig, "a3098_grouping_and_known.png", SRC + "5,000回の平均。細い線は平均の幅。\n年と関係ないまとめ方は1通りの値で、別に決めた%d通りでは%s〜%s" % (out["mixed_ways"]["ways"], show(out["mixed_ways"]["corr4_min"], 4), show(out["mixed_ways"]["corr4_max"], 4)))


if __name__ == "__main__":
    main()
