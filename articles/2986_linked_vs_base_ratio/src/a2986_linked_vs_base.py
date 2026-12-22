"""2986 残る割合が10%から60%に変わると、つないでまとめた器の数は、底の数の何倍から何倍に縮むのか？（かけらの数）

共通の場（場の種2985、器200個、2,000回）。つないだ数（1片以上残った器）と底の数（残った底の片）を同じ回で数え、
何倍か・何個ちがうかが、残る割合でどう動くかを5%刻みで並べる。どちらも割り戻す前の数。
"""
import json
import time
import numpy as np
import matplotlib.pyplot as plt
from common import *

NO = 2986
SRC = "出典：作成者が置いた架空のデータ（記事2986、乱数の種 2985）"
REMAKE = tuple(NO * 100 + i for i in range(1, 6))      # 場を作り直す確かめの種
STEPS = tuple(range(5, 101, 5))                         # 残る割合（%）


def m3(v):
    """回ごとの値の平均と幅［平均, 幅の下, 幅の上］"""
    return list(mean_band(v))


def b3(fn, *cols):
    """平均どうしから fn で出す値と、回を束にした引き直しの幅"""
    return list(boot_band(fn, *cols))


def swing(v):
    """1回の振れ：10%点と90%点"""
    return [float(q_inv(v, .1)), float(q_inv(v, .9))]


def check_field():
    got = rounded(field_check())
    return {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}


def write_csv(path, rows):
    """幅つきの値は3列（平均・下・上）、振れは2列に広げて書く"""
    out = []
    for r in rows:
        o = {}
        for k, v in r.items():
            if isinstance(v, list) and len(v) == 3:
                o[k], o[k + "_low"], o[k + "_high"] = v
            elif isinstance(v, list):
                o[k + "_p10"], o[k + "_p90"] = v
            else:
                o[k] = v
        out.append(o)
    with open(path, "w", encoding="utf-8") as f:
        f.write(",".join(out[0]) + "\n")
        for o in out:
            f.write(",".join(f"{v:.6f}" if isinstance(v, float) else str(v) for v in o.values()) + "\n")


def err(rows, key):
    """棒や点に付ける幅（平均からの下・上の長さ）"""
    a = np.array([r[key] for r in rows]); return a[:, 0], np.stack([a[:, 0] - a[:, 1], a[:, 2] - a[:, 0]])


def t(x, nd=1):
    return f"{round_half_up(abs(x), nd):.{nd}f}"


def sg(x, nd=1):
    """符号つきの文字"""
    return ("+" if x > 0 else "−") + t(x, nd)


EB = {"ecolor": INK, "elinewidth": 1.1, "capsize": 2.5}


ratio = lambda a, c: a / c


def two(F, p):
    k = keep_even(F, p); return count_linked(k), count_base(k)


def row(name, pct, a, c, counts=COUNTS, split=1):
    p = pct / 100; f = 200 * float((1 - none_share(p, split=split)) @ np.array(counts) / 200)
    ok = c > 0
    return {"name": name, "keep_pct": pct, "linked": m3(a), "base": m3(c), "ratio": b3(ratio, a, c), "ratio_swing": swing(a[ok] / c[ok]), "gap": m3(a - c), "gap_swing": swing(a - c),
            "formula_linked": f, "formula_base": 200 * p, "formula_ratio": f / (200 * p), "formula_gap": f - 200 * p, "ratio_limit": 1 / p}


def peak(counts=COUNTS, split=1):
    """式：つないだ数と底の数の開き（個）がいちばん大きい残る割合（0.01%刻み）と、その開き"""
    ps = np.arange(1, 10000) / 10000; c = np.array(counts)
    v = np.array([(1 - none_share(p, split=split)) @ c - 200 * p for p in ps]); i = int(v.argmax()); return {"keep_pct": float(100 * ps[i]), "gap": float(v[i])}


def main():
    t0 = time.time(); res = {"field_check": check_field()}
    F = make_field(); D = {q: two(F, q / 100) for q in STEPS}; del F
    res["sweep"] = [row("主な場", q, *D[q]) for q in STEPS]
    (a1, c1), (a6, c6) = D[10], D[60]
    res["from10_to60"] = {"linked_times": b3(ratio, a6, a1), "base_times": b3(ratio, c6, c1), "linked_add": m3(a6 - a1), "base_add": m3(c6 - c1),
                          "ratio10_over_ratio60": b3(lambda a, c, d, e: a / c / (d / e), a1, c1, a6, c6), "ratio_shrinks_runs_pct": m3(100. * (a1 * c6 > a6 * c1)),
                          "gap30_minus_gap10": m3((D[30][0] - D[30][1]) - (a1 - c1)), "gap60_minus_gap30": m3((a6 - c6) - (D[30][0] - D[30][1])), "gap60_minus_gap10": m3((a6 - c6) - (a1 - c1))}
    sets = [r for r in res["sweep"] if r["keep_pct"] in (10, 30, 60)]; res["formula_peak"] = [{"name": "主な場", **peak()}]
    for name, kw in (("片の数を2倍", dict(split=2)), ("小だけ200個", dict(counts=(200, 0, 0))), ("大だけ200個", dict(counts=(0, 0, 200)))):
        G = make_field(**kw); sets += [row(name, q, *two(G, q / 100), **kw) for q in (10, 30, 60)]; del G; res["formula_peak"].append({"name": name, **peak(**kw)})
    res["settings"] = sets; res["remake"] = []
    for sd in REMAKE:
        G = make_field(sd); v = {q: two(G, q / 100) for q in (10, 30, 60)}; del G
        res["remake"].append({"seed": sd, **{"ratio_%d" % q: b3(ratio, *v[q]) for q in v}, **{"gap_%d" % q: m3(v[q][0] - v[q][1]) for q in v}})

    json.dump(res, open(RES / "a2986_main.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    write_csv(RES / "settings.csv", sets); write_csv(RES / "remake.csv", res["remake"]); write_csv(DATA / "sweep_keep.csv", res["sweep"])

    S = res["sweep"]; x = np.array(STEPS)
    # 図1：2つの数の動きと開き
    fig, ax = plt.subplots(figsize=(8.6, 4.8)); a, ea = err(S, "linked"); c, ec = err(S, "base")
    ax.errorbar(x, a, yerr=ea, color=BLUE, marker="o", ms=5, label="つないだ数", **EB); ax.errorbar(x, c, yerr=ec, color=ORANGE, marker="s", ls="--", ms=5, label="底の数", **EB)
    ax.axhline(200, color=GRAY, lw=1.3); ax.text(1, 204, "割った器200個", fontsize=9)
    for q in (10, 30, 60):
        i = STEPS.index(q); ax.plot([q, q], [c[i] + 4, a[i] - 4], color=INK, ls=":", lw=1.2); ax.text(q + 1.2, (a[i] + c[i]) / 2, "開き\n" + t(a[i] - c[i]) + "個", fontsize=10, va="center")
    ax.set_xlim(0, 102); ax.set_ylim(0, 222); ax.set_xticks(range(0, 101, 10)); ax.set_xlabel("残る割合（%）"); ax.set_ylabel("数えた器の数（2,000回の平均）"); ax.legend(frameon=False, fontsize=10, loc="lower right")
    ax.set_title("2つの数え方の開きは、いったん広がってから閉じる"); save(fig, "a2986_two_counts.png", SRC + "。割り戻す前の数。黒い細い線は平均の幅")

    # 図2：何倍か
    fig, ax = plt.subplots(figsize=(8.6, 4.6)); y, e = err(S, "ratio")
    ax.plot(x, [r["ratio_limit"] for r in S], color=GRAY, lw=1.4, ls="-.", label="上の限り（1÷残る割合）"); ax.plot(x, [r["formula_ratio"] for r in S], "D", color=GRAY, ms=7, label="式の値")
    ax.errorbar(x, y, yerr=e, color=BLUE, marker="o", ms=3.5, label="つないだ数は底の数の何倍か", **EB); ax.axhline(1, color=INK, ls=":", lw=1.1)
    for q in (10, 30, 60): i = STEPS.index(q); ax.annotate(t(y[i], 2) + "倍", (q, y[i]), (q - (1 if q > 10 else 2), y[i] - .95) if q < 60 else (q, y[i] + .45), fontsize=10.5, ha="center")
    ax.set_xlim(0, 102); ax.set_ylim(0, 10.5); ax.set_xticks(range(0, 101, 10)); ax.set_xlabel("残る割合（%）"); ax.set_ylabel("何倍か"); ax.legend(frameon=False, fontsize=10, loc="upper right")
    ax.set_title("何倍かは、残る割合が上がるほど1倍へ縮む"); save(fig, "a2986_ratio.png", SRC + "。上の限りは残る10%で10倍、5%で20倍（図の外）")

    # 図3：割れ方を変える
    names = ["小だけ200個", "主な場", "大だけ200個", "片の数を2倍"]; fig, axes = plt.subplots(1, 2, figsize=(10.6, 4.5))
    for ax, key, yl, tt in ((axes[0], "ratio", "つないだ数は底の数の何倍か", "何倍か"), (axes[1], "gap", "つないだ数−底の数（個）", "何個ちがうか")):
        for i, (n, mk, ls) in enumerate(zip(names, "^oDv", ("--", "-", ":", "-."))):
            s = sorted([r for r in sets if r["name"] == n], key=lambda r: r["keep_pct"]); y, e = err(s, key); ax.errorbar(np.arange(3) + (i - 1.5) * .06, y, yerr=e, color=BLUE, marker=mk, ls=ls, ms=6, mfc="white" if i % 2 == 0 else BLUE, label=n, **EB)
        ax.set_xticks(range(3), ["残る10%", "残る30%", "残る60%"]); ax.set_ylabel(yl); ax.set_title(tt, fontsize=12); ax.set_ylim(0, None)
    axes[0].axhline(1, color=INK, ls=":", lw=1.1); axes[0].legend(frameon=False, fontsize=9.5)
    fig.suptitle("割れ方を変えると、残る10%では大きく分かれ、60%では近い値に寄る", fontsize=13); fig.tight_layout(); save(fig, "a2986_settings.png", SRC)
    print("秒 %.1f" % (time.time() - t0), res["field_check"]["all_equal"])


if __name__ == "__main__":
    main()
