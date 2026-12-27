"""3848 40枚の中身を2枚ずつ20種類から4枚ずつ10種類、8枚ずつ5種類に替えると、手数は何%変わるのか？（札合わせ）

4枚・8枚ある絵も、2枚そろえば取る。取るのはどれも20組。
全部覚える人と覚えない人の平均は順に足す式で決まる。6枚覚える人は数えて出す。
"""
import json
from collections import Counter
from functools import lru_cache
import numpy as np
import matplotlib.pyplot as plt
from common import play, ALL, mean_band, exact_none, exact_all, save, RES, DATA, BLUE, ORANGE, GRAY, INK, BROWN
from tools import FADE, check_field, change_band, diff_band, span, outside, wcsv, plain

SEED = 3848
COPIES = (2, 4, 8)
SRC = "出典：作成者が置いた架空の絵札（記事3848。乱数の種 3848）"


def exact_all_copies(pairs, copies):
    """全部覚える人の手数の平均（式）。絵ごとに（まだ見ていない枚数 u、見て残っている枚数 s＝0か1）を持ち、順に足す"""
    def swap(state, old, new):
        z = list(state); z.remove(old)
        if new != (0, 0):
            z.append(new)
        return tuple(sorted(z))

    @lru_cache(None)
    def e(state):
        if not state:
            return 0.0
        n = sum(u for u, s in state); h = 0.0
        for (u, s), k in Counter(state).items():
            p = k * u / n                                            # 1枚目がこの形の絵
            if s:                                                    # 相手を覚えている
                h += p * (1 + e(swap(state, (u, 1), (u - 1, 0)))); continue
            rest = swap(state, (u, 0), (u - 1, 1))                   # 1枚目だけ見たあとの形
            h += p * (u - 1) / (n - 1) * (1 + e(swap(state, (u, 0), (u - 2, 0))))
            other = list(state); other.remove((u, 0))
            for (v, r), j in Counter(other).items():
                q = p * j * v / (n - 1)
                h += q * (2 + e(swap(rest, (v, 1), (v - 1, 0)))) if r else q * (1 + e(swap(rest, (v, 0), (v - 1, 1))))
        return h
    return e(((copies, 0),) * (2 * pairs // copies))


def H(m, copies, seed=SEED, **k):
    return play((m,), seed=seed, copies=copies, **k)["hands"]


def block(m, seed=SEED, **k):
    h = {c: H(m, c, seed, **k) for c in COPIES}; o = {f"c{c}": list(mean_band(v)) for c, v in h.items()}
    for c in (4, 8):
        o[f"change{c}_pct"] = change_band(h[c], h[2]); o[f"diff{c}_hands"] = diff_band(h[c], h[2])
    return o


def main():
    out = {"field_check": check_field()}
    fa = {}
    for n in (4, 8, 12, 16, 20, 24, 28, 32, 36, 40):
        v = {c: exact_all_copies(n, c) for c in COPIES}
        fa[n] = {"c2": v[2], "c4": v[4], "c8": v[8], "change4_pct": 100 * (v[4] / v[2] - 1), "change8_pct": 100 * (v[8] / v[2] - 1)}
    assert abs(fa[20]["c2"] - exact_all()[0]) < 1e-9
    out["formula_all"] = {f"pairs{n}": v for n, v in fa.items()}
    v = exact_all_copies(18, 2), exact_all_copies(18, 4)               # 36枚は8枚ずつに分けられない
    out["formula_all_pairs18"] = {"c2": v[0], "c4": v[1], "change4_pct": 100 * (v[1] / v[0] - 1)}
    out["formula_none"] = {}
    for n in (20, 40):
        v = {c: exact_none(n, c) for c in COPIES}
        out["formula_none"][f"pairs{n}"] = {"c2": v[2], "c4": v[4], "c8": v[8], "change4_pct": 100 * (v[4] / v[2] - 1), "change8_pct": 100 * (v[8] / v[2] - 1)}
    print(out["formula_all"], out["formula_none"], flush=True)

    # ---- 主な値と作り直し ----
    out["main"] = {"m6": block(6), "all": block(ALL)}
    rem = {w: [block(m, SEED * 100 + j) for j in range(1, 6)] for w, m in (("m6", 6), ("all", ALL))}
    out["remake"] = {w: {k: {"range": span([r[k][0] for r in v]), "main_is": outside(out["main"][w][k][0], span([r[k][0] for r in v]))}
                         for k in v[0]} for w, v in rem.items()}
    out["all_more_runs"] = {"runs": 100_000, **block(ALL, runs=100_000)}
    print(out["main"], out["remake"], out["all_more_runs"], flush=True)
    out["m6_equals_all_when_8_copies"] = bool(np.array_equal(H(6, 8), H(ALL, 8)))

    # ---- 覚える枚数・組の数・決まり ----
    out["memory"] = {f"m{m}": block(m) for m in (3, 5, 8, 10, 12)}
    out["m6_by_pairs"] = {"pairs12": block(6, pairs=12), "pairs40": block(6, pairs=40, runs=10_000)}
    out["fade6"] = block(ALL, fade=FADE[6])
    out["rules"] = {}
    for name, k in (("分かった組を後回しにする", dict(hold=True)), ("2枚目に覚えている札をめくる", dict(second="seen")), ("1枚目をめくった時に覚える", dict(enter="at once"))):
        out["rules"][name] = {"m6": block(6, **k), "all": block(ALL, **k)}
    print("vary", flush=True)

    # ---- 1枚ずつ動かす別の作り ----
    out["plain"] = {}
    for name, m, c, n in (("m6_c4", 6, 4, 4000), ("m6_c8", 6, 8, 4000), ("all_c4", ALL, 4, 4000), ("none_c8", 0, 8, 2000)):
        b = list(mean_band(plain((m,), n, SEED, copies=c)["hands"])); v = exact_none(20, c) if m == 0 else float(H(m, c).mean())
        out["plain"][name] = {"plain_hands": b, "main_hands": v, "inside": bool(b[1] <= v <= b[2])}
    print(out["plain"], flush=True)

    json.dump(out, open(RES / "a3848_main.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    rows = []
    for w, lab in (("m6", "6枚覚える"), ("all", "全部覚える")):
        for c in COPIES:
            v = out["main"][w][f"c{c}"]; r = out["remake"][w][f"c{c}"]["range"]; p = out["main"][w].get(f"change{c}_pct", [0.0, 0.0, 0.0])
            rows.append({"who": lab, "copies": c, "hands": v[0], "hands_low": v[1], "hands_high": v[2], "hands_remake_min": r[0], "hands_remake_max": r[1],
                         "change_pct": p[0], "change_low": p[1], "change_high": p[2], "formula_hands": fa[20][f"c{c}"] if w == "all" else ""})
    for c in COPIES:
        z = out["formula_none"]["pairs20"]
        rows.append({**dict.fromkeys(rows[0], ""), "who": "まったく覚えない（式）", "copies": c, "change_pct": z.get(f"change{c}_pct", 0.0), "formula_hands": z[f"c{c}"]})
    wcsv(RES / "main.csv", rows)
    wcsv(RES / "formula_all_by_pairs.csv", [{"pairs": n, **v} for n, v in fa.items()])
    mem = [(m, out["memory"][f"m{m}"]) for m in (3, 5)] + [(6, out["main"]["m6"])] + [(m, out["memory"][f"m{m}"]) for m in (8, 10, 12)]
    wcsv(DATA / "change_by_memory.csv", [{"keep": m, "hands_c2": v["c2"][0], "hands_c4": v["c4"][0], "hands_c8": v["c8"][0], "change4_pct": v["change4_pct"][0], "change8_pct": v["change8_pct"][0]} for m, v in mem])

    # ---- 図1 ----
    fig, axes = plt.subplots(1, 2, figsize=(9.8, 4.4), gridspec_kw=dict(width_ratios=[1, 1.6])); x = np.arange(3)
    v = [out["formula_none"]["pairs20"][f"c{c}"] for c in COPIES]
    axes[0].bar(x, v, .6, color=BROWN)
    for a, b in zip(x, v):
        axes[0].text(a, b + 6, f"{b:.1f}", ha="center", fontsize=9.5)
    axes[0].set_title("まったく覚えない人（式の値）", fontsize=12); axes[0].set_ylabel("取り終える手数の平均"); axes[0].set_ylim(0, 440)
    for i, (v, c, lab) in enumerate((([out["main"]["m6"][f"c{k}"][0] for k in COPIES], ORANGE, "6枚覚える人（数えた値）"), ([fa[20][f"c{k}"] for k in COPIES], BLUE, "全部覚える人（式の値）"))):
        p = x + (i - .5) * .38; axes[1].bar(p, v, .36, color=c, label=lab)
        for a, b in zip(p, v):
            axes[1].text(a, b + .7, f"{b:.2f}", ha="center", fontsize=9.5)
    axes[1].set_title("6枚覚える人と全部覚える人", fontsize=12); axes[1].legend(frameon=False); axes[1].set_ylim(0, 56)
    for ax in axes:
        ax.set_xticks(x); ax.set_xticklabels(["2枚ずつ\n20種類", "4枚ずつ\n10種類", "8枚ずつ\n5種類"])
    fig.suptitle("40枚の中身を替えたときの手数（左右で縦の目盛りが違う）", y=1.02); fig.tight_layout()
    save(fig, "a3848_hands.png", SRC + "。6枚覚える人は20,000回ずつの平均")

    # ---- 図2：全部覚える人は増えるのか ----
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.5), gridspec_kw=dict(width_ratios=[1.35, 1])); ns = [n for n in fa if n >= 8]; ax = axes[0]
    ax.axhline(0, color=GRAY, lw=1)
    ax.plot(ns, [fa[n]["change4_pct"] for n in ns], "o-", color=BLUE, label="4枚ずつに替える（式）")
    ax.plot(ns, [fa[n]["change8_pct"] for n in ns], "s--", color=BLUE, mfc="white", label="8枚ずつに替える（式）")
    ax.set_xticks(ns); ax.set_xlabel("組の数"); ax.set_ylabel("2枚ずつの場に比べた手数の変化（%）"); ax.set_title("組の数しだいで減りも増えもする", fontsize=12); ax.legend(frameon=False, loc="lower right")
    ax = axes[1]; r5 = [r["change4_pct"][0] for r in rem["all"]]
    for i, (c, b) in enumerate(((INK, out["main"]["all"]["change4_pct"]), (INK, out["all_more_runs"]["change4_pct"]))):
        ax.errorbar(i, b[0], yerr=[[b[0] - b[1]], [b[2] - b[0]]], fmt="o", color=c, capsize=4); ax.text(i + .1, b[0], f"{b[0]:.2f}%", va="center", fontsize=9.5)
    ax.plot([2] * 5, r5, "o", color=GRAY)
    ax.axhline(fa[20]["change4_pct"], color=INK, ls=":", lw=1.4, zorder=0); ax.text(2.45, fa[20]["change4_pct"] + .006, "式の値", ha="right", fontsize=9.5); ax.axhline(0, color=GRAY, lw=1)
    ax.set_xticks(range(3)); ax.set_xticklabels(["20,000回", "100,000回", "作り直し\n5通り"]); ax.set_xlim(-.4, 2.5); ax.set_ylim(-.03, .36); ax.set_ylabel("4枚ずつに替えた時の変化（%）"); ax.set_title("20組の増えを数えて確かめる", fontsize=12)
    fig.suptitle("全部覚える人の手数の変化", y=1.0); fig.tight_layout()
    save(fig, "a3848_all_by_pairs.png", SRC + "。縦の線は数えた値の幅")

    # ---- 図3：覚える枚数ごとの減り ----
    fig, ax = plt.subplots(figsize=(8, 4.5)); lab = [f"{m}枚" for m, _ in mem] + ["全部\n（式）"]; x = np.arange(len(lab))
    for j, c in enumerate((4, 8)):
        v = [-d[f"change{c}_pct"][0] for _, d in mem] + [-fa[20][f"change{c}_pct"]]
        col = [ORANGE] * len(mem) + [BLUE]; p = x + (j - .5) * .38
        for a, b, cc in zip(p, v, col):
            ax.bar(a, b, .36, facecolor=cc if c == 4 else "white", edgecolor=cc, lw=1.6)
            ax.text(a, max(b, 0) + .9, f"{b:.1f}", ha="center", fontsize=9)
    ax.bar([0], [0], facecolor=GRAY, edgecolor=GRAY, label="4枚ずつ（塗り）"); ax.bar([0], [0], facecolor="white", edgecolor=GRAY, label="8枚ずつ（白抜き）")
    ax.axhline(0, color=INK, lw=.8); ax.set_xticks(x); ax.set_xticklabels(lab); ax.set_xlabel("覚える枚数"); ax.set_ylabel("2枚ずつの場に比べた手数の減り（%）"); ax.set_ylim(-3, 66)
    ax.set_title("覚える枚数ごとの、手数の減り（20組）"); ax.legend(frameon=False)
    save(fig, "a3848_by_memory.png", SRC + "。3〜12枚は20,000回ずつの平均。マイナスは手数が増えたこと", y=-.07)


if __name__ == "__main__":
    main()
