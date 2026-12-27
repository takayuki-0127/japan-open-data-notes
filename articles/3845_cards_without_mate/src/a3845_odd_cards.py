"""3845 相手のない札が1枚・2枚・4枚まざると、20組を取り終える手数は何手ずつ延びるのか？（札合わせ）

20組40枚に、相手のない札を足す。めくる人はどれが相手のない札かを知らない。20組取ったら終わり。
全部覚える人は順に足す式で平均が決まる。8枚覚える人は数えて出す。
"""
import json
from functools import lru_cache
import numpy as np
import matplotlib.pyplot as plt
from common import play, ALL, mean_band, save, RES, DATA, BLUE, ORANGE, GRAY, INK
from tools import FADE, check_field, diff_band, span, outside, wcsv, plain

SEED = 3845
ODD = (1, 2, 4)
SRC = "出典：作成者が置いた架空の絵札（記事3845。乱数の種 3845）"


def exact_all_odd(pairs, odd):
    """全部覚える人の手数の平均（式）。a＝まだ1枚も見ていない組、b＝片方だけ見た組、c＝まだ見ていない相手のない札"""
    @lru_cache(None)
    def e(a, b, c):
        if a == 0 and b == 0:
            return 0.0
        n = 2 * a + b + c; m = n - 1; h = 0.0
        if b:
            h += b / n * (1 + e(a, b - 1, c))                        # 1枚目の相手を覚えている
        if a:                                                        # 1枚目が、初めて見る組の札
            p = 2 * a / n / m
            h += p * (1 + e(a - 1, b, c))                            # 2枚目が偶然合う
            if b:
                h += p * b * (2 + e(a - 1, b, c))                    # 2枚目が見た札の相手：次の手で取る
            if a > 1:
                h += p * 2 * (a - 1) * (1 + e(a - 2, b + 2, c))
            if c:
                h += p * c * (1 + e(a - 1, b + 1, c - 1))
        if c:                                                        # 1枚目が、相手のない札
            p = c / n / m
            if b:
                h += p * b * (2 + e(a, b - 1, c - 1))
            if a:
                h += p * 2 * a * (1 + e(a - 1, b + 1, c - 1))
            if c > 1:
                h += p * (c - 1) * (1 + e(a, b, c - 2))
        return h
    return e(pairs, 0, odd)


def H(m, seed=SEED, **k):
    return play((m,), seed=seed, **k)["hands"]


def delays(m, seed=SEED, odds=ODD, **k):
    z = H(m, seed, **k)
    return {"base": list(mean_band(z)), **{f"odd{o}": diff_band(H(m, seed, odd=o, **k), z) for o in odds}}


def main():
    out = {"field_check": check_field()}
    f = {n: {o: exact_all_odd(n, o) for o in (0,) + ODD} for n in (10, 20, 40)}
    out["formula_all"] = {f"pairs{n}": {"base": v[0], **{f"odd{o}": v[o] - v[0] for o in ODD}} for n, v in f.items()}
    out["formula_all_add_pairs"] = {f"add{a}": exact_all_odd(20 + a, 0) - f[20][0] for a in (1, 2)}
    out["formula_all_keep40"] = {f"odd{o}": exact_all_odd(20 - o // 2, o) for o in (0, 2, 4)}

    # ---- 主な値と作り直し ----
    out["main"] = {"all": delays(ALL), "m8": delays(8)}
    rem = {"all": [delays(ALL, SEED * 100 + j) for j in range(1, 6)], "m8": [delays(8, SEED * 100 + j) for j in range(1, 6)]}
    out["remake"] = {w: {k: {"range": span([r[k][0] for r in v]), "main_is": outside(out["main"][w][k][0], span([r[k][0] for r in v]))}
                         for k in v[0]} for w, v in rem.items()}
    print("main", out["main"], out["remake"], flush=True)

    # ---- 覚える枚数・組の数・決まりを変える ----
    out["memory"] = {"m5": delays(5), "m12": delays(12)}
    out["by_pairs"] = {"m8_pairs10": delays(8, pairs=10), "m8_pairs40": delays(8, pairs=40, runs=10_000)}
    out["fade8"] = delays(ALL, fade=FADE[8])
    out["rules_m8"] = {k: delays(8, odds=(4,), **v) for k, v in
                       {"1枚目をめくった時に覚える": dict(enter="at once"), "分かった組を後回しにする": dict(hold=True),
                        "2枚目に覚えている札をめくる": dict(second="seen")}.items()}
    out["rules_all"] = {k: delays(ALL, odds=(4,), **v) for k, v in
                        {"分かった組を後回しにする": dict(hold=True), "2枚目に覚えている札をめくる": dict(second="seen")}.items()}
    print("vary", flush=True)

    # ---- 比べる物差し：組を足す・40枚のまま入れかえる ----
    def compare(seed):
        z = H(8, seed); o = {}
        for a in (1, 2):
            x = H(8, seed, odd=2 * a); y = H(8, seed, pairs=20 + a); w = H(8, seed, pairs=20 - a, odd=2 * a)
            o[f"add_pairs{a}"] = diff_band(y, z); o[f"odd_minus_pairs{a}"] = diff_band(x, y)
            o[f"keep40_odd{2 * a}"] = list(mean_band(w)); o[f"keep40_change{2 * a}"] = diff_band(w, z)
        return o
    out["compare_m8"] = compare(SEED)
    r3 = [compare(SEED * 100 + j) for j in (1, 2, 3)]
    out["compare_m8_remake"] = {k: span([r[k][0] for r in r3]) for k in r3[0]}

    # ---- 1枚ずつ動かす別の作り ----
    out["plain"] = {}
    for name, m, o, n in (("all_odd4", ALL, 4, 4000), ("m8_odd4", 8, 4, 4000), ("m8_odd1", 8, 1, 4000)):
        b = list(mean_band(plain((m,), n, SEED, odd=o)["hands"])); v = float(H(m, odd=o).mean())
        out["plain"][name] = {"plain_hands": b, "main_hands": v, "inside": b[1] <= v <= b[2]}
    print(out["plain"], flush=True)

    json.dump(out, open(RES / "a3845_main.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    rows = []
    for w, lab in (("all", "全部覚える"), ("m8", "8枚覚える")):
        for o in ODD:
            v = out["main"][w][f"odd{o}"]; r = out["remake"][w][f"odd{o}"]["range"]
            rows.append({"who": lab, "odd_cards": o, "delay_hands": v[0], "band_low": v[1], "band_high": v[2], "remake_min": r[0], "remake_max": r[1],
                         "formula": out["formula_all"]["pairs20"][f"odd{o}"] if w == "all" else ""})
    wcsv(RES / "main.csv", rows)
    vs = [("全部覚える・式", "20組", out["formula_all"]["pairs20"]), ("全部覚える・式", "10組", out["formula_all"]["pairs10"]), ("全部覚える・式", "40組", out["formula_all"]["pairs40"]),
          ("5枚", "20組", out["memory"]["m5"]), ("8枚", "20組", out["main"]["m8"]), ("12枚", "20組", out["memory"]["m12"]),
          ("8枚", "10組", out["by_pairs"]["m8_pairs10"]), ("8枚", "40組", out["by_pairs"]["m8_pairs40"]), ("割合で忘れる（1手ごとに5.65%）", "20組", out["fade8"])]
    g = lambda x: x if isinstance(x, float) else x[0]
    wcsv(DATA / "delays_changed.csv", [{"who": a, "pairs": b, "base_hands": g(d["base"]), **{f"delay_odd{o}": g(d[f"odd{o}"]) for o in ODD}} for a, b, d in vs])

    # ---- 図1 ----
    fig, ax = plt.subplots(figsize=(8, 4.4)); x = np.arange(3)
    for i, (w, c, lab) in enumerate((("all", BLUE, "全部覚える人（黒い点線は式の値）"), ("m8", ORANGE, "8枚覚える人"))):
        v = np.array([out["main"][w][f"odd{o}"] for o in ODD]); p = x + (i - .5) * .36
        ax.bar(p, v[:, 0], .34, color=c, label=lab)
        ax.errorbar(p, v[:, 0], yerr=[v[:, 0] - v[:, 1], v[:, 2] - v[:, 0]], fmt="none", ecolor=INK, lw=1, capsize=3)
        for a, b in zip(p, v):
            ax.text(a, b[2] + .12, f"{b[0]:.2f}手", ha="center", fontsize=9.5)
    for a, o in zip(x, ODD):
        ax.plot([a - .36, a], [f[20][o] - f[20][0]] * 2, color=INK, ls=":", lw=1.6)
    ax.set_xticks(x); ax.set_xticklabels([f"{o}枚まざる" for o in ODD]); ax.set_ylim(0, 11); ax.set_ylabel("延びた手数（まざらない場との差）")
    ax.set_title("相手のない札がまざると延びる手数（20組）"); ax.legend(frameon=False, loc="upper left")
    save(fig, "a3845_delay.png", SRC + "。20,000回ずつの平均、黒い線は幅")

    # ---- 図2：同じ枚数の組を足す時と比べる ----
    fig, axes = plt.subplots(1, 2, figsize=(9.5, 4.2), sharey=True)
    fa = out["formula_all"]["pairs20"]; cm = out["compare_m8"]
    for ax, c, tt, a, b in ((axes[0], BLUE, "全部覚える人（式の値）", [fa["odd2"], fa["odd4"]], [out["formula_all_add_pairs"][f"add{k}"] for k in (1, 2)]),
                            (axes[1], ORANGE, "8枚覚える人", [out["main"]["m8"][f"odd{o}"][0] for o in (2, 4)], [cm[f"add_pairs{k}"][0] for k in (1, 2)])):
        ax.bar(np.arange(2) - .18, a, .34, color=c, label="相手のない札を足す"); ax.bar(np.arange(2) + .18, b, .34, facecolor="white", edgecolor=c, lw=1.8, label="同じ枚数の組を足す")
        for i in range(2):
            ax.text(i - .18, a[i] + .15, f"{a[i]:.2f}", ha="center", fontsize=9.5); ax.text(i + .18, b[i] + .15, f"{b[i]:.2f}", ha="center", fontsize=9.5)
        ax.set_xticks([0, 1]); ax.set_xticklabels(["2枚足す", "4枚足す"]); ax.set_title(tt); ax.legend(frameon=False, loc="upper left", fontsize=9.5); ax.set_ylim(0, 11.5)
    axes[0].set_ylabel("延びた手数")
    save(fig, "a3845_vs_pairs.png", SRC + "。右は20,000回ずつの平均")

    # ---- 図3：組の数 ----
    fig, ax = plt.subplots(figsize=(8, 4.4))
    for o, y in zip(ODD, (0, 1, 2)):
        a = [out["formula_all"][f"pairs{n}"][f"odd{o}"] for n in (10, 20, 40)]
        b = [out["by_pairs"]["m8_pairs10"][f"odd{o}"][0], out["main"]["m8"][f"odd{o}"][0], out["by_pairs"]["m8_pairs40"][f"odd{o}"][0]]
        ax.plot(range(3), b, "o-", color=ORANGE, label="8枚覚える人" if y == 0 else None); ax.plot(range(3), a, "s--", color=BLUE, label="全部覚える人（式の値）" if y == 0 else None)
        ax.text(2.06, b[-1], f"{o}枚まざる", va="center", fontsize=9.5)
        for i in (0, 2) if o == 4 else (2,):
            ax.text(i, b[i] + .5, f"{b[i]:.2f}", ha="center", fontsize=9)
    ax.text(2.06, 1.4, "下から1・2・4枚", va="center", fontsize=9.5, color=INK)
    ax.set_xticks(range(3)); ax.set_xticklabels(["10組", "20組", "40組"]); ax.set_xlim(-.2, 2.6); ax.set_ylim(0, 24); ax.set_ylabel("延びた手数")
    ax.set_title("組の数を変えると、延びはどう動くか"); ax.legend(frameon=False, loc="upper left")
    save(fig, "a3845_by_pairs.png", SRC + "。10・20組は20,000回ずつ、40組は10,000回ずつの平均")


if __name__ == "__main__":
    main()
