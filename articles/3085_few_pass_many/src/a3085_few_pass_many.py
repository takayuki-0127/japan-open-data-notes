"""3085 伝える数のばらつきが大きいと、20代後の上位10の名に集まる割合は何倍になるか（名の残り方）

1人が名を伝える数の平均を1人のままにし、分散を1から4へ上げた場を作って、共通の場と比べる。
分散2・8、別の形の分散4、始めの人数、もとの場を80代まで続けた値も数える。
"""
import json
import numpy as np
import matplotlib.pyplot as plt
from common import (make_field, pass_on, count_kinds, top_share, gone_by, mean_band, boot_band, q_inv, round_half_up, field_check, rounded,
                    save, FIELD_EXPECTED, RUNS, NAMES, START, GENS, DATA, RES, BLUE, ORANGE, GRAY, INK)

NO = 3085
SRC = "出典：作成者が置いた架空のデータ（記事3085）。"
REMAKE = tuple(NO * 100 + k for k in range(1, 6))       # 場を作り直すときの種


def pct(x):
    """0か1かの値を、回ごとの割合（%）にする"""
    return 100.0 * np.asarray(x).mean(-1)


def num(v, nd=1):
    """図の数字（四捨五入）"""
    return f"{round_half_up(v, nd):,.{nd}f}"


def flat(name, m):
    """［値, 下, 上］を3列に広げる"""
    return {name: m[0], name + "_lo": m[1], name + "_hi": m[2]}


def write_csv(path, rows):
    ks = list(rows[0])
    with open(path, "w", encoding="utf-8") as h:
        h.write(",".join(ks) + "\n")
        for r in rows:
            h.write(",".join(f"{r[k]:.6f}" if isinstance(r[k], float) else str(r[k]) for k in ks) + "\n")


def check_field():
    """共通の場の確かめの値（場の種3081）と照らす"""
    raw = field_check(); got = rounded(raw)
    return {"expected": FIELD_EXPECTED, "got": got, "got_raw": raw, "all_equal": got == FIELD_EXPECTED}


def spread(v, now):
    """作り直した場の、いちばん小さい値と大きい値。主の値がその中にあるか"""
    return {"low": min(v), "high": max(v), "main": now, "main_inside": bool(min(v) <= now <= max(v))}


def bands(ax, xs, bs):
    """95%の幅の細い縦線"""
    for x, b in zip(xs, bs):
        ax.plot([x, x], b[1:], color=INK, lw=1.2, zorder=6)


def ratio(a, b):
    return a / b


def walk(seed, k, gens=GENS, var=None, start=START):
    """1代ずつ進めて、上位10に集まる割合と残る名の数だけを残す［代×回］（出方は共通の場の作りと同じ）"""
    g = np.random.default_rng([seed, k]); n = np.full((RUNS, NAMES), start, np.int64); S, K = [top_share(n)], [count_kinds(n)]
    for _ in range(gens):
        n = pass_on(g, n, 1.0, var); S.append(top_share(n)); K.append(count_kinds(n))
    return np.array(S), np.array(K), n.sum(1)


def few_pass(seed, k, var=4.0, share=.1):
    """別の形：毎代、1割の人だけが多くに伝える（平均1、分散 var）"""
    g = np.random.default_rng([seed, k]); hi = 1 + np.sqrt((var - 1) * (1 - share) / share); lo = 1 - np.sqrt((var - 1) * share / (1 - share))
    n = np.full((RUNS, NAMES), START, np.int64)
    for _ in range(GENS):
        m = g.binomial(n, share); n = g.poisson(m * hi + (n - m) * lo)
    return top_share(n), count_kinds(n), float(hi), float(lo)


def one_person(var):
    """1人が伝える数を100万人分引き、0人の割合と、多い順に1割の人が伝えた割合を出す"""
    n = 10 ** 6
    y = np.random.default_rng(1).poisson(1, n) if var == 1 else pass_on(np.random.default_rng([1, var]), np.ones(n, np.int64), 1, var)
    y = np.sort(y)[::-1]
    return {"var": var, "zero_pct": float(100 * (y == 0).mean()), "zero_formula": float(100 * gone_by(1, 1, var)[1]), "top_tenth_pct": float(100 * y[:n // 10].sum() / y.sum()), "mean": float(y.mean()), "var_counted": float(y.var())}


def one_by_one(runs=60):
    """別の作り：1人ずつ伝えやすさと伝える数を引いて足す（分散4）"""
    g = np.random.default_rng([NO, 90]); s, k = [], []
    for _ in range(runs):
        p = np.repeat(np.arange(NAMES), START)
        for _ in range(GENS): p = np.repeat(p, g.poisson(g.gamma(1 / 3, 3, len(p))))
        c = sorted(np.bincount(p, minlength=NAMES).tolist(), reverse=True); s.append(100 * sum(c[:10]) / sum(c)); k.append(sum(x > 0 for x in c))
    return {"runs": runs, "top10": mean_band(s), "kinds": mean_band(k)}


def main():
    out = {"field_check": check_field()}
    S1, K1, _ = walk(3081, 0); S4, K4, P4 = walk(NO, 1, var=4); base = S1[-1]
    H = make_field(); out["same_as_common_field"] = bool(np.array_equal(top_share(H[20]), base)); del H
    even = lambda k: mean_band(1000 / k)
    out["main"] = {"var1": mean_band(base), "var4": mean_band(S4[-1]), "ratio": boot_band(ratio, S4[-1], base), "var1_q10_q90": [float(q_inv(base, q)) for q in (.1, .9)], "var4_q10_q90": [float(q_inv(S4[-1], q)) for q in (.1, .9)],
                   "kinds1": mean_band(K1[-1]), "kinds4": mean_band(K4[-1]), "kinds1_formula": float(500 * (1 - gone_by()[-1] ** 5)), "kinds4_formula": float(500 * (1 - gone_by(20, 1, 4)[-1] ** 5)), "people4": mean_band(P4),
                   "even1": even(K1[-1]), "even4": even(K4[-1]), "runs_var4_above_max_var1_pct": float(100 * (S4[-1] > base.max()).mean()), "var1_max": float(base.max()), "var4_min": float(S4[-1].min())}
    out["by_gen"] = [{"gen": t, **flat("var1", mean_band(S1[t])), **flat("var4", mean_band(S4[t])), **flat("ratio", boot_band(ratio, S4[t], S1[t])), "kinds1": float(K1[t].mean()), "kinds4": float(K4[t].mean())} for t in range(1, 21)]
    out["one_person"] = [one_person(v) for v in (1, 2, 4, 8)]
    # 分散と形
    V = [{"case": "分散1（もとの場）", **flat("top10", mean_band(base)), "ratio": 1.0, "ratio_lo": 1.0, "ratio_hi": 1.0, **flat("kinds", mean_band(K1[-1]))}]
    for nm, k, v in (("分散2", 2, 2), ("分散4", 1, 4), ("分散8", 3, 8)):
        s, c, _ = (S4, K4, 0) if v == 4 else walk(NO, k, var=v); V.append({"case": nm, **flat("top10", mean_band(s[-1])), **flat("ratio", boot_band(ratio, s[-1], base)), **flat("kinds", mean_band(c[-1]))})
    s, c, hi, lo = few_pass(NO, 9); V.append({"case": "分散4（1割の人だけが多く伝える形）", **flat("top10", mean_band(s)), **flat("ratio", boot_band(ratio, s, base)), **flat("kinds", mean_band(c))})
    out["cases"] = V; out["few_pass_means"] = [hi, lo]
    # 始めの人数
    out["starts"] = []
    for i, a in enumerate((1, 5, 20)):
        x, y = (S1, S4) if a == 5 else (walk(NO, 10 + i, start=a)[0], walk(NO, 20 + i, var=4, start=a)[0])
        out["starts"].append({"start": a, **flat("var1", mean_band(x[-1])), **flat("var4", mean_band(y[-1])), **flat("ratio", boot_band(ratio, y[-1], x[-1]))})
    # もとの場を80代まで
    L, C, _ = walk(NO, 8, gens=80); out["long"] = [{"gen": t, **flat("top10", mean_band(L[t])), **flat("kinds", mean_band(C[t]))} for t in range(10, 81, 10)]
    out["remake"] = []
    for sd in REMAKE:
        a, b = walk(sd, 0)[0][-1], walk(sd, 1, var=4)[0][-1]
        out["remake"].append({"seed": sd, **flat("var1", mean_band(a)), **flat("var4", mean_band(b)), **flat("ratio", boot_band(ratio, b, a))})
    out["remake_range"] = {k: spread([r[k] for r in out["remake"]], out["main"][k][0]) for k in ("var1", "var4", "ratio")}
    out["other_way"] = one_by_one()
    (RES / "a3085_main.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    write_csv(RES / "by_gen.csv", out["by_gen"]); write_csv(RES / "by_case.csv", V); write_csv(RES / "by_start.csv", out["starts"]); write_csv(RES / "remake.csv", out["remake"])
    write_csv(DATA / "by_run.csv", [{"run": i + 1, "top10_var1": float(base[i]), "top10_var4": float(S4[-1][i]), "kinds_var1": int(K1[-1][i]), "kinds_var4": int(K4[-1][i])} for i in range(RUNS)])
    write_csv(DATA / "long_run.csv", out["long"])

    # ---- 図1：代ごと ----
    fig, ax = plt.subplots(figsize=(8, 4.6)); x = range(21); a, b = S1.mean(1), S4.mean(1)
    ax.plot(x, b, color=ORANGE, lw=2.4, ls="--", marker="s", ms=4, label="ばらつきの大きい場（分散4）"); ax.plot(x, a, color=ORANGE, lw=2.4, marker="o", ms=4, label="もとの場（分散1）")
    ax.axhline(2, color=INK, ls=":", lw=1.2, label="始めの2%")
    for t in (5, 10, 20): ax.text(t, b[t] + 1.8, num(b[t]) + "%", ha="center", fontsize=9.5); ax.text(t, a[t] - 3.6, num(a[t]) + "%", ha="center", fontsize=9.5)
    ax.set_xlim(0, 20.8); ax.set_ylim(0, 56); ax.set_xticks(range(0, 21, 5)); ax.set_xlabel("代（始めを0代目とする）"); ax.set_ylabel("上位10の名に集まる割合（%）"); ax.legend(frameon=False, fontsize=9.5, loc="upper left")
    ax.set_title("平均が同じ1人でも、ばらつきが大きいと早く集まる"); save(fig, "a3085_by_gen.png", SRC + "500種、始めは5人ずつ。2,000回の平均")

    # ---- 図2：1回ごと ----
    fig, ax = plt.subplots(figsize=(8, 4.4)); bins = np.arange(10, 81, 1)
    ax.hist(base, bins=bins, color=ORANGE, ec="white", lw=.4, label="もとの場（分散1）"); ax.hist(S4[-1], bins=bins, fc="white", ec=ORANGE, hatch="////", lw=.8, label="ばらつきの大きい場（分散4）")
    ax.set_xlabel("20代後の上位10の名に集まる割合（%）"); ax.set_ylabel("回の数（2,000回のうち）"); ax.legend(frameon=False, fontsize=9.5); ax.set_title("1回ごとに見ても、2つの場の山は離れている")
    save(fig, "a3085_by_run.png", SRC + "500種、始めは5人ずつ。1ポイントごとに数えた")

    # ---- 図3：分散と形 ----
    fig, ax = plt.subplots(figsize=(8.6, 4.6)); lab = ["分散1\n（もとの場）", "分散2", "分散4", "分散8", "分散4\n（1割の人だけが\n多く伝える形）"]
    ax.bar(0, V[0]["top10"], width=.6, color=ORANGE, label="もとの場"); ax.bar(range(1, 5), [r["top10"] for r in V[1:]], width=.6, fc="white", ec=ORANGE, hatch="////", lw=1.2, label="ばらつきを変えた場")
    bands(ax, range(5), [[r["top10"], r["top10_lo"], r["top10_hi"]] for r in V])
    for i, r in enumerate(V): ax.text(i, r["top10"] + 1.6, num(r["top10"]) + "%" + (f"\n（{num(r['ratio'], 2)}倍）" if i else ""), ha="center", fontsize=9.5)
    ax.set_xticks(range(5)); ax.set_xticklabels(lab, fontsize=9.5); ax.set_ylim(0, 84); ax.set_ylabel("20代後の上位10の名に集まる割合（%）"); ax.legend(frameon=False, fontsize=9.5, loc="upper left"); ax.set_title("分散が大きいほど集まる。形を変えても分散が同じなら近い")
    save(fig, "a3085_by_case.png", SRC + "平均はどれも1人。細い縦線は95%の幅、（ ）はもとの場の何倍か")
    print(out["field_check"]["all_equal"], out["same_as_common_field"])


if __name__ == "__main__":
    main()
