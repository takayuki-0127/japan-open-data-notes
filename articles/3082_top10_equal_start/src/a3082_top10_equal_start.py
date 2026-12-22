"""3082 どの名も始めは5人ずつで差を付けていないのに、上位10の名に集まる人の割合は、始めの2%から5代後・20代後に何%へ上がるのか？（名の残り方）

共通の場（場の種3081）の架空の名500種を20代伝え、人数の多い順に10種の名に集まる人の割合を代ごとに数える。
"""
import json
from common import *

NO = 3082
REMAKE = [NO * 100 + i for i in range(1, 6)]
SRC = "出典：作成者が置いた架空のデータ（記事3082）。"


def num(x, nd):
    """四捨五入して、桁をそろえた文字にする"""
    return f"{round_half_up(x, nd):.{nd}f}"


def flat(k, b):
    return {k: b[0], k + "_lo": b[1], k + "_hi": b[2]}


def write_csv(path, rows):
    with open(path, "w", encoding="utf-8") as f:
        ks = list(rows[0]); f.write(",".join(ks) + "\n")
        for r in rows: f.write(",".join(f"{r[k]:.6f}" if isinstance(r[k], float) else str(r[k]) for k in ks) + "\n")


def check_field():
    """共通の場の確かめの値（場の種3081）と照らす"""
    raw = field_check(); got = rounded(raw)
    return {"expected": FIELD_EXPECTED, "got": got, "got_raw": raw, "all_equal": got == FIELD_EXPECTED}


def remake_range(rows, main):
    """作り直した場の、いちばん小さい値と大きい値。主な場の値がその中にあるか"""
    return {k: {"low": min(r[k] for r in rows), "high": max(r[k] for r in rows), "main": m, "main_inside": bool(min(r[k] for r in rows) <= m <= max(r[k] for r in rows))} for k, m in main.items()}


def swing(v):
    """1回ごとの振れ（10%点と90%点）"""
    return {"q10": float(q_inv(v, .1)), "q90": float(q_inv(v, .9))}


def bands(ax, xs, rows, k):
    """95%の幅の細い縦線"""
    for x, r in zip(xs, rows): ax.plot([x, x], [r[k + "_lo"], r[k + "_hi"]], color=INK, lw=1.2, zorder=6)


def fixed_total(seed, k, start=START, gens=GENS, runs=RUNS):
    """毎代の人の数の合計を始めと同じにそろえる：次の代の人が、前の代の人からでたらめに名をもらう"""
    g = np.random.default_rng([seed, k]); n = np.full((runs, NAMES), start, np.int64); N = int(n[0].sum())
    for t in range(gens): n = g.multinomial(N, n / N)
    return n


def equal_share(n, k=TOP):
    """残る名に等しく分けたとき、k 種の名に集まる割合（%、回ごと）"""
    return 100 * k / np.maximum(count_kinds(n), k)


def row(n):
    s = top_share(n); return {**flat("top10", mean_band(s)), **swing(s), **flat("equal", mean_band(equal_share(n))), **flat("kinds", mean_band(count_kinds(n)))}


def main():
    out = {"field_check": check_field()}; H = make_field(); s5, s20 = top_share(H[5]), top_share(H[20])
    out["by_gens"] = [{"gens": t, **row(H[t])} for t in range(GENS + 1)]; pick = {r["gens"]: r for r in out["by_gens"]}
    out["main"] = {"start": pick[0]["top10"], "gen5": pick[5], "gen20": pick[20], "times_20_over_5": boot_band(lambda a, b: a / b, s20, s5), "gap_to_equal_20": mean_band(s20 - equal_share(H[20])), "gap_to_equal_5": mean_band(s5 - equal_share(H[5]))}
    k = count_kinds(H[20]); out["people_20"] = {"largest_name": mean_band(H[20].max(1)), "mean_of_left": mean_band(H[20].sum(1) / k), "mean_of_top10": mean_band(s20 * H[20].sum(1) / 100 / TOP), "total": mean_band(H[20].sum(1))}
    c = top_set(H[20], make_order()).mean(0) * 100; out["same_rule"] = {"in_top10_pct_mean": float(c.mean()), "in_top10_pct_min": float(c.min()), "in_top10_pct_max": float(c.max()), "sd": float(c.std(ddof=1)), "sd_if_random": float(100 * np.sqrt(.02 * .98 / RUNS))}
    out["top_k"] = [{"k": q, "start": 100 * q / NAMES, **flat("gen5", mean_band(top_share(H[5], q))), **flat("gen20", mean_band(top_share(H[20], q)))} for q in (1, 5, 10, 20, 50)]
    slow = [100 * sum(sorted(v.tolist())[-10:]) / sum(v.tolist()) for v in H[20][:60]]; out["other_way"] = {"runs": 60, "largest_difference": float(max(abs(a - b) for a, b in zip(slow, s20)))}
    ranks = -np.sort(-H[20], 1); by_rank = ranks.mean(0); order5 = (-np.sort(-H[5], 1)).mean(0)
    out["by_rank"] = {str(i): float(by_rank[i - 1]) for i in (1, 10, 11, 50, 100, 150, 184)}
    del H
    out["by_start"] = []
    for a in (1, 5, 10, 20):
        G = make_field() if a == 5 else make_field(NO, 6, start=a)
        for t in (5, 20): out["by_start"].append({"start": a, "gens": t, **row(G[t])})
        del G
    out["cases"] = []
    G = make_field(NO, 7, gens=50); out["cases"] += [{"case": f"始め5人・{t}代後（50代まで伸ばした場）", "start_pct": 2.0, **row(G[t])} for t in (30, 50)]; del G
    G = make_field(NO, 8, names=100); out["cases"] += [{"case": f"名100種・{t}代後", "start_pct": 10.0, **row(G[t])} for t in (5, 20)]; del G
    G = make_field(NO, 9, mean=1.05); out["cases"] += [{"case": f"平均1.05人・{t}代後", "start_pct": 2.0, **row(G[t])} for t in (5, 20)]; del G
    out["cases"] += [{"case": f"合計の人数をそろえる・{t}代後", "start_pct": 2.0, **row(fixed_total(NO, 5, gens=t))} for t in (5, 20)]
    out["remake"] = []
    for s in REMAKE:
        G = make_field(s); out["remake"].append({"seed": s, **flat("gen5", mean_band(top_share(G[5]))), **flat("gen20", mean_band(top_share(G[20]))), **flat("equal20", mean_band(equal_share(G[20])))}); del G
    out["remake_range"] = remake_range(out["remake"], {"gen5": float(s5.mean()), "gen20": float(s20.mean()), "equal20": pick[20]["equal"]})
    (RES / "a3082_main.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    for q in ("by_gens", "by_start", "cases", "top_k", "remake"): write_csv(RES / f"{q}.csv", out[q])
    write_csv(DATA / "by_run.csv", [{"run": i + 1, "top10_gen5": float(s5[i]), "top10_gen20": float(s20[i]), "names_left_gen20": int(k[i])} for i in range(RUNS)])
    write_csv(DATA / "people_by_rank.csv", [{"rank": i + 1, "gen5": float(order5[i]), "gen20": float(by_rank[i])} for i in range(NAMES)])

    # ---- 図1：代ごとの割合 ----
    R = out["by_gens"]; x = [r["gens"] for r in R]; fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.plot(x, [r["top10"] for r in R], color=ORANGE, marker="o", ms=5, lw=2.2, label="上位10の名に集まる割合"); bands(ax, x, R, "top10")
    ax.plot(x, [r["equal"] for r in R], color=GRAY, marker="D", ms=4, lw=1.8, label="残る名に等しく分けたときの割合"); ax.axhline(2, color=INK, ls=":", lw=1.2, label="始めの2%")
    for t in (5, 20): ax.text(t - .2, pick[t]["top10"] + .9, num(pick[t]["top10"], 1) + "%", ha="right", fontsize=11); ax.text(t, pick[t]["equal"] + .7, num(pick[t]["equal"], 1) + "%", ha="center", fontsize=10)
    ax.set_xlim(0, 21); ax.set_ylim(0, 24); ax.set_xticks([0, 5, 10, 15, 20]); ax.set_xlabel("代の数"); ax.set_ylabel("人の割合（%）"); ax.legend(frameon=False, fontsize=10, loc="upper left"); ax.set_title("差を付けずに始めても、代ごとに上位10へ集まっていく")
    save(fig, "a3082_by_gens.png", SRC + "名500種、どれも5人から。2,000回の平均。95%の幅は点より小さい")

    # ---- 図2：20代後の順ごとの人数 ----
    fig, ax = plt.subplots(figsize=(8, 4.5)); y = by_rank[:250]; z = np.arange(1, 251)
    ax.bar(z[:10], y[:10], width=1, color=ORANGE, label="上位10の名"); ax.bar(z[10:], y[10:], width=1, color=BLUE, label="11番目からの名"); ax.axhline(5, color=INK, ls=":", lw=1.4, label="始めの5人")
    ax.annotate(f"1番目 {num(by_rank[0], 1)}人", (1, by_rank[0]), (14, by_rank[0]), va="center", fontsize=10.5); ax.annotate(f"10番目 {num(by_rank[9], 1)}人", (10, by_rank[9]), (22, by_rank[9] + 7), va="center", fontsize=10.5, arrowprops=dict(arrowstyle="-", color=INK, lw=.8))
    ax.set_xlim(0, 250); ax.set_ylim(0, 80); ax.set_xlabel("20代後の人数の多い順"); ax.set_ylabel("人数（人）"); ax.legend(frameon=False, fontsize=10, loc="upper right"); ax.set_title("どの名も決まりは同じなのに、残った名どうしの人数に差が付く")
    save(fig, "a3082_by_rank.png", SRC + "回ごとに多い順に並べ、同じ順の人数を2,000回で平均した。251番目から先は省いた")

    # ---- 図3：始めの人数 ----
    fig, axs = plt.subplots(1, 2, figsize=(10.4, 4.4), sharey=True)
    for ax, t in zip(axs, (5, 20)):
        r = [q for q in out["by_start"] if q["gens"] == t]; ax.bar(range(4), [q["top10"] for q in r], width=.55, color=ORANGE, label="上位10の名に集まる割合"); bands(ax, range(4), r, "top10")
        ax.plot([i + .37 for i in range(4)], [q["equal"] for q in r], "D", color=GRAY, ms=6, label="残る名に等しく分けたら"); ax.axhline(2, color=INK, ls=":", lw=1.2, label="始めの2%")
        for i, q in enumerate(r): ax.text(i, q["top10"] + 1.2, num(q["top10"], 1) + "%", ha="center", fontsize=10.5)
        ax.set_xticks(range(4)); ax.set_xticklabels([f"始め{q['start']}人" for q in r]); ax.set_ylim(0, 62); ax.set_title(f"{t}代後", fontsize=12); ax.tick_params(labelleft=True)
    axs[0].set_ylabel("人の割合（%）"); axs[1].legend(frameon=False, fontsize=10, loc="upper right"); fig.suptitle("始めの人数が少ないほど、早く大きく集まる", y=1.0)
    save(fig, "a3082_by_start.png", SRC + "名500種。細い縦線は95%の幅")
    print("all_equal", out["field_check"]["all_equal"], out["other_way"])


if __name__ == "__main__":
    main()
