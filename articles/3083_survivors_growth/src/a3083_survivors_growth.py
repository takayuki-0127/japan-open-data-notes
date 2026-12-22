"""3083 20代後に残った名の人数だけを始めの5人と比べると、平均は増えも減りもしていないのに、1代あたり何%ずつ増えたように見えるのか？（名の残り方）

共通の場（場の種3081）の架空の名500種を20代伝え、残った名だけの平均の人数と、途絶えた名も0人と数えた平均の人数を、1代あたりの増え方に直して比べる。
"""
import json
from common import *

NO = 3083
REMAKE = [NO * 100 + i for i in range(1, 6)]
SRC = "出典：作成者が置いた架空のデータ（記事3083）。"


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


def left_mean(n):
    """残った名だけの平均の人数（回ごと）"""
    return n.sum(1) / count_kinds(n)


def rate(m, a, t):
    """始めの a 人が t 代で m 人になったときの、1代あたりの増え方（%）"""
    return 100 * ((m / a) ** (1 / t) - 1)


def formula(a=START, t=GENS, mean=MEAN, var=None):
    """式：残った名だけの平均の人数と、1代あたりの増え方（%）"""
    m = a * mean ** t / (1 - gone_by(t, mean, var)[-1] ** a); return float(m), float(rate(m, a, t))


def pooled(x, y, a, t):
    """2,000回を先にまとめてから直した、1代あたりの増え方（%）。x÷y が1つの名あたりの人数"""
    return boot_band(lambda p, q: rate(p / q, a, t), x, y)


def row(n, a, t, **kw):
    m, e = left_mean(n), n.mean(1); r = rate(m, a, t); fm, fr = formula(a, t, **kw)
    return {"start": a, "gens": t, **flat("left", mean_band(m)), "left_formula": fm, **flat("rate", mean_band(r)), "rate_formula": fr, **swing(r), **flat("rate_pooled", pooled(n.sum(1), count_kinds(n), a, t)), **flat("every", mean_band(e)), **flat("every_rate", mean_band(rate(e, a, t))), **flat("every_rate_pooled", pooled(e, np.ones(len(e)), a, t))}


def main():
    out = {"field_check": check_field()}; H = make_field(); n = H[20]; k = n > 0; m = left_mean(n)
    out["main"] = {**row(n, START, GENS), "times": mean_band(m / START), "left_pooled": float(n.sum() / k.sum())}
    out["split"] = {"above5": mean_band(100 * (n > 5).sum(1) / k.sum(1)), "just5": mean_band(100 * (n == 5).sum(1) / k.sum(1)), "below5": mean_band(100 * ((n < 5) & k).sum(1) / k.sum(1)), "median": mean_band(np.array([np.median(v[v > 0]) for v in n]))}
    path = [{"gens": t, **flat("left", mean_band(left_mean(H[t]))), "left_formula": START / (1 - gone_by(t)[-1] ** START) if t else 5.0, **flat("every", mean_band(H[t].mean(1)))} for t in range(GENS + 1)]
    out["by_gens"] = [row(H[t], START, t) for t in (5, 10, 20)]
    slow = []
    for v in n[:60].tolist(): w = [x for x in v if x > 0]; slow.append(100 * ((sum(w) / len(w) / 5) ** .05 - 1))
    out["other_way"] = {"runs": 60, "largest_difference": float(max(abs(a - b) for a, b in zip(slow, rate(m, 5, 20))))}
    runs = [{"run": i + 1, "names_left": int(k[i].sum()), "mean_of_left": float(m[i]), "mean_of_all": float(n[i].mean())} for i in range(RUNS)]; del H
    G = make_field(NO, 4, gens=50); out["by_gens"] += [row(G[t], START, t) for t in (30, 50)]; del G
    f = [formula(t=t)[1] for t in range(1, 101)]; out["formula_peak"] = {"gens": int(np.argmax(f)) + 1, "rate": max(f), "gen1": f[0], "gen100": f[99]}
    out["by_start"] = [row(n if a == 5 else make_field(NO, i, start=a)[20], a, 20) for i, a in enumerate((5, 1, 10, 20))]; out["by_start"].sort(key=lambda r: r["start"])
    out["settings"] = [{"setting": "平均1人・分散1（主な場）", "true_rate": 0.0, **row(n, 5, 20)}]
    for i, (nm, kw) in enumerate((("分散4", {"var": 4}), ("平均0.95人", {"mean": .95}), ("平均1.05人", {"mean": 1.05}))):
        out["settings"].append({"setting": nm, "true_rate": 100 * (kw.get("mean", 1.0) - 1), **row(make_field(NO, 6 + i, **kw)[20], 5, 20, **kw)})
    out["formula_var"] = {str(v): formula(var=v)[1] for v in (2, 4, 8)}
    q = fixed_total(NO, 5); out["fixed_total"] = {**flat("left", mean_band(left_mean(q))), **flat("rate", mean_band(rate(left_mean(q), 5, 20)))}
    out["remake"] = []
    for s in REMAKE: r = row(make_field(s)[20], 5, 20); out["remake"].append({"seed": s, **{x: r[x] for x in ("left", "left_lo", "left_hi", "rate", "rate_lo", "rate_hi", "rate_pooled", "rate_pooled_lo", "rate_pooled_hi", "every_rate", "every_rate_lo", "every_rate_hi", "every_rate_pooled", "every_rate_pooled_lo", "every_rate_pooled_hi")}})
    out["remake_range"] = remake_range(out["remake"], {x: out["main"][x] for x in ("left", "rate", "rate_pooled", "every_rate", "every_rate_pooled")})
    (RES / "a3083_main.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    for x in ("by_gens", "by_start", "settings", "remake"): write_csv(RES / f"{x}.csv", out[x])
    write_csv(DATA / "by_run.csv", runs); write_csv(DATA / "mean_by_gen.csv", path)

    # ---- 図1：代ごとの平均の人数 ----
    x = range(GENS + 1); fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.plot(x, [r["left"] for r in path], color=BLUE, marker="o", ms=5, lw=2.2, label="残った名だけの平均"); bands(ax, x, path, "left")
    ax.plot(x, [r["every"] for r in path], color=GRAY, marker="D", ms=4, lw=1.8, label="全部の名の平均（途絶えた名は0人）"); ax.axhline(5, color=INK, ls=":", lw=1.2, label="始めの5人", zorder=0)
    ax.text(20, path[-1]["left"] + .6, num(path[-1]["left"], 1) + "人", ha="center", fontsize=11); ax.text(20, path[-1]["every"] - 1.1, num(path[-1]["every"], 1) + "人", ha="center", fontsize=11)
    ax.set_xlim(0, 21); ax.set_ylim(0, 16); ax.set_xticks([0, 5, 10, 15, 20]); ax.set_xlabel("代の数"); ax.set_ylabel("1つの名あたりの人数（人）"); ax.legend(frameon=False, fontsize=10, loc="upper left"); ax.set_title("残った名だけを見ると増え続け、全部の名で見ると5人のまま")
    save(fig, "a3083_by_gen.png", SRC + "名500種、どれも5人から。2,000回の平均。細い縦線は95%の幅")

    # ---- 図2：代の数と始めの人数 ----
    fig, axs = plt.subplots(1, 2, figsize=(10.4, 4.4))
    for ax, r, lab, top, t in ((axs[0], out["by_gens"], [f"{q['gens']}代後" for q in out["by_gens"]], 7, "代の数を変える（始め5人）"), (axs[1], out["by_start"], [f"始め{q['start']}人" for q in out["by_start"]], 16, "始めの人数を変える（20代後）")):
        i = range(len(r)); ax.bar(i, [q["rate"] for q in r], width=.55, color=BLUE, label="残った名だけ（数えた値）"); bands(ax, i, r, "rate"); ax.plot([j + .38 for j in i], [q["rate_formula"] for q in r], "D", color=GRAY, ms=6, label="式の値")
        for j, q in enumerate(r): ax.text(j, q["rate"] + top * .02, num(q["rate"], 2) + "%", ha="center", fontsize=10)
        ax.set_xticks(i); ax.set_xticklabels(lab); ax.set_ylim(0, top); ax.set_ylabel("1代あたりの見かけの増え方（%）"); ax.set_title(t, fontsize=12)
    axs[1].legend(frameon=False, fontsize=10, loc="upper right")
    save(fig, "a3083_by_gens_and_start.png", SRC + "本当の増え方はどれも0%。左右で縦の目盛りが違う。細い縦線は95%の幅")

    # ---- 図3：本当に増える場・減る場 ----
    fig, ax = plt.subplots(figsize=(8, 4.5)); r = [next(q for q in out["settings"] if q["setting"] == nm) for nm in ("平均0.95人", "平均1人・分散1（主な場）", "平均1.05人")]; i = np.arange(3)
    ax.bar(i - .19, [q["true_rate"] for q in r], width=.36, color=GRAY, label="全部の名の平均の本当の増え方（置いた値）"); ax.bar(i + .19, [q["rate"] for q in r], width=.36, color=BLUE, label="残った名だけの見かけの増え方"); bands(ax, i + .19, r, "rate"); ax.axhline(0, color=INK, lw=1)
    for j, q in enumerate(r): v = q["true_rate"]; ax.text(j - .19, v + (.3 if v >= 0 else -.9), num(v, 0).replace("-", "−") + "%", ha="center", fontsize=10.5); ax.text(j + .19, q["rate"] + .3, num(q["rate"], 2) + "%", ha="center", fontsize=10.5)
    ax.set_xticks(i); ax.set_xticklabels(["平均0.95人\n（1代に5%ずつ減る）", "平均1人\n（増えも減りもしない）", "平均1.05人\n（1代に5%ずつ増える）"]); ax.set_ylim(-7, 13); ax.set_ylabel("1代あたりの増え方（%）"); ax.legend(frameon=False, fontsize=10, loc="upper left"); ax.set_title("1代に5%ずつ減る場でも、残った名だけなら増えて見える")
    save(fig, "a3083_shrinking.png", SRC + "始め5人、20代後。細い縦線は95%の幅")
    print("all_equal", out["field_check"]["all_equal"], out["other_way"])


if __name__ == "__main__":
    main()
