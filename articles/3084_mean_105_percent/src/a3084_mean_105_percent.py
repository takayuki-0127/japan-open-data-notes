"""3084 1人が伝える数の平均を1人から1.05人に上げると、20代後に残る名の割合は何ポイント上がるのか？（名の残り方）

共通の場（場の種3081）の架空の名500種と、伝える数の平均だけを1.05人にした場をそれぞれ20代伝え、残る名の割合の差を数えて、式の値と並べる。
"""
import json
from common import *

NO = 3084
UP = 1.05
REMAKE = [NO * 100 + i for i in range(1, 6)]
SRC = "出典：作成者が置いた架空のデータ（記事3084）。"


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


def left_pct(n):
    """残る名の割合（%、回ごと）"""
    return 100 * count_kinds(n) / n.shape[-1]


def formula(mean, a=START, t=GENS, var=None):
    """式：a 人で始まった名が t 代後に残る割合（%）"""
    return float(100 * (1 - gone_by(t, mean, var)[-1] ** a))


def pair(n, m, a=START, t=GENS):
    """平均1人の場 n と1.05人の場 m の、残る名の割合と差"""
    x, y = left_pct(n), left_pct(m); f, g = formula(MEAN, a, t), formula(UP, a, t)
    return {"start": a, "gens": t, **flat("one", mean_band(x)), "one_formula": f, **flat("up", mean_band(y)), "up_formula": g, **flat("gap", mean_band(y - x)), "gap_formula": g - f}


def one_by_one(runs=60):
    """別の作り：平均1.05人の場を、1人ずつ伝える数を引いて作る"""
    g = np.random.default_rng([NO, 50]); r = []
    for _ in range(runs):
        people = np.repeat(np.arange(NAMES), START)
        for t in range(GENS): people = np.repeat(people, g.poisson(UP, len(people)))
        r.append(100 * len(set(people.tolist())) / NAMES)
    return np.array(r)


def main():
    out = {"field_check": check_field()}; H, G = make_field(), make_field(NO, 1, mean=UP); n, m = H[20], G[20]; x, y = left_pct(n), left_pct(m); div = lambda a, b: a / b
    out["main"] = {**pair(n, m), "one_swing": swing(x), "up_swing": swing(y), "gap_swing": swing(y - x), "runs_up_larger_pct": float(100 * (y > x).mean())}
    out["people"] = {"total_one": mean_band(n.sum(1)), "total_up": mean_band(m.sum(1)), "total_times": boot_band(div, m.sum(1), n.sum(1)), "total_times_formula": UP ** GENS, "names_times": boot_band(div, y, x), "names_times_formula": formula(UP) / formula(MEAN),
                     "top10_one": mean_band(top_share(n)), "top10_up": mean_band(top_share(m)), "top10_gap": mean_band(top_share(m) - top_share(n)), "per_name_one": mean_band(n.sum(1) / count_kinds(n)), "per_name_up": mean_band(m.sum(1) / count_kinds(m))}
    out["by_gens"] = [pair(H[t], G[t], t=t) for t in (5, 10, 20)]
    path = [{"gens": t, "one": float(left_pct(H[t]).mean()), "one_formula": formula(MEAN, t=t) if t else 100.0, "up": float(left_pct(G[t]).mean()), "up_formula": formula(UP, t=t) if t else 100.0} for t in range(21)]; del H, G
    P, Q = make_field(NO, 2, gens=50), make_field(NO, 3, gens=50, mean=UP); out["by_gens"].append(pair(P[50], Q[50], t=50)); del P, Q
    out["never_gone_up_formula"] = formula(UP, t=5000)
    out["by_start"] = [pair(n, m) if a == 5 else pair(make_field(NO, 10 + i, start=a)[20], make_field(NO, 20 + i, start=a, mean=UP)[20], a) for i, a in enumerate((1, 2, 5, 10, 20))]
    g = [formula(UP, a) - formula(MEAN, a) for a in range(1, 41)]; out["gap_peak_start"] = {"start": int(np.argmax(g)) + 1, "gap": max(g)}
    out["by_mean"] = [{"mean": q, "left_formula": formula(q), "gap_from_1": formula(q) - formula(1.0)} for q in (.9, .95, 1.0, 1.05, 1.1, 1.2)]
    a, b = left_pct(make_field(NO, 30, var=4.0)[20]), left_pct(make_field(NO, 31, mean=UP, var=4.05)[20])
    out["wide"] = {**flat("one", mean_band(a)), "one_formula": formula(1.0, var=4.0), **flat("up", mean_band(b)), "up_formula": formula(UP, var=4.05), **flat("gap", mean_band(b - a)), "gap_formula": formula(UP, var=4.05) - formula(1.0, var=4.0)}
    out["one_by_one"] = {"runs": 60, **flat("up", mean_band(one_by_one()))}
    out["remake"] = [{"seed": s, **{k: v for k, v in pair(make_field(s)[20], make_field(s, 1, mean=UP)[20]).items() if k.split("_")[0] in ("one", "up", "gap") and "formula" not in k}} for s in REMAKE]
    out["remake_range"] = remake_range(out["remake"], {k: out["main"][k] for k in ("one", "up", "gap")})
    (RES / "a3084_main.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    for k in ("by_gens", "by_start", "by_mean", "remake"): write_csv(RES / f"{k}.csv", out[k])
    write_csv(DATA / "by_run.csv", [{"run": i + 1, "names_left_mean1": int(round(x[i] * 5)), "names_left_mean105": int(round(y[i] * 5))} for i in range(RUNS)]); write_csv(DATA / "left_by_gen.csv", path)

    # ---- 図1：代ごとの残る割合 ----
    fig, ax = plt.subplots(figsize=(8, 4.5)); z = range(21); ax.plot(z, [r["up"] for r in path], color=BLUE, ls="--", marker="o", mfc="white", ms=5.5, lw=2, label="平均1.05人"); ax.plot(z, [r["one"] for r in path], color=BLUE, marker="o", ms=5, lw=2, label="平均1人")
    ax.plot(z, [r["one_formula"] for r in path], "x", color=GRAY, ms=5, zorder=5, label="式の値"); ax.plot(z, [r["up_formula"] for r in path], "x", color=GRAY, ms=5, zorder=5)
    ax.text(20.4, y.mean(), num(y.mean(), 1) + "%", va="center", fontsize=11); ax.text(20.4, x.mean(), num(x.mean(), 1) + "%", va="center", fontsize=11); ax.set_xlim(0, 22.5); ax.set_ylim(0, 105); ax.set_xticks([0, 5, 10, 15, 20]); ax.set_xlabel("代の数"); ax.set_ylabel("残る名の割合（%）"); ax.legend(frameon=False, fontsize=10, loc="lower left"); ax.set_title("平均が0.05人違うだけで、代を重ねるほど差が開く")
    save(fig, "a3084_by_gen.png", SRC + "名500種、どれも5人から。2,000回の平均。95%の幅は点より小さい")

    # ---- 図2：始めの人数ごとの差 ----
    r = out["by_start"]; fig, ax = plt.subplots(figsize=(8, 4.5)); ax.bar(range(5), [q["gap"] for q in r], width=.55, color=BLUE, label="数えた値"); bands(ax, range(5), r, "gap"); ax.plot([i + .37 for i in range(5)], [q["gap_formula"] for q in r], "D", color=GRAY, ms=6, label="式の値")
    for i, q in enumerate(r): ax.text(i, q["gap"] + .5, num(q["gap"], 1), ha="center", fontsize=10.5)
    ax.set_xticks(range(5)); ax.set_xticklabels([f"始め{q['start']}人" for q in r]); ax.set_ylim(0, 21); ax.set_ylabel("残る名の割合の上がり（ポイント）"); ax.legend(frameon=False, fontsize=10, loc="upper left"); ax.set_title("上がりがいちばん大きいのは、始めの人数が中くらいのとき")
    save(fig, "a3084_by_start.png", SRC + "平均1.05人の場から平均1人の場を引いた差。20代後。細い縦線は95%の幅")

    # ---- 図3：人の数・残る名・上位10 ----
    O = out["people"]; fig, axs = plt.subplots(1, 3, figsize=(11, 4.2))
    for ax, a, b, c, t, yl, top, nd, u in ((axs[0], O["total_one"], O["total_up"], GRAY, f"全部の人数は{num(O['total_times'][0], 2)}倍", "人数（人）", 8000, 0, "人"), (axs[1], mean_band(x * 5), mean_band(y * 5), BLUE, f"残る名は{num(O['names_times'][0], 2)}倍", "残る名の数（種）", 320, 1, "種"), (axs[2], O["top10_one"], O["top10_up"], ORANGE, "上位10に集まる割合は下がる", "人の割合（%）", 24, 1, "%")):
        ax.bar([0], [a[0]], width=.55, color=c); ax.bar([1], [b[0]], width=.55, color="white", ec=c, hatch="///", lw=1.6)
        for i, v in enumerate((a, b)): ax.plot([i, i], v[1:], color=INK, lw=1.2); ax.text(i, v[0] + top * .02, num(v[0], nd) + u, ha="center", fontsize=10.5)
        ax.set_xticks([0, 1]); ax.set_xticklabels(["平均1人", "平均1.05人"]); ax.set_ylim(0, top); ax.set_ylabel(yl); ax.set_title(t, fontsize=12)
    fig.tight_layout(); save(fig, "a3084_people_names_top10.png", SRC + "20代後。塗りは平均1人の場、斜線は平均1.05人の場。細い縦線は95%の幅")
    print("all_equal", out["field_check"]["all_equal"], out["one_by_one"])


if __name__ == "__main__":
    main()
