"""1390 点の高い人と低い人の正答率の差（問題の見分ける力）は、答える人が50人だと同じ問題でもどれだけ振れるか（架空の研修のあとの確認テスト）"""
import json, time
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from common import DATA, FIG, RES, BLUE, ORANGE, GRAY, INK, LIGHT, GREEN, save

SEED = 1390
SRC = "出典：架空の研修のあとの確認テスト（作成者が乱数で作成、seed 1390）"
LOW, HIGH = 0.2, 0.3   # 作成者が置いた線：「見分ける力が弱く見える」0.2未満、「見分ける力が十分ある」0.3以上


def make_items(rng, J):
    a = rng.uniform(0.5, 2.0, J)
    b = rng.normal(0, 1, J)
    return a, b


def answer(rng, a, b, n, sd_th=1.0):
    th = rng.normal(0, sd_th, n)
    pk = 1 / (1 + np.exp(-a[None, :] * (th[:, None] - b[None, :])))
    know = rng.random(pk.shape) < pk
    guess = rng.random(pk.shape) < 0.25
    return (know | guess).astype(np.int8)


def disc(rng, X):
    """問題ごとに、その問題を除いた残りの問題の合計で並べ、上位3分の1と下位3分の1の正答率の差"""
    n, J = X.shape
    m = n // 3
    rest = X.sum(1)[:, None] - X
    key = rest + rng.random(n)[:, None] * 0.5          # 同点はでたらめに並べる
    order = np.argsort(key, axis=0, kind="stable")
    bot = np.take_along_axis(X, order[:m], 0).mean(0)
    top = np.take_along_axis(X, order[-m:], 0).mean(0)
    return top - bot, top, bot


def pair_disagree(x, y):
    sx = np.sign(x[:, None] - x[None, :]); sy = np.sign(y[:, None] - y[None, :])
    mask = np.triu(np.ones_like(sx, dtype=bool), 1)
    d = np.where(sx == 0, 0.5, (sx != sy).astype(float))
    return float(d[mask].mean())


def run(rng, a, b, n, reps, Dt, sd_th=1.0):
    J = len(a)
    Ds = np.empty((reps, J))
    for r in range(reps):
        Ds[r] = disc(rng, answer(rng, a, b, n, sd_th))[0]
    good = Dt >= HIGH; weak = Dt < LOW
    k = max(1, J // 3)
    top_true = set(np.argsort(-Dt, kind="stable")[:k])
    overlap = np.mean([len(top_true & set(np.argsort(-d, kind="stable")[:k])) / k for d in Ds])
    return Ds, {
        "mean_sd": float(Ds.std(0).mean()),
        "good_looks_weak_pct": float((Ds[:, good] < LOW).mean() * 100) if good.any() else np.nan,
        "weak_looks_good_pct": float((Ds[:, weak] >= HIGH).mean() * 100) if weak.any() else np.nan,
        "le_zero_items_mean": float((Ds <= 0).sum(1).mean()),
        "pair_disagree_pct": float(np.mean([pair_disagree(d, Dt) for d in Ds]) * 100),
        "top_third_overlap_pct": float(overlap * 100),
    }


def main():
    t0 = time.time()
    rng = np.random.default_rng(SEED)
    J = 30
    a, b = make_items(rng, J)
    # 本当の見分ける力：同じ30問を20万人に解かせたときの値
    Xp = answer(rng, a, b, 200_000)
    Dt, topt, bott = disc(rng, Xp)
    pc = Xp.mean(0)
    del Xp
    m50 = 50 // 3
    sd_formula = np.sqrt(topt * (1 - topt) / m50 + bott * (1 - bott) / m50)

    Ds, s50 = run(rng, a, b, 50, 2000, Dt)
    items = pd.DataFrame({"item": [f"問{j+1}" for j in range(J)], "slope_a": a.round(4), "difficulty_b": b.round(4),
                          "correct_rate_pop": pc.round(4), "true_disc": Dt.round(4),
                          "disc50_mean": Ds.mean(0).round(4), "disc50_sd": Ds.std(0).round(4),
                          "disc50_p10": np.quantile(Ds, .1, axis=0).round(4), "disc50_p90": np.quantile(Ds, .9, axis=0).round(4),
                          "sd_rough_formula": sd_formula.round(4),
                          "below_low_line_pct": ((Ds < LOW).mean(0) * 100).round(2)})
    items = items.sort_values("true_disc", ascending=False, kind="stable")
    items.to_csv(RES / "items_50people.csv", index=False)
    pd.DataFrame(Ds[:200].round(4), columns=[f"問{j+1}" for j in range(J)]).to_csv(DATA / "disc_50people_first200.csv", index_label="rep")
    pd.DataFrame({"item": [f"問{j+1}" for j in range(J)], "slope_a": a, "difficulty_b": b}).round(6).to_csv(DATA / "items.csv", index=False)
    X1 = answer(rng, a, b, 50)
    pd.DataFrame(X1, columns=[f"問{j+1}" for j in range(J)]).to_csv(DATA / "answers_50people_example.csv", index_label="person")

    # 同じ30問を、別々の50人の2組が解いたとき
    diffs = []
    for _ in range(1000):
        d1 = disc(rng, answer(rng, a, b, 50))[0]; d2 = disc(rng, answer(rng, a, b, 50))[0]
        diffs.append(np.abs(d1 - d2))
    diffs = np.array(diffs)

    med_item = items.iloc[J // 2]
    good = Dt >= HIGH
    res = {"base": {
        "items": J, "people": 50, "reps": 2000, "group_size_each": m50,
        "one_person_step_pct": round(100 / m50, 2), "item_pairs": J * (J - 1) // 2, "population_for_truth": 200000,
        "true_disc_range": [round(float(Dt.min()), 4), round(float(Dt.max()), 4)],
        "true_disc_median": round(float(np.median(Dt)), 4),
        "items_true_ge_high": int(good.sum()), "items_true_lt_low": int((Dt < LOW).sum()),
        "mean_sd_50": round(s50["mean_sd"], 4),
        "sd_50_range_items": [round(float(Ds.std(0).min()), 4), round(float(Ds.std(0).max()), 4)],
        "mean_sd_rough_formula": round(float(sd_formula.mean()), 4),
        "example_item": {"item": med_item["item"], "true_disc": float(med_item.true_disc),
                         "p10": float(med_item.disc50_p10), "p90": float(med_item.disc50_p90), "sd": float(med_item.disc50_sd)},
        "good_items_look_weak_pct": round(s50["good_looks_weak_pct"], 2),
        "weak_items_look_good_pct": round(s50["weak_looks_good_pct"], 2),
        "items_le_zero_per_run": round(s50["le_zero_items_mean"], 2),
        "pair_disagree_pct": round(s50["pair_disagree_pct"], 2),
        "top10_overlap_pct": round(s50["top_third_overlap_pct"], 2),
        "two_groups_mean_abs_diff": round(float(diffs.mean()), 4),
        "two_groups_diff_ge_02_pct": round(float((diffs >= 0.2).mean() * 100), 2),
    }}

    # 人数ごと（同じ30問、各1,000回）
    rows = []
    for n in (20, 50, 100, 200, 500, 1000):
        _, s = run(rng, a, b, n, 1000, Dt)
        mm = n // 3
        f = np.sqrt(topt * (1 - topt) / mm + bott * (1 - bott) / mm).mean()
        rows.append({"people": n, "group_size_each": mm, "mean_sd": round(s["mean_sd"], 4), "mean_sd_rough_formula": round(float(f), 4),
                     "good_items_look_weak_pct": round(s["good_looks_weak_pct"], 2), "weak_items_look_good_pct": round(s["weak_looks_good_pct"], 2),
                     "pair_disagree_pct": round(s["pair_disagree_pct"], 2), "top10_overlap_pct": round(s["top_third_overlap_pct"], 2)})
    byn = pd.DataFrame(rows); byn.to_csv(RES / "by_people.csv", index=False)
    res["by_people"] = rows

    # 確かめ：人数×問題の数×力のばらつき（27通り、各300回）
    grid = []
    for n in (30, 50, 100):
        for Jg in (10, 30, 60):
            for sdt in (0.5, 1.0, 1.5):
                ag, bg = make_items(rng, Jg)
                Xg = answer(rng, ag, bg, 100_000, sdt)
                Dg = disc(rng, Xg)[0]; del Xg
                _, s = run(rng, ag, bg, n, 300, Dg, sdt)
                grid.append({"people": n, "items": Jg, "sd_ability": sdt, "true_disc_median": round(float(np.median(Dg)), 4),
                             "mean_sd": round(s["mean_sd"], 4), "good_items_look_weak_pct": round(s["good_looks_weak_pct"], 2),
                             "weak_items_look_good_pct": round(s["weak_looks_good_pct"], 2),
                             "pair_disagree_pct": round(s["pair_disagree_pct"], 2)})
    g = pd.DataFrame(grid); g.to_csv(RES / "grid.csv", index=False)
    g50 = g[g.people == 50]
    res["grid_summary"] = {
        "cases": len(g), "reps_each": 300,
        "mean_sd_range": [float(g.mean_sd.min()), float(g.mean_sd.max())],
        "mean_sd_range_50": [float(g50.mean_sd.min()), float(g50.mean_sd.max())],
        "pair_disagree_range": [float(g.pair_disagree_pct.min()), float(g.pair_disagree_pct.max())],
        "pair_disagree_range_50": [float(g50.pair_disagree_pct.min()), float(g50.pair_disagree_pct.max())],
        "good_look_weak_range_50": [float(g50.good_items_look_weak_pct.min()), float(g50.good_items_look_weak_pct.max())],
        "mean_sd_by_people": {str(n): round(float(g[g.people == n].mean_sd.mean()), 4) for n in (30, 50, 100)},
        "mean_sd_by_items": {str(J_): round(float(g[g["items"] == J_].mean_sd.mean()), 4) for J_ in (10, 30, 60)},
        "mean_sd_by_sd_ability": {str(s_): round(float(g[g.sd_ability == s_].mean_sd.mean()), 4) for s_ in (0.5, 1.0, 1.5)},
        "true_disc_median_by_sd_ability": {str(s_): round(float(g[g.sd_ability == s_].true_disc_median.mean()), 4) for s_ in (0.5, 1.0, 1.5)},
    }
    with open(RES / "a1390_main.json", "w", encoding="utf-8") as f:
        json.dump(res, f, ensure_ascii=False, indent=1)

    # 図1：30問の本当の値と、50人で数えた10〜90%
    it = items.reset_index(drop=True)
    fig, ax = plt.subplots(figsize=(7.6, 5.2))
    y = np.arange(J)[::-1]
    ax.hlines(y, it.disc50_p10, it.disc50_p90, color=LIGHT, lw=5, label="50人で数えた値の10〜90%")
    ax.scatter(it.true_disc, y, color=INK, s=18, zorder=3, label="本当の値（20万人）")
    ax.axvline(LOW, color=ORANGE, lw=1, ls="--"); ax.axvline(0, color=GRAY, lw=0.8)
    ax.text(LOW + 0.01, J + 0.3, "0.2（作成者が置いた線）", color=ORANGE, fontsize=8, ha="left")
    ax.set_yticks(y); ax.set_yticklabels(it["item"], fontsize=7)
    ax.set_ylim(-1, J + 1.2)
    ax.set_xlabel("見分ける力（上位3分の1と下位3分の1の正答率の差）")
    ax.set_title("同じ30問でも、50人で数えると見分ける力は大きく振れる")
    ax.legend(loc="lower right", frameon=False, fontsize=8)
    save(fig, "a1390_items_range.png", SRC)

    # 図2：人数ごとの振れ
    fig, ax = plt.subplots(figsize=(6.6, 4.0))
    ax.plot(byn.people, byn.mean_sd, marker="o", color=BLUE, label="乱数で数えた振れ（30問の平均）")
    ax.plot(byn.people, byn.mean_sd_rough_formula, marker="s", ls="--", color=GRAY, label="目安の式")
    for x_, v in zip(byn.people, byn.mean_sd):
        ax.text(x_ * 1.06, v + 0.01, f"{v:.4f}", ha="left", fontsize=8)
    ax.set_xscale("log"); ax.set_xticks(byn.people); ax.set_xticklabels([f"{v:,}" for v in byn.people])
    ax.set_ylim(0, byn.mean_sd.max() * 1.2)
    ax.set_xlabel("答える人数"); ax.set_ylabel("見分ける力の振れ（標準偏差）")
    ax.set_title("人数を増やすと振れは小さくなる（同じ30問、各1,000回）")
    ax.legend(frameon=False, fontsize=8)
    save(fig, "a1390_by_people.png", SRC)

    # 図3：27通り
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.8), sharey=True)
    width = 0.25
    for ax, Jg in zip(axes, (10, 30, 60)):
        sub = g[g["items"] == Jg]
        xs = np.arange(3)
        for kk, (n, c) in enumerate([(30, LIGHT), (50, BLUE), (100, INK)]):
            v = sub[sub.people == n].sort_values("sd_ability").mean_sd.values
            ax.bar(xs + (kk - 1) * width, v, width, color=c, label=f"{n}人")
        ax.set_xticks(xs); ax.set_xticklabels(["0.5", "1.0", "1.5"])
        ax.set_xlabel("答える人の力のばらつき"); ax.set_title(f"問題の数：{Jg}問")
    axes[0].set_ylabel("見分ける力の振れ（標準偏差）")
    axes[0].set_ylim(0, g.mean_sd.max() * 1.15)
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, frameon=False, fontsize=9, loc="lower center", ncol=3, bbox_to_anchor=(0.5, -0.1))
    fig.suptitle("置き方を変えた27通り（各300回）", y=1.02)
    save(fig, "a1390_grid.png", SRC, y=-0.13)
    print(json.dumps(res, ensure_ascii=False, indent=1))
    print("sec", round(time.time() - t0, 1))


if __name__ == "__main__":
    main()
