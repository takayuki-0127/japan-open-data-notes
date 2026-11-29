"""1325 枠の合計と希望の偏りが同じでも、講座ごとの枠の大きさがそろっているときとばらついているときで、第1希望の通る割合はどれだけ違うのか（架空の社内研修の講座）"""
import json, time
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from common import save, FIG, RES, DATA, BLUE, ORANGE, GRAY, INK, LIGHT, GREEN

SEED = 1325
SRC = "出典：架空の社内研修の講座の割り当て（作成者が置いた人数・枠・行きたさからの乱数、seed 1325）"
J = 10
K = 5
COURSES = [chr(ord("A") + j) for j in range(J)]
SPREADS = (0.0, 0.2, 0.4, 0.6)
MAP_JA = {"random": "枠の大きさは人気と無関係", "popular_big": "人気の講座ほど大きい（参考）", "popular_small": "人気の講座ほど小さい（参考）"}


def make_people(rng, n, skew):
    pop = np.linspace(1.0, -1.0, J)
    u = skew * pop[None, :] + rng.standard_normal((n, J))
    return np.argsort(-u, axis=1)


def make_seats(rng, total, spread, mapping):
    """枠の大きさ：対数が平均0・ばらつき spread の乱数に比例させ、合計を total にそろえた整数（各3以上）。
    mapping：random＝どの講座に大きい枠が付くかは乱数、popular_big＝人気の順（A→J）に大きい順、popular_small＝人気の順に小さい順"""
    w = np.exp(rng.normal(0, spread, J)) if spread > 0 else np.ones(J)
    raw = w / w.sum() * (total - 3 * J)
    s = np.floor(raw).astype(int)
    rem = total - 3 * J - s.sum()
    s[np.argsort(-(raw - s), kind="stable")[:rem]] += 1
    s += 3
    if mapping == "popular_big":
        s = np.sort(s)[::-1]
    elif mapping == "popular_small":
        s = np.sort(s)
    assert s.sum() == total and s.min() >= 3
    return s


def first_choice_first(ranks, k, seats, order):
    n = len(ranks)
    left = seats.copy()
    got = np.full(n, -1)
    pos = np.empty(n, int); pos[order] = np.arange(n)
    for r in range(k):
        un = np.where(got < 0)[0]
        un = un[np.argsort(pos[un])]
        for i in un:
            c = ranks[i, r]
            if left[c] > 0:
                left[c] -= 1
                got[i] = r
    return got


def serial(ranks, k, seats, order):
    n = len(ranks)
    left = seats.copy()
    got = np.full(n, -1)
    for i in order:
        for r in range(k):
            c = ranks[i, r]
            if left[c] > 0:
                left[c] -= 1
                got[i] = r
                break
    return got


def one(rng, n, ratio, skew, spread, mapping):
    ranks = make_people(rng, n, skew)
    seats = make_seats(rng, int(round(n * ratio)), spread, mapping)
    order = rng.permutation(n)
    g1 = first_choice_first(ranks, K, seats, order)
    g2 = serial(ranks, K, seats, order)
    d = np.bincount(ranks[:, 0], minlength=J)
    formula = np.minimum(seats, d).sum() / n * 100
    cv = seats.std() / seats.mean()
    return {"first_pct": (g1 == 0).mean() * 100, "unassigned": int((g1 < 0).sum()),
            "serial_first_pct": (g2 == 0).mean() * 100, "serial_unassigned": int((g2 < 0).sum()),
            "formula_first_pct": formula, "seat_cv": cv, "seat_min": int(seats.min()), "seat_max": int(seats.max()),
            "corr_seat_demand": float(np.corrcoef(seats, d)[0, 1]) if spread > 0 else np.nan}, ranks, seats, order, g1


def main():
    t0 = time.time()
    rng = np.random.default_rng(SEED)
    N, RATIO, SKEW, REPS = 300, 1.1, 1.0, 300
    rows = []
    ex = {}
    for mapping in ("random", "popular_big", "popular_small"):
        for spread in SPREADS:
            if mapping != "random" and spread == 0.0:
                continue
            for rep in range(REPS):
                r, ranks, seats, order, g1 = one(rng, N, RATIO, SKEW, spread, mapping)
                rows.append({"mapping": mapping, "spread": spread, "rep": rep, **r})
                if rep == 0 and mapping == "random":
                    ex[spread] = (ranks, seats, g1)
    df = pd.DataFrame(rows)
    df.round(4).to_csv(RES / "base_runs.csv", index=False)
    agg = df.groupby(["mapping", "spread"], sort=False).agg(
        seat_cv=("seat_cv", "mean"), first_pct=("first_pct", "mean"),
        first_p5=("first_pct", lambda x: np.percentile(x, 5)), first_p95=("first_pct", lambda x: np.percentile(x, 95)),
        formula_first_pct=("formula_first_pct", "mean"), unassigned=("unassigned", "mean"),
        unassigned_p5=("unassigned", lambda x: np.percentile(x, 5)), unassigned_p95=("unassigned", lambda x: np.percentile(x, 95)),
        serial_first_pct=("serial_first_pct", "mean"), serial_unassigned=("serial_unassigned", "mean")).reset_index()
    agg = agg.round(2)
    agg.to_csv(RES / "base_by_spread.csv", index=False)
    max_formula_gap = float((df["first_pct"] - df["formula_first_pct"]).abs().max())
    assert max_formula_gap < 1e-9

    eq = agg[(agg.mapping == "random") & (agg.spread == 0.0)].iloc[0]
    base = {}
    for _, r in agg.iterrows():
        key = f"{r.mapping}_{r.spread}"
        base[key] = {"mapping_ja": MAP_JA[r.mapping], "spread": r.spread, "seat_cv": r.seat_cv, "first_pct": r.first_pct,
                     "first_pct_diff_from_equal_pt": round(float(r.first_pct - eq.first_pct), 2),
                     "unassigned": r.unassigned, "unassigned_diff_from_equal": round(float(r.unassigned - eq.unassigned), 2),
                     "serial_first_pct": r.serial_first_pct, "serial_unassigned": r.serial_unassigned}
    # でたらめに付けた大きさで、そろっているときより第1希望の割合が低かった回の割合
    rnd = df[df.mapping == "random"]
    eqv = rnd[rnd.spread == 0.0].first_pct.mean()
    share_lower = {str(s): round(float((rnd[rnd.spread == s].first_pct < eqv).mean() * 100), 2) for s in SPREADS[1:]}
    # 枠と第1希望の人数の関係（でたらめに付けたとき）：相関の正負で分けた第1希望の割合
    r6 = rnd[rnd.spread == 0.6]
    by_corr = {"corr_positive_first_pct": round(float(r6[r6.corr_seat_demand > 0].first_pct.mean()), 2),
               "corr_negative_first_pct": round(float(r6[r6.corr_seat_demand <= 0].first_pct.mean()), 2),
               "corr_positive_share_pct": round(float((r6.corr_seat_demand > 0).mean() * 100), 2)}

    # 1回目の例（でたらめに付けたばらつき0.6）
    ranks, seats, g1 = ex[0.6]
    d = np.bincount(ranks[:, 0], minlength=J)
    got_first = np.array([((g1 == 0) & (ranks[:, 0] == c)).sum() for c in range(J)])
    ranks0, seats0, g10 = ex[0.0]
    d0 = np.bincount(ranks0[:, 0], minlength=J)
    pd.DataFrame({"course": COURSES, "seats": seats, "first_choice_people": d, "first_choice_in": got_first,
                  "empty_after_first_round": np.maximum(seats - d, 0)}).to_csv(DATA / "rep1_spread06_courses.csv", index=False)
    pd.DataFrame({"course": COURSES, "seats": seats0, "first_choice_people": d0,
                  "first_choice_in": [((g10 == 0) & (ranks0[:, 0] == c)).sum() for c in range(J)],
                  "empty_after_first_round": np.maximum(seats0 - d0, 0)}).to_csv(DATA / "rep1_equal_courses.csv", index=False)
    ex1 = {"spread06": {"seats": seats.tolist(), "first_choice_people": d.tolist(), "first_pct": round(float((g1 == 0).mean() * 100), 2),
                        "unassigned": int((g1 < 0).sum())},
           "equal": {"seats": seats0.tolist(), "first_choice_people": d0.tolist(), "first_pct": round(float((g10 == 0).mean() * 100), 2),
                     "unassigned": int((g10 < 0).sum())}}

    # 確かめ：ばらつき×人気の偏り×枠の余裕（大きさは人気と無関係）
    grid = []
    for ratio in (1.0, 1.1, 1.3):
        for skew in (0.5, 1.0, 2.0):
            eqf = None
            for spread in SPREADS:
                rr = [one(rng, N, ratio, skew, spread, "random")[0] for _ in range(150)]
                t = pd.DataFrame(rr)
                row = {"seat_ratio": ratio, "skew": skew, "spread": spread, "reps": 150, "seat_cv": round(float(t.seat_cv.mean()), 3),
                       "first_pct": round(float(t.first_pct.mean()), 2), "unassigned": round(float(t.unassigned.mean()), 2),
                       "serial_first_pct": round(float(t.serial_first_pct.mean()), 2), "serial_unassigned": round(float(t.serial_unassigned.mean()), 2)}
                grid.append(row)
    g = pd.DataFrame(grid)
    for col in ("first_pct", "unassigned", "serial_first_pct", "serial_unassigned"):
        base_eq = g[g.spread == 0.0].set_index(["seat_ratio", "skew"])[col]
        g[f"{col}_diff_from_equal"] = [round(float(r[col] - base_eq[(r["seat_ratio"], r["skew"])]), 2) for _, r in g.iterrows()]
    g.to_csv(RES / "grid.csv", index=False)
    g6 = g[g.spread == 0.6]
    gsum = {
        "spread06_first_diff_pt_range": [float(g6.first_pct_diff_from_equal.min()), float(g6.first_pct_diff_from_equal.max())],
        "spread06_unassigned_diff_range": [float(g6.unassigned_diff_from_equal.min()), float(g6.unassigned_diff_from_equal.max())],
        "spread06_serial_first_diff_pt_range": [float(g6.serial_first_pct_diff_from_equal.min()), float(g6.serial_first_pct_diff_from_equal.max())],
        "spread06_serial_unassigned_diff_range": [float(g6.serial_unassigned_diff_from_equal.min()), float(g6.serial_unassigned_diff_from_equal.max())],
        "n_first_lower_spread_gt0": int((g[g.spread > 0].first_pct_diff_from_equal < 0).sum()), "n_spread_gt0": int((g.spread > 0).sum()),
        "n_unassigned_higher_spread_gt0": int((g[g.spread > 0].unassigned_diff_from_equal > 0).sum()),
        "by_skew_spread06_first_diff": {str(s): float(g6[g6["skew"] == s].first_pct_diff_from_equal.mean().round(2)) for s in (0.5, 1.0, 2.0)},
    }

    main_json = {"setting": {"people": N, "courses": J, "seats_total": 330, "list_length": K, "skew": SKEW, "reps": REPS},
                 "base": base, "max_abs_gap_first_vs_formula_pt": round(max_formula_gap, 6),
                 "random_share_reps_lower_than_equal_pct": share_lower, "random_spread06_by_corr": by_corr,
                 "example_rep1": ex1, "grid_summary": gsum}
    (RES / "a1325_main.json").write_text(json.dumps(main_json, ensure_ascii=False, indent=1), encoding="utf-8")

    # 図1：1回目の例（そろっている・ばらつき0.6）
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2), sharey=True)
    for ax, (sd, dd, ttl) in zip(axes, ((seats0, d0, f"枠がそろっている（第1希望の割合{ex1['equal']['first_pct']}%）"),
                                         (seats, d, f"枠がばらつく（第1希望の割合{ex1['spread06']['first_pct']}%）"))):
        x = np.arange(J)
        ax.bar(x - 0.2, dd, 0.4, color=ORANGE, label="第1希望にした人")
        ax.bar(x + 0.2, sd, 0.4, color=BLUE, label="枠")
        ax.set_xticks(x); ax.set_xticklabels(COURSES)
        ax.set_title(ttl, fontsize=11); ax.set_xlabel("講座（左ほど人気）")
    axes[0].set_ylabel("人・枠"); axes[0].set_ylim(0, None)
    axes[0].legend(frameon=False)
    fig.suptitle("1回目の例：枠の合計330・300人、第1希望の偏りは同じ置き方", y=1.02)
    save(fig, "a1325_example.png", SRC)

    # 図2：ばらつきごとの第1希望の割合
    fig, ax = plt.subplots(figsize=(7.4, 4.3))
    sub = agg[agg.mapping == "random"]
    ax.plot(sub.seat_cv, sub.first_pct, marker="o", color=BLUE, label=MAP_JA["random"])
    for mp, col, mk in (("popular_big", GREEN, "^"), ("popular_small", ORANGE, "v")):
        s2 = pd.concat([agg[(agg.mapping == "random") & (agg.spread == 0.0)], agg[agg.mapping == mp]])
        ax.plot(s2.seat_cv, s2.first_pct, marker=mk, color=col, label=MAP_JA[mp], ls="--")
    ax.set_ylim(0, 100)
    ax.set_xlabel("枠の大きさのばらつき（標準偏差÷平均）")
    ax.set_ylabel("第1希望に入れた人の割合（%、300回の平均）")
    ax.set_title("枠の大きさのばらつきと第1希望の割合（300人・枠330）")
    ax.legend(frameon=False, fontsize=9, loc="lower left")
    save(fig, "a1325_first_by_spread.png", SRC)

    # 図3：確かめ（ばらつき0.6とそろっているときの差）
    fig, ax = plt.subplots(figsize=(7.8, 4.3))
    lab = [f"枠{r:.1f}倍\n偏り{s}" for r, s in zip(g6.seat_ratio, g6["skew"])]
    x = np.arange(len(g6))
    ax.bar(x - 0.2, g6.first_pct_diff_from_equal, 0.4, color=BLUE, label="第1希望の割合の差（ポイント）")
    ax.bar(x + 0.2, g6.unassigned_diff_from_equal, 0.4, color=ORANGE, label="どの希望にも入れない人の差（300人のうちの人数）")
    ax.axhline(0, color=INK, lw=0.8)
    ax.set_xticks(x); ax.set_xticklabels(lab, fontsize=8)
    ax.set_ylabel("ばらつく − そろっている")
    ax.set_xlabel("枠の合計÷人数・人気の偏りの強さ")
    ax.set_title("9通りで、枠の大きさがばらつく（標準偏差÷平均 約0.5）ときの、\nそろっているときとの差（大きさは人気と無関係）", fontsize=12)
    ax.legend(frameon=False, fontsize=9)
    save(fig, "a1325_grid.png", SRC, y=-0.04)
    print(json.dumps(main_json, ensure_ascii=False, indent=1))
    print(agg.to_string())
    print("sec", round(time.time() - t0, 1))


if __name__ == "__main__":
    main()
