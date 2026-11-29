"""1323 書ける希望の数を5つから3つに絞ると、どの希望にも入れない人は何人増え、第1希望の通る割合は変わるのか（架空の社内研修の講座）"""
import json, time
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from common import save, FIG, RES, DATA, BLUE, ORANGE, GRAY, INK, LIGHT

SEED = 1323
SRC = "出典：架空の社内研修の講座の割り当て（作成者が置いた人数・枠・行きたさからの乱数、seed 1323）"
J = 10
COURSES = [chr(ord("A") + j) for j in range(J)]


def make_people(rng, n, skew):
    """行きたさ＝講座の人気（A>B>…>J）×偏りの強さ＋人ごとの好み（標準正規）。順位は行きたさの大きい順"""
    pop = np.linspace(1.0, -1.0, J)
    u = skew * pop[None, :] + rng.standard_normal((n, J))
    return np.argsort(-u, axis=1)  # 各人の希望の順（講座の番号）


def seats_equal(total):
    base = np.full(J, total // J)
    base[: total - base.sum()] += 1
    return base


def first_choice_first(ranks, k, seats, order):
    """第1希望の人を先に入れる決まり：第1希望の回→第2希望の回…。あふれた講座では受け付けた順に入れる"""
    n = len(ranks)
    left = seats.copy()
    got = np.full(n, -1)  # 入った希望の順位（0始まり）、-1はどこにも入れない
    pos = np.empty(n, int); pos[order] = np.arange(n)
    for r in range(k):
        un = np.where(got < 0)[0]
        if len(un) == 0:
            break
        un = un[np.argsort(pos[un])]
        for i in un:
            c = ranks[i, r]
            if left[c] > 0:
                left[c] -= 1
                got[i] = r
    return got


def serial(ranks, k, seats, order):
    """受け付けた順に、空いている中でいちばん上の希望の講座へ入れる決まり"""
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


RULES = {"first": first_choice_first, "serial": serial}
RULE_JA = {"first": "第1希望を先に入れる", "serial": "受け付けた順に上の希望へ"}


def one(rng, n, ratio, skew, ks):
    ranks = make_people(rng, n, skew)
    seats = seats_equal(int(round(n * ratio)))
    order = rng.permutation(n)
    out = {}
    for rule, f in RULES.items():
        for k in ks:
            out[(rule, k)] = f(ranks, k, seats, order)
    return ranks, seats, order, out


def main():
    t0 = time.time()
    rng = np.random.default_rng(SEED)
    N, RATIO, SKEW, REPS = 300, 1.1, 1.0, 300
    KS = list(range(1, J + 1))
    rows = []
    first_share = np.zeros(J)
    move = {rule: np.zeros(8, float) for rule in RULES}  # k=3で入れない人が、k=5では何番目に入っていたか
    ex = None
    for rep in range(REPS):
        ranks, seats, order, out = one(rng, N, RATIO, SKEW, KS)
        first_share += np.bincount(ranks[:, 0], minlength=J) / N
        for (rule, k), got in out.items():
            rows.append({"rep": rep, "rule": rule, "k": k,
                         "first_pct": (got == 0).mean() * 100,
                         "unassigned": int((got < 0).sum()),
                         "mean_rank_assigned": float(got[got >= 0].mean() + 1)})
        for rule in RULES:
            g5, g3 = out[(rule, 5)], out[(rule, 3)]
            newly = (g3 < 0) & (g5 >= 0)
            for r in range(5):
                move[rule][r] += ((g3 < 0) & (g5 == r)).sum()
            move[rule][5] += ((g3 < 0) & (g5 < 0)).sum()
            move[rule][6] += ((g3 >= 0) & (g3 < g5) & (g5 >= 0)).sum()
            move[rule][7] += ((g3 >= 0) & (g5 < 0)).sum()
        if rep == 0:
            ex = (ranks, seats, order, out)
    df = pd.DataFrame(rows)
    df.to_csv(RES / "base_runs.csv", index=False)
    first_share = first_share / REPS * 100

    summ = df.groupby(["rule", "k"]).agg(first_pct=("first_pct", "mean"), first_p5=("first_pct", lambda x: np.percentile(x, 5)),
                                         first_p95=("first_pct", lambda x: np.percentile(x, 95)),
                                         unassigned=("unassigned", "mean"), unassigned_p5=("unassigned", lambda x: np.percentile(x, 5)),
                                         unassigned_p95=("unassigned", lambda x: np.percentile(x, 95)),
                                         mean_rank_assigned=("mean_rank_assigned", "mean")).reset_index()
    summ = summ.round(2)
    summ.to_csv(RES / "base_by_k.csv", index=False)

    # 5つ→3つの差（同じ人・同じ受け付けの順で比べる）
    piv = df.pivot_table(index=["rep", "rule"], columns="k", values=["first_pct", "unassigned"]).reset_index()
    base = {}
    for rule in RULES:
        p = piv[piv["rule"] == rule]
        d_un = p[("unassigned", 3)] - p[("unassigned", 5)]
        d_fc = p[("first_pct", 3)] - p[("first_pct", 5)]
        m = move[rule]
        base[rule] = {
            "rule_ja": RULE_JA[rule],
            "unassigned_k5": round(float(p[("unassigned", 5)].mean()), 2),
            "unassigned_k3": round(float(p[("unassigned", 3)].mean()), 2),
            "unassigned_increase_mean": round(float(d_un.mean()), 2),
            "unassigned_increase_p5": round(float(np.percentile(d_un, 5)), 2),
            "unassigned_increase_p95": round(float(np.percentile(d_un, 95)), 2),
            "unassigned_increase_min": int(d_un.min()), "unassigned_increase_max": int(d_un.max()),
            "first_pct_k5": round(float(p[("first_pct", 5)].mean()), 2),
            "first_pct_k3": round(float(p[("first_pct", 3)].mean()), 2),
            "first_pct_diff_mean_pt": round(float(d_fc.mean()), 2),
            "first_pct_diff_min_pt": round(float(d_fc.min()), 2),
            "first_pct_diff_max_pt": round(float(d_fc.max()), 2),
            "reps_first_pct_same_pct": round(float((d_fc == 0).mean() * 100), 2),
            "reps_first_pct_up_pct": round(float((d_fc > 0).mean() * 100), 2),
            "k3_unassigned_where_in_k5_per_rep": {"rank1": round(m[0] / REPS, 2), "rank2": round(m[1] / REPS, 2), "rank3": round(m[2] / REPS, 2),
                                                  "rank4": round(m[3] / REPS, 2), "rank5": round(m[4] / REPS, 2), "also_unassigned": round(m[5] / REPS, 2)},
            "k3_higher_rank_than_k5_per_rep": round(m[6] / REPS, 2),
            "k5_unassigned_but_k3_assigned_per_rep": round(m[7] / REPS, 2),
        }
    # 余った枠（どこにも入れない人がいても、枠は空いている）
    for rule in RULES:
        for k in (3, 5):
            assigned = N - summ[(summ.rule == rule) & (summ.k == k)]["unassigned"].iloc[0]
            base[rule][f"empty_seats_k{k}"] = round(float(330 - assigned), 2)

    # 1回目の例
    ranks, seats, order, out = ex
    exrows = []
    for c in range(J):
        exrows.append({"course": COURSES[c], "seats": int(seats[c]), "first_choice_people": int((ranks[:, 0] == c).sum()),
                       "listed_top3_people": int((ranks[:, :3] == c).any(axis=1).sum()),
                       "listed_top5_people": int((ranks[:, :5] == c).any(axis=1).sum())})
    pd.DataFrame(exrows).to_csv(DATA / "rep1_courses.csv", index=False)
    pd.DataFrame({"person": np.arange(N), "order": np.argsort(order),
                  **{f"choice{r+1}": [COURSES[c] for c in ranks[:, r]] for r in range(5)},
                  "first_k5_rank": out[("first", 5)] + 1, "first_k3_rank": out[("first", 3)] + 1,
                  "serial_k5_rank": out[("serial", 5)] + 1, "serial_k3_rank": out[("serial", 3)] + 1}).to_csv(DATA / "rep1_people.csv", index=False)
    ex1 = {rule: {"unassigned_k5": int((out[(rule, 5)] < 0).sum()), "unassigned_k3": int((out[(rule, 3)] < 0).sum()),
                  "first_pct_k5": round(float((out[(rule, 5)] == 0).mean() * 100), 2), "first_pct_k3": round(float((out[(rule, 3)] == 0).mean() * 100), 2)}
           for rule in RULES}

    # 確かめ：枠の余裕×人気の偏り×人数
    grid = []
    for ratio in (1.0, 1.1, 1.3):
        for skew in (0.5, 1.0, 2.0):
            for n in (100, 300, 1000):
                reps = 100 if n < 1000 else 40
                acc = {(r, k): [] for r in RULES for k in (3, 5)}
                for _ in range(reps):
                    ranks, seats, order, out = one(rng, n, ratio, skew, (3, 5))
                    for key, got in out.items():
                        acc[key].append(((got < 0).sum(), (got == 0).mean() * 100))
                row = {"seat_ratio": ratio, "skew": skew, "people": n, "reps": reps,
                       "first_choice_top_course_pct": None}
                for rule in RULES:
                    a5, a3 = np.array(acc[(rule, 5)]), np.array(acc[(rule, 3)])
                    row[f"{rule}_unassigned_k5"] = round(float(a5[:, 0].mean()), 2)
                    row[f"{rule}_unassigned_k3"] = round(float(a3[:, 0].mean()), 2)
                    row[f"{rule}_increase_per100"] = round(float((a3[:, 0] - a5[:, 0]).mean() / n * 100), 2)
                    row[f"{rule}_first_pct_k5"] = round(float(a5[:, 1].mean()), 2)
                    row[f"{rule}_first_diff_pt"] = round(float((a3[:, 1] - a5[:, 1]).mean()), 2)
                # 偏りの目安：講座Aを第1希望にした人の割合
                rk = make_people(np.random.default_rng(SEED + 99), 20000, skew)
                row["first_choice_top_course_pct"] = round(float((rk[:, 0] == 0).mean() * 100), 2)
                grid.append(row)
    g = pd.DataFrame(grid)
    g.to_csv(RES / "grid.csv", index=False)
    gm = g[g.seat_ratio > 1.0]
    gsum = {
        "first_increase_per100_range": [float(g.first_increase_per100.min()), float(g.first_increase_per100.max())],
        "serial_increase_per100_range": [float(g.serial_increase_per100.min()), float(g.serial_increase_per100.max())],
        "first_first_diff_pt_range": [float(g.first_first_diff_pt.min()), float(g.first_first_diff_pt.max())],
        "serial_first_diff_pt_range": [float(g.serial_first_diff_pt.min()), float(g.serial_first_diff_pt.max())],
        "by_skew_first_increase_per100": {str(s): [float(g[g["skew"] == s].first_increase_per100.min()), float(g[g["skew"] == s].first_increase_per100.max())] for s in (0.5, 1.0, 2.0)},
        "by_skew_serial_increase_per100": {str(s): [float(g[g["skew"] == s].serial_increase_per100.min()), float(g[g["skew"] == s].serial_increase_per100.max())] for s in (0.5, 1.0, 2.0)},
        "by_ratio_first_increase_per100": {str(r): [float(g[g.seat_ratio == r].first_increase_per100.min()), float(g[g.seat_ratio == r].first_increase_per100.max())] for r in (1.0, 1.1, 1.3)},
        "top_course_first_share_pct": {str(s): float(g[g["skew"] == s].first_choice_top_course_pct.iloc[0]) for s in (0.5, 1.0, 2.0)},
    }

    main_json = {"setting": {"people": N, "courses": J, "seats_each": 33, "seats_total": 330, "skew": SKEW, "reps": REPS,
                             "first_choice_share_pct_by_course": dict(zip(COURSES, np.round(first_share, 2).tolist()))},
                 "base": base, "example_rep1": ex1, "grid_summary": gsum}
    (RES / "a1323_main.json").write_text(json.dumps(main_json, ensure_ascii=False, indent=1), encoding="utf-8")

    # 図1：書ける希望の数ごとの、どこにも入れない人
    fig, ax = plt.subplots(figsize=(7.2, 4.2))
    for rule, col, mk in (("first", BLUE, "o"), ("serial", ORANGE, "s")):
        s = summ[summ.rule == rule]
        ax.plot(s.k, s.unassigned, marker=mk, color=col, label=RULE_JA[rule])
    ax.axvspan(2.8, 5.2, color=LIGHT, alpha=0.25, lw=0)
    ax.set_xticks(KS); ax.set_ylim(0, None)
    ax.set_xlabel("書ける希望の数"); ax.set_ylabel("どの希望にも入れない人（人、300回の平均）")
    ax.set_title("書ける希望の数ごとの、どの希望にも入れない人（300人・枠330）")
    ax.legend(frameon=False)
    save(fig, "a1323_unassigned_by_k.png", SRC)

    # 図2：第1希望の通る割合
    fig, ax = plt.subplots(figsize=(7.2, 4.2))
    w = 0.38
    for i, rule in enumerate(("first", "serial")):
        vals = [base[rule]["first_pct_k5"], base[rule]["first_pct_k3"]]
        b = ax.bar(np.arange(2) + (i - 0.5) * w, vals, w, color=[BLUE, ORANGE][i], label=RULE_JA[rule])
        for x, v in zip(np.arange(2) + (i - 0.5) * w, vals):
            ax.text(x, v + 0.8, f"{v:.2f}%", ha="center", fontsize=9, color=INK)
    ax.set_xticks([0, 1]); ax.set_xticklabels(["希望5つまで", "希望3つまで"])
    ax.set_ylim(0, 100); ax.set_ylabel("第1希望に入れた人の割合（%、300回の平均）")
    ax.set_title("第1希望の通る割合（5つまでと3つまで）")
    ax.legend(frameon=False, loc="upper right")
    save(fig, "a1323_first_pct.png", SRC)

    # 図3：確かめ（増えた人数、100人あたり）
    fig, ax = plt.subplots(figsize=(7.6, 4.4))
    labs = []
    xs = np.arange(len(g))
    ax.scatter(xs - 0.12, g.first_increase_per100, color=BLUE, s=22, label=RULE_JA["first"])
    ax.scatter(xs + 0.12, g.serial_increase_per100, color=ORANGE, s=22, marker="s", label=RULE_JA["serial"])
    for i in range(9, len(g), 9):
        ax.axvline(i - 0.5, color=GRAY, lw=0.6)
    ax.set_xticks([1 + 3 * i for i in range(9)])
    ax.set_xticklabels(["偏り弱", "基本", "偏り強"] * 3, fontsize=9)
    for i, lab in enumerate(["枠＝人数の1.0倍", "枠＝人数の1.1倍", "枠＝人数の1.3倍"]):
        ax.text(4 + 9 * i, -0.1, lab, transform=ax.get_xaxis_transform(), ha="center", va="top", fontsize=10)
    ax.set_ylim(0, None)
    ax.set_ylabel("増えた入れない人（100人あたり）")
    ax.set_title("27通りで、5つ→3つにして増えた入れない人\n（区切りの中の3つの点は人数100・300・1,000人）", fontsize=12)
    ax.legend(frameon=False)
    save(fig, "a1323_grid.png", SRC, y=-0.06)
    print(json.dumps(main_json, ensure_ascii=False, indent=1))
    print("sec", round(time.time() - t0, 1))


if __name__ == "__main__":
    main()
