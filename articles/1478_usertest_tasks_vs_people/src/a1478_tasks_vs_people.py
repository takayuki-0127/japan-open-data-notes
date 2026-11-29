"""1478 同じテストの時間で、1人に課題を8つ頼んで5人に使ってもらうのと、4つずつ頼んで10人に使ってもらうのとでは、見つかる問題の数はどれだけ違うのか？（架空のデータ）

作成者が置いた架空の会員サイトの画面。課題は A〜H の8つ（会員登録・住所の変更・予約・取り消し など）。
  - 課題についてくる問題：課題ごとに4つ（計32）。その課題をやった人だけが出会う。1人が出会う確率の元の値 p0 は
    0〜1の山の形の乱数（基本は平均0.25）。1人ずつの出会いやすさの揺れ τ=0.5（その人の乱数 u を p0 の対数オッズに足す）
  - 人についてくる問題：G 個（基本8。画面の共通の言葉・メニューの分かりにくさ など）。参加する人ごとに、その問題に
    「引っかかりやすい人」かどうかが確率 s（基本は0.175〜0.325の一様な乱数、平均0.25）で決まり、引っかかりやすい人は
    どの課題をやっても1つの課題ごとに確率 r=0.5 で出会う。引っかかりにくい人は出会わない
組み方（どれも「人×課題」が40回分）：
  ① 5人×8課題（A〜H を全員）
  ② 10人×4課題（全員が同じ A〜D）
  ③ 10人×4課題（1〜5人目が A〜D、6〜10人目が E〜H。どの課題も5人）
数えるもの：1回のテストで1人でも出会った問題の数（課題についてくる問題・人についてくる問題）
式：人についてくる問題が見つかる確率は、揺れを平均した s で 1−(1−s×(1−(1−r)^課題の数))^人数（式どおり）
確かめ：G（0・8・24）× s の平均（0.1・0.25・0.4）× 課題の問題の p0 の平均（0.1・0.25・0.4）の27通り（各1,000回）。seed 1478
"""
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from common import RES, DATA, save, BLUE, ORANGE, GRAY, INK, LIGHT, GREEN

SEED = 1478
SRC = "出典：架空の会員サイトの画面の問題（作成者が置いた出会う確率・引っかかりやすい人の割合からの乱数、seed 1478）"
TASKS = list("ABCDEFGH")
PER_TASK = 4
TAU, R_MEET = 0.5, 0.5
REPS, GRID_REPS = 4000, 1000
PSHAPE = {0.1: (1.0, 9.0), 0.25: (1.0, 3.0), 0.4: (1.6, 2.4)}
DESIGNS = {"D1": "① 5人×8課題", "D2": "② 10人×同じ4課題", "D3": "③ 10人×4課題（8課題を半分ずつ）"}


def r(v, d=4):
    return round(float(v), d) + 0.0


def expit(x):
    return 1 / (1 + np.exp(-x))


def assignment(design):
    """人×課題の行列（True＝その人がその課題をやる）"""
    if design == "D1":
        return np.ones((5, 8), bool)
    a = np.zeros((10, 8), bool)
    if design == "D2":
        a[:, :4] = True
    else:
        a[:5, :4] = True
        a[5:, 4:] = True
    return a


def one_rep(rng, g, s_mean, pmean, keep=False):
    a_, b_ = PSHAPE[pmean]
    p0 = np.clip(rng.beta(a_, b_, (8, PER_TASK)), 0.002, 0.98)
    lo = np.log(p0 / (1 - p0))
    s = rng.uniform(max(s_mean - 0.075, 0.0), s_mean + 0.075, g)
    out = {}
    for d in DESIGNS:
        asg = assignment(d)
        npeople = asg.shape[0]
        u = TAU * rng.standard_normal(npeople)
        # 課題についてくる問題：課題 t をやった人ごとに出会うか
        pr = expit(lo[None, :, :] + u[:, None, None])  # 人×課題×問題
        met = (rng.random(pr.shape) < pr) & asg[:, :, None]
        task_found = met.any(0)  # 課題×問題
        # 人についてくる問題
        sus = rng.random((npeople, g)) < s[None, :]
        ntask = asg.sum(1)
        meet_any = rng.random((npeople, g)) < (1 - (1 - R_MEET) ** ntask)[:, None]
        person_found = (sus & meet_any).any(0)
        out[d] = dict(task=int(task_found.sum()), person=int(person_found.sum()),
                      per_task=task_found.sum(1), task_found=task_found, person_found=person_found)
    if keep:
        out["p0"] = p0
        out["s"] = s
    return out


def main():
    rng = np.random.default_rng(SEED)
    res = {"seed": SEED, "tasks": 8, "task_problems": 8 * PER_TASK, "tau": TAU, "r_meet_per_task": R_MEET,
           "base": dict(person_problems=8, s_mean=0.25, s_low=0.175, s_high=0.325, p0_mean=0.25), "designs": DESIGNS}

    # 基本
    rows, per_task = [], {d: [] for d in DESIGNS}
    keep = None
    for i in range(REPS):
        o = one_rep(rng, 8, 0.25, 0.25, keep=(i == 0))
        if i == 0:
            keep = o
        rows.append({f"{d}_{k}": o[d][k] for d in DESIGNS for k in ["task", "person"]})
        for d in DESIGNS:
            per_task[d].append(o[d]["per_task"])
    df = pd.DataFrame(rows)
    for d in DESIGNS:
        df[f"{d}_total"] = df[f"{d}_task"] + df[f"{d}_person"]
    srows = []
    for d, lab in DESIGNS.items():
        srows.append(dict(design=d, label=lab, task_found_mean=r(df[f"{d}_task"].mean(), 2),
                          person_found_mean=r(df[f"{d}_person"].mean(), 2), total_mean=r(df[f"{d}_total"].mean(), 2),
                          total_p10=r(np.percentile(df[f"{d}_total"], 10), 1),
                          total_p90=r(np.percentile(df[f"{d}_total"], 90), 1)))
    summ = pd.DataFrame(srows)
    summ.to_csv(RES / "by_design_base.csv", index=False)
    res["by_design_base"] = srows
    res["base_compare"] = dict(
        d2_more_than_d1_pct=r(100 * np.mean(df.D2_total > df.D1_total), 2),
        d3_more_than_d1_pct=r(100 * np.mean(df.D3_total > df.D1_total), 2),
        d3_minus_d1_task=r(df.D3_task.mean() - df.D1_task.mean(), 2),
        d3_minus_d1_person=r(df.D3_person.mean() - df.D1_person.mean(), 2),
        d1_minus_d2_total=r(df.D1_total.mean() - df.D2_total.mean(), 2),
        d3_minus_d1_total=r(df.D3_total.mean() - df.D1_total.mean(), 2))
    # 式どおり：人についてくる問題が見つかる確率（s=0.25）
    def pf(s, nt, npl):
        return 1 - (1 - s * (1 - (1 - R_MEET) ** nt)) ** npl
    res["formula_person_problem_found_pct"] = dict(
        s025_5people_8tasks=r(100 * pf(0.25, 8, 5), 2), s025_10people_4tasks=r(100 * pf(0.25, 4, 10), 2),
        s01_5people_8tasks=r(100 * pf(0.1, 8, 5), 2), s01_10people_4tasks=r(100 * pf(0.1, 4, 10), 2))
    res["person_found_rate_sim_pct"] = dict(D1=r(100 * df.D1_person.mean() / 8, 2), D2=r(100 * df.D2_person.mean() / 8, 2),
                                            D3=r(100 * df.D3_person.mean() / 8, 2))
    ptask = pd.DataFrame({DESIGNS[d]: np.mean(per_task[d], 0).round(3) for d in DESIGNS})
    ptask.insert(0, "task", TASKS)
    res["d2_minus_d1_per_task_A_to_D_mean"] = r(np.mean(np.mean(per_task["D2"], 0)[:4] - np.mean(per_task["D1"], 0)[:4]), 2)
    res["person_found_sim_vs_formula_max_abs_diff_pt"] = r(max(
        abs(res["person_found_rate_sim_pct"]["D1"] - res["formula_person_problem_found_pct"]["s025_5people_8tasks"]),
        abs(res["person_found_rate_sim_pct"]["D2"] - res["formula_person_problem_found_pct"]["s025_10people_4tasks"]),
        abs(res["person_found_rate_sim_pct"]["D3"] - res["formula_person_problem_found_pct"]["s025_10people_4tasks"])), 2)
    ptask.to_csv(RES / "per_task_base.csv", index=False)
    res["per_task_base"] = ptask.to_dict(orient="records")

    # データ：1回目のテストの問題ごとの見つかり方
    recs = []
    for t in range(8):
        for j in range(PER_TASK):
            recs.append(dict(problem=f"{TASKS[t]}{j+1}", kind="課題についてくる", p0=round(float(keep["p0"][t, j]), 4),
                             **{f"found_{d}": int(keep[d]["task_found"][t, j]) for d in DESIGNS}))
    for j in range(8):
        recs.append(dict(problem=f"共通{j+1}", kind="人についてくる", p0=round(float(keep["s"][j]), 4),
                         **{f"found_{d}": int(keep[d]["person_found"][j]) for d in DESIGNS}))
    pd.DataFrame(recs).rename(columns={"p0": "p0_or_s"}).to_csv(DATA / "problems_test1.csv", index=False)
    df.head(500).to_csv(DATA / "found_counts_first500.csv", index_label="test_id")

    # 27通り
    grows = []
    for g in [0, 8, 24]:
        for sm in [0.1, 0.25, 0.4]:
            for pm in [0.1, 0.25, 0.4]:
                acc = {d: [] for d in DESIGNS}
                for _ in range(GRID_REPS):
                    o = one_rep(rng, g, sm, pm)
                    for d in DESIGNS:
                        acc[d].append(o[d]["task"] + o[d]["person"])
                m = {d: np.mean(acc[d]) for d in DESIGNS}
                grows.append(dict(person_problems=g, s_mean=sm, p0_mean=pm, D1_total=r(m["D1"], 2), D2_total=r(m["D2"], 2),
                                  D3_total=r(m["D3"], 2), D1_minus_D2=r(m["D1"] - m["D2"], 2),
                                  D3_minus_D1=r(m["D3"] - m["D1"], 2)))
    grid = pd.DataFrame(grows)
    grid.to_csv(RES / "grid27.csv", index=False)
    d2w = grid[grid.D2_total > grid.D1_total]
    res["grid27"] = dict(n_d2_beats_d1=int(len(d2w)),
                         d2_beats_d1_cases=[dict(person_problems=int(a), s_mean=b, p0_mean=c)
                                            for a, b, c in zip(d2w.person_problems, d2w.s_mean, d2w.p0_mean)],
                         d1_minus_d2_min=r(grid.D1_minus_D2.min(), 2), d1_minus_d2_max=r(grid.D1_minus_D2.max(), 2),
                         d3_minus_d1_min=r(grid.D3_minus_D1.min(), 2), d3_minus_d1_max=r(grid.D3_minus_D1.max(), 2),
                         g0_d3_minus_d1_min=r(grid[grid.person_problems == 0].D3_minus_D1.min(), 2),
                         g0_d3_minus_d1_max=r(grid[grid.person_problems == 0].D3_minus_D1.max(), 2))

    with open(RES / "a1478_main.json", "w", encoding="utf-8") as f:
        json.dump(res, f, ensure_ascii=False, indent=1)

    # 図1：組み方ごとの内訳
    fig, ax = plt.subplots(figsize=(7.2, 3.8))
    y = np.arange(3)
    ax.barh(y, summ.task_found_mean, color=BLUE, label="課題についてくる問題（32個のうち）")
    ax.barh(y, summ.person_found_mean, left=summ.task_found_mean, color=ORANGE, label="人についてくる問題（8個のうち）")
    for i, row in summ.iterrows():
        ax.text(row.total_mean + 0.4, i, f"計 {row.total_mean:.2f}", va="center", fontsize=9)
    ax.set_yticks(y); ax.set_yticklabels(summ.label); ax.invert_yaxis()
    ax.set_xlim(0, 40); ax.set_xlabel("1回のテストで見つかった問題の数（4,000回の平均）")
    ax.set_title("同じ40回分の「人×課題」で見つかる問題の数（基本の置き方）")
    ax.legend(frameon=False, fontsize=8.5, loc="upper center", bbox_to_anchor=(0.45, -0.2), ncol=2)
    save(fig, "a1478_designs.png", SRC, y=-0.2)

    # 図2：課題ごと
    fig, ax = plt.subplots(figsize=(7.4, 3.6))
    x = np.arange(8); w = 0.27
    for j, (d, c) in enumerate(zip(DESIGNS, [BLUE, ORANGE, GREEN])):
        ax.bar(x + (j - 1) * w, ptask[DESIGNS[d]], width=w, color=c, label=DESIGNS[d])
    ax.set_xticks(x); ax.set_xticklabels([f"課題{t}" for t in TASKS])
    ax.set_ylim(0, 4); ax.set_ylabel("見つかった問題の数（4つのうち）")
    ax.set_title("課題ごとの、課題についてくる問題の見つかった数（4,000回の平均）")
    ax.legend(frameon=False, fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.12), ncol=3)
    save(fig, "a1478_per_task.png", SRC, y=-0.2)

    # 図3：27通り ①−②
    fig, ax = plt.subplots(figsize=(7.6, 4.0))
    labs, vals = [], []
    for g in [0, 8, 24]:
        for sm in [0.1, 0.25, 0.4]:
            for pm in [0.1, 0.25, 0.4]:
                row = grid[(grid.person_problems == g) & (grid.s_mean == sm) & (grid.p0_mean == pm)].iloc[0]
                vals.append(row.D1_minus_D2)
    vals = np.array(vals)
    x = np.arange(27)
    ax.bar(x, vals, color=[BLUE if v >= 0 else ORANGE for v in vals])
    ax.axhline(0, color=INK, lw=0.8)
    for k, g in enumerate([0, 8, 24]):
        ax.axvline(k * 9 - 0.5, color=GRAY, lw=0.6, ls=":") if k else None
        ax.text(k * 9 + 4, vals.max() * 1.08, f"人についてくる問題 {g}個", ha="center", fontsize=9)
    ax.set_xticks(x)
    ax.set_xticklabels([f"{sm}\n{pm}" for g in [0, 8, 24] for sm in [0.1, 0.25, 0.4] for pm in [0.1, 0.25, 0.4]], fontsize=6)
    ax.set_xlabel("上段：引っかかりやすい人の割合の平均 s、下段：課題の問題の出会う確率の平均", fontsize=9)
    ax.set_ylabel("①−② の見つかった数")
    ax.set_ylim(min(vals.min() * 1.2, -1), vals.max() * 1.2)
    ax.set_title("①5人×8課題 と ②10人×同じ4課題 の差（27通り、各1,000回）")
    save(fig, "a1478_grid.png", SRC, y=-0.04)


if __name__ == "__main__":
    main()
