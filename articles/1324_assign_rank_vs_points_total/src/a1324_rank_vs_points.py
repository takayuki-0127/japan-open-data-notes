"""1324 希望を順位で集めるか、講座ごとの行きたさの点数で集めるかで、割り当てたあとの本当の行きたさの合計はどれだけ違うのか（架空の社内研修の講座）"""
import json, time
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.optimize import linear_sum_assignment
from common import save, FIG, RES, DATA, BLUE, ORANGE, GRAY, INK, LIGHT, GREEN

SEED = 1324
SRC = "出典：架空の社内研修の講座の割り当て（作成者が置いた行きたさ・点の付け方からの乱数、seed 1324）"
J = 10
COURSES = [chr(ord("A") + j) for j in range(J)]
METHODS = ["rank", "points", "best", "random"]
METHOD_JA = {"rank": "①順位で集める", "points": "②点数で集める", "best": "③本当の行きたさで決める（上限・参考）", "random": "④でたらめに割り当て（参考）"}


def make_people(rng, n, skew, s_lo, s_hi):
    """本当の行きたさ（0〜10点）＝5＋気持ちの強さ×（講座の人気×偏り＋人ごとの好み）。0〜10に収める"""
    pop = np.linspace(1.0, -1.0, J)
    s = rng.uniform(s_lo, s_hi, n)
    v = 5 + s[:, None] * (skew * pop[None, :] + rng.standard_normal((n, J)))
    return np.clip(v, 0, 10), s


def report_points(rng, v, kuse):
    """書く点数：0〜10の整数。くせ＝人ごとに点を伸ばす・縮める倍率（中心5から）と、全体を上げ下げするずれ"""
    n = len(v)
    b = np.exp(rng.normal(0, kuse, n))
    c = rng.normal(0, 2 * kuse, n)
    return np.clip(np.round(5 + b[:, None] * (v - 5) + c[:, None]), 0, 10)


def assign(cost, seats):
    col_course = np.repeat(np.arange(J), seats)
    big = cost[:, col_course]
    r, c = linear_sum_assignment(big)
    out = np.empty(len(cost), int)
    out[r] = col_course[c]
    return out


def one(rng, n, ratio, skew, s_lo, s_hi, kuse):
    v, s = make_people(rng, n, skew, s_lo, s_hi)
    total = int(round(n * ratio))
    seats = np.full(J, total // J); seats[: total - seats.sum()] += 1
    # 順位（同じ点はでたらめに並べた本当の行きたさの順）
    order = np.argsort(-(v + rng.uniform(0, 1e-9, v.shape)), axis=1)
    rank = np.empty_like(order); rank[np.arange(n)[:, None], order] = np.arange(1, J + 1)[None, :]
    pts = report_points(rng, v, kuse)
    got = {"rank": assign(rank.astype(float), seats),
           "points": assign(-pts, seats),
           "best": assign(-v, seats)}
    rnd = np.repeat(np.arange(J), seats)
    got["random"] = rng.permutation(rnd)[:n]
    res = {}
    for m, g in got.items():
        tv = v[np.arange(n), g]
        res[m] = {"mean_v": tv.mean(), "first_pct": (rank[np.arange(n), g] == 1).mean() * 100,
                  "mean_rank": rank[np.arange(n), g].mean(), "tv": tv, "rk": rank[np.arange(n), g]}
    return v, s, pts, rank, seats, got, res


def main():
    t0 = time.time()
    rng = np.random.default_rng(SEED)
    N, RATIO, SKEW, SLO, SHI, KUSE, REPS = 300, 1.1, 1.0, 0.5, 2.5, 0.0, 200
    rows = []
    worse_cnt, better_cnt = [], []
    by_s = []
    ex = None
    for rep in range(REPS):
        v, s, pts, rank, seats, got, res = one(rng, N, RATIO, SKEW, SLO, SHI, KUSE)
        row = {"rep": rep}
        for m in METHODS:
            row[f"{m}_mean_v"] = res[m]["mean_v"]; row[f"{m}_total_v"] = res[m]["mean_v"] * N
            row[f"{m}_first_pct"] = res[m]["first_pct"]; row[f"{m}_mean_rank"] = res[m]["mean_rank"]
        d = res["rank"]["tv"] - res["points"]["tv"]
        row["people_lower_in_rank"] = int((d < -1e-12).sum()); row["people_higher_in_rank"] = int((d > 1e-12).sum())
        rows.append(row)
        # 気持ちの強さで3つに分けて、①と②の差（1人あたり）
        q = np.quantile(s, [1 / 3, 2 / 3])
        grp = np.digitize(s, q)
        for gi in range(3):
            msk = grp == gi
            by_s.append({"rep": rep, "group": gi, "rank_mean_v": res["rank"]["tv"][msk].mean(), "points_mean_v": res["points"]["tv"][msk].mean(),
                         "rank_first_pct": (res["rank"]["rk"][msk] == 1).mean() * 100, "points_first_pct": (res["points"]["rk"][msk] == 1).mean() * 100})
        if rep == 0:
            ex = (v, s, pts, rank, got)
    df = pd.DataFrame(rows)
    df.round(4).to_csv(RES / "base_runs.csv", index=False)
    bs = pd.DataFrame(by_s).groupby("group").mean().drop(columns="rep").reset_index()
    bs["group_ja"] = ["弱い3分の1", "中ほど3分の1", "強い3分の1"]
    bs = bs.round(3)
    bs.to_csv(RES / "base_by_strength.csv", index=False)

    def m(c): return round(float(df[c].mean()), 3)
    gain = df["best_mean_v"] - df["random_mean_v"]
    base = {m_: {"method_ja": METHOD_JA[m_], "mean_v_per_person": m(f"{m_}_mean_v"), "total_v": round(float(df[f"{m_}_total_v"].mean()), 1),
                 "first_pct": m(f"{m_}_first_pct"), "mean_rank": m(f"{m_}_mean_rank")} for m_ in METHODS}
    diff_total = df["points_total_v"] - df["rank_total_v"]
    base_cmp = {
        "points_minus_rank_total": round(float(diff_total.mean()), 1),
        "points_minus_rank_total_p5": round(float(np.percentile(diff_total, 5)), 1),
        "points_minus_rank_total_p95": round(float(np.percentile(diff_total, 95)), 1),
        "points_minus_rank_per_person": round(float((df["points_mean_v"] - df["rank_mean_v"]).mean()), 3),
        "reps_points_higher_pct": round(float((diff_total > 0).mean() * 100), 2),
        "rank_share_of_gain_pct": round(float(((df["rank_mean_v"] - df["random_mean_v"]) / gain).mean() * 100), 2),
        "points_share_of_gain_pct": round(float(((df["points_mean_v"] - df["random_mean_v"]) / gain).mean() * 100), 2),
        "rank_below_best_pct": round(float(((df["best_mean_v"] - df["rank_mean_v"]) / df["best_mean_v"]).mean() * 100), 2),
        "points_below_best_pct": round(float(((df["best_mean_v"] - df["points_mean_v"]) / df["best_mean_v"]).mean() * 100), 2),
        "people_lower_in_rank_mean": round(float(df["people_lower_in_rank"].mean()), 2),
        "people_higher_in_rank_mean": round(float(df["people_higher_in_rank"].mean()), 2),
        "first_pct_rank_minus_points_pt": round(float((df["rank_first_pct"] - df["points_first_pct"]).mean()), 3),
    }

    # 1回目の例
    v, s, pts, rank, got = ex
    pd.DataFrame({"person": np.arange(N), "strength": np.round(s, 3),
                  **{f"true_{c}": np.round(v[:, j], 2) for j, c in enumerate(COURSES)},
                  **{f"points_{c}": pts[:, j].astype(int) for j, c in enumerate(COURSES)},
                  "course_rank_method": [COURSES[c] for c in got["rank"]], "course_points_method": [COURSES[c] for c in got["points"]]}
                 ).to_csv(DATA / "rep1_people.csv", index=False)

    # 確かめ：くせ×気持ちの強さのばらつき×人気の偏り
    grid = []
    for kuse in (0.0, 0.3, 0.6):
        for (slo, shi, sname) in ((1.5, 1.5, "same"), (0.5, 2.5, "base"), (0.2, 4.0, "wide")):
            for skew in (0.5, 1.0, 2.0):
                acc = {m_: [] for m_ in METHODS}
                fp = {m_: [] for m_ in METHODS}
                for _ in range(30):
                    *_, res = one(rng, N, RATIO, skew, slo, shi, kuse)
                    for m_ in METHODS:
                        acc[m_].append(res[m_]["mean_v"]); fp[m_].append(res[m_]["first_pct"])
                a = {m_: np.array(acc[m_]) for m_ in METHODS}
                g_ = a["best"] - a["random"]
                grid.append({"kuse": kuse, "strength": sname, "strength_lo": slo, "strength_hi": shi, "skew": skew, "reps": 30,
                             **{f"{m_}_mean_v": round(float(a[m_].mean()), 3) for m_ in METHODS},
                             "points_minus_rank_total": round(float((a["points"] - a["rank"]).mean() * N), 1),
                             "rank_share_of_gain_pct": round(float(((a["rank"] - a["random"]) / g_).mean() * 100), 2),
                             "points_share_of_gain_pct": round(float(((a["points"] - a["random"]) / g_).mean() * 100), 2),
                             "rank_first_pct": round(float(np.mean(fp["rank"])), 2), "points_first_pct": round(float(np.mean(fp["points"])), 2)})
    g = pd.DataFrame(grid)
    g.to_csv(RES / "grid.csv", index=False)
    gsum = {
        "points_minus_rank_total_range": [float(g.points_minus_rank_total.min()), float(g.points_minus_rank_total.max())],
        "rank_share_range": [float(g.rank_share_of_gain_pct.min()), float(g.rank_share_of_gain_pct.max())],
        "points_share_range": [float(g.points_share_of_gain_pct.min()), float(g.points_share_of_gain_pct.max())],
        "n_points_higher": int((g.points_minus_rank_total > 0).sum()), "n_total": int(len(g)),
        "by_kuse_points_minus_rank_total": {str(k): [float(g[g.kuse == k].points_minus_rank_total.min()), float(g[g.kuse == k].points_minus_rank_total.max())] for k in (0.0, 0.3, 0.6)},
        "by_strength_points_minus_rank_total": {s_: [float(g[g.strength == s_].points_minus_rank_total.min()), float(g[g.strength == s_].points_minus_rank_total.max())] for s_ in ("same", "base", "wide")},
        "by_kuse_points_share": {str(k): [float(g[g.kuse == k].points_share_of_gain_pct.min()), float(g[g.kuse == k].points_share_of_gain_pct.max())] for k in (0.0, 0.3, 0.6)},
    }

    main_json = {"setting": {"people": N, "courses": J, "seats_total": 330, "skew": SKEW, "strength_range": [SLO, SHI], "kuse": KUSE, "reps": REPS},
                 "base": base, "base_compare": base_cmp, "grid_summary": gsum}
    (RES / "a1324_main.json").write_text(json.dumps(main_json, ensure_ascii=False, indent=1), encoding="utf-8")

    # 図1：本当の行きたさ（1人あたり）
    fig, ax = plt.subplots(figsize=(7.4, 4.2))
    vals = [base[m_]["mean_v_per_person"] for m_ in METHODS]
    cols = [BLUE, ORANGE, GREEN, GRAY]
    ax.barh(range(4)[::-1], vals, color=cols)
    for i, v_ in zip(range(4)[::-1], vals):
        ax.text(v_ + 0.08, i, f"{v_:.3f}点", va="center", fontsize=10)
    ax.set_yticks(range(4)[::-1]); ax.set_yticklabels([METHOD_JA[m_] for m_ in METHODS])
    ax.set_xlim(0, 10); ax.set_xlabel("割り当てた講座の本当の行きたさ（1人あたり、0〜10点、200回の平均）")
    ax.set_title("4つの割り当て方での本当の行きたさ（300人・枠330）")
    save(fig, "a1324_methods.png", SRC)

    # 図2：気持ちの強さ別
    fig, ax = plt.subplots(figsize=(7.2, 4.2))
    x = np.arange(3); w = 0.36
    ax.bar(x - w / 2, bs.rank_mean_v, w, color=BLUE, label=METHOD_JA["rank"])
    ax.bar(x + w / 2, bs.points_mean_v, w, color=ORANGE, label=METHOD_JA["points"])
    for xi, a_, b_ in zip(x, bs.rank_mean_v, bs.points_mean_v):
        ax.text(xi - w / 2, a_ + 0.12, f"{a_:.2f}", ha="center", fontsize=9)
        ax.text(xi + w / 2, b_ + 0.12, f"{b_:.2f}", ha="center", fontsize=9)
    ax.set_xticks(x); ax.set_xticklabels(["気持ちの強さが\n弱い3分の1", "中ほど3分の1", "強い3分の1"])
    ax.set_ylim(0, 10); ax.set_ylabel("本当の行きたさ（1人あたり、0〜10点）")
    ax.set_title("気持ちの強さで分けた、本当の行きたさ")
    ax.legend(frameon=False, loc="upper left")
    save(fig, "a1324_by_strength.png", SRC)

    # 図3：確かめ（②−①の合計の差）
    fig, ax = plt.subplots(figsize=(7.8, 4.4))
    xs = np.arange(len(g))
    colmap = {"same": GRAY, "base": BLUE, "wide": ORANGE}
    for s_ in ("same", "base", "wide"):
        sub = g[g.strength == s_]
        ax.scatter(sub.index, sub.points_minus_rank_total, color=colmap[s_], s=26,
                   label={"same": "気持ちの強さ：全員同じ", "base": "基本（0.5〜2.5）", "wide": "広い（0.2〜4.0）"}[s_])
    ax.axhline(0, color=INK, lw=0.8)
    for i in (9, 18):
        ax.axvline(i - 0.5, color=GRAY, lw=0.6)
    ax.set_xticks([4, 13, 22]); ax.set_xticklabels(["点の付け方のくせ：なし", "くせ：中", "くせ：大"])
    ax.set_ylabel("②点数 − ①順位（本当の行きたさの合計、点）")
    ax.set_title("27通りで、②と①の本当の行きたさの合計の差（300人）\n（同じ色の3点は左から人気の偏り弱・基本・強）", fontsize=12)
    ax.legend(frameon=False, fontsize=9, loc="upper right")
    save(fig, "a1324_grid.png", SRC)
    print(json.dumps(main_json, ensure_ascii=False, indent=1))
    print(bs)
    print("sec", round(time.time() - t0, 1))


if __name__ == "__main__":
    main()
