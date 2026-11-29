"""A1380 仕事が来る時刻がばらばらなとき、今ある中でいちばん短い仕事から始めるのと、
少しあとに来る短い仕事を待ってから始めるのとで、平均の終わる時刻はどれだけ違うのか？

架空のA印刷所の受付（機械1台、1件ずつ、途中で止めない）。仕事の札には来る時刻と作業の時間が
前もって書いてある（予約の札）と置く。seed 1380
"""
import json, math, time
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from common import save, DATA, RES, BLUE, ORANGE, GRAY, INK, LIGHT, GREEN

T0 = time.time()
SEED = 1380
SRC = "出典：架空のA印刷所の仕事の札（作成者が置いた来る時刻・作業の時間からの乱数、seed 1380）"
DAY = 480.0          # 受け付ける時間（分）
MEAN_P = 20.0        # 作業の時間の平均（分）
WAITS = [0, 5, 10, 20, 40, 80]


def make_day(rng, rho, cv):
    lam = rho / MEAN_P
    n = rng.poisson(lam * DAY)
    r = np.sort(rng.uniform(0, DAY, n))
    s2 = math.log(1 + cv ** 2)
    p = rng.lognormal(math.log(MEAN_P) - s2 / 2, math.sqrt(s2), n)
    return r, p


def run(r, p, rule, w=0.0):
    """rule: 'arrival' 来た順 / 'shortest' 窓 w 分の中で短い順 / 'earliest_finish' 待つ時間を足して早く終わる順。終わる時刻の配列を返す"""
    n = len(r)
    done = [False] * n
    c = [0.0] * n
    t = 0.0
    rl, pl = r.tolist(), p.tolist()
    for _ in range(n):
        if rule == "arrival":
            j = min((k for k in range(n) if not done[k]), key=lambda k: rl[k])
        elif rule == "earliest_finish":
            # 待つ時間も足して、いちばん早く終わる仕事を選ぶ（待つ幅は決めない）
            j = min((k for k in range(n) if not done[k]), key=lambda k: (max(t, rl[k]) + pl[k], pl[k]))
        else:
            first = min(rl[k] for k in range(n) if not done[k])
            now = max(t, first)          # 何もなければ、次の仕事が来るまで空く
            lim = now + w
            j = min((k for k in range(n) if not done[k] and rl[k] <= lim), key=lambda k: (pl[k], rl[k]))
        st = max(t, rl[j])
        t = st + pl[j]
        c[j] = t
        done[j] = True
    return np.array(c)


def simulate(rho, cv, reps, rng, rules):
    out = {name: {"meanC": [], "meanF": [], "last": [], "maxF": [], "n": []} for name, _, _ in rules}
    for _ in range(reps):
        r, p = make_day(rng, rho, cv)
        if len(r) == 0:
            continue
        for name, rule, w in rules:
            c = run(r, p, rule, w)
            f = c - r
            o = out[name]
            o["meanC"].append(c.mean()); o["meanF"].append(f.mean())
            o["last"].append(c.max()); o["maxF"].append(f.max()); o["n"].append(len(r))
    return {k: {kk: np.array(vv) for kk, vv in v.items()} for k, v in out.items()}


rng = np.random.default_rng(SEED)
RULES = [("来た順", "arrival", 0)] + [(f"待つ幅{w}分", "shortest", w) for w in WAITS] + [("待ちを足して早く終わる順", "earliest_finish", 0)]

# ---- 基本：利用率0.8・ばらつき1.0（標準偏差÷平均）・4,000日
BASE_RHO, BASE_CV, BASE_REPS = 0.8, 1.0, 4000
base = simulate(BASE_RHO, BASE_CV, BASE_REPS, rng, RULES)
ref = base["待つ幅0分"]
rows = []
for name, rule, w in RULES:
    o = base[name]
    dC = o["meanC"] - ref["meanC"]
    rows.append({"rule": name, "wait_min": w if rule == "shortest" else None,
                 "mean_finish_min": round(o["meanC"].mean(), 3),
                 "mean_flow_min": round(o["meanF"].mean(), 3),
                 "diff_vs_now_min": round(dC.mean(), 3),
                 "diff_vs_now_pct_of_flow": round(100 * dC.mean() / ref["meanF"].mean(), 3),
                 "flow_diff_equals_finish_diff": bool(np.allclose(o["meanF"] - ref["meanF"], dC)),
                 "p_day_better_than_now": round(100 * np.mean(dC < -1e-9), 3),
                 "p_day_worse_than_now": round(100 * np.mean(dC > 1e-9), 3),
                 "mean_last_finish_min": round(o["last"].mean(), 3),
                 "mean_max_flow_min": round(o["maxF"].mean(), 3)})
by_wait = pd.DataFrame(rows)
by_wait.to_csv(RES / "by_wait.csv", index=False)

# ---- 例の1日（基本の置き方の最初の日を data に）
rng_ex = np.random.default_rng(SEED + 1)
r_ex, p_ex = make_day(rng_ex, BASE_RHO, BASE_CV)
ex = pd.DataFrame({"job": np.arange(1, len(r_ex) + 1), "arrive_min": r_ex.round(3), "work_min": p_ex.round(3)})
for name, rule, w in RULES:
    ex["finish_" + {"shortest": f"wait{w}", "arrival": "arrival", "earliest_finish": "earliest_finish"}[rule]] = run(r_ex, p_ex, rule, w).round(3)
ex.to_csv(DATA / "example_day.csv", index=False)

# 例の日の data（基本の置き方の最初の300日の札）
rng_d = np.random.default_rng(SEED + 2)
recs = []
for d in range(300):
    r, p = make_day(rng_d, BASE_RHO, BASE_CV)
    for i in range(len(r)):
        recs.append((d + 1, i + 1, round(r[i], 3), round(p[i], 3)))
pd.DataFrame(recs, columns=["day", "job", "arrive_min", "work_min"]).to_csv(DATA / "job_cards_300days.csv", index=False)

# ---- 確かめ：利用率3通り × ばらつき3通り × 待つ幅6通り（各1,000日）
grid_rows = []
for rho in [0.5, 0.8, 0.95]:
    for cv in [0.5, 1.0, 2.0]:
        g = simulate(rho, cv, 1000, rng, RULES)
        g0 = g["待つ幅0分"]
        for name, rule, w in RULES:
            o = g[name]
            dC = o["meanC"] - g0["meanC"]
            grid_rows.append({"utilization": rho, "work_time_cv": cv, "rule": name,
                              "wait_min": w if rule == "shortest" else None,
                              "mean_flow_min": round(o["meanF"].mean(), 3),
                              "diff_vs_now_min": round(dC.mean(), 3),
                              "diff_vs_now_pct_of_flow": round(100 * dC.mean() / g0["meanF"].mean(), 3),
                              "p_day_better_than_now": round(100 * np.mean(dC < -1e-9), 3)})
grid = pd.DataFrame(grid_rows)
grid.to_csv(RES / "grid.csv", index=False)

gw = grid[grid.wait_min.notna() & (grid.wait_min > 0)]
best = gw.loc[gw.groupby(["utilization", "work_time_cv"]).diff_vs_now_min.idxmin()]
arrival = grid[grid.rule == "来た順"]
earliest_finish = grid[grid.rule == "待ちを足して早く終わる順"]
best_vs_earliest_finish = best.merge(earliest_finish[["utilization", "work_time_cv", "diff_vs_now_pct_of_flow"]], on=["utilization", "work_time_cv"], suffixes=("_bestwait", "_earliest_finish"))
w5 = gw[gw.wait_min == 5]
summary = {
    "n_settings": int(len(grid) // len(RULES)),
    "best_wait_by_setting": best[["utilization", "work_time_cv", "wait_min", "diff_vs_now_min", "diff_vs_now_pct_of_flow"]].to_dict("records"),
    "best_gain_pct_range": [float(best.diff_vs_now_pct_of_flow.min()), float(best.diff_vs_now_pct_of_flow.max())],
    "settings_where_some_wait_beats_now": int((best.diff_vs_now_min < 0).sum()),
    "wait5_pct_range": [float(w5.diff_vs_now_pct_of_flow.min()), float(w5.diff_vs_now_pct_of_flow.max())],
    "wait80_pct_range": [float(gw[gw.wait_min == 80].diff_vs_now_pct_of_flow.min()), float(gw[gw.wait_min == 80].diff_vs_now_pct_of_flow.max())],
    "earliest_finish_pct_range": [float(earliest_finish.diff_vs_now_pct_of_flow.min()), float(earliest_finish.diff_vs_now_pct_of_flow.max())],
    "earliest_finish_vs_best_wait": best_vs_earliest_finish[["utilization", "work_time_cv", "diff_vs_now_pct_of_flow_bestwait", "diff_vs_now_pct_of_flow_earliest_finish"]].to_dict("records"),
    "arrival_pct_range": [float(arrival.diff_vs_now_pct_of_flow.min()), float(arrival.diff_vs_now_pct_of_flow.max())],
}

main = {"seed": SEED, "base": {"utilization": BASE_RHO, "work_time_cv": BASE_CV, "mean_work_min": MEAN_P,
                               "day_min": DAY, "days": BASE_REPS,
                               "mean_jobs_per_day": round(float(ref["n"].mean()), 3)},
        "example_day": {"jobs": int(len(ex)), "mean_finish_min": {c.replace("finish_", ""): round(float(ex[c].mean()), 1) for c in ex.columns if c.startswith("finish_")}},
        "by_wait": by_wait.to_dict("records"), "grid_summary": summary}
(RES / "a1380_main.json").write_text(json.dumps(main, ensure_ascii=False, indent=1, default=float), encoding="utf-8")

# ---- 図1：待つ幅ごとの平均の終わる時刻の差（基本）
fig, ax = plt.subplots(figsize=(7.4, 4.2))
sub = by_wait[by_wait.rule != "来た順"]
cols = [BLUE if v <= 0 else ORANGE for v in sub.diff_vs_now_min]
cols[-1] = GREEN
labs = [f"{int(w)}分" if w == w else "待ちを足して\n早く終わる順" for w in sub.wait_min]
ax.bar(labs, sub.diff_vs_now_min, color=cols)
for i, v in enumerate(sub.diff_vs_now_min):
    ax.text(i, v + (0.15 if v >= 0 else -0.15), f"{v:+.3f}", ha="center", va="bottom" if v >= 0 else "top", fontsize=9)
ax.axhline(0, color=INK, lw=0.8)
ax.set_xlabel("あとに来る短い仕事を待つ幅（右端は待つ幅を決めない並べ方）")
ax.set_ylabel("平均の終わる時刻の差（分、待つ幅0分との差）")
ax.set_title("短い仕事を待つ幅ごとの、平均の終わる時刻の差（利用率0.8・4,000日）")
lo = min(0, sub.diff_vs_now_min.min()); hi = sub.diff_vs_now_min.max()
ax.set_ylim(lo - 0.15 * (hi - lo) - 0.3, hi * 1.15 + 0.3)
save(fig, "a1380_by_wait.png", SRC, y=-0.07)

# ---- 図2：例の1日（来た順・待つ幅0分・待つ幅20分の並び）
fig, axes = plt.subplots(3, 1, figsize=(8.6, 5.4), sharex=True)
show = [("来た順", "finish_arrival"), ("待つ幅0分", "finish_wait0"), ("待つ幅20分", "finish_wait20")]
for ax, (lab, col) in zip(axes, show):
    for _, row in ex.iterrows():
        st = row[col] - row.work_min
        ax.barh(0, row.work_min, left=st, color=LIGHT if row.work_min > MEAN_P else BLUE, edgecolor="white", height=0.6)
    ax.scatter(ex.arrive_min, np.full(len(ex), 0.55), marker="v", color=GRAY, s=12)
    ax.set_yticks([]); ax.set_ylabel(lab, rotation=0, ha="right", va="center")
    ax.set_title(f"{lab}：仕事1件あたりの平均の終わる時刻 {ex[col].mean():.1f}分", fontsize=10, loc="left")
axes[-1].set_xlabel("受付が開いてからの時刻（分）　▼は仕事が来た時刻、濃い色は平均より短い仕事")
fig.suptitle("例の1日（利用率0.8）の並び", y=1.0)
save(fig, "a1380_example_day.png", SRC)

# ---- 図3：確かめ（待つ幅20分までの差と、待ちを足して早く終わる順、9通り）
fig, axes = plt.subplots(1, 3, figsize=(11, 3.8), sharey=True)
colors = {0.5: GREEN, 1.0: BLUE, 2.0: ORANGE}
for ax, rho in zip(axes, [0.5, 0.8, 0.95]):
    e = earliest_finish[earliest_finish.utilization == rho]
    for cv in [0.5, 1.0, 2.0]:
        s = gw[(gw.utilization == rho) & (gw.work_time_cv == cv) & (gw.wait_min <= 20)]
        ax.plot([0] + list(s.wait_min), [0] + list(s.diff_vs_now_pct_of_flow), marker="o", color=colors[cv], label=f"ばらつき{cv}")
        v = e[e.work_time_cv == cv].diff_vs_now_pct_of_flow.iloc[0]
        ax.scatter([27], [v], marker="*", s=110, color=colors[cv], zorder=3)
    ax.axhline(0, color=INK, lw=0.8)
    ax.set_title(f"利用率{rho}", fontsize=11)
    ax.set_xticks([0, 5, 10, 20, 27]); ax.set_xticklabels(["0", "5", "10", "20", "★"])
    ax.set_xlabel("待つ幅（分）")
axes[0].set_ylabel("待つ幅0分との差（%）")
axes[0].legend(fontsize=8)
fig.suptitle("置き方を変えた9通りでの差（平均の待ちと作業の時間に対する%、各1,000日）\n★は待つ幅を決めずに「待ちを足して早く終わる順」、ばらつきは作業の時間の標準偏差÷平均", y=1.06, fontsize=11)
fig.subplots_adjust(bottom=0.2)
save(fig, "a1380_grid.png", SRC, y=-0.03)

print(by_wait.to_string())
print(json.dumps(summary, ensure_ascii=False, indent=1, default=float))
print("sec", round(time.time() - T0, 1))
