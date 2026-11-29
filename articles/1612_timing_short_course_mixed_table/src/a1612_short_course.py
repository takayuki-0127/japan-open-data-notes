"""1612 コースの長さを0.5%短く測っていた記録会のタイムを、正しい長さの記録会のタイムと1つの表に並べると、上位20人はどれだけ入れかわるか？

企画68の共通の場：架空の地域の大人の記録会、参加者200人（番号だけ）。
1,000mの本当のタイム 平均240秒・標準偏差25秒（190〜330秒に収める）、5kmは1,000mの5.4倍に1人ずつ±2%の振れ、
その日の調子の振れ 標準偏差1.5%。一斉に出て、合図からスタートの線を越えるまで列の前から後ろへ0〜90秒。
この場面で足したもの：200人をくじで100人ずつ2つの記録会（X：正しい5km、Y：本当は0.5%短い）に分ける。
記録は線を越えてからのタイム（機械の時計）。1kmあたりの速さはコースの長さで変わらないと置く。
正しい答え：その日の5kmを正しい長さで走ったときのタイム。
"""
import json
import time
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from common import save, DATA, RES, BLUE, ORANGE, GRAY, INK, LIGHT

T0 = time.time()
SEED = 1612
N = 200
SRC = "出典：架空の地域の2つの記録会の5km（作成者が置いた速さとコースの短さからの乱数、seed 1612）"


def make(rng, n_rep):
    t1 = np.clip(rng.normal(240, 25, (n_rep, N)), 190, 330)
    t5 = 5.4 * t1 * (1 + rng.uniform(-0.02, 0.02, (n_rep, N)))
    day = t5 * (1 + rng.normal(0, 0.015, (n_rep, N)))
    pos = np.argsort(rng.random((n_rep, N)), axis=1)
    delay = 90 * pos / (N - 1)
    return t1, t5, day, delay


def ranks(a):
    return np.argsort(np.argsort(a, axis=1), axis=1) + 1


def run(rng, n_rep, short, n_y, basis="net", keep=False):
    t1, t5, day, delay = make(rng, n_rep)
    # くじで n_y 人を Y に
    y = np.zeros((n_rep, N), bool)
    pick = np.argsort(rng.random((n_rep, N)), axis=1)[:, :n_y]
    np.put_along_axis(y, pick, True, axis=1)
    base = delay if basis == "gun" else 0.0
    true_t = base + day
    rec = base + day * np.where(y, 1 - short, 1.0)
    tr, rr = ranks(true_t), ranks(rec)
    out = dict(n_rep=n_rep, short_pct=short * 100, n_y=n_y, basis=basis)
    for k in [3, 10, 20, 50]:
        swapped = ((rr <= k) & (tr > k)).sum(1)
        out[f"top{k}_mean_swapped"] = round(float(swapped.mean()), 4)
        out[f"top{k}_p_any_swap_pct"] = round(float((swapped > 0).mean() * 100), 2)
    out["top20_y_true_mean"] = round(float(((tr <= 20) & y).sum(1).mean()), 4)
    out["top20_y_rec_mean"] = round(float(((rr <= 20) & y).sum(1).mean()), 4)
    out["top20_max_swapped"] = int(((rr <= 20) & (tr > 20)).sum(1).max())
    out["winner_changed_pct"] = round(float((np.argmin(rec, 1) != np.argmin(true_t, 1)).mean() * 100), 2)
    out["y_mean_time_cut_sec"] = round(float((true_t - rec)[y].mean()), 3)
    out["y_mean_rank_gain_all"] = round(float((tr - rr)[y].mean()), 3)
    # 同じ記録会の中の順位は動かないか（作りどおり0）
    chg = 0
    for grp in [y, ~y]:
        a = np.where(grp, true_t, np.inf)
        b = np.where(grp, rec, np.inf)
        chg += int((ranks(a)[grp] != ranks(b)[grp]).sum())
    out["within_event_rank_changes"] = chg
    if keep:
        return out, dict(t1=t1, t5=t5, day=day, delay=delay, y=y, true_t=true_t, rec=rec, tr=tr, rr=rr)
    return out


rng = np.random.default_rng(SEED)
base, arr = run(rng, 20000, 0.005, 100, "net", keep=True)

sw = ((arr["rr"] <= 20) & (arr["tr"] > 20)).sum(1)
dist = pd.Series(sw).value_counts().sort_index()
dist_df = pd.DataFrame(dict(top20_swapped=dist.index, n_rep=dist.values,
                            pct=(dist.values / len(sw) * 100).round(2)))
dist_df.to_csv(RES / "top20_swap_distribution.csv", index=False)

# 最初の1回（data）
first = pd.DataFrame(dict(
    runner_no=np.arange(1, N + 1),
    event=np.where(arr["y"][0], "Y", "X"),
    true_1000m_sec=arr["t1"][0].round(3),
    true_5km_sec=arr["t5"][0].round(3),
    day_5km_correct_sec=arr["day"][0].round(3),
    recorded_net_sec=arr["rec"][0].round(3),
    correct_rank=arr["tr"][0],
    table_rank=arr["rr"][0],
))
first.to_csv(DATA / "first_table.csv", index=False)
f0 = first
in_tab = f0[f0.table_rank <= 20]
in_true = f0[f0.correct_rank <= 20]
first_info = dict(
    top20_swapped=int((in_tab.correct_rank > 20).sum()),
    entered=[dict(runner_no=int(r.runner_no), event=r.event, correct_rank=int(r.correct_rank),
                  table_rank=int(r.table_rank)) for r in in_tab[in_tab.correct_rank > 20].itertuples()],
    dropped=[dict(runner_no=int(r.runner_no), event=r.event, correct_rank=int(r.correct_rank),
                  table_rank=int(r.table_rank)) for r in in_true[in_true.table_rank > 20].itertuples()],
    top20_y_true=int((in_true.event == "Y").sum()),
    top20_y_table=int((in_tab.event == "Y").sum()),
    time_20th_sec=round(float(np.sort(arr["true_t"][0])[19]), 3),
    gap_20_21_sec=round(float(np.sort(arr["true_t"][0])[20] - np.sort(arr["true_t"][0])[19]), 3),
)

# 上位20位の境のタイムの近さ：20位の前後で、Y の縮み（約0.5%）の幅に入る人数
t_sorted = np.sort(arr["true_t"], axis=1)
cut20 = t_sorted[:, 19]
cut_cut = 0.005 * cut20
near = ((arr["true_t"] > cut20[:, None]) & (arr["true_t"] <= (cut20 + cut_cut)[:, None])).sum(1)
near_info = dict(mean_20th_time_sec=round(float(cut20.mean()), 2),
                 mean_half_pct_of_20th_sec=round(float(cut_cut.mean()), 3),
                 mean_runners_within_that_behind_20th=round(float(near.mean()), 3))

rows = []
for basis in ["net", "gun"]:
    for n_y in [50, 100, 150]:
        for s in [0.001, 0.0025, 0.005, 0.01, 0.02]:
            rows.append(run(rng, 4000, s, n_y, basis))
rob = pd.DataFrame(rows)
rob.to_csv(RES / "robust.csv", index=False)

main = dict(
    setting=dict(n_runners=N, n_x=100, n_y=100, short_pct=0.5, basis="線を越えてからのタイム（net）",
                 n_rep=20000, seed=SEED),
    base=base,
    first_table=first_info,
    near_cutoff=near_info,
    robust_top20_mean_swapped_range=[float(rob.top20_mean_swapped.min()), float(rob.top20_mean_swapped.max())],
    robust_within_event_rank_changes_net=int(rob[rob.basis == "net"].within_event_rank_changes.sum()),
    robust_within_event_rank_changes_gun=int(rob[rob.basis == "gun"].within_event_rank_changes.sum()),
    gun_05_100_within_event_moved_per_rep=round(float(rob[(rob.basis == "gun") & (rob.n_y == 100) & (rob.short_pct.round(3) == 0.5)]
                                                      .eval("within_event_rank_changes / n_rep").iloc[0]), 3),
)
with open(RES / "a1612_main.json", "w", encoding="utf-8") as f:
    json.dump(main, f, ensure_ascii=False, indent=1)

# 図1：コースの短さごとの、上位20人の入れかわり
fig, ax = plt.subplots(figsize=(7.2, 4.2))
sub = rob[rob.basis == "net"]
ss = [0.1, 0.25, 0.5, 1, 2]
w = 0.26
for k, (ny, c) in enumerate(zip([50, 100, 150], [LIGHT, BLUE, INK])):
    v = [sub[(sub.short_pct.round(3) == s) & (sub.n_y == ny)].top20_mean_swapped.iloc[0] for s in ss]
    xs = np.arange(len(ss)) + (k - 1) * w
    ax.bar(xs, v, w, color=c, label=f"短いコースの記録会 {ny}人・正しいコース {N - ny}人")
    for x, yv in zip(xs, v):
        ax.text(x, yv + 0.03, f"{yv:g}", ha="center", va="bottom", fontsize=6.5, rotation=90)
ax.set_xticks(np.arange(len(ss)))
ax.set_xticklabels([f"{s}%" for s in ss])
ax.set_xlabel("コースの長さを短く測っていた割合")
ax.set_ylabel("上位20人のうち入れかわった人数（平均）")
ax.set_ylim(0, 1.8)
ax.set_title("1つの表の上位20人に、本当は21位以下の人が入った人数")
ax.legend(fontsize=8.5, frameon=False, loc="upper left")
save(fig, "a1612_swaps_by_short.png", SRC + "。各4,000回、線を越えてからのタイム")

# 図2：入れかわった人数の分布（0.5%短い、100人ずつ）
fig, ax = plt.subplots(figsize=(6.4, 4.0))
ax.bar(dist_df.top20_swapped, dist_df.pct, color=BLUE, width=0.7)
for x, yv in zip(dist_df.top20_swapped, dist_df.pct):
    ax.text(x, yv + 0.8, f"{yv:.2f}%", ha="center", fontsize=8.5)
ax.set_xticks(dist_df.top20_swapped)
ax.set_xlabel("上位20人のうち入れかわった人数")
ax.set_ylabel("20,000回のうちの割合（%）")
ax.set_ylim(0, max(dist_df.pct) * 1.15)
ax.set_title("0.5%短いコースの記録会をまぜたときの入れかわり")
save(fig, "a1612_swap_distribution.png", SRC + "。100人ずつ、20,000回")

# 図3：最初の1回の上位30人（正しい長さのタイムと表のタイム）
fig, ax = plt.subplots(figsize=(7.4, 5.2))
f30 = f0[(f0.correct_rank <= 30) | (f0.table_rank <= 30)].sort_values("correct_rank")
for r in f30.itertuples():
    col = ORANGE if r.event == "Y" else BLUE
    ax.plot([0, 1], [r.correct_rank, r.table_rank], color=col, lw=1.4 if r.event == "Y" else 1.0,
            alpha=0.9)
    ax.text(-0.03, r.correct_rank, f"{r.runner_no}", ha="right", va="center", fontsize=6.5, color=col)
    ax.text(1.03, r.table_rank, f"{r.runner_no}", ha="left", va="center", fontsize=6.5, color=col)
ax.axhline(20.5, color=INK, lw=1, ls="--")
ax.set_ylim(31, 0)
ax.set_xlim(-0.3, 1.3)
ax.set_xticks([0, 1])
ax.set_xticklabels(["正しい長さで走ったときの順位", "1つの表の順位"])
ax.set_ylabel("順位")
ax.plot([], [], color=ORANGE, label="Y（0.5%短いコース）")
ax.plot([], [], color=BLUE, label="X（正しいコース）")
ax.legend(fontsize=8.5, frameon=False, loc="center left", bbox_to_anchor=(1.0, 0.5))
ax.set_title("最初の1回の上位30位まで（番号は参加者の番号）")
save(fig, "a1612_first_table_bump.png", SRC + "。点線の上が上位20人")

print(json.dumps(main, ensure_ascii=False, indent=1))
print(rob[["short_pct", "n_y", "basis", "top20_mean_swapped", "top20_p_any_swap_pct", "top20_y_rec_mean", "winner_changed_pct"]].to_string())
print("sec", round(time.time() - T0, 1))
