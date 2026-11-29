"""1610 ゴールに大勢が続けて着く時間帯に、係が手で順番と時刻を書き取ると、記録の遅れはどれだけたまり、
どのあたりの順位の人のタイムがどれだけ遅く出るのか？（タイム計測）

共通の場（企画68、meet.py）の5km（200人が一斉に出る。並ぶ順はでたらめ、線を越えるまで0〜90秒）。
ゴールに着く時刻＝合図からの時刻（機械の時計、正しい答え）。
この記事で足したもの（共通の場にない）：ゴールの係1人が、着いた順に1人ずつ番号と時刻を書き取る。
1人分の書き取りにかかる時間は平均2.5秒・標準偏差0.5秒の正規（1.0秒未満は1.0秒）。
係は手が空いたら、まだ書いていない人のうちいちばん先に着いた人に移り、時計を見て時刻を書く。
書いた時刻＝その人に移った時刻＋時計を見る遅れ（共通の場の手の時計の止めの遅れ：平均0.05秒・標準偏差0.06秒）。
比べ：時刻だけをその場で押して残し、番号はあとで書く方式（遅れは止めの遅れだけ）。
"""
import json
import time
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from common import save, RES, DATA, BLUE, ORANGE, GRAY, INK, GREEN
import meet

T0 = time.time()
SEED = 1610
REPS = 3000
N = meet.N
WRITE_MEAN, WRITE_SD, WRITE_MIN = 2.5, 0.5, 1.0
SRC = "出典：架空の記録会の5km（作成者が乱数で作成、seed 1610）"
BANDS = [(1, 20), (21, 50), (51, 80), (81, 110), (111, 140), (141, 170), (171, 200)]


def arrivals(rng, reps, span=meet.CROSS_MAX):
    t1 = meet.true_1000(rng, (reps, N))
    t5 = meet.true_5k(rng, t1)
    net = meet.run(rng, t5)
    pos = np.array([rng.permutation(N) for _ in range(reps)])
    gun = net + span * pos / (N - 1)
    return np.round(np.sort(gun, axis=1), 3)  # 着いた順


def clerk(rng, a, write_mean=WRITE_MEAN, clerks=1):
    """a：(reps, N) 着いた時刻（着順）。戻り値：書いた時刻−着いた時刻（秒）"""
    reps = a.shape[0]
    w = np.maximum(rng.normal(write_mean, WRITE_SD * write_mean / WRITE_MEAN, a.shape), WRITE_MIN * write_mean / WRITE_MEAN)
    look = rng.normal(*meet.HAND_STOP, a.shape)
    start = np.empty_like(a)
    free = np.full((reps, clerks), -np.inf)
    for i in range(N):
        j = np.argmin(free, axis=1)
        f = free[np.arange(reps), j]
        s = np.maximum(a[:, i], f)
        start[:, i] = s
        free[np.arange(reps), j] = s + w[:, i]
    rec = np.round(start + look, 2)  # 0.01秒まで書く
    return rec - a, start - a


def band_stats(err):
    rows = []
    for lo, hi in BANDS:
        e = err[:, lo - 1:hi]
        rows.append({"finish_rank_band": f"{lo}-{hi}", "mean_late_s": round(float(e.mean()), 2),
                     "p90_late_s": round(float(np.percentile(e, 90)), 2),
                     "share_late_over_5s_pct": round(100 * float((e > 5).mean()), 2)})
    return pd.DataFrame(rows)


rng = np.random.default_rng(SEED)
a = arrivals(rng, REPS)
err, wait = clerk(rng, a)
look_only = rng.normal(*meet.HAND_STOP, a.shape)  # 比べ：時刻だけその場で押す

maxe = err.max(1)
argmax_rank = err.argmax(1) + 1
gaps = np.diff(a, axis=1)
# 10秒ごとに着く人数のいちばん多い所
peak10 = np.array([np.histogram(r, bins=np.arange(r.min(), r.max() + 10, 10))[0].max() for r in a])
main = {
    "reps": REPS, "runners": N, "write_s": {"mean": WRITE_MEAN, "sd": WRITE_SD, "min": WRITE_MIN},
    "capacity_per_10s": round(10 / WRITE_MEAN, 2),
    "arrivals_peak_per_10s_mean": round(float(peak10.mean()), 2),
    "share_gap_under_write_mean_pct": round(100 * float((gaps < WRITE_MEAN).mean()), 2),
    "finish_span_s_mean": round(float((a[:, -1] - a[:, 0]).mean()), 1),
    "max_late_s": {"mean": round(float(maxe.mean()), 2), "p5": round(float(np.percentile(maxe, 5)), 2),
                   "p95": round(float(np.percentile(maxe, 95)), 2)},
    "rank_of_max_late": {"median": float(np.median(argmax_rank)), "p5": float(np.percentile(argmax_rank, 5)),
                         "p95": float(np.percentile(argmax_rank, 95))},
    "mean_late_all_s": round(float(err.mean()), 3),
    "share_late_over_1s_pct": round(100 * float((err > 1).mean()), 2),
    "share_late_over_5s_pct": round(100 * float((err > 5).mean()), 2),
    "share_late_over_30s_pct": round(100 * float((err > 30).mean()), 2),
    "last_runner_late_s_mean": round(float(err[:, -1].mean()), 3),
    "first_runner_late_s_mean": round(float(err[:, 0].mean()), 3),
    "look_only": {"mean_late_s": round(float(look_only.mean()), 3), "sd_s": round(float(look_only.std()), 3),
                  "max_abs_s_mean": round(float(np.abs(look_only).max(1).mean()), 3)},
    "order_kept": "書いた順（着順）は正しいと置いた（作りどおり、順位は変わらない）",
}
bands = band_stats(err)
bands.to_csv(RES / "by_finish_band.csv", index=False)
main["band_mean_late_s"] = {r.finish_rank_band: r.mean_late_s for r in bands.itertuples()}

# 着順ごとの平均の遅れ
by_rank = pd.DataFrame({"finish_rank": np.arange(1, N + 1), "mean_late_s": np.round(err.mean(0), 3),
                        "p10_late_s": np.round(np.percentile(err, 10, axis=0), 3),
                        "p90_late_s": np.round(np.percentile(err, 90, axis=0), 3)})
by_rank.to_csv(RES / "by_finish_rank.csv", index=False)
peak_rank = int(by_rank.mean_late_s.idxmax() + 1)
main["rank_with_largest_mean_late"] = {"rank": peak_rank, "mean_late_s": float(by_rank.mean_late_s.max())}

# 1回分の例（data）
ex = pd.DataFrame({"finish_rank": np.arange(1, N + 1), "arrive_s": a[0], "written_s": np.round(a[0] + err[0], 2),
                   "late_s": np.round(err[0], 2)})
ex.to_csv(DATA / "finish_example.csv", index=False)
main["example_rep"] = {"max_late_s": round(float(err[0].max()), 2), "rank_of_max": int(err[0].argmax() + 1)}

# 確かめ：書き取りの時間×線を越えるまでの幅×係の人数
grid = []
for gi, wm in enumerate([1.5, 2.0, 2.5, 3.0, 4.0]):
    for span in (0, 90):
        for c in (1, 2):
            g = np.random.default_rng([SEED, gi, span, c])
            aa = arrivals(g, 1000, span)
            e, _ = clerk(g, aa, wm, c)
            mx = e.max(1)
            grid.append({"write_mean_s": wm, "cross_span_s": span, "clerks": c,
                         "max_late_mean_s": round(float(mx.mean()), 2),
                         "max_late_p95_s": round(float(np.percentile(mx, 95)), 2),
                         "mean_late_s": round(float(e.mean()), 3),
                         "share_late_over_5s_pct": round(100 * float((e > 5).mean()), 2),
                         "rank_of_max_median": float(np.median(e.argmax(1) + 1))})
grid = pd.DataFrame(grid)
grid.to_csv(RES / "grid.csv", index=False)
g1 = grid[grid.clerks == 1]
main["grid_summary"] = {
    "one_clerk_span90_max_late_mean_s": {str(r.write_mean_s): r.max_late_mean_s for r in g1[g1.cross_span_s == 90].itertuples()},
    "one_clerk_span0_max_late_mean_s": {str(r.write_mean_s): r.max_late_mean_s for r in g1[g1.cross_span_s == 0].itertuples()},
    "two_clerks_span90_max_late_mean_s": {str(r.write_mean_s): r.max_late_mean_s for r in grid[(grid.clerks == 2) & (grid.cross_span_s == 90)].itertuples()},
}

# 図1：1回分の例
fig, ax = plt.subplots(figsize=(7.6, 4.3))
ax.plot(ex.finish_rank, ex.late_s, color=ORANGE, lw=1.8)
ax.set_xlabel("着順（200人）")
ax.set_ylabel("書いた時刻の遅れ（秒）")
ax.set_ylim(bottom=min(0, ex.late_s.min()))
ax.set_title("1回分の例：続けて着く間に、書き取りの遅れがたまっていく")
save(fig, "a1610_example_backlog.png", SRC + "、1回分。係1人、1人分の書き取り平均2.5秒")

# 図2：着順の帯ごとの平均の遅れ
fig, ax = plt.subplots(figsize=(7.6, 4.2))
xb = np.arange(len(bands))
ax.bar(xb, bands.mean_late_s, color=ORANGE)
for i, v in enumerate(bands.mean_late_s):
    ax.text(i, v + 0.6, f"{v:.2f}", ha="center", fontsize=9)
ax.set_xticks(xb); ax.set_xticklabels([b.replace("-", "〜") + "位" for b in bands.finish_rank_band], fontsize=9)
ax.set_xlabel("着順の帯"); ax.set_ylabel("書いた時刻の遅れの平均（秒）"); ax.set_ylim(0, None)
ax.set_title("着順の帯ごとの、記録の遅れ（3,000回の平均）")
save(fig, "a1610_by_band.png", SRC + "、3,000回。係1人、1人分の書き取り平均2.5秒")

# 図3：確かめ
fig, ax = plt.subplots(figsize=(7.8, 4.3))
ws = [1.5, 2.0, 2.5, 3.0, 4.0]
w = 0.26
for j, (span, c, lab, col) in enumerate([(90, 1, "係1人・線を越えるまで0〜90秒", ORANGE), (0, 1, "係1人・全員が同時に線を越える", GRAY),
                                         (90, 2, "係2人・線を越えるまで0〜90秒", BLUE)]):
    vals = [grid[(grid.write_mean_s == x) & (grid.cross_span_s == span) & (grid.clerks == c)].max_late_mean_s.iloc[0] for x in ws]
    ax.bar(np.arange(5) + (j - 1) * w, vals, w, color=col, label=lab)
    for i, v in enumerate(vals):
        ax.text(i + (j - 1) * w, v + 2, f"{v:.2f}", ha="center", fontsize=6)
ax.set_xticks(range(5)); ax.set_xticklabels([f"{x}秒" for x in ws])
ax.set_xlabel("1人分の書き取りにかかる時間（平均）")
ax.set_ylabel("1回の中でいちばん大きな遅れ（秒、平均）")
ax.set_ylim(0, None)
ax.set_title("書き取りの時間を変えたときの、いちばん大きな遅れ（各1,000回）", fontsize=12)
ax.legend(frameon=False, fontsize=8.5, loc="upper left")
save(fig, "a1610_grid.png", SRC)

with open(RES / "a1610_main.json", "w", encoding="utf-8") as f:
    json.dump(main, f, ensure_ascii=False, indent=1)
print(json.dumps(main, ensure_ascii=False, indent=1))
print(bands.to_string()); print(grid.to_string())
print("sec", round(time.time() - T0, 1))
