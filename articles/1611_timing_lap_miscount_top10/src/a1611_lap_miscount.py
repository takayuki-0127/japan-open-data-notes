"""1611 1周1kmを5周する5kmで、周回を数え違える人が1%いると、上位10人にまちがったタイムの人が入る割合は？

企画68の共通の場：架空の地域の大人の記録会、参加者200人（番号だけ）。
1,000mの本当のタイム 平均240秒・標準偏差25秒（190〜330秒に収める）、5kmは1,000mの5.4倍に1人ずつ±2%の振れ、
その日の調子の振れ 標準偏差1.5%。一斉に出て、合図からスタートの線を越えるまで列の前から後ろへ0〜90秒。
この場面で足したもの：周回を数え違える人（1人ずつ独立に1%）。半分は1周多く数えて4周で終え、半分は1周少なく数えて6周走る。
記録は合図からのタイム（機械の時計）。確かめで線を越えてからのタイムも数える。
"""
import json
import time
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from common import save, DATA, RES, BLUE, ORANGE, GRAY, INK, LIGHT

T0 = time.time()
SEED = 1611
N = 200
SRC = "出典：架空の地域の記録会の5km（作成者が置いた速さと数え違いからの乱数、seed 1611）"


def make_events(rng, n_ev):
    t1 = np.clip(rng.normal(240, 25, (n_ev, N)), 190, 330)
    t5 = 5.4 * t1 * (1 + rng.uniform(-0.02, 0.02, (n_ev, N)))
    day = t5 * (1 + rng.normal(0, 0.015, (n_ev, N)))
    pos = np.argsort(rng.random((n_ev, N)), axis=1)  # 列の位置（0が前）。速さと関係なくくじで並ぶ
    delay = 90 * pos / (N - 1)
    return t1, t5, day, delay


def run(rng, n_ev, rate, short_share, basis="gun", keep=False):
    t1, t5, day, delay = make_events(rng, n_ev)
    u = rng.random((n_ev, N))
    miss = u < rate
    short = miss & (rng.random((n_ev, N)) < short_share)   # 1周多く数えて4周で終える
    long_ = miss & ~short                                   # 1周少なく数えて6周走る
    laps = np.where(short, 4, np.where(long_, 6, 5))
    base = delay if basis == "gun" else 0.0
    true_rec = base + day                  # 5周を正しく走ったときの記録（正しい答え）
    rec = base + day * laps / 5            # 記録されたタイム（1周の速さは同じと置く）
    rank = np.argsort(np.argsort(rec, axis=1), axis=1) + 1
    trank = np.argsort(np.argsort(true_rec, axis=1), axis=1) + 1
    top = rank <= 10
    wrong_top = (top & miss).sum(1)
    short_top = (top & short).sum(1)
    long_top = (top & long_).sum(1)
    pushed = ((trank <= 10) & ~top).sum(1)   # 本当の上位10人のうち、記録の上位10人から外れた人
    win_wrong = (miss & (rank == 1)).any(1)
    out = dict(
        n_events=n_ev,
        miscount_rate_pct=rate * 100,
        short_share_pct=short_share * 100,
        basis=basis,
        mean_miscounters=round(float(miss.sum(1).mean()), 4),
        p_top10_has_wrong_pct=round(float((wrong_top > 0).mean() * 100), 2),
        mean_wrong_in_top10=round(float(wrong_top.mean()), 4),
        mean_short_in_top10=round(float(short_top.mean()), 4),
        mean_long_in_top10=round(float(long_top.mean()), 4),
        p_winner_wrong_pct=round(float(win_wrong.mean() * 100), 2),
        mean_true_top10_pushed_out=round(float(pushed.mean()), 4),
        short_in_top10_pct_of_short=round(float(top[short].mean() * 100), 2) if short.any() else None,
        long_in_top10_pct_of_long=round(float(top[long_].mean() * 100), 2) if long_.any() else None,
        short_mean_rank_gain=round(float((trank - rank)[short].mean()), 2) if short.any() else None,
        long_mean_rank_drop=round(float((rank - trank)[long_].mean()), 2) if long_.any() else None,
        short_mean_time_cut_sec=round(float((true_rec - rec)[short].mean()), 2) if short.any() else None,
        long_mean_time_add_sec=round(float((rec - true_rec)[long_].mean()), 2) if long_.any() else None,
    )
    if keep:
        return out, dict(t1=t1, t5=t5, day=day, delay=delay, laps=laps, rec=rec, true_rec=true_rec,
                         rank=rank, trank=trank, short=short, long_=long_)
    return out


rng = np.random.default_rng(SEED)
base, arr = run(rng, 20000, 0.01, 0.5, "gun", keep=True)

# 最初の記録会（data）
first = pd.DataFrame(dict(
    runner_no=np.arange(1, N + 1),
    true_1000m_sec=arr["t1"][0].round(3),
    true_5km_sec=arr["t5"][0].round(3),
    day_5km_sec=arr["day"][0].round(3),
    start_delay_sec=arr["delay"][0].round(3),
    laps_run=arr["laps"][0],
    recorded_gun_sec=arr["rec"][0].round(3),
    correct_gun_sec=arr["true_rec"][0].round(3),
    recorded_rank=arr["rank"][0],
    correct_rank=arr["trank"][0],
))
first.to_csv(DATA / "first_event_runners.csv", index=False)

# 数え違えた人の記録の順位（20,000回分）
ms = arr["short"] | arr["long_"]
mc = pd.DataFrame(dict(
    direction=np.where(arr["short"][ms], "4周で終えた", "6周走った"),
    laps_run=arr["laps"][ms],
    correct_rank=arr["trank"][ms],
    recorded_rank=arr["rank"][ms],
))
mc.to_csv(RES / "miscounter_ranks.csv", index=False)

# 確かめ：数え違いの割合×向きの割合×タイムの起点
rows = []
for basis in ["gun", "net"]:
    for rate in [0.005, 0.01, 0.02, 0.04]:
        for ss in [0.25, 0.5, 0.75]:
            rows.append(run(rng, 5000, rate, ss, basis))
rob = pd.DataFrame(rows)
rob.to_csv(RES / "robust.csv", index=False)

# 1人だけ4周で終えたとき、何位に入るか（本当の順位ごと、合図からのタイム）
t1, t5, day, delay = make_events(rng, 5000)
rec_ok = delay + day
cut = np.sort(rec_ok, axis=1)[:, 9]  # 10位のタイム（その人以外もほぼ同じ）
short_time = delay + day * 0.8
p_enter_if_short = float((short_time < cut[:, None]).mean() * 100)
p_enter_if_short_net = float((day * 0.8 < np.sort(day, axis=1)[:, 9][:, None]).mean() * 100)

main = dict(
    setting=dict(n_runners=N, laps=5, lap_km=1, miscount_rate_pct=1, short_share_pct=50,
                 basis="合図からのタイム（gun）", n_events=20000, seed=SEED),
    base=base,
    first_event=dict(
        n_miscount=int(ms[0].sum()),
        miscounters=[dict(runner_no=int(i + 1), laps_run=int(arr["laps"][0][i]),
                          correct_rank=int(arr["trank"][0][i]), recorded_rank=int(arr["rank"][0][i]))
                     for i in np.where(ms[0])[0]],
        top10_wrong=int(((arr["rank"][0] <= 10) & ms[0]).sum()),
    ),
    p_enter_top10_if_one_short_pct=round(p_enter_if_short, 2),
    p_enter_top10_if_one_short_net_pct=round(p_enter_if_short_net, 2),
    short_rank_quantiles=dict(zip(["q10", "q50", "q90"],
                                  [int(x) for x in np.percentile(mc[mc.laps_run == 4].recorded_rank, [10, 50, 90])])),
    long_rank_quantiles=dict(zip(["q10", "q50", "q90"],
                                 [int(x) for x in np.percentile(mc[mc.laps_run == 6].recorded_rank, [10, 50, 90])])),
    long_best_recorded_rank=int(mc[mc.laps_run == 6].recorded_rank.min()),
    long_any_in_top10=int((mc[mc.laps_run == 6].recorded_rank <= 10).sum()),
    n_short_total=int((mc.laps_run == 4).sum()),
    n_long_total=int((mc.laps_run == 6).sum()),
    robust_range_p_top10_has_wrong_pct=[float(rob.p_top10_has_wrong_pct.min()), float(rob.p_top10_has_wrong_pct.max())],
)

# 図1：数え違えた人の記録の順位
fig, ax = plt.subplots(figsize=(7.6, 4.2))
bins = np.arange(0, 201, 10)
s = mc[mc.laps_run == 4].recorded_rank
l = mc[mc.laps_run == 6].recorded_rank
ax.hist(s, bins=bins, color=ORANGE, alpha=0.85, label=f"1周多く数えて4周で終えた（{len(s):,}人）",
        weights=np.full(len(s), 100 / len(s)))
ax.hist(l, bins=bins, color=BLUE, alpha=0.7, label=f"1周少なく数えて6周走った（{len(l):,}人）",
        weights=np.full(len(l), 100 / len(l)))
ax.axvline(10.5, color=INK, lw=1, ls="--")
ax.text(12, ax.get_ylim()[1] * 0.92, "上位10人", fontsize=9)
ax.set_xlim(0, 200)
ax.set_xlabel("記録の順位（200人のうち、10位ごと）")
ax.set_ylabel("その向きの人のうちの割合（%）")
ax.set_title("4周で終えた人は上位に、6周走った人は下位に集まった")
ax.legend(fontsize=9, frameon=False, loc="upper center")
save(fig, "a1611_miscount_rank_hist.png", SRC + "。20,000回の記録会の数え違えた人すべて")

# 図2：数え違いの割合ごとの、上位10人にまちがったタイムの人が入る割合
fig, ax = plt.subplots(figsize=(7.2, 4.2))
sub = rob[(rob.basis == "gun")]
rates = [0.5, 1, 2, 4]
w = 0.26
for k, (ss, c) in enumerate(zip([25, 50, 75], [LIGHT, BLUE, INK])):
    v = [sub[(sub.miscount_rate_pct == r) & (sub.short_share_pct == ss)].p_top10_has_wrong_pct.iloc[0] for r in rates]
    xs = np.arange(len(rates)) + (k - 1) * w
    ax.bar(xs, v, w, color=c, label=f"数え違えた人のうち4周で終える人 {ss}%")
    for x, y in zip(xs, v):
        ax.text(x, y + 1, f"{y:g}", ha="center", fontsize=7)
ax.set_xticks(np.arange(len(rates)))
ax.set_xticklabels([f"{r}%" for r in rates])
ax.set_xlabel("周回を数え違える人の割合")
ax.set_ylabel("上位10人に1人以上入る割合（%）")
ax.set_ylim(0, 100)
ax.set_title("上位10人にまちがったタイムの人が入った記録会の割合")
ax.legend(fontsize=8.5, frameon=False, loc="upper left")
save(fig, "a1611_top10_wrong_by_rate.png", SRC + "。各5,000回、合図からのタイム")

# 図3：本当の順位と記録の順位（最初の300回の数え違えた人）
fig, ax = plt.subplots(figsize=(6.4, 5.6))
m300 = np.zeros_like(ms)
m300[:300] = True
sm = arr["short"] & m300
lm = arr["long_"] & m300
ax.plot([0, 200], [0, 200], color=GRAY, lw=0.8)
ax.scatter(arr["trank"][sm], arr["rank"][sm], s=14, color=ORANGE, label="4周で終えた")
ax.scatter(arr["trank"][lm], arr["rank"][lm], s=14, color=BLUE, marker="s", label="6周走った")
ax.axhline(10.5, color=INK, lw=1, ls="--")
ax.set_xlim(0, 201)
ax.set_ylim(0, 201)
ax.set_xlabel("5周を正しく走ったときの順位")
ax.set_ylabel("記録の順位")
ax.set_title("数え違えた人の順位の動き（最初の300回）")
ax.legend(fontsize=9, frameon=True, loc="center")
save(fig, "a1611_true_vs_recorded_rank.png", SRC + "。点線の下が上位10人")

with open(RES / "a1611_main.json", "w", encoding="utf-8") as f:
    json.dump(main, f, ensure_ascii=False, indent=1)
print(json.dumps(main, ensure_ascii=False, indent=1))
print("sec", round(time.time() - T0, 1))
