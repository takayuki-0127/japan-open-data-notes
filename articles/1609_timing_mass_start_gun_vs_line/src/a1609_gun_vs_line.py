"""1609 200人が一斉に出る5kmで、合図からのタイムと、スタートの線を越えてからのタイムとでは、
列の後ろから出た人ほど順位がどれだけ違うのか？（タイム計測）

共通の場（企画68、meet.py）の5km。並ぶ順はでたらめ（くじ）。列の前から後ろへ、
合図からスタートの線を越えるまで0〜90秒（並んだ位置に比例）。
線を越えてからのタイム＝機械の時計で線を越えた時刻からゴールまで（その人が走った時間。正しい答え）。
合図からのタイム＝線を越えてからのタイム＋線を越えるまでの時間。
"""
import json
import time
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from common import save, RES, DATA, BLUE, ORANGE, GRAY, INK, GREEN
import meet

T0 = time.time()
SEED = 1609
REPS = 5000
N = meet.N
SRC = "出典：架空の記録会の5km（作成者が乱数で作成、seed 1609）"


def ranks(x):
    return np.argsort(np.argsort(x, axis=1, kind="stable"), axis=1, kind="stable") + 1


def simulate(rng, reps, span=meet.CROSS_MAX, sort_sd=None):
    """戻り値：位置（0が先頭）ごとの配列 (reps, N) の 線を越えてからの順位・合図からの順位・線を越えるまでの時間
    sort_sd：None なら並ぶ順はでたらめ。数を入れると、本当の5kmのタイム×(1＋その標準偏差の正規の乱数)の速い順に前から並ぶ（確かめ用）"""
    t1 = meet.true_1000(rng, (reps, N))
    t5 = meet.true_5k(rng, t1)
    net = meet.run(rng, t5)
    if sort_sd is None:
        pos = np.array([rng.permutation(N) for _ in range(reps)])
    else:
        guess = t5 * (1 + rng.normal(0, sort_sd, t5.shape))
        pos = ranks(guess) - 1
    cross = np.round(span * pos / (N - 1), 3)
    gun = np.round(net + cross, 3)
    rn, rg = ranks(net), ranks(gun)
    # 位置の順に並べ直す
    order = np.argsort(pos, axis=1)
    take = lambda a: np.take_along_axis(a, order, 1)
    return take(rn), take(rg), take(cross), take(net), take(gun)


def summarize(rn, rg):
    d = rg - rn  # 正なら合図からの順位のほうが下
    dec = d.reshape(d.shape[0], 10, N // 10)
    top10_kept = ((rn <= 10) & (rg <= 10)).sum(1)
    return {
        "mean_abs_rank_change": round(float(np.abs(d).mean()), 3),
        "share_moved_10_or_more_pct": round(100 * float((np.abs(d) >= 10).mean()), 2),
        "front10pct_mean_change": round(float(dec[:, 0].mean()), 3),
        "back10pct_mean_change": round(float(dec[:, 9].mean()), 3),
        "back10pct_max_drop_mean": round(float(dec[:, 9].max(1).mean()), 3),
        "net_top10_still_top10_mean": round(float(top10_kept.mean()), 3),
    }


rng = np.random.default_rng(SEED)
rn, rg, cross, net, gun = simulate(rng, REPS)
d = rg - rn
main = {"reps": REPS, "runners": N, "line_order": "でたらめ（くじ）", "cross_span_s": [0, meet.CROSS_MAX]}
main.update(summarize(rn, rg))

# 位置の帯（10%ずつ）ごと
dec_rows = []
for k in range(10):
    sl = slice(k * 20, (k + 1) * 20)
    dk = d[:, sl]
    dec_rows.append({"line_band": f"{k * 20 + 1}-{(k + 1) * 20}", "cross_s_range": f"{cross[0, sl][0]:.1f}-{cross[0, sl][-1]:.1f}",
                     "mean_change": round(float(dk.mean()), 2), "p10_change": float(np.percentile(dk, 10)),
                     "p90_change": float(np.percentile(dk, 90)), "max_drop": int(dk.max()), "max_gain": int(dk.min()),
                     "share_down_10plus_pct": round(100 * float((dk >= 10).mean()), 2)})
by_line = pd.DataFrame(dec_rows)
by_line.to_csv(RES / "by_line_band.csv", index=False)

# 列の後ろ10%の人を、線を越えてからの順位の帯で分ける（同じ90秒近くでも、走った順位で落ち方が違う）
back = slice(180, 200)
rnb, db = rn[:, back].ravel(), d[:, back].ravel()
mid_rows = []
for lo, hi in [(1, 10), (11, 50), (51, 100), (101, 150), (151, 190), (191, 200)]:
    m = (rnb >= lo) & (rnb <= hi)
    mid_rows.append({"net_rank_band": f"{lo}-{hi}", "n": int(m.sum()), "mean_drop_back10pct": round(float(db[m].mean()), 3)})
by_net_back = pd.DataFrame(mid_rows)
by_net_back.to_csv(RES / "back10pct_by_net_rank.csv", index=False)
main["back10pct_mean_drop_by_net_rank"] = {r.net_rank_band: r.mean_drop_back10pct for r in by_net_back.itertuples()}
main["net_time_sd_s_mean"] = round(float(net.std(1).mean()), 2)
main["net_time_mean_s"] = round(float(net.mean()), 2)
main["front_vs_back_mean_change_pt"] = round(main["back10pct_mean_change"] - main["front10pct_mean_change"], 3)

# 1回分の例（data）
ex = pd.DataFrame({"line_pos": np.arange(1, N + 1), "cross_s": cross[0], "net_s": net[0], "gun_s": gun[0],
                   "net_rank": rn[0], "gun_rank": rg[0]})
ex["rank_change"] = ex.gun_rank - ex.net_rank
ex.to_csv(DATA / "race_example.csv", index=False)
main["example_rep"] = {"max_drop": int(ex.rank_change.max()), "max_gain": int(-ex.rank_change.min()),
                       "net_top10_still_top10": int(((ex.net_rank <= 10) & (ex.gun_rank <= 10)).sum())}

# 確かめ：線を越えるまでの幅×並ぶ順
grid = []
for gi, span in enumerate([30, 60, 90, 180]):
    for so in (None, 0.05, 0.15):
        g = np.random.default_rng([SEED, gi, 0 if so is None else int(so * 100)])
        a, b, *_ = simulate(g, 1000, span, so)
        s = summarize(a, b)
        s.update({"cross_span_s": span, "line_order": "でたらめ" if so is None else f"本当の速さ順（見込みの振れ{int(so * 100)}%）"})
        grid.append(s)
grid = pd.DataFrame(grid)[["cross_span_s", "line_order", "mean_abs_rank_change", "share_moved_10_or_more_pct",
                           "front10pct_mean_change", "back10pct_mean_change", "back10pct_max_drop_mean", "net_top10_still_top10_mean"]]
grid.to_csv(RES / "grid.csv", index=False)
main["grid_summary"] = {
    "random_back10pct_mean_change": {int(r.cross_span_s): r.back10pct_mean_change for r in grid[grid.line_order == "でたらめ"].itertuples()},
    "sorted5_back10pct_mean_change": {int(r.cross_span_s): r.back10pct_mean_change for r in grid[grid.line_order == "本当の速さ順（見込みの振れ5%）"].itertuples()},
    "sorted5_mean_abs_rank_change": {int(r.cross_span_s): r.mean_abs_rank_change for r in grid[grid.line_order == "本当の速さ順（見込みの振れ5%）"].itertuples()},
}

# 図1：1回分の例（並んだ位置と順位の変わり）
fig, ax = plt.subplots(figsize=(7.6, 4.4))
ax.scatter(ex.line_pos, ex.rank_change, s=12, color=BLUE, alpha=0.8)
ax.axhline(0, color=INK, lw=0.8)
ax.set_xlabel("スタートで並んだ位置（1が先頭、200が最後尾。線を越えるまで0〜90秒）")
ax.set_ylabel("順位の変わり（位、正なら下がる）")
ax.set_title("1回分の例：合図からの順位−線を越えてからの順位\n列の後ろの人ほど、合図からの順位で下がる", fontsize=12)
save(fig, "a1609_example_scatter.png", SRC + "、1回分")

# 図2：位置の帯ごとの平均の順位の変わり
fig, ax = plt.subplots(figsize=(7.6, 4.2))
xb = np.arange(10)
cols = [ORANGE if v > 0 else BLUE for v in by_line.mean_change]
ax.bar(xb, by_line.mean_change, color=cols)
for i, v in enumerate(by_line.mean_change):
    ax.text(i, v + (0.6 if v >= 0 else -1.6), f"{v:.2f}", ha="center", fontsize=8.5)
ax.axhline(0, color=INK, lw=0.8)
ax.set_xticks(xb); ax.set_xticklabels([b.replace("-", "〜") for b in by_line.line_band], fontsize=8.5)
ax.set_xlabel("並んだ位置（前から何番目、20人ずつ）")
ax.set_ylabel("順位の変わりの平均（位、正なら下がる）")
ax.set_ylim(-21, 21)
ax.set_title("並んだ位置ごとの、合図からの順位の変わり（5,000回の平均）")
save(fig, "a1609_by_line_band.png", SRC + "、5,000回")

# 図3：確かめ
fig, ax = plt.subplots(figsize=(7.6, 4.2))
spans = [30, 60, 90, 180]
w = 0.26
for j, (lab, col) in enumerate([("でたらめ", BLUE), ("本当の速さ順（見込みの振れ5%）", GREEN), ("本当の速さ順（見込みの振れ15%）", GRAY)]):
    vals = [grid[(grid.cross_span_s == s) & (grid.line_order == lab)].back10pct_mean_change.iloc[0] for s in spans]
    ax.bar(np.arange(4) + (j - 1) * w, vals, w, color=col, label="並ぶ順：" + lab)
    for i, v in enumerate(vals):
        ax.text(i + (j - 1) * w, v + 0.8, f"{v:.3f}", ha="center", fontsize=6)
ax.set_xticks(range(4)); ax.set_xticklabels([f"0〜{s}秒" for s in spans])
ax.set_xlabel("合図からスタートの線を越えるまでの時間（列の前から後ろへ）")
ax.set_ylabel("列の後ろ20人の順位の変わりの平均（位）")
ax.set_ylim(0, None)
ax.set_title("線を越えるまでの幅と並ぶ順を変えた12通り（各1,000回）")
ax.legend(frameon=False, fontsize=8.5, loc="upper left")
save(fig, "a1609_grid.png", SRC)

with open(RES / "a1609_main.json", "w", encoding="utf-8") as f:
    json.dump(main, f, ensure_ascii=False, indent=1)
print(json.dumps(main, ensure_ascii=False, indent=1))
print(by_line.to_string()); print(by_net_back.to_string()); print(grid.to_string())
print("sec", round(time.time() - T0, 1))
