"""1608 組の人数が8人と12人にばらつくと、「各組の上位2人が進む」決まりで、
同じ速さの人の進みやすさは組の人数でどれだけ違うのか？（タイム計測）

共通の場（企画68、meet.py）の1,000m。基本は10人ずつ20組だが、この記事では
8人の組10個と12人の組10個（合計200人・20組）に変える。組はくじ。各組の上位2人（40人）が進む。
比べ：同じ200人を10人ずつ20組に分けたとき。
"""
import json
import time
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from common import save, FIG, RES, DATA, BLUE, ORANGE, GRAY, INK, GREEN
import meet

T0 = time.time()
SEED = 1608
REPS = 20000
CHUNK = 5000
SRC = "出典：架空の記録会の1,000m（作成者が乱数で作成、seed 1608）"
BANDS = [(1, 10), (11, 20), (21, 30), (31, 40), (41, 60), (61, 100), (101, 200)]


def sizes_of(small, large):
    """small人の組10個と large人の組10個（small=large=10 なら10人ずつ20組）"""
    return [small] * 10 + [large] * 10


def simulate(rng, sizes, reps, day_sd=meet.DAY_SD, extra=0):
    """戻り値：本当の順位ごと・組の人数ごとの「出た回数」「進んだ回数」、本当の上位K人のうち落ちた人数"""
    sizes = np.array(sizes)
    n = sizes.sum()
    starts = np.concatenate([[0], np.cumsum(sizes)[:-1]])
    template = np.repeat(np.arange(len(sizes)), sizes)
    k_adv = 2 * len(sizes) + extra
    size_vals = sorted(set(sizes.tolist()))
    cnt = {s: np.zeros(n) for s in size_vals}
    adv = {s: np.zeros(n) for s in size_vals}
    lost = []
    done = 0
    while done < reps:
        r = min(CHUNK, reps - done)
        t = meet.true_1000(rng, (r, n))
        race = meet.run(rng, t, day_sd)
        heat = np.array([rng.permutation(template) for _ in range(r)])
        key = heat * 1000.0 + race
        order = np.argsort(key, axis=1, kind="stable")
        hs = np.take_along_axis(heat, order, 1)
        pos_in_heat = np.arange(n)[None, :] - starts[hs]
        rank_in_heat = np.empty_like(pos_in_heat)
        np.put_along_axis(rank_in_heat, order, pos_in_heat, 1)
        go = rank_in_heat < 2
        if extra:
            rest = np.where(go, np.inf, race)
            pick = np.argsort(rest, axis=1, kind="stable")[:, :extra]
            np.put_along_axis(go, pick, True, 1)
        true_rank = np.argsort(np.argsort(t, axis=1), axis=1)  # 0が最も速い
        hsize = sizes[heat]
        for s in size_vals:
            m = hsize == s
            cnt[s] += np.bincount(true_rank[m], minlength=n)
            adv[s] += np.bincount(true_rank[m & go], minlength=n)
        lost.append(((true_rank < k_adv) & ~go).sum(1))
        done += r
    return cnt, adv, np.concatenate(lost), k_adv


def band_p(cnt, adv, lo, hi):
    sl = slice(lo - 1, hi)
    return adv[sl].sum() / cnt[sl].sum()


rng = np.random.default_rng(SEED)

# 1回分の例（data）
t1 = meet.true_1000(rng)
race1 = meet.run(rng, t1)
heat1 = rng.permutation(np.repeat(np.arange(20), sizes_of(8, 12)))
df1 = pd.DataFrame({"runner": np.arange(1, 201), "true_1000_s": np.round(t1, 3), "race_s": race1,
                    "heat": heat1 + 1, "heat_size": np.array(sizes_of(8, 12))[heat1]})
df1["true_rank"] = df1["true_1000_s"].rank(method="first").astype(int)
df1["rank_in_heat"] = df1.groupby("heat")["race_s"].rank(method="first").astype(int)
df1["advanced"] = (df1["rank_in_heat"] <= 2).astype(int)
df1.sort_values(["heat", "rank_in_heat"]).to_csv(DATA / "heats_example.csv", index=False)

# 基本：8人×10組＋12人×10組、比べ：10人×20組
cnt, adv, lost, K = simulate(rng, sizes_of(8, 12), REPS)
cnt10, adv10, lost10, _ = simulate(rng, sizes_of(10, 10), REPS)

rows = []
for r in range(200):
    rows.append({"true_rank": r + 1,
                 "p_heat8": round(adv[8][r] / cnt[8][r], 4), "n_heat8": int(cnt[8][r]),
                 "p_heat12": round(adv[12][r] / cnt[12][r], 4), "n_heat12": int(cnt[12][r]),
                 "p_heat10_all": round(adv10[10][r] / cnt10[10][r], 4)})
by_rank = pd.DataFrame(rows)
by_rank.to_csv(RES / "by_true_rank.csv", index=False)

band_rows = []
for lo, hi in BANDS:
    p8, p12 = band_p(cnt[8], adv[8], lo, hi), band_p(cnt[12], adv[12], lo, hi)
    p10 = band_p(cnt10[10], adv10[10], lo, hi)
    band_rows.append({"true_rank_band": f"{lo}-{hi}", "p_heat8_pct": round(100 * p8, 2),
                      "p_heat12_pct": round(100 * p12, 2), "diff_pt": round(100 * (p8 - p12), 2),
                      "ratio_8_over_12": round(p8 / p12, 4) if p12 > 0 else None,
                      "p_heat10_all_pct": round(100 * p10, 2)})
bands = pd.DataFrame(band_rows)
bands.to_csv(RES / "by_band.csv", index=False)

overall8 = adv[8].sum() / cnt[8].sum()
overall12 = adv[12].sum() / cnt[12].sum()
# 本当の順位が同じで、8人の組なら進めるのに12人の組では進めない度合い：進む割合が5割を切る本当の順位
def last_rank_over(p, th=0.5):
    idx = np.where(p >= th)[0]
    return int(idx.max() + 1) if len(idx) else 0

p8_arr = adv[8] / cnt[8]
p12_arr = adv[12] / cnt[12]
p10_arr = adv10[10] / cnt10[10]
main = {
    "reps": REPS, "runners": 200, "heats": "8人×10組＋12人×10組（比べ：10人×20組）", "advance": "各組の上位2人（40人）",
    "overall_p_heat8_pct": round(100 * overall8, 3), "overall_p_heat12_pct": round(100 * overall12, 3),
    "overall_formula_pct": {"heat8": 25.0, "heat12": round(100 * 2 / 12, 3)},
    "band_21_40": {"p_heat8_pct": round(100 * band_p(cnt[8], adv[8], 21, 40), 2),
                   "p_heat12_pct": round(100 * band_p(cnt[12], adv[12], 21, 40), 2),
                   "p_heat10_all_pct": round(100 * band_p(cnt10[10], adv10[10], 21, 40), 2),
                   "diff_pt": round(100 * (band_p(cnt[8], adv[8], 21, 40) - band_p(cnt[12], adv[12], 21, 40)), 2)},
    "band_11_20": {"p_heat8_pct": round(100 * band_p(cnt[8], adv[8], 11, 20), 2),
                   "p_heat12_pct": round(100 * band_p(cnt[12], adv[12], 11, 20), 2)},
    "rank_40": {"p_heat8_pct": round(100 * p8_arr[39], 2), "p_heat12_pct": round(100 * p12_arr[39], 2),
                "p_heat10_all_pct": round(100 * p10_arr[39], 2),
                "diff_pt": round(100 * (p8_arr[39] - p12_arr[39]), 2)},
    "rank_20": {"p_heat8_pct": round(100 * p8_arr[19], 2), "p_heat12_pct": round(100 * p12_arr[19], 2),
                "p_heat10_all_pct": round(100 * p10_arr[19], 2)},
    "last_true_rank_with_p_over_50pct": {"heat8": last_rank_over(p8_arr), "heat12": last_rank_over(p12_arr),
                                         "heat10_all": last_rank_over(p10_arr)},
    "true_top40_lost_mean": {"heat8_12": round(float(lost.mean()), 3), "heat10_all": round(float(lost10.mean()), 3)},
    "example_rep": {"advanced_from_heat8": int(df1.query("heat_size==8").advanced.sum()),
                    "advanced_from_heat12": int(df1.query("heat_size==12").advanced.sum()),
                    "true_top40_lost": int(((df1.true_rank <= 40) & (df1.advanced == 0)).sum())},
}

# 確かめ：組の人数の組み合わせ×その日の調子の振れ×決まり（上位2人だけ／上位2人＋タイムで8人）
grid = []
for gi, (sm, lg) in enumerate([(9, 11), (8, 12), (6, 14)]):
    for sd in (0.005, 0.015, 0.03):
        for extra in (0, 8):
            g = np.random.default_rng([SEED, gi, int(sd * 1000), extra])
            c, a, l, k = simulate(g, sizes_of(sm, lg), 4000, sd, extra)
            ps, pl = band_p(c[sm], a[sm], 21, 40), band_p(c[lg], a[lg], 21, 40)
            grid.append({"small": sm, "large": lg, "day_sd_pct": sd * 100, "rule": "上位2人" if extra == 0 else "上位2人＋タイムで8人",
                         "advance_n": k, "p_small_21_40_pct": round(100 * ps, 2), "p_large_21_40_pct": round(100 * pl, 2),
                         "diff_pt": round(100 * (ps - pl), 2),
                         "overall_small_pct": round(100 * a[sm].sum() / c[sm].sum(), 2),
                         "overall_large_pct": round(100 * a[lg].sum() / c[lg].sum(), 2),
                         "true_topK_lost_mean": round(float(l.mean()), 3)})
grid = pd.DataFrame(grid)
grid.to_csv(RES / "grid.csv", index=False)
base = grid.query("small==8 and day_sd_pct==1.5")
main["grid_summary"] = {
    "diff_pt_range_top2": [float(grid.query("rule=='上位2人'").diff_pt.min()), float(grid.query("rule=='上位2人'").diff_pt.max())],
    "diff_pt_range_top2_plus8": [float(grid.query("rule!='上位2人'").diff_pt.min()), float(grid.query("rule!='上位2人'").diff_pt.max())],
    "base_8_12_top2_plus8": base.query("rule!='上位2人'").iloc[0][["p_small_21_40_pct", "p_large_21_40_pct", "diff_pt"]].to_dict(),
}

# 図1：本当の順位ごとの進む割合
fig, ax = plt.subplots(figsize=(7.6, 4.4))
x = np.arange(1, 81)
ax.plot(x, 100 * p8_arr[:80], color=BLUE, lw=2, label="8人の組")
ax.plot(x, 100 * p10_arr[:80], color=GRAY, lw=1.6, ls="--", label="10人の組（全部10人ずつのとき）")
ax.plot(x, 100 * p12_arr[:80], color=ORANGE, lw=2, label="12人の組")
ax.axvline(40.5, color=INK, lw=0.8, ls=":")
ax.text(41.5, 92, "本当の上位40人", fontsize=9, color=INK)
ax.set_xlabel("その人の本当の速さの順位（200人の中）")
ax.set_ylabel("各組の上位2人に入って進む割合（%）")
ax.set_ylim(0, 100); ax.set_xlim(1, 80)
ax.set_title("同じ本当の順位でも、8人の組のほうが進みやすい")
ax.legend(frameon=False, fontsize=9, loc="lower left")
save(fig, "a1608_p_by_rank.png", SRC + "、2万回")

# 図2：帯ごとの棒
fig, ax = plt.subplots(figsize=(7.6, 4.2))
xb = np.arange(len(bands))
ax.bar(xb - 0.2, bands.p_heat8_pct, 0.4, color=BLUE, label="8人の組")
ax.bar(xb + 0.2, bands.p_heat12_pct, 0.4, color=ORANGE, label="12人の組")
for i, rw in bands.iterrows():
    ax.text(i - 0.2, rw.p_heat8_pct + 1, f"{rw.p_heat8_pct:.2f}", ha="center", fontsize=7)
    ax.text(i + 0.2, rw.p_heat12_pct + 1, f"{rw.p_heat12_pct:.2f}", ha="center", fontsize=7)
ax.set_xticks(xb); ax.set_xticklabels([b.replace("-", "〜") + "位" for b in bands.true_rank_band], fontsize=9)
ax.set_xlabel("本当の速さの順位の帯"); ax.set_ylabel("進む割合（%）"); ax.set_ylim(0, 105)
ax.set_title("本当の順位の帯ごとの、進む割合（各組の上位2人）")
ax.legend(frameon=False, fontsize=9)
save(fig, "a1608_band_bars.png", SRC + "、2万回")

# 図3：確かめ
fig, ax = plt.subplots(figsize=(8.2, 4.4))
labs, vals, cols = [], [], []
for _, rw in grid.iterrows():
    labs.append(f"{rw.small}/{rw.large}人\n{rw.day_sd_pct:g}%")
    vals.append(rw.diff_pt); cols.append(BLUE if rw.rule == "上位2人" else GREEN)
xx = np.arange(len(grid))
ax.bar(xx, vals, color=cols)
for i, v in enumerate(vals):
    ax.text(i, v + 0.4, f"{v:.2f}", ha="center", fontsize=6)
ax.set_xticks(xx); ax.set_xticklabels(labs, fontsize=6.5)
ax.set_ylabel("進む割合の差（ポイント）")
ax.set_xlabel("小さい組/大きい組の人数、その日の調子の振れ（標準偏差）")
ax.set_ylim(0, max(vals) * 1.15)
ax.set_title("本当の21〜40位の進む割合の差（小さい組−大きい組）\n組の人数・調子の振れ・決まりを変えた18通り（各4,000回）", fontsize=12)
from matplotlib.patches import Patch
ax.legend(handles=[Patch(color=BLUE, label="各組の上位2人だけ"), Patch(color=GREEN, label="上位2人＋残りからタイムで8人")],
          frameon=False, fontsize=9, loc="upper left")
save(fig, "a1608_grid.png", SRC)

with open(RES / "a1608_main.json", "w", encoding="utf-8") as f:
    json.dump(main, f, ensure_ascii=False, indent=1)
print(json.dumps(main, ensure_ascii=False, indent=1))
print(bands.to_string()); print(grid.to_string())
print("sec", round(time.time() - T0, 1))
