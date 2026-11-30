"""1763 2台で30分回すのと、1台で60分回すのとで、掃けた割合と残る所はどう違うのか（自動の床掃除）"""
import json, math, time
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from common import (Field, Stream, Bot, field_check, q_inv, r1, r2, r3, save, DATA, FIG, RES,
                    BLUE, ORANGE, GRAY, INK, LIGHT, GREEN, STEPS_PER_MIN, W, H)

T0 = time.time()
SEED = 1763
RUNS = 200
SRC = "出典：作成者が置いた架空の事務所の床と、床を掃く機械の動き方（乱数 seed 1763、200回ずつ）"
BANDS = [(0, 5, "0〜5m"), (5, 10, "5〜10m"), (10, 15, "10〜15m"), (15, 99, "15m以上")]


def band_masks(field):
    """充電台の中心のマスからのまっすぐの距離（m）で、掃けるマスを4つの帯に分ける"""
    gx, gy = np.meshgrid(np.arange(W), np.arange(H), indexing="ij")
    dist = 0.1 * np.hypot(gx - field.dock[0], gy - field.dock[1])
    return [(name, field.sweep & (dist >= lo) & (dist < hi)) for lo, hi, name in BANDS]


EARLY = (1, 5)


def later_moves(bot, minutes, field):
    """後から動く側（2台目・1台の後半）を動かし、最初の1分・5分に掃いた掃けるマスも残す（乱数の順は変わらない）"""
    early, done = {}, 0
    for m in EARLY:
        if m < minutes:
            bot.move((m - done) * STEPS_PER_MIN); done = m
            early[m] = (bot.swept > 0) & field.sweep
    bot.move((minutes - done) * STEPS_PER_MIN)
    return early


def two_units(field, minutes, seed=SEED, start2=None, spread=math.pi / 2):
    """2台：1回ごとに、1台目の minutes 分を全部動かしてから2台目の minutes 分を動かす（乱数もこの順）"""
    st = Stream(seed)
    out = []
    for _ in range(RUNS):
        a = Bot(field, st, spread=spread); a.move(minutes * STEPS_PER_MIN)
        b = Bot(field, st, start=start2, spread=spread)
        early = later_moves(b, minutes, field)
        out.append(((a.swept > 0) & field.sweep, (b.swept > 0) & field.sweep, early))
    return out


def one_unit(field, minutes, seed=SEED, spread=math.pi / 2):
    """1台：同じ種の生成器を作り直して、2×minutes 分。前半と後半（後半の始まりの位置を含む）で掃いたマスを分ける"""
    st = Stream(seed)
    out = []
    for _ in range(RUNS):
        u = Bot(field, st, spread=spread); u.move(minutes * STEPS_PER_MIN)
        first = (u.swept > 0) & field.sweep
        u.swept = np.zeros((W, H), np.int8); u.cnt = 0
        early = later_moves(u, minutes, field)
        out.append((first, (u.swept > 0) & field.sweep, early))
    return out


def stats(pairs, field, bands):
    n = field.n_sweep
    a = np.array([p[0].sum() for p in pairs]); b = np.array([p[1].sum() for p in pairs])
    ov = np.array([(p[0] & p[1]).sum() for p in pairs]); un = a + b - ov
    s = {"cov_union_mean": 100 * un.mean() / n, "cov_union_q50": q_inv(100 * un / n, .5),
         "cov_union_q10": q_inv(100 * un / n, .1),
         "cov_part1_mean": 100 * a.mean() / n, "cov_part2_mean": 100 * b.mean() / n,
         "overlap_mean": 100 * ov.mean() / n, "only1_mean": 100 * (a - ov).mean() / n, "only2_mean": 100 * (b - ov).mean() / n,
         "left_mean": 100 - 100 * un.mean() / n}
    for name, m in bands:
        nb = m.sum()
        s[f"band_{name}_cells"] = int(nb)
        s[f"band_{name}_overlap"] = 100 * np.mean([(p[0] & p[1] & m).sum() for p in pairs]) / nb
        s[f"band_{name}_cov"] = 100 * np.mean([((p[0] | p[1]) & m).sum() for p in pairs]) / nb
    for m in EARLY:
        if m in pairs[0][2]:
            e = [p[2][m] for p in pairs]
            s[f"later_first{m}min_cells"] = float(np.mean([x.sum() for x in e]))
            s[f"later_first{m}min_already_pct"] = 100 * np.mean([(x & p[0]).sum() for x, p in zip(e, pairs)]) / np.mean([x.sum() for x in e])
    s["later_all_already_pct"] = 100 * ov.mean() / b.mean()
    near = bands[0][1]
    s["overlap_share_in_0_5m"] = 100 * np.mean([(p[0] & p[1] & near).sum() for p in pairs]) / np.mean(ov)
    return s, 100 * un / n, 100 * ov / n


base = Field()
chk = field_check(base)
bands = band_masks(base)
two = two_units(base, 30)
one = one_unit(base, 30)
s2, un2, ov2 = stats(two, base, bands)
s1, un1, ov1 = stats(one, base, bands)
diff = un2 - un1
main = {"two_units_30min": s2, "one_unit_60min": s1,
        "diff_union_mean_pt": s2["cov_union_mean"] - s1["cov_union_mean"],
        "diff_se_pt": float(np.sqrt(un2.var(ddof=1) / RUNS + un1.var(ddof=1) / RUNS)),
        "sd_two_pt": float(un2.std(ddof=1)), "sd_one_pt": float(un1.std(ddof=1)),
        "two_overlap_if_unrelated_pct": s2["cov_part1_mean"] * s2["cov_part2_mean"] / 100,
        "two_overlap_minus_unrelated_pt": s2["overlap_mean"] - s2["cov_part1_mean"] * s2["cov_part2_mean"] / 100,
        "band_0_5m_overlap_diff_pt": s2["band_0〜5m_overlap"] - s1["band_0〜5m_overlap"],
        "band_cov_diff_pt": {name: s2[f"band_{name}_cov"] - s1[f"band_{name}_cov"] for _, _, name in BANDS},
        "later_first1min_minus_all_pt": {"one_second_half": s1["later_first1min_already_pct"] - s1["later_all_already_pct"],
                                         "two_second_unit": s2["later_first1min_already_pct"] - s2["later_all_already_pct"]},
        "scene_guide_from_brief_40runs": {"two_units_30min": 73.87, "one_unit_60min": 74.82},
        "band_share_of_sweepable": {name: 100 * m.sum() / base.n_sweep for name, m in bands}}
pd.DataFrame({"run": np.arange(1, RUNS + 1), "two_units_union_pct": un2, "two_units_overlap_pct": ov2,
              "one_unit_60min_pct": un1, "one_unit_halves_overlap_pct": ov1}
             ).to_csv(DATA / "runs_main.csv", index=False, float_format="%.6f")
band_rows = []
for name, m in bands:
    band_rows.append({"band": name, "cells": int(m.sum()), "share_of_sweepable_pct": 100 * m.sum() / base.n_sweep,
                      "two_overlap_pct": s2[f"band_{name}_overlap"], "one_overlap_pct": s1[f"band_{name}_overlap"],
                      "two_cov_pct": s2[f"band_{name}_cov"], "one_cov_pct": s1[f"band_{name}_cov"]})
band_df = pd.DataFrame(band_rows)
band_df.to_csv(RES / "by_band.csv", index=False, float_format="%.6f")

# ---------------- 確かめ：置き方を変える（どれも種1763で作り直した200回ずつ） ----------------
far_dock = (194, 5)
rob_rows = [{"setting": "2台30分と1台60分（既定）", "two": s2["cov_union_mean"], "one": s1["cov_union_mean"],
             "two_overlap": s2["overlap_mean"], "one_overlap": s1["overlap_mean"]}]
for name, mins, start2, sp in [("2台15分と1台30分", 15, None, math.pi / 2),
                               ("2台60分と1台120分", 60, None, math.pi / 2),
                               ("2台目を右下の隅（194,5）から", 30, far_dock, math.pi / 2),
                               ("跳ね返りの振れ ±45度", 30, None, math.pi / 4)]:
    t2, _, _ = stats(two_units(base, mins, start2=start2, spread=sp), base, bands)
    if start2 is not None:
        t1 = s1
    else:
        t1, _, _ = stats(one_unit(base, mins, spread=sp), base, bands)
    rob_rows.append({"setting": name, "two": t2["cov_union_mean"], "one": t1["cov_union_mean"],
                     "two_overlap": t2["overlap_mean"], "one_overlap": t1["overlap_mean"]})
rob = pd.DataFrame(rob_rows)
rob["diff_pt"] = rob["two"] - rob["one"]
rob.to_csv(RES / "robustness.csv", index=False, float_format="%.6f")

rounded = {"two": {k: r2(v) for k, v in s2.items() if not k.endswith("_cells")},
           "one": {k: r2(v) for k, v in s1.items() if not k.endswith("_cells")},
           "diff_union_pt": r2(main["diff_union_mean_pt"]), "diff_se_pt": r2(main["diff_se_pt"]),
           "sd_two_pt": r2(main["sd_two_pt"]), "sd_one_pt": r2(main["sd_one_pt"]),
           "two_overlap_if_unrelated_pct": r2(main["two_overlap_if_unrelated_pct"]),
           "two_overlap_minus_unrelated_pt": r2(main["two_overlap_minus_unrelated_pt"]),
           "band_0_5m_overlap_diff_pt": r2(main["band_0_5m_overlap_diff_pt"]),
           "band_cov_diff_pt": {k: r2(v) for k, v in main["band_cov_diff_pt"].items()},
           "later_first1min_minus_all_pt": {k: r2(v) for k, v in main["later_first1min_minus_all_pt"].items()},
           "later_first1min_cells": {"two": r2(s2["later_first1min_cells"]), "one": r2(s1["later_first1min_cells"])},
           "band_share_pct": {k: r2(v) for k, v in main["band_share_of_sweepable"].items()},
           "robust": {r["setting"]: {"two": r2(r["two"]), "one": r2(r["one"]), "diff": r2(r["diff_pt"]),
                                     "two_overlap": r2(r["two_overlap"]), "one_overlap": r2(r["one_overlap"])}
                      for _, r in rob.iterrows()}}
out = {"field_seed": 1761, "scene_seed": SEED, "runs": RUNS, "field_check": chk,
       "field_check_match": chk["shelf_left_x"] == [1, 114, 158] and chk["sweepable_cells"] == 19638
       and chk["unreachable_cells"] == 14 and chk["reachable_centers"] == 18719 and chk["max_steps_from_dock"] == 193,
       "far_dock_reachable": bool(base.reach[far_dock]), "main": main, "rounded": json.loads(json.dumps(rounded))}
with open(RES / "a1763_main.json", "w", encoding="utf-8") as fp:
    json.dump(out, fp, ensure_ascii=False, indent=1)

# ---------------- 図 ----------------
fig, ax = plt.subplots(figsize=(8.6, 3.6))
rows = [("1台で60分\n（前半30分・後半30分）", s1, "前半だけ", "後半だけ"), ("2台で30分ずつ", s2, "1台目だけ", "2台目だけ")]
for i, (lab, s, l1, l2) in enumerate(rows):
    left = 0
    for key, col, nm in (("only1_mean", LIGHT, l1), ("overlap_mean", ORANGE, "両方"), ("only2_mean", BLUE, l2),
                         ("left_mean", "#e8e7e3", "残り")):
        v = s[key]
        ax.barh(i, v, left=left, color=col, edgecolor="white", height=.6)
        ax.text(left + v / 2, i, f"{nm}\n{r2(v):.2f}%", ha="center", va="center", fontsize=8.6,
                color="white" if col in (BLUE, ORANGE) else INK)
        left += v
ax.set_yticks([0, 1]); ax.set_yticklabels([r[0] for r in rows])
ax.set_xlim(0, 100); ax.set_xlabel("掃けるマス（19,638マス）に対する割合（%、200回の平均）")
ax.set_title(f"掃けた割合：1台60分 {r2(s1['cov_union_mean']):.2f}%、2台30分 {r2(s2['cov_union_mean']):.2f}%")
save(fig, "a1763_breakdown.png", SRC, y=-0.1)

fig, ax = plt.subplots(figsize=(8.4, 4.2))
x = np.arange(len(BANDS))
ax.bar(x - .2, band_df["one_overlap_pct"], .38, color=LIGHT, label="1台60分：前半と後半の両方で掃いたマス")
ax.bar(x + .2, band_df["two_overlap_pct"], .38, color=ORANGE, label="2台30分：2台とも掃いたマス")
for i in range(len(BANDS)):
    ax.text(x[i] - .2, band_df["one_overlap_pct"][i] + 1, f"{r2(band_df['one_overlap_pct'][i]):.2f}", ha="center", fontsize=8.8)
    ax.text(x[i] + .2, band_df["two_overlap_pct"][i] + 1, f"{r2(band_df['two_overlap_pct'][i]):.2f}", ha="center", fontsize=8.8)
ax.set_xticks(x); ax.set_xticklabels([f"{b}\n（{int(c):,}マス）" for b, c in zip(band_df["band"], band_df["cells"])])
ax.set_ylim(0, max(band_df["two_overlap_pct"].max(), band_df["one_overlap_pct"].max()) * 1.3)
ax.set_xlabel("充電台からのまっすぐの距離"); ax.set_ylabel("帯の掃けるマスのうち、重ねて掃いた割合（%）")
ax.set_title("重ねて掃いたマスの割合を、充電台からの距離で分ける（200回の平均）")
ax.legend(frameon=False, fontsize=9, loc="upper right")
save(fig, "a1763_overlap_by_distance.png", SRC, y=-0.08)

fig, ax = plt.subplots(figsize=(8.4, 4.4))
y = np.arange(len(rob))
ax.barh(y - .2, rob["one"], .38, color=LIGHT, label="1台（2台の合計と同じ時間）")
ax.barh(y + .2, rob["two"], .38, color=BLUE, label="2台（同じ時間を半分ずつ）")
for i in range(len(rob)):
    ax.text(rob["one"][i] + .8, y[i] - .2, f"{r2(rob['one'][i]):.2f}%", va="center", fontsize=8.8)
    ax.text(rob["two"][i] + .8, y[i] + .2, f"{r2(rob['two'][i]):.2f}%（差{r2(rob['diff_pt'][i]):+.2f}）", va="center", fontsize=8.8)
ax.set_yticks(y); ax.set_yticklabels(rob["setting"]); ax.invert_yaxis()
ax.set_xlim(0, 128); ax.set_xlabel("掃けた割合（%、200回の平均）")
ax.set_title("置き方を変えたときの、2台と1台の掃けた割合")
ax.set_xticks([0, 20, 40, 60, 80, 100])
ax.legend(frameon=False, fontsize=9, loc="upper center", bbox_to_anchor=(0.45, -0.16), ncol=2)
save(fig, "a1763_robustness.png", SRC, y=-0.1)

print(json.dumps(rounded, ensure_ascii=False))
print("sec", round(time.time() - T0, 1))
