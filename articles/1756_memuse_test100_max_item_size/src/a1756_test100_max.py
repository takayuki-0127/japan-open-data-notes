"""1756 試験で100件だけ流して1件の量の最大を見ると、本番の1時間に来る1件の最大をどれだけ低く見るのか（メモリの使用量）
共通の場（種1749）の200時間と、場面の乱数（種1756）で引いた試験の量をくらべる。"""
import json, time
from statistics import NormalDist
import numpy as np
import pandas as pd
from common import (plt, save, FIG, RES, DATA, BLUE, ORANGE, GRAY, INK, LIGHT, GREEN,
                    make_field, field_check, q_inv, r_half_up, SKIP_MS, N_HOURS)

T0 = time.time()
SRC = "出典：架空のアプリと処理の列（作成者が乱数で作成、共通の場 seed 1749、場面 seed 1756、企画80 場面8）"
SCENE_SEED = 1756
N_TESTS = [100, 1000, 10000]   # 100件が場面の値、1,000件・10,000件は確かめ
REPS = 200


def size_of(z):
    """共通の場と同じ量の式（1MB単位に切り上げ）"""
    return np.ceil(np.exp(np.log(20) + 0.8 * z)).astype(np.int64)


def median_max(n):
    """n 件の量の最大の中央値（式どおり）：量の式に、標準正規の 0.5^(1/n) 点を入れて切り上げた値"""
    zq = NormalDist().inv_cdf(0.5 ** (1.0 / n))
    return int(np.ceil(np.exp(np.log(20) + 0.8 * zq)))


hours = make_field()
fc, _, _ = field_check(hours)

# 本番：場の各時間の60秒以後に来た処理の1件の最大
hmax, hn, all_w = [], [], []
for t, s, d in hours:
    w = s[t >= SKIP_MS]
    hmax.append(int(w.max())); hn.append(int(w.size)); all_w.append(w)
hmax = np.array(hmax); hn = np.array(hn)
all_w = np.sort(np.concatenate(all_w))

# 試験：場面の乱数1つから、100件×200回 → 1,000件×200回 → 10,000件×200回の順に引く
rng = np.random.default_rng(SCENE_SEED)
tests = {}
for n in N_TESTS:
    tests[n] = np.array([int(size_of(rng.standard_normal(n)).max()) for _ in range(REPS)])

rows = []
summary = {}
for n in N_TESTS:
    tm = tests[n]
    # 同じ番号の時間どうし（試験 i 回目と場の i 時間目）
    ratio = tm / hmax
    over_cnt = np.array([int((s[t >= SKIP_MS] > tm[i]).sum()) for i, (t, s, d) in enumerate(hours)])
    share_le = np.searchsorted(all_w, tm, side="right") / all_w.size   # 場の全件のうち試験の最大以下の割合
    summary[str(n)] = {
        "test_max_mean": float(tm.mean()), "test_max_q50": q_inv(tm, 0.5), "test_max_q90": q_inv(tm, 0.9),
        "test_max_min": int(tm.min()), "test_max_max": int(tm.max()),
        "median_max_formula": median_max(n),
        "ratio_test_to_hour_mean": float(ratio.mean()),
        "ratio_test_to_hour_q50": q_inv(ratio, 0.5), "ratio_test_to_hour_q90": q_inv(ratio, 0.9),
        "hours_test_ge_hour": int((tm >= hmax).sum()),
        "items_over_test_max_per_hour_mean": float(over_cnt.mean()),
        "items_over_test_max_per_hour_q50": q_inv(over_cnt, 0.5),
        "share_field_items_le_test_max_mean": float(share_le.mean()),
    }
    for i in range(REPS):
        rows.append({"n_test": n, "rep": i + 1, "test_max": int(tm[i]), "hour_max": int(hmax[i]),
                     "ratio": float(ratio[i]), "hour_items_over_test_max": int(over_cnt[i])})

hour_sum = {"hour_max_mean": float(hmax.mean()), "hour_max_q50": q_inv(hmax, 0.5), "hour_max_q90": q_inv(hmax, 0.9),
            "hour_max_min": int(hmax.min()), "hour_max_max": int(hmax.max()),
            "hour_n_mean": float(hn.mean()),
            "median_max_formula_at_mean_n": median_max(int(round(hn.mean()))),
            "field_q99": q_inv(all_w, 0.99), "field_q999": q_inv(all_w, 0.999), "field_q9999": q_inv(all_w, 0.9999),
            "field_median": q_inv(all_w, 0.5), "field_mean": float(all_w.mean()), "field_n": int(all_w.size)}
hour_sum["hour_max_mean_over_field_median"] = hour_sum["hour_max_mean"] / hour_sum["field_median"]

# 件数ごとの最大の中央値（式どおり）の線
curve = pd.DataFrame({"n": [int(x) for x in np.unique(np.round(np.logspace(1, 5, 41)).astype(int))]})
curve["median_max_formula"] = curve["n"].map(median_max)
curve.to_csv(RES / "formula_curve.csv", index=False)

pd.DataFrame(rows).to_csv(RES / "tests_vs_hours.csv", index=False)
pd.DataFrame({"hour": np.arange(1, N_HOURS + 1), "n_after_60s": hn, "max_size": hmax}).to_csv(DATA / "hour_max_size.csv", index=False)

res = {"field_check": fc,
       "scene": "場面8：試験。場面の乱数で量だけを100件引くことを200回（確かめ1,000件・10,000件）。場の各時間の60秒以後に来た処理の1件の最大とくらべる",
       "draw_order": "種1756の生成器1つから、100件×200回 → 1,000件×200回 → 10,000件×200回の順に rng.standard_normal(n) を引く",
       "hour": hour_sum, "tests": summary}
(RES / "a1756_main.json").write_text(json.dumps(res, ensure_ascii=False, indent=1))

# ---- 図1：1件の最大の平均（試験と本番）
labs = ["試験\n100件", "試験\n1,000件", "試験\n10,000件", f"本番の1時間\n（約{r_half_up(hn.mean(), 0):,.0f}件）"]
vals = [summary[str(n)]["test_max_mean"] for n in N_TESTS] + [hour_sum["hour_max_mean"]]
fig, ax = plt.subplots(figsize=(7.4, 4.4))
ax.bar(range(4), vals, color=[BLUE, LIGHT, LIGHT, GRAY])
for i, v in enumerate(vals):
    ax.text(i, v + 10, f"{r_half_up(v, 3):,.3f}MB", ha="center", va="bottom", fontsize=9)
ax.set_xticks(range(4)); ax.set_xticklabels(labs)
ax.set_ylim(0, max(vals) * 1.18)
ax.set_ylabel("1件の量の最大（200回の平均、MB）")
ax.set_title("流した件数と、見える1件の最大")
save(fig, "a1756_max_by_count.png", SRC)

# ---- 図2：200回ずつのちらばり（100件の試験と本番の1時間）
fig, ax = plt.subplots(figsize=(7.6, 4.2))
bins = np.arange(0, 1400, 25)
ax.hist(tests[100], bins=bins, color=BLUE, alpha=0.85, label="試験100件の最大（200回）")
ax.hist(hmax, bins=bins, color=GRAY, alpha=0.7, label="本番の1時間の最大（200時間）")
ax.set_xlabel("1件の量の最大（MB）"); ax.set_ylabel("回数")
ax.legend(frameon=False)
ax.set_title("試験100件の最大と、本番の1時間の最大")
save(fig, "a1756_hist_test100_vs_hour.png", SRC)

# ---- 図3：件数と最大の中央値（式どおり）と、数えた値
fig, ax = plt.subplots(figsize=(7.4, 4.4))
ax.plot(curve["n"], curve["median_max_formula"], color=GRAY, lw=1.5, label="最大の中央値（式どおり）")
ax.scatter(N_TESTS, [summary[str(n)]["test_max_q50"] for n in N_TESTS], color=BLUE, zorder=3, label="試験の最大の中央値（200回）")
ax.scatter([hn.mean()], [hour_sum["hour_max_q50"]], color=ORANGE, zorder=3, label="本番の1時間の最大の中央値（200時間）")
ax.set_xscale("log")
ax.set_ylim(0, None)
ax.set_xlabel("流した件数（目盛りは10倍ごと）"); ax.set_ylabel("1件の量の最大（MB）")
ax.legend(frameon=False, loc="upper left", fontsize=9)
ax.set_xticks([10, 100, 1000, 10000, 100000]); ax.set_xticklabels(["10", "100", "1,000", "1万", "10万"])
ax.set_title("10〜10万件で、件数を10倍にするたびに最大は上に伸びた")
save(fig, "a1756_formula_curve.png", SRC)

print("done", round(time.time() - T0, 1), "sec")
print(json.dumps(hour_sum, ensure_ascii=False))
print(json.dumps(summary, ensure_ascii=False, indent=0))
