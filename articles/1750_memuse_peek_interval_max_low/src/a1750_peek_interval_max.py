"""1750 1秒・10秒・60秒ごとにのぞいた使用量の最大は、本当の最大をどれだけ低く見るのか"""
import json, time
import numpy as np
import pandas as pd
from common import (plt, save, RES, DATA, BLUE, ORANGE, GRAY, INK, LIGHT, GREEN, iter_field, release_time, usage_ms,
                    usage_steps, step_stats, value_at, FieldCheck, q_inv, COUNT_FROM, T_MS)

t0 = time.time()
SRC = "出典：作成者が置いた架空のアプリと処理の列（企画80の共通の場、場の種1749。のぞく時刻は場面の種1750）"
SCENE_SEED = 1750
DELTAS = [1, 10, 60]
FIXED_OFF = 370     # 確かめ：区切りの中ののぞく時刻を x.370秒に固定
rng = np.random.default_rng(SCENE_SEED)
fc = FieldCheck()
rows = []
prof_sum = np.zeros(1000)
argmax_off = np.zeros(1000, dtype=np.int64)
for h, (t, s, d) in enumerate(iter_field()):
    R = release_time(t, d)
    tu, v = usage_steps(t, s, R)
    mx, mn = step_stats(tu, v)
    fc.add(t, s, d, mx, mn)
    u = usage_ms(t, s, R)[COUNT_FROM:]
    assert u.max() == mx
    prof_sum += u.reshape(-1, 1000).mean(0)
    am = int(np.argmax(u)) + COUNT_FROM
    argmax_off[am % 1000] += 1
    row = {"hour": h + 1, "true_max_mb": mx, "true_mean_mb": mn, "true_max_offset_ms": am % 1000,
           "ms_ge90pct_of_max": int((u >= 0.9 * mx).sum()), "ms_ge95pct_of_max": int((u >= 0.95 * mx).sum())}
    for D in DELTAS:
        n = 3540 // D
        off = rng.integers(0, D * 1000, n)
        times = COUNT_FROM + np.arange(n, dtype=np.int64) * D * 1000 + off
        pv = value_at(tu, v, times)
        row[f"peek{D}s_max_mb"] = float(pv.max()); row[f"peek{D}s_ratio"] = float(pv.max() / mx)
        row[f"peek{D}s_mean_mb"] = float(pv.mean())
    for D in DELTAS:
        n = 3540 // D
        times = COUNT_FROM + np.arange(n, dtype=np.int64) * D * 1000 + FIXED_OFF
        pv = value_at(tu, v, times)
        row[f"fixed{D}s_max_mb"] = float(pv.max()); row[f"fixed{D}s_ratio"] = float(pv.max() / mx)
    rows.append(row)
    del u
check, true_mean, true_max = fc.result()
df = pd.DataFrame(rows)
df.to_csv(DATA / "hourly_peek.csv", index=False)

def summ(prefix):
    r = df[f"{prefix}_ratio"].to_numpy(); m = df[f"{prefix}_max_mb"].to_numpy()
    return {"peek_max_mean_mb": float(m.mean()), "ratio_mean": float(r.mean()), "ratio_sd": float(r.std(ddof=1)),
            "ratio_min": float(r.min()), "ratio_q10": float(q_inv(r, .1)), "ratio_q50": float(q_inv(r, .5)),
            "ratio_q90": float(q_inv(r, .9)), "ratio_max": float(r.max()),
            "shortfall_mean_mb": float((df.true_max_mb - m).mean()),
            "hours_ratio_ge95_pct": float((r >= 0.95).mean() * 100), "hours_ratio_lt80_pct": float((r < 0.8).mean() * 100),
            "hours_hit_true_max": int((r == 1.0).sum())}

res = {"random": {f"{D}s": summ(f"peek{D}s") for D in DELTAS}, "fixed_x370": {f"{D}s": summ(f"fixed{D}s") for D in DELTAS}}
for D in DELTAS:
    res["random"][f"{D}s"]["n_peeks_per_hour"] = 3540 // D
    res["random"][f"{D}s"]["peek_mean_of_values_mb"] = float(df[f"peek{D}s_mean_mb"].mean())
prof = prof_sum / len(df)
true = {"true_max_mean_mb": float(true_max.mean()), "true_max_q50_mb": float(q_inv(true_max, .5)),
        "true_max_q90_mb": float(q_inv(true_max, .9)), "true_mean_mean_mb": float(true_mean.mean()),
        "ms_ge90pct_of_max_mean": float(df.ms_ge90pct_of_max.mean()), "ms_ge90pct_of_max_q50": int(q_inv(df.ms_ge90pct_of_max, .5)),
        "ms_ge95pct_of_max_mean": float(df.ms_ge95pct_of_max.mean()), "ms_ge95pct_of_max_q50": int(q_inv(df.ms_ge95pct_of_max, .5)),
        "share_ms_ge90pct_of_max_pct": float(df.ms_ge90pct_of_max.mean() / (T_MS - COUNT_FROM) * 100),
        "true_max_offset_ge900_pct": float(argmax_off[900:].sum() / len(df) * 100),
        "true_max_offset_q50_ms": int(q_inv(df.true_max_offset_ms, .5))}
profile = {"mean_usage_at_offset0_mb": float(prof[0]), "mean_usage_at_offset370_mb": float(prof[370]),
           "mean_usage_at_offset999_mb": float(prof[999]), "mean_usage_all_mb": float(prof.mean())}
main = {"field_check": check, "scene_seed": SCENE_SEED, "true": true, "by_interval": res, "within_second_profile": profile}
json.dump(main, open(RES / "a1750_main.json", "w"), ensure_ascii=False, indent=1)
pd.DataFrame([{"how": k, "interval": D, **v} for k in res for D, v in res[k].items()]).to_csv(RES / "by_interval.csv", index=False)
pd.DataFrame({"offset_ms": np.arange(1000), "mean_usage_mb": prof, "n_hours_true_max_here": argmax_off}).to_csv(RES / "within_second_profile.csv", index=False)

# 図1：のぞく間隔ごとの のぞいた最大÷本当の最大
fig, ax = plt.subplots(figsize=(8, 4.2))
xs = np.arange(3)
rm = [res["random"][f"{D}s"]["ratio_mean"] for D in DELTAS]
lo = [res["random"][f"{D}s"]["ratio_q10"] for D in DELTAS]; hi = [res["random"][f"{D}s"]["ratio_q90"] for D in DELTAS]
ax.bar(xs, rm, 0.55, color=BLUE)
ax.errorbar(xs, rm, yerr=[np.array(rm) - lo, np.array(hi) - rm], fmt="none", ecolor=INK, capsize=6, lw=1)
for i in range(3):
    ax.text(xs[i] + 0.3, rm[i], f"{rm[i]:.4f}", va="center", fontsize=10)
ax.axhline(1, color=GRAY, lw=1, ls="--"); ax.text(2.42, 1.005, "本当の最大＝1", va="bottom", ha="right", fontsize=9, color=GRAY)
ax.set_xticks(xs, [f"{D}秒ごと\n（1時間に{3540 // D:,}回）" for D in DELTAS]); ax.set_ylim(0, 1.08)
ax.set_ylabel("のぞいた最大 ÷ 本当の最大（200時間の平均）")
ax.set_title("のぞく間隔が長いほど、最大を低く見る（線は10%点〜90%点）")
save(fig, "a1750_ratio_by_interval.png", SRC + "。区切りの中のでたらめな時刻に1回ずつのぞいた")

# 図2：1秒の中の平均の使用量（のこぎりの形）
fig, ax = plt.subplots(figsize=(8, 4.2))
ax.plot(np.arange(1000), prof, color=BLUE, lw=1.5)
ax.axvline(FIXED_OFF, color=ORANGE, lw=1, ls="--"); ax.text(FIXED_OFF + 8, prof.min() + 5, "x.370秒", color=ORANGE, fontsize=9)
ax.set_xlabel("1秒の中の時刻（ms、0は片付けの直後）"); ax.set_ylabel("平均の使用量（MB）"); ax.set_xlim(0, 999)
ax.set_ylim(0, prof.max() * 1.1)
ax.set_title("片付けのあと使用量は1秒かけてたまる（200時間の平均）")
save(fig, "a1750_within_second.png", SRC)

# 図3：1時間ごとの比の分かれ方（でたらめにのぞく）
fig, ax = plt.subplots(figsize=(8, 4.2))
bins = np.arange(0.5, 1.0001, 0.02)
for D, c in zip(DELTAS, [BLUE, GREEN, ORANGE]):
    ax.hist(df[f"peek{D}s_ratio"], bins=bins, histtype="step", lw=1.8, color=c, label=f"{D}秒ごと")
ax.set_xlabel("のぞいた最大 ÷ 本当の最大（1時間ごと）"); ax.set_ylabel("時間の数（200時間）"); ax.set_ylim(0, None)
ax.legend(frameon=False, loc="upper left"); ax.set_title("1時間ごとの比の分かれ方")
save(fig, "a1750_ratio_hist.png", SRC)

print(json.dumps({"check": check["all_match"], "random": {k: round(v["ratio_mean"], 4) for k, v in res["random"].items()},
                  "fixed1": res["fixed_x370"]["1s"]["peek_max_mean_mb"]}, ensure_ascii=False))
print("sec", round(time.time() - t0, 1))
