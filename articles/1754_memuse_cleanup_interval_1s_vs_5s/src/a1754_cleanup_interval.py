"""1754 片付けの間隔を1秒から5秒にすると、見かけの使用量の平均と最大はどれだけ増えるか
企画80の共通の場（種1749）の200時間に、片付けの間隔を1・2・5秒（確かめに3・10秒）で当てる。場面の乱数は使わない。"""
import json, time
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from common import (field_hours, FieldCheck, usage_series, max_mean, q_inv, r_half_up, release_time,
                    H_MS, SKIP_MS, BASE_MB, RATE, save, RES, DATA, BLUE, ORANGE, GRAY, INK, LIGHT, GREEN)

T0 = time.time()
SRC = "出典：架空のアプリと処理の列（作成者が乱数で作成、企画80の共通の場 seed 1749）"
MAIN = (1000, 2000, 5000)
ROB = (3000, 10000)
ALL = (1000, 2000, 3000, 5000, 10000)


def bc(idx, w):
    m = idx < H_MS
    return np.bincount(idx[m], weights=w[m], minlength=H_MS)[:H_MS]


def cum_release(end, w, T):
    """各ミリ秒までに片付けで返った量の累計（返る時刻は T の倍数）"""
    rel = release_time(end, T)
    m = rel < H_MS
    C = np.cumsum(np.bincount(rel[m] // T, weights=w[m], minlength=H_MS // T)[:H_MS // T])
    return np.repeat(C, T)


rows, fc, ex = [], FieldCheck(), None
for h, (t, size, dur) in enumerate(field_hours(), start=1):
    end = t + dur; w = size.astype(float)
    S_t = np.cumsum(bc(t, w)); S_e = np.cumsum(bc(end, w))
    run = S_t - S_e
    r = {"hour": h, "n": len(t), "run_mean": float(run[SKIP_MS:].mean())}
    keep = {}
    for T in ALL:
        u = BASE_MB + S_t - cum_release(end, w, T)
        mx, mn = max_mean(u)
        i = SKIP_MS + int(np.argmax(u[SKIP_MS:]))
        r[f"max_{T}"], r[f"mean_{T}"] = mx, mn
        r[f"pend_mean_{T}"] = mn - BASE_MB - r["run_mean"]
        r[f"pend_at_max_{T}"] = float(u[i] - BASE_MB - run[i])
        if T == 1000:
            assert np.array_equal(u, usage_series(t, size, dur))
            fc.add(t, size, dur, mx, mn)
        if h == 1 and T in (1000, 5000):
            keep[T] = u
    if h == 1:
        a = 600_000
        ex = pd.DataFrame({"ms": np.arange(a, a + 20000), "c1s": keep[1000][a:a + 20000], "c5s": keep[5000][a:a + 20000]})
    rows.append(r)

df = pd.DataFrame(rows)
fchk = fc.result()
size_mean = fchk["size_mean_mb_raw"]; dur_mean = fchk["dur_mean_ms_raw"]
run_mean = float(df.run_mean.mean())
out = {}
for T in ALL:
    mx, mn = df[f"max_{T}"], df[f"mean_{T}"]
    out[str(T // 1000) + "s"] = {
        "interval_ms": T, "mean_mb": float(mn.mean()), "max_mean_mb": float(mx.mean()),
        "max_q50_mb": float(q_inv(mx, 0.5)), "max_q90_mb": float(q_inv(mx, 0.9)),
        "max_min_mb": float(mx.min()), "max_max_mb": float(mx.max()),
        "mean_ratio_vs_1s": float((mn / df["mean_1000"]).mean()), "max_ratio_vs_1s": float((mx / df["max_1000"]).mean()),
        "max_ratio_vs_1s_min": float((mx / df["max_1000"]).min()), "max_ratio_vs_1s_max": float((mx / df["max_1000"]).max()),
        "mean_increase_mb": float((mn - df["mean_1000"]).mean()), "max_increase_mb": float((mx - df["max_1000"]).mean()),
        "max1s_plus_mean_increase_mb": float(df["max_1000"].mean() + (mn - df["mean_1000"]).mean()),
        "pending_mean_mb": float(df[f"pend_mean_{T}"].mean()),
        "pending_at_max_mean_mb": float(df[f"pend_at_max_{T}"].mean()),
        # 式の目安：1秒の量（件数×量の平均）×間隔の半分（終わった時刻は片付けの区切りの中でほぼ一様）
        "pending_formula_mb": RATE * size_mean * (T / 1000) / 2,
        "mean_formula_mb": BASE_MB + RATE * size_mean * dur_mean / 1000 + RATE * size_mean * (T / 1000) / 2,
    }
R = r_half_up
res = {"field_check": fchk, "running_mean_mb": run_mean,
       "running_formula_mb": RATE * size_mean * dur_mean / 1000,
       "by_interval": {k: v for k, v in out.items() if v["interval_ms"] in MAIN},
       "robust_by_interval": {k: v for k, v in out.items() if v["interval_ms"] in ROB},
       "rounded": {k: {"mean_mb": R(v["mean_mb"], 3), "max_mean_mb": R(v["max_mean_mb"], 3),
                       "mean_ratio": R(v["mean_ratio_vs_1s"], 3), "max_ratio": R(v["max_ratio_vs_1s"], 3),
                       "mean_increase_pct": R((v["mean_ratio_vs_1s"] - 1) * 100, 2),
                       "max_increase_pct": R((v["max_ratio_vs_1s"] - 1) * 100, 2)} for k, v in out.items()},
       "notes": {"ratio": "同じ時間どうしの比（その間隔の値÷1秒の値）を200時間で平均した",
                 "formula": "pending_formula_mb・mean_formula_mb は目安の式（作りどおりの近似）。数えた値と並べるためのもの"}}
pd.DataFrame([{"interval_s": v["interval_ms"] // 1000, **{k: v[k] for k in v if k != "interval_ms"}} for v in out.values()]) \
    .to_csv(RES / "by_interval.csv", index=False, float_format="%.6f")
df.to_csv(DATA / "hourly_summary.csv", index=False, float_format="%.6f")
ex.to_csv(RES / "hour1_excerpt_20s.csv", index=False, float_format="%.1f")

# 図1：1時間目の600〜620秒
fig, ax = plt.subplots(figsize=(8, 4))
x = (ex.ms - ex.ms.iloc[0]) / 1000 + 600
ax.plot(x, ex.c5s, color=ORANGE, lw=0.8, label="5秒ごとに片付け")
ax.plot(x, ex.c1s, color=BLUE, lw=0.8, label="1秒ごとに片付け（共通の場）")
ax.set_ylim(0, None); ax.set_xlabel("1時間目の秒"); ax.set_ylabel("使用量（MB）")
ax.set_title("片付けの間隔で変わる見かけの使用量（1時間目の20秒）")
ax.legend(frameon=False, fontsize=9, loc="upper left")
save(fig, "a1754_excerpt_20s.png", SRC)

# 図2：平均と最大（200時間の平均）
fig, ax = plt.subplots(figsize=(7.5, 4))
ks = ["1s", "2s", "5s"]; xx = np.arange(3)
vm = [out[k]["mean_mb"] for k in ks]; vx = [out[k]["max_mean_mb"] for k in ks]
b1 = ax.bar(xx - 0.2, vm, 0.4, color=LIGHT, label="使用量の平均")
b2 = ax.bar(xx + 0.2, vx, 0.4, color=ORANGE, label="使用量の最大（1時間ごとの最大の平均）")
for b, v in list(zip(b1, vm)) + list(zip(b2, vx)):
    ax.text(b.get_x() + b.get_width() / 2, v + 50, f"{R(v, 3):,.3f}", ha="center", fontsize=8)
ax.set_xticks(xx); ax.set_xticklabels(["1秒ごと\n（共通の場）", "2秒ごと", "5秒ごと"]); ax.set_ylabel("MB")
ax.set_ylim(0, max(vx) * 1.15); ax.set_title("片付けの間隔と使用量（200時間）")
ax.legend(frameon=False, fontsize=9, loc="upper left")
save(fig, "a1754_mean_max_bars.png", SRC)

# 図3：間隔ごとの比（1秒に対する倍率）、確かめの3秒・10秒を含む
fig, ax = plt.subplots(figsize=(7.5, 4))
ks = ["1s", "2s", "3s", "5s", "10s"]; xx = np.arange(5)
vm = [out[k]["mean_ratio_vs_1s"] for k in ks]; vx = [out[k]["max_ratio_vs_1s"] for k in ks]
b1 = ax.bar(xx - 0.2, vm, 0.4, color=LIGHT, label="平均の倍率")
b2 = ax.bar(xx + 0.2, vx, 0.4, color=ORANGE, label="最大の倍率")
for b, v in list(zip(b1, vm)) + list(zip(b2, vx)):
    ax.text(b.get_x() + b.get_width() / 2, v + 0.08, f"{R(v, 3):.3f}", ha="center", fontsize=8)
ax.set_xticks(xx); ax.set_xticklabels(["1秒", "2秒", "3秒\n（確かめ）", "5秒", "10秒\n（確かめ）"])
ax.set_xlabel("片付けの間隔"); ax.set_ylabel("1秒ごとに対する倍率")
ax.set_ylim(0, max(vm + vx) * 1.15); ax.set_title("間隔を延ばすと、平均も最大も増える")
ax.legend(frameon=False, fontsize=9, loc="upper left")
save(fig, "a1754_ratio_by_interval.png", SRC + "。倍率は同じ時間どうしの比を200時間で平均", y=-0.1)

RUN_SEC = round(time.time() - T0, 1)  # 所要は results に書かない（流し直しで一致させるため）
with open(RES / "a1754_main.json", "w", encoding="utf-8") as f:
    json.dump(res, f, ensure_ascii=False, indent=1)
print(fchk["all_match"], json.dumps(res["rounded"], ensure_ascii=False), RUN_SEC)
