"""1751 処理が1件終わるたびに0.001MBずつ返らない漏れを、10分の試験で見つけられるのか"""
import json, time
import numpy as np
import pandas as pd
from common import (plt, save, RES, DATA, BLUE, ORANGE, GRAY, INK, LIGHT, GREEN, iter_field, release_time,
                    usage_steps, step_stats, value_at, FieldCheck, q_inv, COUNT_FROM, T_MS)

t0 = time.time()
SRC = "出典：作成者が置いた架空のアプリと処理の列（企画80の共通の場、場の種1749）。漏れは作成者が置いた値"
LEAKS = [0.001, 0.01]                       # 1件終わるたびに返らずに残る量（MB）。既定0.001、確かめ0.01
TESTS = {"10min": 600, "20min": 1200, "30min": 1800, "59min": 3540}   # 60秒から数えた試験の長さ（秒）。本文は10分と59分
PEEK_OFF = 370                              # 毎秒 x.370秒にのぞく
fc = FieldCheck()
rows = []
ex = None
for h, (t, s, d) in enumerate(iter_field()):
    R = release_time(t, d)
    tu, v = usage_steps(t, s, R)
    mx, mn = step_stats(tu, v)
    fc.add(t, s, d, mx, mn)
    Rs = np.sort(R)
    row = {"hour": h + 1, "n_released_by_end": int(np.searchsorted(Rs, T_MS - 1, side="right"))}
    for name, L in TESTS.items():
        times = 1000 * np.arange(60, 60 + L, dtype=np.int64) + PEEK_OFF
        x = times / 1000.0
        y0 = value_at(tu, v, times).astype(np.float64)
        cnt = np.searchsorted(Rs, times, side="right").astype(np.float64)   # その時刻までに返った（終わって片付いた）件数
        xc = x - x.mean()
        row[f"slope_{name}_noleak"] = float((xc * (y0 - y0.mean())).sum() / (xc * xc).sum())
        for lk in LEAKS:
            y = y0 + lk * cnt
            row[f"slope_{name}_leak{lk}"] = float((xc * (y - y.mean())).sum() / (xc * xc).sum())
        if h == 0 and name == "10min":
            ex = {"x": x, "y0": y0, "y1": y0 + LEAKS[0] * cnt}
    rows.append(row)
check, true_mean, true_max = fc.result()
df = pd.DataFrame(rows)
df.to_csv(DATA / "hourly_slopes.csv", index=False)

res = {}
for name in TESTS:
    s0 = df[f"slope_{name}_noleak"].to_numpy()
    thr = float(q_inv(s0, 0.95))
    r = {"test_seconds": TESTS[name], "n_points": TESTS[name], "threshold_q95_noleak_mb_per_s": thr,
         "noleak_slope_mean": float(s0.mean()), "noleak_slope_sd": float(s0.std(ddof=1)),
         "noleak_over_threshold_pct": float((s0 > thr).mean() * 100)}
    for lk in LEAKS:
        s1 = df[f"slope_{name}_leak{lk}"].to_numpy()
        r[f"leak{lk}"] = {"detected_pct": float((s1 > thr).mean() * 100), "slope_mean": float(s1.mean()),
                          "slope_sd": float(s1.std(ddof=1)), "slope_diff_mean": float((s1 - s0).mean()),
                          "slope_diff_min": float((s1 - s0).min()), "slope_diff_max": float((s1 - s0).max()),
                          "leak_slope_over_noleak_sd": float((s1 - s0).mean() / s0.std(ddof=1)),
                          "leak_mb_over_test_mean": float(((s1 - s0) * TESTS[name]).mean())}
    res[name] = r
leak_end = {f"leak{lk}_mb_at_hour_end_mean": float((df.n_released_by_end * lk).mean()) for lk in LEAKS}
main = {"field_check": check, "peek_offset_ms": PEEK_OFF, "by_test": res, "leak_at_hour_end": leak_end,
        "formula_leak_slope_mb_per_s": {f"leak{lk}": lk * 20 for lk in LEAKS},
        "true_usage_mean_mb": float(true_mean.mean()), "true_max_mean_mb": float(true_max.mean())}
json.dump(main, open(RES / "a1751_main.json", "w"), ensure_ascii=False, indent=1)
out = []
for name, r in res.items():
    for lk in LEAKS:
        out.append({"test": name, "seconds": r["test_seconds"], "leak_mb": lk, "threshold": r["threshold_q95_noleak_mb_per_s"],
                    "noleak_sd": r["noleak_slope_sd"], "detected_pct": r[f"leak{lk}"]["detected_pct"],
                    "slope_diff_mean": r[f"leak{lk}"]["slope_diff_mean"]})
pd.DataFrame(out).to_csv(RES / "detect_by_test.csv", index=False)

# 図1：傾きの分かれ方（10分と59分、漏れなし・0.001MB）
fig, axs = plt.subplots(1, 2, figsize=(11, 4.2))
for ax, name, ttl in [(axs[0], "10min", "10分の試験（600点）"), (axs[1], "59min", "59分の試験（3,540点）")]:
    s0 = df[f"slope_{name}_noleak"]; s1 = df[f"slope_{name}_leak0.001"]
    lo = min(s0.min(), s1.min()); hi = max(s0.max(), s1.max())
    bins = np.linspace(lo, hi, 36)
    ax.hist(s0, bins=bins, histtype="stepfilled", alpha=0.45, color=GRAY, label="漏れなし")
    ax.hist(s1, bins=bins, histtype="step", lw=1.8, color=ORANGE, label="漏れ0.001MB")
    thr = res[name]["threshold_q95_noleak_mb_per_s"]
    ax.axvline(thr, color=INK, lw=1.2, ls="--")
    ax.set_title(f"{ttl}：見つけた割合 {res[name]['leak0.001']['detected_pct']:.2f}%", fontsize=11)
    ax.set_xlabel("傾き（MB/秒）"); ax.set_ylabel("時間の数（200時間）"); ax.set_ylim(0, None)
    ax.legend(frameon=False, fontsize=9)
fig.suptitle("点線＝漏れなしの200時間の傾きの95%点（これを超えたら見つけたと数える）", fontsize=11, y=1.04)
save(fig, "a1751_slope_hist.png", SRC + "。毎秒 x.370秒にのぞいた値に直線を当てた")

# 図2：試験の長さと見つけた割合
fig, ax = plt.subplots(figsize=(8, 4.2))
names = list(TESTS); xs = np.arange(len(names)); w = 0.38
for k, (lk, c) in enumerate([(0.001, ORANGE), (0.01, BLUE)]):
    vals = [res[n][f"leak{lk}"]["detected_pct"] for n in names]
    ax.bar(xs + (k - 0.5) * w, vals, w, color=c, label=f"漏れ{lk}MB")
    for i, vv in enumerate(vals):
        ax.text(xs[i] + (k - 0.5) * w, vv + 1, f"{vv:.1f}%", ha="center", fontsize=8.5)
ax.axhline(5, color=GRAY, lw=1, ls="--", label="漏れなしで線を超える5%（作りどおり）")
ax.set_xticks(xs, ["10分", "20分", "30分", "59分"]); ax.set_ylim(0, 135); ax.set_yticks(range(0, 101, 20))
ax.set_ylabel("見つけた割合（%、200時間）"); ax.set_xlabel("試験の長さ（60秒から）")
ax.legend(frameon=False, loc="upper left", ncol=2, fontsize=9.5); ax.set_title("試験が長いほど、小さい漏れも見つかる")
save(fig, "a1751_detect_by_length.png", SRC)

# 図3：1時間目の10分の試験でのぞいた値
fig, ax = plt.subplots(figsize=(9, 4.2))
ax.plot(ex["x"], ex["y0"], color=GRAY, lw=0.8, label="漏れなし")
ax.plot(ex["x"], ex["y1"], color=ORANGE, lw=0.8, alpha=0.8, label="漏れ0.001MB")
for y, c in [(ex["y0"], INK), (ex["y1"], ORANGE)]:
    b = np.polyfit(ex["x"], y, 1); ax.plot(ex["x"], np.polyval(b, ex["x"]), color=c, lw=1.6, ls="--")
ax.set_xlabel("時刻（秒）"); ax.set_ylabel("のぞいた使用量（MB）"); ax.set_ylim(0, None); ax.set_xlim(60, 660)
ax.legend(frameon=False, loc="lower right"); ax.set_title("1時間目の10分：漏れの分は振れの中に埋もれる（破線は当てた直線）")
save(fig, "a1751_example_10min.png", SRC)

print(json.dumps({"check": check["all_match"], **{n: {"thr": res[n]["threshold_q95_noleak_mb_per_s"], "d1": res[n]["leak0.001"]["detected_pct"], "d10": res[n]["leak0.01"]["detected_pct"]} for n in TESTS}}, ensure_ascii=False))
print("sec", round(time.time() - t0, 1))
