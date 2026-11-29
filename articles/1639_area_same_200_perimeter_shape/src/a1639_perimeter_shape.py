"""A1639 同じ 200㎡ でも、細長い形ほど周りの長さはどれだけ長くなり、面積から周りの長さを見込むとどれだけ外れるのか。
企画70の共通の場（床E：同じ200㎡で縦横の比を変えた細長い床、区画群A：展示会の区画40個、床B：L字の床、巻き尺の誤差）。seed 1639"""
import time, json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from common import save, RES, DATA, BLUE, ORANGE, GRAY, INK, LIGHT, GREEN

T0 = time.time()
SEED = 1639
rng = np.random.default_rng(SEED)
SRC = "出典：架空の倉庫の床・展示会の区画（作成者が置いた形と乱数、seed 1639）"
AREA = 200.0
SD_TAPE = 2.0        # 巻き尺の1回ごとの誤差（mm）
N_REP = 1000         # 倉庫の床40枚の作り直し


def per(s, l):
    return 2 * (s + l)


main = {"area_m2": AREA}
# ---- 1. 200㎡ の長方形：周りの長さと「正方形とみなした見込み 4√A」（式どおり） ----
sq = np.sqrt(AREA)
shapes = [(sq, sq), (10, 20), (8, 25), (5, 40), (4, 50), (2.5, 80), (2, 100)]
rows = []
for s, l in shapes:
    P = per(s, l)
    rows.append({"short_m": round(s, 4), "long_m": round(l, 4), "ratio": round(l / s, 4), "perimeter_m": round(P, 4),
                 "est_square_m": round(4 * sq, 4), "err_square_pct": round((4 * sq / P - 1) * 100, 2),
                 "perim_over_square": round(P / (4 * sq), 4),
                 "area_from_perim_m2": round((P / 4) ** 2, 2), "area_from_perim_times": round((P / 4) ** 2 / AREA, 3)})
r200 = pd.DataFrame(rows)
r200.to_csv(RES / "rect200.csv", index=False)
main["check_formula_maxdiff_m"] = round(float(max(abs(per(s_, l_) - 2 * np.sqrt(AREA) * (np.sqrt(l_ / s_) + np.sqrt(s_ / l_))) for s_, l_ in shapes)), 10)
main["rect200"] = rows

# ---- 2. 区画群A（40個）から「周り÷√面積」の係数を決める ----
combos = [(w, d) for w in [3, 4, 5, 6] for d in [3, 4]]
idx = rng.integers(0, len(combos), 40)
bo = pd.DataFrame([{"booth": i + 1, "w_m": combos[k][0], "d_m": combos[k][1]} for i, k in enumerate(idx)])
bo["area_m2"] = bo.w_m * bo.d_m
bo["perimeter_m"] = per(bo.w_m, bo.d_m)
bo["ratio"] = (np.maximum(bo.w_m, bo.d_m) / np.minimum(bo.w_m, bo.d_m)).round(4)
bo.to_csv(DATA / "booths.csv", index=False)
K = float((bo.perimeter_m / np.sqrt(bo.area_m2)).mean())
main["booth_k"] = round(K, 4)
main["booth_k_min"] = round(float((bo.perimeter_m / np.sqrt(bo.area_m2)).min()), 4)
main["booth_k_max"] = round(float((bo.perimeter_m / np.sqrt(bo.area_m2)).max()), 4)
main["booth_ratio_max"] = float(bo.ratio.max())
be = K * np.sqrt(bo.area_m2)
main["booth_fit_err_pct_maxabs"] = round(float((np.abs(be / bo.perimeter_m - 1)).max() * 100), 2)
main["booth_total_area"] = float(bo.area_m2.sum())
main["booth_total_perim"] = float(bo.perimeter_m.sum())
main["booth_total_est_each"] = round(float(be.sum()), 2)
main["booth_total_est_lump"] = round(float(K * np.sqrt(bo.area_m2.sum())), 2)
main["booth_total_est_lump_times"] = round(float(bo.perimeter_m.sum() / (K * np.sqrt(bo.area_m2.sum()))), 3)
main["sqrt40"] = round(float(np.sqrt(40)), 4)

# 係数 K を 200㎡ の長方形とL字の床Bに当てる
for r in main["rect200"]:
    r["est_booth_k_m"] = round(K * sq, 4)
    r["err_booth_k_pct"] = round((K * sq / r["perimeter_m"] - 1) * 100, 2)
r200 = pd.DataFrame(main["rect200"]); r200.to_csv(RES / "rect200.csv", index=False)
LB_P = per(12, 9)      # L字（12m×9m から4m×3m を角で欠く）の周りは外側の長方形と同じ 42m
LB_A = 12 * 9 - 4 * 3
main["floorB"] = {"area_m2": LB_A, "perimeter_m": LB_P, "est_square_m": round(4 * np.sqrt(LB_A), 4),
                  "err_square_pct": round((4 * np.sqrt(LB_A) / LB_P - 1) * 100, 2),
                  "est_booth_k_m": round(K * np.sqrt(LB_A), 4), "err_booth_k_pct": round((K * np.sqrt(LB_A) / LB_P - 1) * 100, 2)}

# ---- 3. 倉庫の床40枚（どれも200㎡、短い辺 2〜10m）：1枚ずつの外れと合計の外れ ----
def make_floors(rng, lo=2.0, hi=10.0, n=40):
    s = np.round(rng.uniform(lo, hi, n), 1)
    return s, AREA / s


s, l = make_floors(rng)
fl = pd.DataFrame({"floor": np.arange(1, 41), "short_m": s, "long_m": l.round(4), "ratio": (l / s).round(4),
                   "perimeter_m": per(s, l).round(4)})
fl["est_booth_k_m"] = round(K * sq, 4)
fl["err_pct"] = ((fl.est_booth_k_m / fl.perimeter_m - 1) * 100).round(2)
# 巻き尺で2辺を測って出した周り（1mm 単位、誤差 標準偏差2mm）
ts = np.round(s * 1000 + rng.normal(0, SD_TAPE, 40)) / 1000
tl = np.round(l * 1000 + rng.normal(0, SD_TAPE, 40)) / 1000
fl["tape_perimeter_m"] = per(ts, tl).round(4)
fl["tape_err_mm"] = ((fl.tape_perimeter_m - fl.perimeter_m) * 1000).round(1)
fl.to_csv(DATA / "floors.csv", index=False)
main["floors40"] = {"total_perim": round(float(fl.perimeter_m.sum()), 2), "total_est_each": round(float(K * sq * 40), 2),
                    "total_est_each_err_pct": round(float((K * sq * 40 / fl.perimeter_m.sum() - 1) * 100), 2),
                    "total_est_lump": round(float(K * np.sqrt(AREA * 40)), 2),
                    "total_est_lump_err_pct": round(float((K * np.sqrt(AREA * 40) / fl.perimeter_m.sum() - 1) * 100), 2),
                    "err_pct_min": float(fl.err_pct.min()), "err_pct_max": float(fl.err_pct.max()),
                    "err_pct_median": float(fl.err_pct.median()),
                    "share_err_below_m20": round(float((fl.err_pct < -20).mean() * 100), 1),
                    "perim_min": float(fl.perimeter_m.min()), "perim_max": float(fl.perimeter_m.max()),
                    "tape_err_mm_maxabs": float(fl.tape_err_mm.abs().max())}

# ---- 4. 確かめ：係数を決めた形の組 × 倉庫の床の細長さの幅（各 N_REP 回作り直し） ----
refs = {"正方形だけ（k=4）": [(1, 1)],
        "区画群A（比1〜2）": None,
        "比1〜4の長方形": [(1, q) for q in [1, 1.5, 2, 2.5, 3, 3.5, 4]]}
ranges = [(5.0, 10.0), (2.0, 10.0), (2.0, 5.0)]
rob = []
for rname, rs in refs.items():
    if rs is None:
        k = K
    else:
        k = float(np.mean([per(a, b) / np.sqrt(a * b) for a, b in rs]))
    for lo, hi in ranges:
        tot_err, each_med, lump_err = [], [], []
        for _ in range(N_REP):
            s, l = make_floors(rng, lo, hi)
            P = per(s, l)
            tot_err.append((k * sq * 40 / P.sum() - 1) * 100)
            each_med.append(np.median((k * sq / P - 1) * 100))
            lump_err.append((k * np.sqrt(AREA * 40) / P.sum() - 1) * 100)
        tot_err = np.array(tot_err)
        rob.append({"ref": rname, "k": round(k, 4), "short_lo": lo, "short_hi": hi,
                    "ratio_hi": round(AREA / lo / lo, 1), "ratio_lo": round(AREA / hi / hi, 1),
                    "total_err_mean_pct": round(float(tot_err.mean()), 2),
                    "total_err_p5_pct": round(float(np.percentile(tot_err, 5)), 2),
                    "total_err_p95_pct": round(float(np.percentile(tot_err, 95)), 2),
                    "each_median_err_mean_pct": round(float(np.mean(each_med)), 2),
                    "lump_err_mean_pct": round(float(np.mean(lump_err)), 2)})
rb = pd.DataFrame(rob)
rb.to_csv(RES / "robust.csv", index=False)
main["robust_total_err_range"] = [float(rb.total_err_mean_pct.min()), float(rb.total_err_mean_pct.max())]
main["robust_lump_err_range"] = [float(rb.lump_err_mean_pct.min()), float(rb.lump_err_mean_pct.max())]

# ---- 式の曲線 ----
ratio = np.exp(np.linspace(0, np.log(60), 200))
curve = pd.DataFrame({"ratio": ratio.round(4), "perimeter_m": (2 * sq * (np.sqrt(ratio) + 1 / np.sqrt(ratio))).round(4)})
curve.to_csv(RES / "curve.csv", index=False)

# ---- 図1：細長さと周りの長さ ----
fig, ax = plt.subplots(figsize=(7.4, 4.3))
ax.plot(curve.ratio, curve.perimeter_m, color=BLUE, lw=2, label="200㎡ の長方形の周り（式どおり）")
ax.axhline(4 * sq, color=ORANGE, lw=1.5, ls="--", label=f"正方形とみなした見込み 4√200＝{round(4*sq,4)}m")
ax.axhline(K * sq, color=GREEN, lw=1.2, ls=":", label=f"区画群Aの係数で見込む {round(K,4)}×√200＝{round(K*sq,4)}m")
for r in rows[1:]:
    ax.plot(r["ratio"], r["perimeter_m"], "o", color=INK, ms=5)
    ax.annotate(f'{r["short_m"]:g}m×{r["long_m"]:g}m\n{r["perimeter_m"]:g}m', (r["ratio"], r["perimeter_m"]),
                textcoords="offset points", xytext=(-8, 8), fontsize=8.5, ha="right")
ax.set_xscale("log"); ax.set_xticks([1, 2, 5, 10, 20, 50]); ax.set_xticklabels(["1", "2", "5", "10", "20", "50"])
ax.set_ylim(0, 230)
ax.set_xlabel("長い辺÷短い辺（目盛りは対数）"); ax.set_ylabel("周りの長さ（m）")
ax.set_title("同じ200㎡でも、周りの長さは形で56.5685m〜204m")
ax.legend(fontsize=8.5, frameon=False, loc="upper left")
save(fig, "a1639_curve.png", SRC)

# ---- 図2：倉庫の床40枚の外れ ----
fs = fl.sort_values("ratio")
fig, ax = plt.subplots(figsize=(8.2, 4.2))
ax.bar(np.arange(40), fs.perimeter_m, color=LIGHT, label="本当の周りの長さ")
ax.axhline(K * sq, color=ORANGE, lw=1.6, label=f"区画群Aの係数で見込んだ周り（{round(K*sq,4)}m、40枚とも同じ）")
ax.set_xticks(np.arange(0, 40, 5)); ax.set_xticklabels([f'{v:g}' for v in fs.ratio.values[::5].round(1)])
ax.set_xlabel("床（長い辺÷短い辺の小さい順。目盛りはその床の比）"); ax.set_ylabel("周りの長さ（m）")
ax.set_ylim(0, 230)
ax.set_title(f"どれも200㎡の倉庫の床40枚：見込みの外れは{main['floors40']['err_pct_max']}%〜{main['floors40']['err_pct_min']}%（本当より短い）")
ax.legend(fontsize=9, frameon=False, loc="upper left")
save(fig, "a1639_floors.png", SRC)

# ---- 図3：合計で見込むと ----
fig, axes = plt.subplots(1, 2, figsize=(9.6, 4.0))
for ax, (ttl, tru, each, lump) in zip(axes, [
        ("区画群A（40個、合計 %g㎡）" % main["booth_total_area"], main["booth_total_perim"], main["booth_total_est_each"], main["booth_total_est_lump"]),
        ("倉庫の床40枚（合計 8,000㎡）", main["floors40"]["total_perim"], main["floors40"]["total_est_each"], main["floors40"]["total_est_lump"])]):
    v = [tru, each, lump]
    ax.bar([0, 1, 2], v, color=[BLUE, LIGHT, ORANGE], width=0.6)
    for i, x in enumerate(v):
        ax.text(i, x, f"{x:,}m", ha="center", va="bottom", fontsize=9)
    ax.set_xticks([0, 1, 2]); ax.set_xticklabels(["本当の合計", "1つずつ\n係数×√面積", "合計の面積で\n係数×√合計"], fontsize=9)
    ax.set_ylim(0, max(v) * 1.15); ax.set_title(ttl, fontsize=11); ax.set_ylabel("周りの長さの合計（m）")
fig.suptitle("周りの長さは、面積のように合計してから見込めない", y=1.02)
save(fig, "a1639_total.png", SRC)

main["run_sec"] = round(time.time() - T0, 1)
with open(RES / "a1639_main.json", "w", encoding="utf-8") as fo:
    json.dump({k: v for k, v in main.items() if k != "run_sec"}, fo, ensure_ascii=False, indent=1)
print(json.dumps(main, ensure_ascii=False))
print(rb.to_string())
print("sec", main["run_sec"])
