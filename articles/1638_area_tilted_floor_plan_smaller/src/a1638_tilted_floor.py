"""A1638 傾いた床を平らな図の上で測ると、本当の広さよりどれだけ小さく出るのか（傾き 5°・15°・30°）。
企画70の共通の場（床E：架空の倉庫の傾いた床、図面 1/100・読みの誤差 標準偏差0.3mm、巻き尺 1mm 単位・誤差 標準偏差2mm）。seed 1638"""
import time, json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from common import save, RES, DATA, BLUE, ORANGE, GRAY, INK, LIGHT, GREEN

T0 = time.time()
SEED = 1638
rng = np.random.default_rng(SEED)
SRC = "出典：架空の倉庫の傾いた床（作成者が置いた形と乱数、seed 1638）"

W, LS = 10.0, 20.0          # 傾いていない向きの幅、斜面に沿った長さ（m）。本当の面積 200㎡
TRUE = W * LS
ANG = [5, 15, 30]
N = 5000
SCALE = 100                 # 図面 1/100
SD_DRAW = 0.3               # 図の上の読みの誤差（mm、標準偏差）
SD_TAPE = 2.0               # 巻き尺の1回ごとの誤差（mm、標準偏差）
SD_ANG = [0.5, 1.0]         # 傾きを角度で読むときの誤差（度、標準偏差）：この場面だけ


def draw_len(true_m, rng, n, sd=SD_DRAW):
    """図面の上で読んだ長さ（m）。図の上の長さ(mm)に読みの誤差を足して100倍"""
    paper = true_m * 1000 / SCALE + rng.normal(0, sd, n)
    return paper * SCALE / 1000


def tape_len(true_m, rng, n):
    """巻き尺で読んだ長さ（m）。1mm 単位で読む"""
    return np.round(true_m * 1000 + rng.normal(0, SD_TAPE, n)) / 1000


def summarize(r):
    """r：測った面積÷本当の面積"""
    p = (r - 1) * 100
    return {"mean_pct": round(float(p.mean()), 4), "sd_pct": round(float(p.std()), 4),
            "p5_pct": round(float(np.percentile(p, 5)), 4), "p95_pct": round(float(np.percentile(p, 95)), 4),
            "within1_pct": round(float((np.abs(p) <= 1).mean() * 100), 2),
            "within05_pct": round(float((np.abs(p) <= 0.5).mean() * 100), 2),
            "below_pct": round(float((p < 0).mean() * 100), 2), "above_pct": round(float((p > 0).mean() * 100), 2)}


rows, keep, main = [], [], {"true_area_m2": TRUE, "width_m": W, "slope_len_m": LS, "n": N, "by_angle": {}}
for a in ANG:
    t = np.radians(a)
    plan_l = LS * np.cos(t)
    rise = LS * np.sin(t)
    f = {"angle": a, "plan_len_m": round(plan_l, 4), "rise_m": round(rise, 4),
         "formula_ratio": round(float(np.cos(t)), 6), "formula_short_pct": round(float((np.cos(t) - 1) * 100), 4),
         "formula_short_m2": round(float(TRUE * (np.cos(t) - 1)), 4)}
    wd = draw_len(W, rng, N); ld = draw_len(plan_l, rng, N)
    A = wd * ld                                           # ①図面のまま
    wt = tape_len(W, rng, N); lt = tape_len(LS, rng, N)
    B = wt * lt                                           # ②巻き尺を床に沿わせる
    C = {}
    for s in SD_ANG:                                      # ③図面÷cos(読んだ角度)
        C[s] = A / np.cos(t + np.radians(rng.normal(0, s, N)))
    h = tape_len(rise, rng, N)                            # ④図面＋高さの差を巻き尺で
    D = wd * np.sqrt(ld ** 2 + h ** 2)
    res = {"A_plan": summarize(A / TRUE), "B_tape": summarize(B / TRUE),
           "C_angle05": summarize(C[0.5] / TRUE), "C_angle10": summarize(C[1.0] / TRUE),
           "D_rise": summarize(D / TRUE)}
    # 図の読みの誤差だけの散らばり（傾きの分を除いた）と、傾きの分の比
    res["A_plan"]["short_over_sd"] = round(float(-(np.cos(t) - 1) * 100 / res["A_plan"]["sd_pct"]), 3)
    main["by_angle"][str(a)] = {**f, **res}
    for k, v in res.items():
        rows.append({"angle": a, "method": k, **{kk: vv for kk, vv in v.items()}})
    keep.append(pd.DataFrame({"angle": a, "draw_w_m": wd.round(5), "draw_l_m": ld.round(5), "tape_w_m": wt, "tape_l_m": lt,
                              "tape_rise_m": h, "area_plan": A.round(4), "area_tape": B.round(4),
                              "area_angle05": C[0.5].round(4), "area_angle10": C[1.0].round(4), "area_rise": D.round(4)}))
pd.DataFrame(rows).to_csv(RES / "methods.csv", index=False)
pd.concat(keep).to_csv(DATA / "measures.csv", index=False)

# ---- 式の曲線：0〜35° ----
deg = np.arange(0, 35.5, 0.5)
curve = pd.DataFrame({"angle": deg, "ratio": np.cos(np.radians(deg)).round(6),
                      "short_pct": ((np.cos(np.radians(deg)) - 1) * 100).round(4),
                      "half_sq_pct": (-(np.radians(deg) ** 2) / 2 * 100).round(4)})
curve.to_csv(RES / "curve.csv", index=False)
main["ratio_15_over_5"] = round(float((1 - np.cos(np.radians(15))) / (1 - np.cos(np.radians(5)))), 3)
main["ratio_30_over_15"] = round(float((1 - np.cos(np.radians(30))) / (1 - np.cos(np.radians(15)))), 3)

# ---- 確かめ1：200㎡ の形と傾く向き × 傾き（①図面のまま、各 N 回） ----
shapes = [(10, 20), (5, 40), (4, 50), (2, 100)]
rob = []
for (s, l) in shapes:
    for along in ["long", "short"]:
        for a in [0] + ANG:
            t = np.radians(a)
            pw, pl = (s, l * np.cos(t)) if along == "long" else (s * np.cos(t), l)
            A = draw_len(pw, rng, N) * draw_len(pl, rng, N)
            r = summarize(A / (s * l))
            rob.append({"short_m": s, "long_m": l, "tilt_along": along, "angle": a, "method": "A_plan", **r})
# ---- 確かめ2：図の読みの誤差の大きさ（10m×20m、①） ----
for sd in [0.15, 0.3, 0.6]:
    for a in [0] + ANG:
        t = np.radians(a)
        A = draw_len(W, rng, N, sd) * draw_len(LS * np.cos(t), rng, N, sd)
        rob.append({"short_m": 10, "long_m": 20, "tilt_along": "long", "angle": a, "method": f"A_plan_sd{sd}", **summarize(A / TRUE)})
# ---- 確かめ3：床の一部だけ傾く（傾く部分の長さの割合 s、①の平均と式） ----
part = []
for sh in [0.25, 0.5, 0.75, 1.0]:
    for a in ANG:
        t = np.radians(a)
        plan_l = LS * (1 - sh) + LS * sh * np.cos(t)
        A = draw_len(W, rng, N) * draw_len(plan_l, rng, N)
        part.append({"slope_share": sh, "angle": a, "formula_short_pct": round(float(sh * (np.cos(t) - 1) * 100), 4),
                     **summarize(A / TRUE)})
pd.DataFrame(rob).to_csv(RES / "robust_shape.csv", index=False)
pd.DataFrame(part).to_csv(RES / "robust_part.csv", index=False)
rb = pd.DataFrame(rob)
main["shape_within1"] = {f"{r.short_m}x{r.long_m}_{r.tilt_along}_{r.angle}": r.within1_pct
                         for r in rb[rb.method == "A_plan"].itertuples()}
main["shape_sd_flat"] = {f"{r.short_m}x{r.long_m}": r.sd_pct
                         for r in rb[(rb.method == "A_plan") & (rb.angle == 0) & (rb.tilt_along == "long")].itertuples()}
pd.DataFrame([{"short_m": 10, "long_m": 20, "slope_along": "long", "true_area_m2": TRUE,
               **{f"plan_len_{a}": round(LS * np.cos(np.radians(a)), 4) for a in ANG},
               **{f"rise_{a}": round(LS * np.sin(np.radians(a)), 4) for a in ANG}}]).to_csv(DATA / "floor.csv", index=False)

# ---- 図1：式の曲線 ----
fig, ax = plt.subplots(figsize=(7.2, 4.2))
ax.plot(curve.angle, curve.short_pct, color=BLUE, lw=2, label="平らな図で出る面積のずれ（式どおり）")
sd10 = main["shape_sd_flat"]["10x20"]
ax.axhspan(-sd10, sd10, color=LIGHT, alpha=0.6, label=f"傾きのない床を図面で測ったときの散らばり（±{sd10}%、標準偏差）")
for a in ANG:
    v = main["by_angle"][str(a)]["formula_short_pct"]
    ax.plot(a, v, "o", color=ORANGE, ms=7)
    ax.annotate(f"{a}°：{v}%", (a, v), textcoords="offset points", xytext=(6, -14 if a < 30 else 6), fontsize=10)
ax.set_xlabel("床の傾き（度）"); ax.set_ylabel("本当の広さとの差（%）")
ax.set_title(f"傾き5°→15°で、ずれは{main['ratio_15_over_5']}倍（10m×20m の床、200㎡、式どおり）")
ax.set_ylim(-15, 1.5); ax.axhline(0, color=GRAY, lw=0.8)
ax.legend(loc="lower left", fontsize=9, frameon=False)
save(fig, "a1638_curve.png", SRC)

# ---- 図2：測り方ごとの散らばり ----
lab = {"A_plan": "①図面のまま", "C_angle10": "③図面÷傾き（角度の読み±1°）", "D_rise": "④図面＋高さの差（巻き尺）", "B_tape": "②巻き尺を床に沿わせる"}
fig, axes = plt.subplots(1, 3, figsize=(11, 4.0), sharey=True)
mdf = pd.concat(keep)
for ax, a in zip(axes, ANG):
    d = mdf[mdf.angle == a]
    cols = ["area_plan", "area_angle10", "area_rise", "area_tape"]
    data = [(d[c] / TRUE - 1) * 100 for c in cols]
    ax.boxplot(data, vert=False, whis=(5, 95), showfliers=False, widths=0.5,
               medianprops=dict(color=ORANGE), boxprops=dict(color=BLUE), whiskerprops=dict(color=BLUE), capprops=dict(color=BLUE))
    ax.axvline(0, color=GRAY, lw=0.8)
    ax.set_yticks([1, 2, 3, 4]); ax.set_yticklabels([lab[k] for k in ["A_plan", "C_angle10", "D_rise", "B_tape"]])
    ax.set_title(f"傾き {a}°"); ax.set_xlabel("本当の広さとの差（%）")
fig.suptitle("測り方ごとの面積のずれ（箱は25〜75%、ひげは5〜95%、各5,000回）", y=1.02)
save(fig, "a1638_methods.png", SRC)

# ---- 図3：200㎡ の形ごとの「±1%に入る割合」（①図面のまま、傾きは長い辺の向き） ----
fig, ax = plt.subplots(figsize=(8, 4.2))
x = np.arange(len(shapes)); wbar = 0.2
for i, (a, c) in enumerate(zip([0] + ANG, [GRAY, LIGHT, BLUE, ORANGE])):
    v = [main["shape_within1"][f"{s}x{l}_long_{a}"] for s, l in shapes]
    ax.bar(x + (i - 1.5) * wbar, v, wbar, color=c, label=f"傾き {a}°")
ax.set_xticks(x); ax.set_xticklabels([f"{s}m×{l}m" for s, l in shapes])
ax.set_ylim(0, 105); ax.set_ylabel("本当の広さの±1%に入った割合（%）")
ax.set_title("図面のまま測ったとき、±1%に入った割合（200㎡ の床、各5,000回）")
ax.legend(fontsize=9, frameon=False, ncol=4, loc="upper right")
save(fig, "a1638_shapes.png", SRC)

main["run_sec"] = round(time.time() - T0, 1)
with open(RES / "a1638_main.json", "w", encoding="utf-8") as fo:
    json.dump({k: v for k, v in main.items() if k != "run_sec"}, fo, ensure_ascii=False, indent=1)
print(json.dumps(main, ensure_ascii=False)[:3000])
print("sec", main["run_sec"])
