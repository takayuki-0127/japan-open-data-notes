"""1765 跳ね返るときにいつも同じ角度で曲がる決まりにすると、同じ道を回り続けて、掃けた割合はどこで頭打ちになるのか？（自動の床掃除）
企画81の共通の場（種1761）＋場面の種1765（比べる相手のでたらめの動き方だけで使う）。"""
import json, math, time
import numpy as np
import matplotlib.pyplot as plt
from common import (make_field, run_field_check, walk_random, walk_fixed_turn, quantile, r, save, W, H,
                    TICKS_PER_MIN, FIG, RES, DATA, BLUE, ORANGE, GRAY, INK, LIGHT, GREEN)

T0 = time.time()
SEED = 1765
RUNS = 200
SRC = "出典：作成者が置いた架空の事務所の床（企画81の共通の場 seed 1761、場面 seed 1765）"

f = make_field()
fc = run_field_check(f)
assert fc["match"], fc
S = int(f["sweepable"].sum())
P = f["P"]
M60, M240, M480, M1440 = 60, 240, 480, 1440
DIRS = [15 * k for k in range(24)]


def theta(deg):
    return math.radians(deg)


def last_increase_min(counts, upto):
    """upto 分までで、掃いたマスの数が最後に増えた分（1分ごとに見る）。0分（時刻0）から増えなければ0"""
    c = counts[:upto]
    last = 0
    prev = None
    for m, v in enumerate(c, start=1):
        if prev is not None and v > prev:
            last = m
        if prev is None and v > 0:
            last = 1
        prev = v
    return last


# ---- 本文：決まった曲がり方（135度、だめなら45度ずつ）、初めの向き24通り、1回を1,440分まで回して途中の分で読む ----
rows = []
curves = {}
covs = {}
for deg in DIRS:
    cov, counts, last_new = walk_fixed_turn(P, M1440 * TICKS_PER_MIN, theta(deg))
    curves[deg] = counts
    covs[deg] = cov
    rows.append({"deg": deg, "pct60": counts[M60 - 1] / S * 100, "pct240": counts[M240 - 1] / S * 100,
                 "pct480": counts[M480 - 1] / S * 100, "pct1440": counts[M1440 - 1] / S * 100,
                 "last_increase_min_240": last_increase_min(counts, M240),
                 "last_new_tick_1440": last_new, "last_new_min_1440": last_new / TICKS_PER_MIN})
p60 = np.array([x["pct60"] for x in rows]); p240 = np.array([x["pct240"] for x in rows])
p480 = np.array([x["pct480"] for x in rows]); p1440 = np.array([x["pct1440"] for x in rows])
lastinc = np.array([x["last_increase_min_240"] for x in rows])
same_60_240 = int(np.sum(np.array([curves[d][M60 - 1] for d in DIRS]) == np.array([curves[d][M240 - 1] for d in DIRS])))
flat_by_180 = int(np.sum(lastinc <= 180))    # 180分から240分まで1マスも増えなかった向き
fixed = {"min60": float(p60.min()), "max60": float(p60.max()), "mean60": float(p60.mean()),
         "q50_60": float(quantile(p60, 0.5)), "q10_60": float(quantile(p60, 0.1)),
         "min240": float(p240.min()), "max240": float(p240.max()), "mean240": float(p240.mean()),
         "q50_240": float(quantile(p240, 0.5)), "q10_240": float(quantile(p240, 0.1)),
         "mean480": float(p480.mean()), "mean1440": float(p1440.mean()), "max1440": float(p1440.max()),
         "dirs_same_60_240": same_60_240, "dirs_flat_180_240": flat_by_180,
         "dirs_flat_before_60": int(np.sum(lastinc <= 60)),
         "dirs_increase_after_240": int(np.sum(p1440 > p240)),
         "dirs_below_50pct_240": int(np.sum(p240 < 50)),
         "range_60_0to180deg": [float(p60[:13].min()), float(p60[:13].max())]}

# ---- 比べる相手：でたらめの動き方（種1765で200回、1回240分） ----
rng = np.random.default_rng(SEED)
rand = []
for i in range(RUNS):
    _, counts, _ = walk_random(rng, P, M240 * TICKS_PER_MIN)
    rand.append(counts)
rand = np.array(rand) / S * 100
r60, r240 = rand[:, M60 - 1], rand[:, M240 - 1]
random_ = {"mean60": float(r60.mean()), "q10_60": float(quantile(r60, 0.1)), "min60": float(r60.min()),
           "q50_60": float(quantile(r60, 0.5)),
           "mean240": float(r240.mean()), "q10_240": float(quantile(r240, 0.1)), "min240": float(r240.min()),
           "q50_240": float(quantile(r240, 0.5)),
           "runs_increase_180_240": int(np.sum(rand[:, M240 - 1] > rand[:, 180 - 1])),
           "fixed_dirs_at_or_above_random_min60": int(np.sum(p60 >= r60.min())),
           "fixed_dirs_at_or_above_random_min240": int(np.sum(p240 >= r240.min()))}

# ---- 確かめ1：最初に曲がる角度を変える（だめなら45度ずつは同じ）。24通り×240分 ----
sens_turn = []
for first_deg in (90, 120, 135, 150, 165):
    v60, v240, flat = [], [], 0
    for deg in DIRS:
        _, counts, _ = walk_fixed_turn(P, M240 * TICKS_PER_MIN, theta(deg), first=math.radians(first_deg))
        v60.append(counts[M60 - 1] / S * 100); v240.append(counts[M240 - 1] / S * 100)
        flat += last_increase_min(counts, M240) <= 180
    v60, v240 = np.array(v60), np.array(v240)
    sens_turn.append({"first_turn_deg": first_deg, "min60": float(v60.min()), "max60": float(v60.max()),
                      "mean60": float(v60.mean()), "min240": float(v240.min()), "max240": float(v240.max()),
                      "mean240": float(v240.mean()), "q50_240": float(quantile(v240, 0.5)), "dirs_flat_180_240": int(flat)})

# ---- 確かめ2：初めの向きを7.5度・0.1度ずらした24通り（135度で曲がる） ----
sens_shift = []
for shift in (7.5, 0.1):
    v60, v240, flat = [], [], 0
    for deg in DIRS:
        _, counts, _ = walk_fixed_turn(P, M240 * TICKS_PER_MIN, theta(deg + shift))
        v60.append(counts[M60 - 1] / S * 100); v240.append(counts[M240 - 1] / S * 100)
        flat += last_increase_min(counts, M240) <= 180
    v60, v240 = np.array(v60), np.array(v240)
    sens_shift.append({"shift_deg": shift, "min60": float(v60.min()), "max60": float(v60.max()), "mean60": float(v60.mean()),
                       "min240": float(v240.min()), "max240": float(v240.max()), "mean240": float(v240.mean()),
                       "q50_240": float(quantile(v240, 0.5)), "dirs_flat_180_240": int(flat)})

out = {"field_check": fc, "seed_field": 1761, "seed_scene": SEED, "fixed_turn": {"first_deg": 135, "then_deg": 45},
       "fixed": fixed, "by_direction": rows, "random": random_, "sens_first_turn": sens_turn,
       "sens_start_shift": sens_shift}
out["rounded"] = {"fixed60": [r(fixed["min60"], 2), r(fixed["max60"], 2)], "fixed240": [r(fixed["min240"], 2), r(fixed["max240"], 2)],
                  "fixed_q50_60": r(fixed["q50_60"], 2), "fixed_q50_240": r(fixed["q50_240"], 2),
                  "fixed_mean60": r(fixed["mean60"], 2), "fixed_mean240": r(fixed["mean240"], 2),
                  "random_mean60": r(random_["mean60"], 2), "random_mean240": r(random_["mean240"], 2),
                  "random_min60": r(random_["min60"], 2), "random_min240": r(random_["min240"], 2)}
(RES / "a1765_main.json").write_text(json.dumps(out, ensure_ascii=False, indent=1, default=float), encoding="utf-8")

with open(RES / "by_direction.csv", "w", encoding="utf-8") as fh:
    keys = ["deg", "pct60", "pct240", "pct480", "pct1440", "last_increase_min_240", "last_new_min_1440"]
    fh.write(",".join(keys) + "\n")
    for x in rows:
        fh.write(",".join(repr(x[k]) for k in keys) + "\n")
with open(RES / "sensitivity.csv", "w", encoding="utf-8") as fh:
    fh.write("kind,value,min60,max60,mean60,min240,max240,mean240,q50_240,dirs_flat_180_240\n")
    for s in sens_turn:
        fh.write("first_turn_deg," + ",".join(repr(s[k]) for k in ("first_turn_deg", "min60", "max60", "mean60", "min240",
                                                                  "max240", "mean240", "q50_240", "dirs_flat_180_240")) + "\n")
    for s in sens_shift:
        fh.write("start_shift_deg," + ",".join(repr(s[k]) for k in ("shift_deg", "min60", "max60", "mean60", "min240",
                                                                   "max240", "mean240", "q50_240", "dirs_flat_180_240")) + "\n")
with open(DATA / "minute_curves.csv", "w", encoding="utf-8") as fh:
    fh.write("minute," + ",".join(f"fixed_{d}deg" for d in DIRS) + ",random_mean,random_q10,random_q90\n")
    for m in range(1, M240 + 1):
        vals = [curves[d][m - 1] / S * 100 for d in DIRS]
        col = rand[:, m - 1]
        fh.write(f"{m}," + ",".join(repr(v) for v in vals) +
                 f",{float(col.mean())!r},{float(quantile(col, 0.1))!r},{float(quantile(col, 0.9))!r}\n")

# ---- 図1：分ごとの掃けた割合 ----
fig, ax = plt.subplots(figsize=(7.4, 4.4))
mins = np.arange(1, M240 + 1)
for i, d in enumerate(DIRS):
    ax.plot(mins, np.array(curves[d][:M240]) / S * 100, color=ORANGE, lw=0.8, alpha=0.55,
            label="決まった曲がり方（初めの向き24通り）" if i == 0 else None)
ax.plot(mins, rand.mean(axis=0), color=BLUE, lw=2.2, label="でたらめに跳ね返る（200回の平均）")
ax.fill_between(mins, [quantile(rand[:, j], 0.1) for j in range(M240)], [quantile(rand[:, j], 0.9) for j in range(M240)],
                color=LIGHT, alpha=0.6, label="でたらめの10%点〜90%点")
ax.axvline(60, color=GRAY, lw=0.8, ls=":")
ax.set_xlim(0, 240); ax.set_ylim(0, 100)
ax.set_xlabel("回った時間（分）"); ax.set_ylabel("掃けた割合（%）")
ax.set_title("決まった曲がり方は多くの向きで途中から増えない")
ax.legend(loc="lower right", fontsize=8.5, frameon=False)
save(fig, "a1765_curves.png", SRC)

# ---- 図2：向きごとの60分と240分（棒、0から） ----
fig, ax = plt.subplots(figsize=(8.6, 4.2))
x = np.arange(24)
ax.bar(x - 0.2, p60, width=0.4, color=LIGHT, label="60分")
ax.bar(x + 0.2, p240, width=0.4, color=ORANGE, label="240分")
ax.axhline(random_["mean60"], color=BLUE, ls="--", lw=1)
ax.axhline(random_["mean240"], color=BLUE, ls="-", lw=1)
ax.text(23.7, random_["mean60"] + 1.0, f"でたらめ\n60分 {r(random_['mean60'], 2):.2f}%", ha="left", va="bottom", fontsize=8.5, color=BLUE)
ax.text(23.7, random_["mean240"] + 1.0, f"でたらめ\n240分 {r(random_['mean240'], 2):.2f}%", ha="left", va="bottom", fontsize=8.5, color=BLUE)
ax.set_xticks(x); ax.set_xticklabels([str(d) for d in DIRS], fontsize=8); ax.set_xlim(-0.8, 27.5)
ax.set_xlabel("初めの向き（度）"); ax.set_ylabel("掃けた割合（%）"); ax.set_ylim(0, 118)
ax.set_title("決まった曲がり方：初めの向きごとの掃けた割合")
ax.legend(loc="upper left", fontsize=9, frameon=False, ncol=2)
save(fig, "a1765_by_direction.png", SRC)

# ---- 図3：掃いたマスの地図（240分）：低い向きと高い向き ----
lo = int(DIRS[int(np.argmin(p240))]); hi = int(DIRS[int(np.argmax(p240))])
fig, axes = plt.subplots(2, 1, figsize=(7.6, 7.6))
for ax, d in zip(axes, (lo, hi)):
    c = np.frombuffer(bytes(covs[d]), dtype=np.uint8).reshape(W, H).astype(float)
    img = np.where(f["block"], 2.0, c)
    img = np.where(~f["block"] & ~f["sweepable"], 3.0, img)
    from matplotlib.colors import ListedColormap
    cmap = ListedColormap(["#eeeeee", ORANGE, INK, "#bbbbbb"])
    ax.imshow(img.T, origin="lower", cmap=cmap, vmin=0, vmax=3, interpolation="nearest")
    _, cc, _ = walk_fixed_turn(P, M240 * TICKS_PER_MIN, theta(d))
    ax.set_title(f"初めの向き{d}度：240分で{r(cc[-1] / S * 100, 2):.2f}%（オレンジが掃いたマス、黒は棚と脚）", fontsize=10)
    ax.set_xticks([0, 50, 100, 150, 199]); ax.set_yticks([0, 50, 99])
axes[1].set_xlabel("x（マス）")
fig.tight_layout()
save(fig, "a1765_maps.png", SRC)

print(json.dumps(out["rounded"], ensure_ascii=False))
print(json.dumps(fixed, ensure_ascii=False, default=float))
print(json.dumps(random_, ensure_ascii=False, default=float))
print(sens_turn, sens_shift, sep="\n")
print("sec", round(time.time() - T0, 1))
