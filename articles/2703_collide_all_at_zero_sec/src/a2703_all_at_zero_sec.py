"""2703 全台が毎分0秒ちょうどに送る決まりで、届く割合はどこまで下がるか（企画159 場面7）"""
import json, csv, time
import numpy as np
from common import *

T0 = time.time()
R = lambda x, nd=3: round_half_up(x, nd)
SRC = "出典：作成者が置いた架空のデータ（記事2703）"
F = make_field()
fc = field_check(F)


def zero_sec(cmins, half=None):
    """毎分0秒（自分の時計）に送る。本当の送り始め＝分の時計のずれ。毎分同じ並びなので1分ぶんで1時間が決まる（作りどおり）。
    half を与えたら、ずれを ±half ms に伸び縮みさせる（並びは同じ）。返り値：回ごとの届く割合（%）"""
    res = []
    for c in cmins:
        c = c if half is None else c / CLOCK_MIN_MS * half
        res.append((~collide(c)).mean() * 100)
    return np.array(res)


def formula(n, half):
    """目安：n 個が幅 2×half の中に一様に散らばるとき、1つが前後10ms に別の知らせを持たない見込み。
    rough は端を無視した e^(−2×n×10÷(2×half))、edge は端の近くで片側しかない分を入れた値"""
    L = 2.0 * half
    rough = np.exp(-2 * n * MSG_MS / L) * 100
    x = (np.arange(200000) + 0.5) / 200000 * L
    ell = np.minimum(x, MSG_MS) + np.minimum(L - x, MSG_MS)
    edge = np.mean((1 - ell / L) ** (n - 1)) * 100
    return rough, edge


cm = [r["cmin"] for r in F]
z = zero_sec(cm)
nP = sum(len(r["t"]) for r in F)
rand_ok = 100 - sum(collide(r["t"]).sum() for r in F) / nP * 100      # 好きな時に送る（20時間まとめて）
rand_never = []; rand_hour = []
for r in F:
    h = collide(r["t"]); okc = np.bincount(r["dev"][~h], minlength=N_DEV)
    rand_never.append((okc == 0).mean() * 100); rand_hour.append((~h).mean() * 100)
rough, edge = formula(N_DEV, CLOCK_MIN_MS)
main = {"zero_deliv_pct": R(z.mean()), "zero_hour_min_pct": R(z.min()), "zero_hour_max_pct": R(z.max()),
        "zero_hour_q10_pct": R(q_inv(z, .1)), "zero_hour_q90_pct": R(q_inv(z, .9)),
        "random_deliv_pct": R(rand_ok), "random_hour_min_pct": R(min(rand_hour)), "random_hour_max_pct": R(max(rand_hour)),
        "ratio_to_random_pct": R(z.mean() / rand_ok * 100), "drop_pt": R(rand_ok - z.mean()),
        "formula_rough_pct": R(rough), "formula_edge_pct": R(edge),
        "never_dev_zero_pct": R(100 - z.mean()), "never_dev_random_pct": R(np.mean(rand_never)),
        "msgs_per_hour_zero": N_DEV * 60, "msgs_per_hour_random_mean": R(nP / len(F), 1)}
# 1時間目の1分の中の位置（端と真ん中）：10秒を1秒ずつに分けた届く割合
c0 = cm[0]; ok0 = ~collide(c0)
edges = np.arange(-5000, 5001, 1000)
by_sec = []
for i in range(10):
    m = (c0 >= edges[i]) & (c0 < edges[i + 1])
    by_sec.append({"from_ms": int(edges[i]), "to_ms": int(edges[i + 1]), "n": int(m.sum()), "deliv_pct": R(ok0[m].mean() * 100)})
main["hour1_by_second"] = by_sec
print("main", round(time.time() - T0, 1), flush=True)

# ---- 確かめ1：ずれの幅（共通の場のずれを伸び縮み、20時間） ----
by_spread = []
for half in [500, 1000, 2000, 5000, 10000, 30000]:
    zz = zero_sec(cm, half); ro, ed = formula(N_DEV, half)
    by_spread.append({"half_ms": half, "deliv_pct": R(zz.mean()), "hour_min_pct": R(zz.min()), "hour_max_pct": R(zz.max()),
                      "formula_rough_pct": R(ro), "formula_edge_pct": R(ed), "never_dev_pct": R(100 - zz.mean()),
                      "ratio_to_random_pct": R(zz.mean() / rand_ok * 100)})
print("spread", round(time.time() - T0, 1), flush=True)

# ---- 確かめ2：台数（±5秒、ずれは default_rng(2703) から1時間ずつ20回） ----
by_dev = []
rng = np.random.default_rng(2703)
for nd in [250, 500, 1000, 2000]:
    zz = np.array([(~collide(rng.uniform(-CLOCK_MIN_MS, CLOCK_MIN_MS, nd))).mean() * 100 for _ in range(RUNS)])
    ro, ed = formula(nd, CLOCK_MIN_MS)
    Fx = make_field(seed=2703 * 100 + 1, runs=2, n_dev=nd) if nd != 1000 else None
    rnd = (100 - sum(collide(r["t"]).sum() for r in Fx) / sum(len(r["t"]) for r in Fx) * 100) if Fx else rand_ok
    by_dev.append({"devices": nd, "deliv_pct": R(zz.mean()), "formula_rough_pct": R(ro), "formula_edge_pct": R(ed),
                   "random_deliv_pct": R(rnd), "ratio_to_random_pct": R(zz.mean() / rnd * 100)})
print("dev", round(time.time() - T0, 1), flush=True)

# ---- 確かめ3：場の作り直し（make_field(seed=2703×100＋k)、20時間のずれ） ----
refield = []
for k in range(1, 6):
    Fk = make_field(seed=2703 * 100 + k, runs=RUNS)
    zz = zero_sec([r["cmin"] for r in Fk])
    rk = 100 - sum(collide(r["t"]).sum() for r in Fk) / sum(len(r["t"]) for r in Fk) * 100
    refield.append({"seed": 2703 * 100 + k, "deliv_pct": R(zz.mean()), "hour_min_pct": R(zz.min()), "hour_max_pct": R(zz.max()),
                    "random_deliv_pct": R(rk)})
print("refield", round(time.time() - T0, 1), flush=True)

out = {"field_check": {"expected": FIELD_EXPECTED, "got": fc, "all_equal": fc == FIELD_EXPECTED},
       "setting": {"devices": N_DEV, "clock_min_half_ms": CLOCK_MIN_MS, "hours": RUNS, "seed_field": FIELD_SEED, "seed_scene": 2703},
       "main": main, "by_spread": by_spread, "by_devices": by_dev, "refield": refield,
       "per_hour": [{"hour": i + 1, "zero_deliv_pct": R(z[i]), "random_deliv_pct": R(rand_hour[i])} for i in range(RUNS)]}


def wcsv(path, rows):
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)


wcsv(RES / "by_spread.csv", by_spread); wcsv(RES / "by_devices.csv", by_dev); wcsv(RES / "refield.csv", refield)
wcsv(RES / "per_hour.csv", out["per_hour"])
o = np.argsort(c0)
wcsv(DATA / "hour1_offsets.csv", [{"device": int(d), "offset_ms": R(c0[d], 4), "delivered": int(ok0[d])} for d in o])

# ---- 図 ----
# 図1：1時間目、300ms の窓に送り始める知らせ（1本＝10ms）。窓は−5,000〜+4,700ms を100ms 刻みで動かし、
# 届く割合が1時間目全体の値にいちばん近い窓（同じなら早い窓）を選ぶ
best = None
for w0 in range(-5000, 4701, 100):
    m = (c0 >= w0) & (c0 < w0 + 300)
    if m.sum() < 20: continue
    gap = abs(ok0[m].mean() - ok0.mean())
    if best is None or gap < best[0] - 1e-12: best = (gap, w0)
W0 = best[1]
fig, ax = plt.subplots(figsize=(8.6, 3.4))
sel = np.flatnonzero((c0 >= W0) & (c0 < W0 + 300))
lane = np.zeros(len(sel), int); ends = []
for j, d in enumerate(sel[np.argsort(c0[sel])]):
    k = 0
    while k < len(ends) and ends[k] > c0[d]:
        k += 1
    if k == len(ends): ends.append(0)
    ends[k] = c0[d] + MSG_MS
    ax.broken_barh([(c0[d], MSG_MS)], (k + 0.1, 0.8), color=BLUE if ok0[d] else GRAY)
ax.set_xlim(W0, W0 + 310); ax.set_ylim(0, max(3, len(ends)) + 0.2); ax.set_yticks([])
ax.set_xlabel("毎分0秒からのずれ（ms）。毎分この並びがくり返す")
n_sel = len(sel); n_ok = int(ok0[sel].sum())
ax.set_title(f"1時間目：{W0:,}〜{W0 + 300:,}ms".replace("-", "−") + f" に送り始める{n_sel}台（青＝届く{n_ok}台、灰＝重なって消える）")
ax.spines["left"].set_visible(False)
save(fig, "a2703_minute_offsets.png", SRC, y=-0.06)
main["fig1_window_from_ms"] = W0; main["fig1_window_n"] = n_sel; main["fig1_window_ok"] = n_ok

# 図2：ずれの幅と届く割合
fig, ax = plt.subplots(figsize=(7.4, 4.4))
hs = np.array([r["half_ms"] for r in by_spread]) / 1000
ax.plot(hs, [r["deliv_pct"] for r in by_spread], "o-", color=ORANGE, lw=2, label="毎分0秒に送る（数えた値）")
ax.plot(hs, [r["formula_edge_pct"] for r in by_spread], "--", color=INK, lw=1, label="目安（端を入れた式）")
ax.axhline(rand_ok, color=BLUE, lw=1.5, label=f"好きな時に送る（{main['random_deliv_pct']:.3f}%）")
for h, r in zip(hs, by_spread):
    ax.annotate(f"{r['deliv_pct']:.3f}%", (h, r["deliv_pct"]), textcoords="offset points",
                xytext=(0, 8) if r["deliv_pct"] < 5 else (5, -14), ha="center" if r["deliv_pct"] < 5 else "left", fontsize=8.5)
ax.axvline(5, color=LIGHT, lw=6, alpha=0.5, zorder=0)
ax.set_xscale("log"); ax.set_xticks(hs); ax.set_xticklabels([f"±{h:g}" for h in hs])
ax.set_ylim(0, 100)
ax.set_xlabel("分の時計のずれの幅（秒、対数の目盛り。主な値は±5秒）"); ax.set_ylabel("届く割合（%）")
ax.set_title("1,000台：時計のずれの幅で届く割合はほぼ決まる")
ax.legend(fontsize=9, frameon=False, loc="upper left")
save(fig, "a2703_by_spread.png", SRC)

# 図3：1時間ごとの届く割合
fig, ax = plt.subplots(figsize=(8.6, 4.0))
xx = np.arange(1, RUNS + 1); wbar = 0.4
ax.bar(xx - wbar / 2, rand_hour, wbar, color=BLUE, label="好きな時に送る")
ax.bar(xx + wbar / 2, z, wbar, color=ORANGE, label="毎分0秒に送る（±5秒のずれ）")
ax.set_xticks(xx); ax.set_xlabel("何時間目か（時計のずれは1時間ごとに引き直し）"); ax.set_ylabel("届く割合（%）")
ax.set_ylim(0, 100); ax.set_title("1時間ごとの届く割合（1,000台）")
ax.legend(fontsize=9, frameon=False, loc="upper right", ncol=2)
save(fig, "a2703_per_hour.png", SRC)

with open(RES / "a2703_main.json", "w", encoding="utf-8") as f:
    json.dump(out, f, ensure_ascii=False, indent=1)
print("done", round(time.time() - T0, 1))
