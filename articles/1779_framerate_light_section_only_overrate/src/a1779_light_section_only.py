"""1779 測る区間を軽い所だけにすると、60秒全体の平均のコマ数と下位1%をどれだけ良く見るのか"""
import json, time, csv
import numpy as np
from common import (plt, save, RES, DATA, BLUE, ORANGE, GRAY, INK, LIGHT, GREEN, iter_field, frames_nowait, field_check,
                    FIELD_EXPECTED, MEDIANS, HEAVY_P, low1_fps, q_inv, round_half_up)

t0 = time.time()
SRC = "出典：作成者が置いた架空のゲームの場面と描く時間（企画82の共通の場、場の種1773。待たずに出す設定、1,000回）"
US = 1_000_000

# 測る窓（a, b]：描き終わりの時刻が a より後で b 以下のコマを数える（0から始まる窓は 0 も含む。描き終わりは0より後なので同じ）
WINDOWS = [
    ("w0_60", "0〜60秒（全体）", 0, 60),
    ("w0_20", "0〜20秒（軽い所）", 0, 20),
    ("w0_10", "0〜10秒", 0, 10),
    ("w10_20", "10〜20秒", 10, 20),
    ("w20_30", "20〜30秒", 20, 30),
    ("w30_40", "30〜40秒", 30, 40),
    ("w40_50", "40〜50秒", 40, 50),
    ("w50_60", "50〜60秒", 50, 60),
    ("w0_30", "0〜30秒", 0, 30),
    ("w0_40", "0〜40秒", 0, 40),
    ("w40_60", "40〜60秒（重い所）", 40, 60),
]

# 置き方を変えた確かめ（場の同じ乱数 z・u・s で、置き方だけを変える）
VARIANTS = [
    ("base", "共通の場（6区間 10〜18ms・重い処理0.5%）", dict()),
    ("no_heavy", "重い処理なし", dict(heavy_p=0.0)),
    ("heavy2pct", "重い処理2%", dict(heavy_p=0.02)),
    ("spread030", "ばらつき0.30", dict(log_sd=0.30)),
    ("last14", "区間6も14ms（10・11・12・13・14・14ms）", dict(medians=(10.0, 11.0, 12.0, 13.0, 14.0, 14.0))),
    ("flat13", "6区間とも13ms", dict(medians=(13.0,) * 6)),
]

fc = field_check()
if fc != FIELD_EXPECTED:
    raise SystemExit(f"共通の場の確かめの値と合わない: {fc}")


def win_stats(en, d, idx, u, a, b):
    m = (en > a * US) & (en <= b * US)
    dd = d[m]
    heavy = u[idx[m]] < HEAVY_P
    k = -(-len(dd) // 100)
    order = np.argsort(-dd, kind="stable")[:k]          # 長い順（同じ時間は描いた順に前）
    return dict(n=int(m.sum()), fps=m.sum() / (b - a), low1=float(low1_fps(dd)), n_heavy=int(heavy.sum()),
                k_low=int(k), heavy_in_low=int(heavy[order].sum()))


rows = []                          # 既定：1回×窓
sec_rows = []                      # 確かめ：区間1・2（描き始めで決める）で数える
var = {k: dict(fps60=[], low60=[], fps20=[], low20=[]) for k, _, _ in VARIANTS}
for r, (z, u, s) in enumerate(iter_field()):
    for key, _, kw in VARIANTS:
        st, en, d, sec, idx = frames_nowait(z, u, s, **kw)
        w60 = win_stats(en, d, idx, u, 0, 60); w20 = win_stats(en, d, idx, u, 0, 20)
        var[key]["fps60"].append(w60["fps"]); var[key]["low60"].append(w60["low1"])
        var[key]["fps20"].append(w20["fps"]); var[key]["low20"].append(w20["low1"])
        if key == "base":
            for wk, wl, a, b in WINDOWS:
                x = win_stats(en, d, idx, u, a, b)
                rows.append(dict(run=r + 1, window=wk, **x))
            m = sec <= 1
            dd = d[m]
            sec_rows.append(dict(run=r + 1, n=int(m.sum()), fps=m.sum() / 20, low1=float(low1_fps(dd)),
                                 last_end_us=int(en[m][-1]), n_cross20=int(((st < 20 * US) & (en > 20 * US)).sum())))


def summ(x):
    x = np.asarray(x, dtype=float)
    return dict(mean=float(x.mean()), sd=float(x.std(ddof=1)), q10=float(q_inv(x, 0.1)), q50=float(q_inv(x, 0.5)),
                q90=float(q_inv(x, 0.9)), min=float(x.min()), max=float(x.max()))


def col(wk, key):
    return np.array([x[key] for x in rows if x["window"] == wk], dtype=float)


F60, L60 = col("w0_60", "fps"), col("w0_60", "low1")
win_sum = []
for wk, wl, a, b in WINDOWS:
    f, l = col(wk, "fps"), col(wk, "low1")
    rf, rl = (f / F60 - 1) * 100, (l / L60 - 1) * 100
    win_sum.append(dict(window=wk, label=wl, a_sec=a, b_sec=b, n_mean=float(col(wk, "n").mean()),
                        fps_mean=float(f.mean()), fps_q10=float(q_inv(f, 0.1)), fps_q50=float(q_inv(f, 0.5)), fps_q90=float(q_inv(f, 0.9)),
                        low1_mean=float(l.mean()), low1_q10=float(q_inv(l, 0.1)), low1_q50=float(q_inv(l, 0.5)), low1_q90=float(q_inv(l, 0.9)),
                        fps_gap_pct_mean=float(rf.mean()), low1_gap_pct_mean=float(rl.mean()),
                        low1_gap_pct_q10=float(q_inv(rl, 0.1)), low1_gap_pct_q50=float(q_inv(rl, 0.5)), low1_gap_pct_q90=float(q_inv(rl, 0.9)),
                        runs_low1_worse_than_whole=int((l < L60).sum()),
                        n_heavy_mean=float(col(wk, "n_heavy").mean()), k_low_mean=float(col(wk, "k_low").mean()),
                        heavy_in_low_mean=float(col(wk, "heavy_in_low").mean()),
                        heavy_share_of_low_pct=float(col(wk, "heavy_in_low").sum() / col(wk, "k_low").sum() * 100)))

F20, L20 = col("w0_20", "fps"), col("w0_20", "low1")
gap_fps = (F20 / F60 - 1) * 100
gap_low = (L20 / L60 - 1) * 100

# 確かめ：区間1・2（描き始めで決める）で数える
S = {k: np.array([x[k] for x in sec_rows], dtype=float) for k in sec_rows[0]}
by_sec = dict(fps=summ(S["fps"]), low1=summ(S["low1"]), fps_gap_pct=summ((S["fps"] / F60 - 1) * 100),
              low1_gap_pct=summ((S["low1"] / L60 - 1) * 100), n_diff_vs_end_rule=summ(S["n"] - col("w0_20", "n")),
              n_cross20=summ(S["n_cross20"]))

var_rows = []
for key, label, kw in VARIANTS:
    v = {k: np.array(x) for k, x in var[key].items()}
    gf = (v["fps20"] / v["fps60"] - 1) * 100; gl = (v["low20"] / v["low60"] - 1) * 100
    var_rows.append(dict(variant=key, label=label, fps60_mean=float(v["fps60"].mean()), fps20_mean=float(v["fps20"].mean()),
                         fps_gap_pct_mean=float(gf.mean()), low60_mean=float(v["low60"].mean()), low20_mean=float(v["low20"].mean()),
                         low1_gap_pct_mean=float(gl.mean()), low1_gap_pct_q10=float(q_inv(gl, 0.1)), low1_gap_pct_q90=float(q_inv(gl, 0.9)),
                         runs_low1_worse=int((v["low20"] < v["low60"]).sum())))

main = dict(
    field_check=dict(expected=FIELD_EXPECTED, got=fc, match=True),
    runs=1000,
    window_rule="描き終わりの時刻が a より後で b 以下のコマ（0〜20秒は描き終わりが20,000,000µs以下）。平均のコマ数＝コマの数÷窓の秒数、下位1%＝窓の中のコマの描く時間で数える",
    whole=dict(fps=summ(F60), low1=summ(L60)),
    light=dict(fps=summ(F20), low1=summ(L20)),
    fps_gap_pct_per_run=summ(gap_fps), low1_gap_pct_per_run=summ(gap_low),
    fps_gap_pct_of_means=float((F20.mean() / F60.mean() - 1) * 100), low1_gap_pct_of_means=float((L20.mean() / L60.mean() - 1) * 100),
    runs_light_fps_higher=int((F20 > F60).sum()), runs_light_low1_lower=int((L20 < L60).sum()),
    runs_light_low1_lower_pct=float((L20 < L60).mean() * 100),
    by_section_start_rule=by_sec, windows=win_sum, variants=var_rows,
    rounded=dict(fps60=round_half_up(F60.mean(), 3), fps20=round_half_up(F20.mean(), 3), low60=round_half_up(L60.mean(), 3),
                 low20=round_half_up(L20.mean(), 3), fps_gap_pct=round_half_up(gap_fps.mean(), 2), low1_gap_pct=round_half_up(gap_low.mean(), 2)),
)


def wcsv(path, rr):
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rr[0].keys()))
        w.writeheader()
        for x in rr:
            w.writerow({k: (f"{v:.6f}" if isinstance(v, float) else v) for k, v in x.items()})


wcsv(DATA / "runs_windows.csv", rows)
wcsv(RES / "windows.csv", win_sum)
wcsv(RES / "variants.csv", var_rows)

# ---- 図1：窓ごとの平均のコマ数と下位1% ----
show = ["w0_60", "w0_20", "w0_10", "w10_20", "w20_30", "w30_40", "w40_50", "w50_60"]
ws = {x["window"]: x for x in win_sum}
fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.8))
for ax, key, ttl in [(axes[0], "fps_mean", "平均のコマ数：軽い所ほど高い"), (axes[1], "low1_mean", "下位1%：10秒の窓はどこでも全体より高い")]:
    vals = [ws[k][key] for k in show]
    cols = [GRAY, ORANGE] + [BLUE] * 6
    ax.bar(np.arange(len(show)), vals, color=cols)
    for i, v in enumerate(vals):
        ax.text(i, v + max(vals) * 0.015, f"{v:.3f}", ha="center", fontsize=7.5)
    ax.set_xticks(np.arange(len(show)), ["全体\n0〜60秒", "軽い所\n0〜20秒"] + [f"区間{i + 1}\n{10 * i}〜{10 * i + 10}秒" for i in range(6)], fontsize=7.5)
    ax.set_ylim(0, max(vals) * 1.15)
    ax.set_ylabel("1秒あたりのコマ数（1,000回の平均）")
    ax.set_title(ttl)
fig.suptitle("0〜20秒だけで測ると、平均のコマ数も下位1%も60秒全体より高く出る", y=1.02)
save(fig, "a1779_by_window.png", SRC)

# ---- 図2：1回ごとの比べ（下位1%） ----
fig, ax = plt.subplots(figsize=(7.6, 5.0))
ax.scatter(L60, L20, s=6, color=BLUE, alpha=0.5)
lo, hi = min(L60.min(), L20.min()) * 0.95, max(L60.max(), L20.max()) * 1.03
ax.plot([lo, hi], [lo, hi], color=GRAY, lw=1)
ax.text(hi * 0.97, hi * 0.93, "同じ値の線", color=GRAY, fontsize=8.5, ha="right")
ax.set_xlim(lo, hi); ax.set_ylim(lo, hi)
ax.set_xlabel("60秒全体の下位1%のコマ数")
ax.set_ylabel("0〜20秒だけの下位1%のコマ数")
nlow = int((L20 < L60).sum())
ax.set_title(f"1,000回のうち{1000 - nlow}回は軽い所の下位1%が高く、{nlow}回は低かった")
save(fig, "a1779_low1_per_run.png", SRC)

# ---- 図3：置き方を変えた確かめ ----
fig, ax = plt.subplots(figsize=(9, 4.6))
labs = [x["label"] for x in var_rows][::-1]
gf = [x["fps_gap_pct_mean"] for x in var_rows][::-1]; gl = [x["low1_gap_pct_mean"] for x in var_rows][::-1]
y = np.arange(len(labs)); h = 0.38
ax.barh(y + h / 2, gf, h, color=BLUE, label="平均のコマ数")
ax.barh(y - h / 2, gl, h, color=ORANGE, label="下位1%のコマ数")
for i in range(len(labs)):
    ax.text(max(gf[i], 0) + 0.5, y[i] + h / 2, f"{gf[i]:+.2f}%", va="center", fontsize=8)
    ax.text(max(gl[i], 0) + 0.5, y[i] - h / 2, f"{gl[i]:+.2f}%", va="center", fontsize=8)
ax.axvline(0, color=INK, lw=0.8)
ax.set_yticks(y, labs, fontsize=8.5)
ax.set_xlim(min(0, min(gf + gl)) - 2, max(gf + gl) * 1.25)
ax.set_xlabel("0〜20秒だけで測った値が60秒全体より高い割合（1回ごとの比の1,000回の平均、%）")
v13 = [x for x in var_rows if x["variant"] == "flat13"][0]
ax.set_title(f"区間の重さの差がなければ、平均のずれは消え、下位1%は{v13['low1_gap_pct_mean']:+.2f}%残る", fontsize=12)
ax.legend(frameon=False, fontsize=9, loc="lower right")
save(fig, "a1779_variants.png", SRC)

run_sec = round(time.time() - t0, 1)
with open(RES / "a1779_main.json", "w", encoding="utf-8") as f:
    json.dump(main, f, ensure_ascii=False, indent=1)
print(json.dumps({k: main[k] for k in ["whole", "light", "fps_gap_pct_per_run", "low1_gap_pct_per_run", "fps_gap_pct_of_means",
                                       "low1_gap_pct_of_means", "runs_light_fps_higher", "runs_light_low1_lower", "by_section_start_rule", "rounded"]},
                 ensure_ascii=False, indent=1))
for x in win_sum:
    print(x["window"], round(x["fps_mean"], 3), round(x["low1_mean"], 3), round(x["fps_gap_pct_mean"], 2), round(x["low1_gap_pct_mean"], 2),
          x["runs_low1_worse_than_whole"], round(x["n_heavy_mean"], 3), round(x["heavy_share_of_low_pct"], 2))
for x in var_rows:
    print(x)
print("sec", run_sec)
