"""1774 下位1%のコマ数は、何秒測れば落ち着くのか"""
import json, time, csv
import numpy as np
from common import (plt, save, RES, DATA, BLUE, ORANGE, GRAY, INK, LIGHT, GREEN, frames_nowait, low1_fps, field_check,
                    FIELD_EXPECTED, HEAVY_P, q_inv, round_half_up)

t0 = time.time()
SEED = 1774
RUNS = 1000
DRAW = 50_000            # 1回ごとに z・u・s を50,000ずつ
T_LONG = 600_000_000     # 1回＝600秒（µs）
MED = 13.0
TS = [5, 10, 20, 30, 60, 120, 180, 300, 450, 600]   # 最初の何秒で数えるか（5・10・30・60・120・300・600 は場面の決まり、20・180・450 は足した）
BANDS = [0.05, 0.10, 0.20]
KEEP = 3000              # 1回ごとに長い順に残すコマの数（まとめた下位1%を出すため。足りていることを下で確かめる）
SRC = "出典：作成者が置いた架空のゲームの場面（60秒とも中央値13ms・重い処理0.5%、場面の種1774で600秒×1,000回）"
VARIANTS = [
    ("base", "共通の場の置き方（中央値13ms・ばらつき0.15・重い処理0.5%）", dict()),
    ("no_heavy", "重い処理なし", dict(heavy_p=0.0)),
    ("heavy1pct", "重い処理1%", dict(heavy_p=0.01)),
    ("spread030", "ばらつき0.30（重い処理0.5%）", dict(log_sd=0.30)),
]

def low1_fast(x):
    """low1_fps と同じ値（長い順に ceil(n/100) コマの平均。並べ切らずに上から取る）"""
    m = len(x); k = -(-m // 100)
    return 1000.0 / (np.partition(x, m - k)[m - k:].mean() / 1000.0)


fc = field_check()
fc_ok = fc == FIELD_EXPECTED

rng = np.random.default_rng(SEED)
store = {k: dict(low=np.zeros((RUNS, len(TS))), fps=np.zeros((RUNS, len(TS))), n=np.zeros((RUNS, len(TS)), dtype=np.int64),
                 top=[], ntot=0, heavy_in_top=[]) for k, _, _ in VARIANTS}
run_rows = []
for r in range(RUNS):
    z = rng.standard_normal(DRAW); u = rng.random(DRAW); s = rng.uniform(40, 120, DRAW)
    for key, _, kw in VARIANTS:
        st, en, d, sec, idx = frames_nowait(z, u, s, medians=(MED,), t_end=T_LONG, sec_us=T_LONG, **kw)
        S = store[key]
        for j, T in enumerate(TS):
            m = int(np.searchsorted(en, T * 1_000_000, side="right"))
            S["low"][r, j] = low1_fast(d[:m]); S["n"][r, j] = m; S["fps"][r, j] = m / T
        hp = kw.get("heavy_p", HEAVY_P)
        o = np.argsort(-d, kind="stable")[:KEEP]
        S["top"].append(np.stack([d[o], (u[idx[o]] < hp).astype(np.int64)]))
        S["ntot"] += len(d)
        if key == "base" and r < 20:
            assert all(abs(low1_fast(d[:int(np.searchsorted(en, T * 1_000_000, side="right"))]) - low1_fps(d[:int(np.searchsorted(en, T * 1_000_000, side="right"))])) < 1e-9 for T in TS)
        if key == "base":
            run_rows.append(dict(run=r + 1, n_frames_600s=len(d), n_heavy_600s=int((u[idx] < hp).sum()),
                                 **{f"low1_{T}s": float(S["low"][r, j]) for j, T in enumerate(TS)}))

res_var = []
by_T_rows = []
for key, label, kw in VARIANTS:
    S = store[key]
    allv = np.concatenate([t[0] for t in S["top"]]); allh = np.concatenate([t[1] for t in S["top"]])
    k = -(-S["ntot"] // 100)
    o = np.argsort(-allv, kind="stable")[:k]
    thr = allv[o[-1]]
    min_kept = min(int(t[0][-1]) for t in S["top"])
    assert min_kept < thr, "残したコマが足りない"
    true_low = 1000.0 / (allv[o].mean() / 1000.0)
    heavy_share_top = float(allh[o].mean())
    rows = []
    for j, T in enumerate(TS):
        x = S["low"][:, j]
        row = dict(variant=key, T_sec=T, frames_mean=float(S["n"][:, j].mean()), frames_in_low1_mean=float(np.mean(-(-S["n"][:, j] // 100))),
                   low1_mean=float(x.mean()), low1_q10=float(q_inv(x, 0.1)), low1_q50=float(q_inv(x, 0.5)), low1_q90=float(q_inv(x, 0.9)),
                   low1_min=float(x.min()), low1_max=float(x.max()), ratio_mean=float((x / true_low).mean()))
        for b in BANDS:
            row[f"within_{int(b * 100)}pct"] = float(np.mean(np.abs(x / true_low - 1) <= b) * 100)
        f = S["fps"][:, j]; true_fps = S["ntot"] / (RUNS * 600)
        row["fps_mean_within_1pct"] = float(np.mean(np.abs(f / true_fps - 1) <= 0.01) * 100)
        row["fps_mean_within_10pct"] = float(np.mean(np.abs(f / true_fps - 1) <= 0.10) * 100)
        rows.append(row)
    first90 = next((r_["T_sec"] for r_ in rows if r_["within_10pct"] >= 90), None)
    res_var.append(dict(variant=key, label=label, true_low1=float(true_low), true_fps=float(S["ntot"] / (RUNS * 600)),
                        n_frames_total=int(S["ntot"]), k_low1=int(k), heavy_share_in_low1_frames_pct=heavy_share_top * 100,
                        first_T_within10_90pct=first90, by_T=rows))
    by_T_rows += rows

base = res_var[0]
main = dict(field_check=dict(expected=FIELD_EXPECTED, got=fc, match=fc_ok), scene_seed=SEED, runs=RUNS, T_sec=TS,
            variants=res_var,
            n_heavy_600s_mean=float(np.mean([x["n_heavy_600s"] for x in run_rows])),
            rounded=dict(true_low1=round_half_up(base["true_low1"], 3),
                         within10={str(r_["T_sec"]): round_half_up(r_["within_10pct"], 2) for r_ in base["by_T"]}))


def wcsv(path, rows):
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        for x in rows:
            w.writerow({k: (f"{v:.6f}" if isinstance(v, float) else v) for k, v in x.items()})


wcsv(DATA / "runs_1000_low1_by_T.csv", run_rows)
wcsv(RES / "by_T_variants.csv", by_T_rows)

# ---- 図1：何秒で数えたかと、1,000回の下位1%の幅 ----
fig, ax = plt.subplots(figsize=(8.4, 4.6))
B = base["by_T"]; xs = np.arange(len(TS))
q10 = [r_["low1_q10"] for r_ in B]; q50 = [r_["low1_q50"] for r_ in B]; q90 = [r_["low1_q90"] for r_ in B]
ax.fill_between(xs, q10, q90, color=LIGHT, label="1,000回の10%点〜90%点")
ax.plot(xs, q50, color=BLUE, marker="o", label="1,000回の50%点")
tl = base["true_low1"]
ax.axhline(tl, color=ORANGE, lw=1.3); ax.axhspan(tl * 0.9, tl * 1.1, color=ORANGE, alpha=0.10)
ax.text(len(TS) - 1, tl * 1.1 + 0.6, f"本当の値 {tl:.3f}（±10%の幅）", color=ORANGE, ha="right", fontsize=9)
ax.set_xticks(xs, [f"{T}秒" for T in TS]); ax.set_ylim(0, max(q90) * 1.08)
ax.set_xlabel("最初の何秒で数えたか"); ax.set_ylabel("下位1%のコマ数")
ax.set_title("短く測るほど、下位1%は回によって大きく振れた")
ax.legend(frameon=False, loc="upper right", fontsize=9)
save(fig, "a1774_low1_band_by_seconds.png", SRC)

# ---- 図2：±10%に入った回の割合 ----
fig, ax = plt.subplots(figsize=(8.4, 4.4))
w = 0.38
a = [r_["within_10pct"] for r_ in B]
ax.bar(xs, a, 0.6, color=BLUE)
for i, v in enumerate(a):
    ax.text(i, v + 1.5, f"{v:.2f}%", ha="center", fontsize=8.5)
ax.axhline(90, color=GRAY, lw=1, ls="--"); ax.text(-0.4, 91.5, "9割", color=GRAY, fontsize=8.5)
ax.set_xticks(xs, [f"{T}秒" for T in TS]); ax.set_ylim(0, 108)
ax.set_xlabel("最初の何秒で数えたか"); ax.set_ylabel("本当の値の±10%に入った回（%）")
ax.set_title("下位1%が本当の値の±10%に入った回の割合（1,000回）")
save(fig, "a1774_within10_by_seconds.png", SRC)

# ---- 図3：置き方を変えた確かめ ----
fig, ax = plt.subplots(figsize=(8.4, 4.6))
cols = [ORANGE, BLUE, GREEN, GRAY]
for (key, label, _), c, rv in zip(VARIANTS, cols, res_var):
    ax.plot(xs, [r_["within_10pct"] for r_ in rv["by_T"]], marker="o", color=c, label=f"{label}（本当の値 {rv['true_low1']:.3f}）")
ax.axhline(90, color=GRAY, lw=1, ls="--")
ax.set_xticks(xs, [f"{T}秒" for T in TS]); ax.set_ylim(0, 105)
ax.set_xlabel("最初の何秒で数えたか"); ax.set_ylabel("±10%に入った回（%）")
ax.set_title("重い処理の入り方を変えると、落ち着くまでの秒数が変わる")
ax.legend(frameon=False, loc="lower right", fontsize=8)
save(fig, "a1774_variants.png", SRC)

run_sec = round(time.time() - t0, 1)
with open(RES / "a1774_main.json", "w", encoding="utf-8") as f:
    json.dump(main, f, ensure_ascii=False, indent=1)
for rv in res_var:
    print(rv["variant"], rv["true_low1"], rv["true_fps"], rv["heavy_share_in_low1_frames_pct"], rv["first_T_within10_90pct"])
    for r_ in rv["by_T"]:
        print("  ", r_["T_sec"], round(r_["frames_mean"], 1), round(r_["low1_q10"], 3), round(r_["low1_q50"], 3), round(r_["low1_q90"], 3),
              r_["within_5pct"], r_["within_10pct"], r_["within_20pct"], r_["fps_mean_within_1pct"], round(r_["ratio_mean"], 4))
print(main["n_heavy_600s_mean"], "sec", run_sec)
