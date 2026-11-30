"""1773 コマごとに「1,000÷描く時間」を出して平均すると、コマの総数÷60秒よりどれだけ高く出るのか"""
import json, time, csv
import numpy as np
from common import (plt, save, RES, DATA, BLUE, ORANGE, GRAY, INK, LIGHT, GREEN, iter_field, frames_nowait, field_check,
                    FIELD_EXPECTED, MEDIANS, HEAVY_P, LOG_SD, q_inv, round_half_up)

t0 = time.time()
SRC = "出典：作成者が置いた架空のゲームの場面と描く時間（企画82の共通の場、場の種1773）"

# 置き方を変えた確かめ（どれも場の同じ乱数 z・u・s を使い、置き方だけ変える）
VARIANTS = [
    ("base", "共通の場（6区間 10〜18ms・ばらつき0.15・重い処理0.5%）", dict()),
    ("no_heavy", "重い処理なし", dict(heavy_p=0.0)),
    ("no_spread", "ばらつきなし（重い処理はあり）", dict(log_sd=0.0)),
    ("spread030", "ばらつき0.30", dict(log_sd=0.30)),
    ("heavy2pct", "重い処理2%", dict(heavy_p=0.02)),
    ("flat13", "6区間とも13ms", dict(medians=(13.0,) * 6)),
    ("flat13_no_heavy", "6区間とも13ms・重い処理なし", dict(medians=(13.0,) * 6, heavy_p=0.0)),
    ("flat13_plain", "6区間とも13ms・ばらつきなし・重い処理なし", dict(medians=(13.0,) * 6, heavy_p=0.0, log_sd=0.0)),
]

# 場の確かめ
fc = field_check()
fc_ok = fc == FIELD_EXPECTED

runs = []                    # 既定の1回ごとの値
sec_rows = []                # 既定の1回×区間
var = {k: dict(total=[], inv=[], busy=[]) for k, _, _ in VARIANTS}
for r, (z, u, s) in enumerate(iter_field()):
    for key, _, kw in VARIANTS:
        st, en, d, sec, idx = frames_nowait(z, u, s, **kw)
        n = len(d)
        var[key]["total"].append(n / 60)
        var[key]["inv"].append(float(np.mean(1e6 / d)))
        var[key]["busy"].append(n / (d.sum() / 1e6))
        if key == "base":
            inv = 1e6 / d
            heavy = u[idx] < HEAVY_P
            runs.append(dict(run=r + 1, n_frames=n, fps_total=n / 60, fps_mean_of_inv=float(inv.mean()),
                             fps_busy_time=n / (d.sum() / 1e6), last_end_us=int(en[-1]),
                             mean_dur_ms=float(d.mean() / 1000), n_heavy=int(heavy.sum()),
                             fps_mean_of_inv_no_heavy_frames=float(inv[~heavy].mean())))
            for k in range(6):
                m = sec == k
                sec_rows.append(dict(run=r + 1, section=k + 1, median_ms=MEDIANS[k], n_frames=int(m.sum()),
                                     fps_count_div10=m.sum() / 10, fps_mean_of_inv=float(inv[m].mean()),
                                     fps_busy_time=m.sum() / (d[m].sum() / 1e6)))

R = {k: np.array([x[k] for x in runs]) for k in runs[0]}
gap_pct = (R["fps_mean_of_inv"] / R["fps_total"] - 1) * 100
gap_busy_pct = (R["fps_busy_time"] / R["fps_total"] - 1) * 100
gap_inv_vs_busy_pct = (R["fps_mean_of_inv"] / R["fps_busy_time"] - 1) * 100


def summ(x, nd=3):
    x = np.asarray(x, dtype=float)
    return dict(mean=float(x.mean()), sd=float(x.std(ddof=1)), q10=float(q_inv(x, 0.1)), q50=float(q_inv(x, 0.5)),
                q90=float(q_inv(x, 0.9)), min=float(x.min()), max=float(x.max()))


# 区間ごと
sec_sum = []
for k in range(6):
    rows = [x for x in sec_rows if x["section"] == k + 1]
    a = np.array([x["fps_count_div10"] for x in rows]); b = np.array([x["fps_mean_of_inv"] for x in rows])
    c = np.array([x["fps_busy_time"] for x in rows])
    sec_sum.append(dict(section=k + 1, median_ms=MEDIANS[k], fps_count_div10_mean=float(a.mean()),
                        fps_mean_of_inv_mean=float(b.mean()), fps_busy_time_mean=float(c.mean()),
                        gap_pct_mean=float(((b / a - 1) * 100).mean()),
                        gap_vs_busy_pct_mean=float(((b / c - 1) * 100).mean()),
                        n_frames_mean=float(np.mean([x["n_frames"] for x in rows]))))

# 置き方ごと
var_rows = []
for key, label, kw in VARIANTS:
    t = np.array(var[key]["total"]); i = np.array(var[key]["inv"])
    g = (i / t - 1) * 100
    var_rows.append(dict(variant=key, label=label, fps_total_mean=float(t.mean()), fps_mean_of_inv_mean=float(i.mean()),
                         gap_pct_of_means=float((i.mean() / t.mean() - 1) * 100), gap_pct_mean=float(g.mean()),
                         gap_pct_min=float(g.min()), gap_pct_max=float(g.max()), runs_inv_not_higher=int((i <= t).sum())))

# 重い処理のコマを除いた平均（どこから差が来るかの目安）
inv_nh = R["fps_mean_of_inv_no_heavy_frames"]

main = dict(
    field_check=dict(expected=FIELD_EXPECTED, got=fc, match=fc_ok),
    runs=len(runs),
    fps_total=summ(R["fps_total"]), fps_mean_of_inv=summ(R["fps_mean_of_inv"]), fps_busy_time=summ(R["fps_busy_time"]),
    gap_pct_per_run=summ(gap_pct), gap_pct_of_means=float((R["fps_mean_of_inv"].mean() / R["fps_total"].mean() - 1) * 100),
    runs_inv_not_higher=int((R["fps_mean_of_inv"] <= R["fps_total"]).sum()),
    gap_busy_vs_total_pct=summ(gap_busy_pct), gap_inv_vs_busy_pct=summ(gap_inv_vs_busy_pct),
    mean_dur_ms=summ(R["mean_dur_ms"]), fps_from_mean_dur=float(np.mean(1000 / R["mean_dur_ms"])),
    n_heavy=summ(R["n_heavy"]), fps_mean_of_inv_no_heavy_frames=summ(inv_nh),
    by_section=sec_sum, variants=var_rows,
    rounded=dict(fps_total=round_half_up(R["fps_total"].mean(), 3), fps_mean_of_inv=round_half_up(R["fps_mean_of_inv"].mean(), 3),
                 gap_pct_of_means=round_half_up((R["fps_mean_of_inv"].mean() / R["fps_total"].mean() - 1) * 100, 2)),
)


def wcsv(path, rows):
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        for x in rows:
            w.writerow({k: (f"{v:.6f}" if isinstance(v, float) else v) for k, v in x.items()})


wcsv(DATA / "runs_1000.csv", runs)
wcsv(DATA / "runs_by_section.csv", sec_rows)
wcsv(RES / "by_section.csv", sec_sum)
wcsv(RES / "variants.csv", var_rows)

# ---- 図1：区間ごとの比べ ----
fig, ax = plt.subplots(figsize=(8, 4.4))
x = np.arange(6); w = 0.38
a = [r["fps_count_div10_mean"] for r in sec_sum]; b = [r["fps_mean_of_inv_mean"] for r in sec_sum]
ax.bar(x - w / 2, a, w, color=BLUE, label="コマの数÷10秒")
ax.bar(x + w / 2, b, w, color=ORANGE, label="コマごとの1,000÷描く時間の平均")
for i in range(6):
    ax.text(x[i] - w / 2, a[i] + 1, f"{a[i]:.3f}", ha="center", fontsize=8)
    ax.text(x[i] + w / 2, b[i] + 1, f"{b[i]:.3f}", ha="center", fontsize=8)
ax.set_xticks(x, [f"区間{k + 1}\n（{MEDIANS[k]:.0f}ms）" for k in range(6)])
ax.set_ylim(0, 115); ax.set_ylabel("1秒あたりのコマ数（1,000回の平均）")
ax.set_title("10秒の区間ごとでも、コマごとの平均のほうが高い")
ax.legend(frameon=False, loc="upper right", fontsize=9)
save(fig, "a1773_by_section.png", SRC)

# ---- 図2：1回ごとの差の分布 ----
fig, ax = plt.subplots(figsize=(8, 4.2))
ax.hist(gap_pct, bins=np.arange(np.floor(gap_pct.min()), np.ceil(gap_pct.max()) + 0.25, 0.25), color=BLUE, edgecolor="white")
ax.axvline(gap_pct.mean(), color=ORANGE, lw=1.5)
ax.text(gap_pct.mean() + 0.12, ax.get_ylim()[1] * 0.97, f"1,000回の平均 +{gap_pct.mean():.2f}%", color=ORANGE, fontsize=9, va="top",
        bbox=dict(facecolor="white", edgecolor="none", pad=1))
ax.set_xlabel("コマごとの1,000÷描く時間の平均が、総数÷60秒より高い割合（%）")
ax.set_ylabel("回の数（1,000回）")
ax.set_title("1,000回のどの回でも、コマごとの平均のほうが高く出た")
save(fig, "a1773_gap_per_run.png", SRC)

# ---- 図3：置き方を変えた差 ----
fig, ax = plt.subplots(figsize=(8.6, 4.6))
labs = [r["label"] for r in var_rows][::-1]; vals = [r["gap_pct_of_means"] for r in var_rows][::-1]
cols = [ORANGE if r["variant"] == "base" else BLUE for r in var_rows][::-1]
ax.barh(np.arange(len(vals)), vals, color=cols)
for i, v in enumerate(vals):
    ax.text(v + 0.15, i, f"+{v:.2f}%", va="center", fontsize=8.5)
ax.set_yticks(np.arange(len(vals)), labs, fontsize=8.5)
ax.set_xlim(0, max(vals) * 1.2)
ax.set_xlabel("コマごとの平均が総数÷60秒より高い割合（1,000回の平均どうし、%）")
ax.set_title(f"置き方を変えると差は+{min(vals):.2f}〜+{max(vals):.2f}%（どの置き方でも低くは出ない）")
save(fig, "a1773_variants.png", SRC)

main["run_sec"] = round(time.time() - t0, 1)
run_sec = main.pop("run_sec")
with open(RES / "a1773_main.json", "w", encoding="utf-8") as f:
    json.dump(main, f, ensure_ascii=False, indent=1)
print(json.dumps({k: main[k] for k in ["field_check", "fps_total", "fps_mean_of_inv", "gap_pct_per_run", "gap_pct_of_means", "runs_inv_not_higher", "gap_busy_vs_total_pct", "gap_inv_vs_busy_pct", "fps_mean_of_inv_no_heavy_frames", "fps_from_mean_dur"]}, ensure_ascii=False, indent=1))
print(json.dumps(sec_sum, ensure_ascii=False, indent=1)); print(json.dumps(var_rows, ensure_ascii=False, indent=1))
print("sec", run_sec)
