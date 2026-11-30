"""1726 送る間隔を60秒から10秒・300秒にすると、衝突は6分の1・5倍になるか（企画78の共通の場）"""
import json, time
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from common import (save, DATA, RES, BLUE, ORANGE, GRAY, INK, LIGHT, GREEN, make_field, make_edits, conflicts,
                    summarize, field_check, qpoint, N_DAYS, DAY_SEC, DELAY)

SEED = 1726
MAIN = [10, 60, 300]
ALL = [5, 10, 20, 30, 60, 120, 180, 300, 600]
N_SETS = 200
SRC = "出典：架空の共有の表（企画78の共通の場、作成者が乱数で作成、共通の場 seed 1725、場面 seed 1726）"
t0 = time.time()

chk, cf0, sm0 = field_check(make_field())
if not chk["matches_field_values"]:
    raise SystemExit("共通の場の確かめの値と合わない: " + json.dumps(chk, ensure_ascii=False))
fd = make_field()


def window_mean(phi, interval):
    """目安の窓：端末 a の編集から、端末 b が受け取るまでの平均（a の送るまで 間隔÷2 ＋ 0.2秒 ＋ b の次に送るまで）。
    別の端末の組（a・b と b・a）で平均し、1日の初めと17:00 の端は入れない"""
    ph = phi * interval / 60.0
    w = []
    for a in range(ph.size):
        for b in range(ph.size):
            if a != b:
                g = (ph[b] - (ph[a] + DELAY)) % interval
                w.append(interval / 2 + DELAY + g)
    return float(np.mean(w))


def wrap_share(phi, interval):
    """相手（b）の送る時刻が、自分（a）の変更が着くまでの0.2秒の間に来てしまう組の割合（そのときは丸1回分待つ）"""
    ph = phi * interval / 60.0
    n = [((ph[b] - ph[a]) % interval) < DELAY for a in range(ph.size) for b in range(ph.size) if a != b]
    return float(100 * np.mean(n))


rows, perday = [], {}
for I in ALL:
    cf = conflicts(fd, interval=I)
    sm = summarize(fd, cf)
    n3 = sum(r["terms"] >= 3 for r in sm["clusters"])
    wm = window_mean(fd["phi"], I)
    rows.append({"interval_sec": I, "conflicts_per_day": sm["conflicts_per_day"], "conflicts_total": sm["conflicts"],
                 "conflict_pairs_per_day": sm["pairs_per_day"], "same_cell_pairs_per_day": sm["same_cell_pairs_per_day"],
                 "clusters_3plus": n3, "clusters_3plus_pct": 100 * n3 / max(sm["conflicts"], 1),
                 "clusters_per_pair": sm["conflicts"] / max(sm["pairs"], 1),
                 "window_mean_sec": wm, "wrap_pairs_pct": wrap_share(fd["phi"], I),
                 "pairs_guide": sm["same_cell_pairs_per_day"] * 2 * wm / DAY_SEC})
    perday[I] = sm["per_day"]
tab = pd.DataFrame(rows)
b60 = tab.set_index("interval_sec").loc[60]
tab["conflicts_vs_60"] = tab.conflicts_per_day / b60.conflicts_per_day
tab["pairs_vs_60"] = tab.conflict_pairs_per_day / b60.conflict_pairs_per_day
tab["interval_vs_60"] = tab.interval_sec / 60
tab["window_vs_60"] = tab.window_mean_sec / b60.window_mean_sec
tab["pairs_guide_vs_actual"] = tab.conflict_pairs_per_day / tab.pairs_guide
main = tab[tab.interval_sec.isin(MAIN)].copy()

# ---- 確かめ：同じ作り方の250日を200組（種1726の生成器1つから続けて引く。1組ごとに 10・60・300秒で数える） ----
rng = np.random.default_rng(SEED)
srows = []
for s in range(N_SETS):
    f = make_edits(rng)
    r = {"set": s + 1}
    for I in MAIN:
        sm = summarize(f, conflicts(f, interval=I))
        r[f"conflicts_{I}"] = sm["conflicts_per_day"]; r[f"pairs_{I}"] = sm["pairs_per_day"]
    r["ratio_10_vs_60"] = r["conflicts_10"] / r["conflicts_60"]
    r["ratio_300_vs_60"] = r["conflicts_300"] / r["conflicts_60"]
    srows.append(r)
sets = pd.DataFrame(srows)
ss = {}
for c in ["conflicts_10", "conflicts_60", "conflicts_300", "pairs_10", "pairs_60", "pairs_300",
          "ratio_10_vs_60", "ratio_300_vs_60"]:
    v = sets[c].to_numpy()
    ss[c] = {"mean": float(v.mean()), "q10": float(qpoint(v, 0.1)), "q50": float(qpoint(v, 0.5)),
             "q90": float(qpoint(v, 0.9)), "min": float(v.min()), "max": float(v.max())}
ss["ratio_of_means_10_vs_60"] = ss["conflicts_10"]["mean"] / ss["conflicts_60"]["mean"]
ss["ratio_of_means_300_vs_60"] = ss["conflicts_300"]["mean"] / ss["conflicts_60"]["mean"]
ss["pairs_ratio_of_means_10_vs_60"] = ss["pairs_10"]["mean"] / ss["pairs_60"]["mean"]
ss["pairs_ratio_of_means_300_vs_60"] = ss["pairs_300"]["mean"] / ss["pairs_60"]["mean"]
ss["sets_10_below_one_sixth_pct"] = float(100 * (sets.ratio_10_vs_60 <= 1 / 6).mean())
ss["sets_300_ge_5x_pct"] = float(100 * (sets.ratio_300_vs_60 >= 5).mean())
ss["sets_ratio10_ge_field_pct"] = float(100 * (sets.ratio_10_vs_60 >= float(main.iloc[0].conflicts_vs_60)).mean())
ss["guide_random_phase_10_vs_60"] = (10 + DELAY) / (60 + DELAY)     # 送る時刻のずれがでたらめなときの目安の窓の比
ss["guide_random_phase_300_vs_60"] = (300 + DELAY) / (60 + DELAY)

tab.to_csv(RES / "by_interval.csv", index=False)
sets.to_csv(RES / "sets200.csv", index=False)
pd.DataFrame({"day": np.arange(1, N_DAYS + 1), **{f"interval_{I}": perday[I] for I in MAIN}}).to_csv(
    RES / "per_day_by_interval.csv", index=False)
pd.DataFrame({"terminal": [f"P{k + 1:02d}" for k in range(20)], "phi_sec": fd["phi"],
              **{f"phase_{I}s": fd["phi"] * I / 60 for I in MAIN}}).to_csv(DATA / "send_phase.csv", index=False)

out = {"field_check": chk, "by_interval": rows,
       "main": main[["interval_sec", "conflicts_per_day", "conflicts_vs_60", "conflict_pairs_per_day", "pairs_vs_60",
                     "interval_vs_60", "window_mean_sec", "window_vs_60", "wrap_pairs_pct", "clusters_3plus", "clusters_per_pair",
                     "pairs_guide", "pairs_guide_vs_actual"]].to_dict("records"),
       "sets200": ss}

# ---- 図1：10・60・300秒の1日の衝突と、間隔に比例したらの値 ----
fig, ax = plt.subplots(figsize=(7, 4.2))
x = np.arange(3)
v = main.conflicts_per_day.to_numpy()
prop = b60.conflicts_per_day * main.interval_vs_60.to_numpy()
ax.bar(x - 0.18, v, width=0.36, color=BLUE, label="数えた衝突の件数（場の250日）")
ax.bar(x + 0.18, prop, width=0.36, color=LIGHT, label="間隔に比例したら（60秒の値×間隔÷60）")
for i in range(3):
    ax.text(i - 0.18, v[i] + 0.3, f"{v[i]:.3f}", ha="center", fontsize=9.5, color=INK)
    ax.text(i + 0.18, prop[i] + 0.3, f"{prop[i]:.3f}", ha="center", fontsize=9.5, color=GRAY)
ax.set_xticks(x, [f"{I}秒ごと" for I in MAIN]); ax.set_ylim(0, max(prop) * 1.15)
ax.set_ylabel("衝突の件数（1日平均）")
ax.set_title("10秒では比例より多く、300秒では比例より少なかった")
ax.legend(fontsize=8.5, frameon=False, loc="upper left")
save(fig, "a1726_main_intervals.png", SRC)

# ---- 図2：60秒を1とした倍率（間隔・衝突の組・衝突の件数）。両方の軸は対数 ----
fig, ax = plt.subplots(figsize=(7, 4.3))
ax.plot(tab.interval_sec, tab.interval_vs_60, "--", color=GRAY, label="間隔÷60")
ax.plot(tab.interval_sec, tab.pairs_vs_60, "o-", color=ORANGE, label="衝突の組")
ax.plot(tab.interval_sec, tab.conflicts_vs_60, "s-", color=BLUE, label="衝突の件数（つながりで1件）")
ax.set_xscale("log"); ax.set_yscale("log")
ax.set_xticks(ALL, [str(I) for I in ALL]); ax.minorticks_off()
yt = [0.1, 0.2, 0.5, 1, 2, 5, 10]
ax.set_yticks(yt, [f"{v:g}" for v in yt])
ax.set_xlabel("送る間隔（秒、対数の目盛り）"); ax.set_ylabel("60秒のときを1とした倍率（対数の目盛り）")
ax.set_title("衝突の組は間隔にほぼ比例し、件数は長い間隔で比例より下がった")
ax.legend(fontsize=8.5, frameon=False)
save(fig, "a1726_ratio_by_interval.png", SRC)

# ---- 図3：200組の倍率の散らばり（10秒÷60秒、300秒÷60秒） ----
fig, axs = plt.subplots(1, 2, figsize=(8.2, 3.8))
for ax, c, ref, lab in [(axs[0], "ratio_10_vs_60", 1 / 6, "10秒÷60秒"), (axs[1], "ratio_300_vs_60", 5, "300秒÷60秒")]:
    ax.hist(sets[c], bins=20, color=BLUE)
    ax.axvline(ref, color=ORANGE, ls="--", label=f"比例なら {ref:.3f}" if ref < 1 else f"比例なら {ref:.0f}")
    ax.set_xlabel(lab + "（1組ごとの倍率）"); ax.set_ylabel("組の数")
    ax.legend(fontsize=8.5, frameon=False)
fig.suptitle("同じ作り方の250日を200組作り直したときの倍率", fontsize=12)
save(fig, "a1726_sets_ratio.png", SRC)

json.dump(out, open(RES / "a1726_main.json", "w"), ensure_ascii=False, indent=1,
          default=lambda o: o.item() if hasattr(o, "item") else str(o))
print(json.dumps({k: out[k] for k in ["main", "sets200"]}, ensure_ascii=False, indent=1, default=float))
print(tab.to_string())
print("run_sec", round(time.time() - t0, 1))
