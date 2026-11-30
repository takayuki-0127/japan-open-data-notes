"""1734 全員が毎分同じ時刻に送る決まりと、端末ごとに送る時刻がずれている決まりで、衝突の件数はどちらが多いか（企画78の共通の場）"""
import json, time
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from common import (save, DATA, RES, BLUE, ORANGE, GRAY, INK, LIGHT, GREEN, make_field, make_edits, conflicts,
                    summarize, field_check, qpoint, N_DAYS, DAY_SEC, DELAY, N_TERM)

SEED = 1734
N_SETS = 200
WIDTHS = [0, 0.1, 0.2, 0.5, 1, 2, 5, 10, 20, 30, 60]   # 送る時刻のずれの幅（秒）。ずれ＝φk×幅÷60
SRC = "出典：架空の共有の表（企画78の共通の場、作成者が乱数で作成、共通の場 seed 1725、場面 seed 1734）"
t0 = time.time()

chk, cf0, sm0 = field_check(make_field())
if not chk["matches_field_values"]:
    raise SystemExit("共通の場の確かめの値と合わない: " + json.dumps(chk, ensure_ascii=False))
fd = make_field()
ZERO = np.zeros(N_TERM)


def window_mean(ph, interval):
    """目安の窓：端末 a の編集から端末 b が受け取るまでの平均（a の送るまで 間隔÷2 ＋ b が a の変更を受け取る次の送る時刻まで）。
    別の端末の組で平均。1日の初めと17:00 の端は入れない（1726 と同じ目安）"""
    w = []
    for a in range(ph.size):
        for b in range(ph.size):
            if a != b:
                g = (ph[b] - (ph[a] + DELAY)) % interval
                w.append(interval / 2 + DELAY + g)
    return float(np.mean(w))


def measure(f, phases, interval=60.0):
    cf = conflicts(f, interval=interval, phases=phases)
    sm = summarize(f, cf)
    a, b, arr, send = cf["pair_a"], cf["pair_b"], cf["arr"], cf["send"]
    tie = arr[a] == arr[b]
    n3 = sum(r["terms"] >= 3 for r in sm["clusters"])
    return {"conflicts_per_day": sm["conflicts_per_day"], "conflicts_total": sm["conflicts"],
            "pairs_per_day": sm["pairs_per_day"], "pairs_total": sm["pairs"], "lost_per_day": sm["lost_per_day"],
            "lost_total": sm["lost"], "clusters_3plus": int(n3),
            "pairs_same_arrival": int(tie.sum()), "pairs_same_arrival_pct": float(100 * tie.mean()) if a.size else 0.0,
            "pairs_same_arrival_at_1700": int((tie & (send[a] == DAY_SEC)).sum())}, sm, cf


# ---- 主な結果：ずらす（場の φ）と一斉（ずれ0） ----
stag, sm_s, cf_s = measure(fd, fd["phi"])
simu, sm_z, cf_z = measure(fd, ZERO)
w_stag = window_mean(fd["phi"], 60.0)
w_simu = window_mean(ZERO, 60.0)          # ずれ0：a の送るまで 平均30秒 ＋ 着いてから次の一斉の回まで 60秒 ＝ 90秒
main = {"staggered": {**stag, "window_mean_sec": w_stag}, "simultaneous": {**simu, "window_mean_sec": w_simu},
        "ratio_conflicts": simu["conflicts_per_day"] / stag["conflicts_per_day"],
        "ratio_pairs": simu["pairs_per_day"] / stag["pairs_per_day"],
        "ratio_lost": simu["lost_per_day"] / stag["lost_per_day"],
        "ratio_window_guide": w_simu / w_stag,
        "ratio_window_random_phase": (60 * 1.5) / (60 + DELAY),   # 送る時刻のずれがでたらめなときの目安（90秒÷60.2秒）
        "same_cell_pairs_per_day": sm_s["same_cell_pairs_per_day"]}

# 一斉に送るときの衝突の組を、同じ回に送った組（着く時刻が同じ）と、別の回に送った組に分ける
ed = fd["edits"]
a, b = cf_z["pair_a"], cf_z["pair_b"]
pz = pd.DataFrame({"day": ed["day"][a] + 1, "row": ed["row"][a], "col": ed["col"][a] + 1,
                   "first_term": [f"P{k + 1:02d}" for k in ed["term"][a]], "first_ms": ed["tms"][a],
                   "first_sent_sec": cf_z["send"][a],
                   "second_term": [f"P{k + 1:02d}" for k in ed["term"][b]], "second_ms": ed["tms"][b],
                   "second_sent_sec": cf_z["send"][b]})
pz["same_round"] = pz.first_sent_sec == pz.second_sent_sec
pz["gap_sec"] = (pz.second_ms - pz.first_ms) / 1000
# ずらしたときに、同じ2つの編集が衝突の組だったか
spairs = set(zip(cf_s["pair_a"].tolist(), cf_s["pair_b"].tolist()))
pz["also_conflict_when_staggered"] = [(x, y) in spairs for x, y in zip(a.tolist(), b.tolist())]
zpairs = set(zip(a.tolist(), b.tolist()))
main["pairs_both"] = int(pz.also_conflict_when_staggered.sum())
main["pairs_only_simultaneous"] = int((~pz.also_conflict_when_staggered).sum())
main["pairs_only_staggered"] = int(sum((x, y) not in zpairs for x, y in spairs))
main["simultaneous_same_round_pairs"] = int(pz.same_round.sum())
main["simultaneous_same_round_pct"] = float(100 * pz.same_round.mean())
main["simultaneous_gap_mean_sec"] = float(pz.gap_sec.mean())
sp = pd.DataFrame({"gap": (ed["tms"][cf_s["pair_b"]] - ed["tms"][cf_s["pair_a"]]) / 1000})
main["staggered_gap_mean_sec"] = float(sp.gap.mean())

# ---- 確かめ1：ずれの幅（ずれ＝φk×幅÷60）。幅0が一斉、幅60が場 ----
wrows = []
for W in WIDTHS:
    m, _, _ = measure(fd, fd["phi"] * W / 60.0)
    wrows.append({"width_sec": W, **m, "window_mean_sec": window_mean(fd["phi"] * W / 60.0, 60.0)})
wtab = pd.DataFrame(wrows)
wtab["vs_staggered"] = wtab.conflicts_per_day / stag["conflicts_per_day"]

# ---- 確かめ2：送る間隔 10・300秒でも（ずらす＝φk×間隔÷60、一斉＝0） ----
irows = []
for I in [10, 60, 300]:
    ms, _, _ = measure(fd, fd["phi"] * I / 60.0, I)
    mz, _, _ = measure(fd, ZERO, I)
    irows.append({"interval_sec": I, "staggered_per_day": ms["conflicts_per_day"], "simultaneous_per_day": mz["conflicts_per_day"],
                  "ratio": mz["conflicts_per_day"] / ms["conflicts_per_day"],
                  "staggered_pairs_per_day": ms["pairs_per_day"], "simultaneous_pairs_per_day": mz["pairs_per_day"],
                  "ratio_pairs": mz["pairs_per_day"] / ms["pairs_per_day"],
                  "window_staggered": window_mean(fd["phi"] * I / 60.0, I), "window_simultaneous": window_mean(ZERO, I),
                  "simultaneous_same_arrival_pct": mz["pairs_same_arrival_pct"]})
itab = pd.DataFrame(irows)
itab["ratio_window_guide"] = itab.window_simultaneous / itab.window_staggered

# ---- 確かめ3：同じ作り方の250日を200組（種1734の生成器1つから続けて引く。1組ごとに、その組の φ と一斉で数える） ----
rng = np.random.default_rng(SEED)
srows = []
for s in range(N_SETS):
    f = make_edits(rng)
    cs = summarize(f, conflicts(f, phases=f["phi"]))
    cz = summarize(f, conflicts(f, phases=ZERO))
    srows.append({"set": s + 1, "staggered_per_day": cs["conflicts_per_day"], "simultaneous_per_day": cz["conflicts_per_day"],
                  "staggered_pairs_per_day": cs["pairs_per_day"], "simultaneous_pairs_per_day": cz["pairs_per_day"],
                  "ratio": cz["conflicts_per_day"] / cs["conflicts_per_day"],
                  "ratio_pairs": cz["pairs_per_day"] / cs["pairs_per_day"],
                  "window_staggered": window_mean(f["phi"], 60.0)})
sets = pd.DataFrame(srows)
ss = {}
for c in ["staggered_per_day", "simultaneous_per_day", "ratio", "ratio_pairs", "window_staggered"]:
    v = sets[c].to_numpy()
    ss[c] = {"mean": float(v.mean()), "q10": float(qpoint(v, 0.1)), "q50": float(qpoint(v, 0.5)),
             "q90": float(qpoint(v, 0.9)), "min": float(v.min()), "max": float(v.max())}
ss["ratio_of_means"] = ss["simultaneous_per_day"]["mean"] / ss["staggered_per_day"]["mean"]
ss["ratio_pairs_of_means"] = float(sets.simultaneous_pairs_per_day.mean() / sets.staggered_pairs_per_day.mean())
ss["sets_simultaneous_more_pct"] = float(100 * (sets.ratio > 1).mean())
ss["sets_ratio_ge_field_pct"] = float(100 * (sets.ratio >= main["ratio_conflicts"]).mean())
ss["sets_ratio_ge_1_5_pct"] = float(100 * (sets.ratio >= 1.5).mean())

# ---- 書き出し ----
wtab.to_csv(RES / "by_width.csv", index=False)
itab.to_csv(RES / "by_interval.csv", index=False)
sets.to_csv(RES / "sets200.csv", index=False)
pz.to_csv(RES / "simultaneous_pairs.csv", index=False)
pd.DataFrame({"day": np.arange(1, N_DAYS + 1), "staggered": sm_s["per_day"], "simultaneous": sm_z["per_day"]}).to_csv(
    RES / "per_day.csv", index=False)
pd.DataFrame({"terminal": [f"P{k + 1:02d}" for k in range(N_TERM)], "phi_sec": fd["phi"], "simultaneous_sec": ZERO}).to_csv(
    DATA / "send_phase.csv", index=False)
out = {"field_check": chk, "main": main, "by_width": wrows, "by_interval": irows, "sets200": ss}

# ---- 図1：ずらす・一斉の1日の衝突（と、目安の窓の比で見込んだ値） ----
fig, ax = plt.subplots(figsize=(6.8, 4.2))
v = [stag["conflicts_per_day"], simu["conflicts_per_day"]]
guide = stag["conflicts_per_day"] * main["ratio_window_guide"]
ax.bar([0, 1], v, width=0.55, color=[BLUE, ORANGE])
ax.hlines(guide, 0.72, 1.28, color=INK, ls="--", lw=1.2)
ax.text(1.32, guide, f"ずらしたときの件数×目安の窓の比\n（{w_simu:.0f}秒÷{w_stag:.3f}秒）＝{guide:.3f}件", va="center", fontsize=8.5, color=INK)
for i in range(2):
    ax.text(i, v[i] / 2, f"{v[i]:.3f}件", ha="center", fontsize=11, color="white")
ax.set_xticks([0, 1], ["端末ごとに送る時刻が\nずれる（共通の場）", "全員が毎分0秒に\n一斉に送る"])
ax.set_xlim(-0.5, 2.6); ax.set_ylim(0, max(v) * 1.25)
ax.set_ylabel("衝突の件数（1日平均、場の250日）")
ax.set_title(f"一斉に送ると衝突は{main['ratio_conflicts']:.2f}倍だった")
save(fig, "a1734_main_compare.png", SRC)

# ---- 図2：ずれの幅と衝突の件数 ----
fig, ax = plt.subplots(figsize=(7, 4.2))
xs = np.arange(len(WIDTHS))
ax.plot(xs, wtab.conflicts_per_day, "o-", color=BLUE)
for x, y in zip(xs, wtab.conflicts_per_day):
    ax.text(x, y + 0.08, f"{y:.3f}", ha="center", fontsize=8, color=INK)
ax.axhline(stag["conflicts_per_day"], color=GRAY, ls="--", lw=1)
ax.set_xticks(xs, [f"{w:g}" for w in WIDTHS])
ax.set_ylim(0, wtab.conflicts_per_day.max() * 1.2)
ax.set_xlabel("送る時刻のずれの幅（秒。0は一斉、60は共通の場。目盛りは等間隔でない）")
ax.set_ylabel("衝突の件数（1日平均）")
ax.set_title("ずれの幅が届くまでの0.2秒以下なら、一斉とほぼ同じだけ起きた")
save(fig, "a1734_by_width.png", SRC)

# ---- 図3：200組の倍率（一斉÷ずらす） ----
fig, ax = plt.subplots(figsize=(6.8, 4))
ax.hist(sets.ratio, bins=20, color=BLUE)
ax.axvline(1, color=GRAY, ls=":", label="同じ（1倍）")
ax.axvline(main["ratio_window_random_phase"], color=ORANGE, ls="--",
           label=f"目安（90秒÷60.2秒＝{main['ratio_window_random_phase']:.3f}倍）")
ax.set_xlabel("一斉に送る÷ずらして送る（1組ごとの衝突の件数の倍率）"); ax.set_ylabel("組の数")
ax.set_title("同じ作り方の250日を200組作り直したときの倍率")
ax.legend(fontsize=8.5, frameon=False)
save(fig, "a1734_sets_ratio.png", SRC)

json.dump(out, open(RES / "a1734_main.json", "w"), ensure_ascii=False, indent=1,
          default=lambda o: o.item() if hasattr(o, "item") else str(o))
print(json.dumps({k: out[k] for k in ["main", "sets200"]}, ensure_ascii=False, indent=1, default=float))
print(wtab.to_string()); print(itab.to_string())
print("run_sec", round(time.time() - t0, 1))
