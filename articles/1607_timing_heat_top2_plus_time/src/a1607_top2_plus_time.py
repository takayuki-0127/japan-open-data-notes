"""A1607 10人ずつ20組で走り、各組の上位2人と、残りのタイムの速い8人が次へ進む決まりでは、
くじで組を分けると、本当の速さの上位48人のうち何人が落ち、タイムだけで選ぶときより何人多いのか。
企画68の共通の場（架空の地域の大人の記録会、参加者200人、1,000m を10人ずつ20組）。seed 1607"""
import time, json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from common import save, RES, DATA, BLUE, ORANGE, GRAY, INK, LIGHT, GREEN

T0 = time.time()
SEED = 1607
N = 200
HEAT = 10
N_HEATS = 20
MU, SD, LO, HI = 240.0, 25.0, 190.0, 330.0
FORM = 0.015
K_PLACE, K_TIME = 2, 8
ADV = 48
N_REP = 2000
N_ROB = 300
SRC = "出典：架空の記録会の参加者200人・1,000m（作成者が置いた本当のタイム・その日の調子の振れからの乱数、seed 1607）"


def true_times(rng, n=N, sd=SD):
    t = rng.normal(MU, sd, n)
    bad = (t < LO) | (t > HI)
    while bad.any():
        t[bad] = rng.normal(MU, sd, bad.sum())
        bad = (t < LO) | (t > HI)
    return t


def advance(actual, heat, k_place, k_time, adv=ADV):
    """各組の上位 k_place 人（着順）＋残りのタイムの速い人で合わせて adv 人"""
    sel = np.zeros(len(actual), bool)
    place = np.zeros(len(actual), int)
    for h in np.unique(heat):
        idx = np.where(heat == h)[0]
        o = idx[np.argsort(actual[idx])]
        place[o] = np.arange(1, len(o) + 1)
        sel[o[:k_place]] = True
    rest = np.where(~sel)[0]
    n_more = adv - sel.sum()
    sel[rest[np.argsort(actual[rest])[:n_more]]] = True
    return sel, place


def one_day(rng, sd=SD, form=FORM, k_place=K_PLACE, k_time=K_TIME):
    tt = true_times(rng, sd=sd)
    actual = np.round(tt * (1 + form * rng.normal(0, 1, N)), 3)
    heat = rng.permutation(np.repeat(np.arange(N_HEATS), HEAT))
    true_rank = np.argsort(np.argsort(tt)) + 1
    top = true_rank <= ADV
    sel_rule, place = advance(actual, heat, k_place, k_time)
    sel_time = np.zeros(N, bool); sel_time[np.argsort(actual)[:ADV]] = True
    return tt, actual, heat, true_rank, top, sel_rule, sel_time, place


def metrics(tt, actual, heat, true_rank, top, sel_rule, sel_time, place, k_place=K_PLACE):
    miss_rule = int((top & ~sel_rule).sum())
    miss_time = int((top & ~sel_time).sum())
    by_place = sel_rule & (place <= k_place)
    # 本当の上位48人が同じ組に何人いたか
    n_top_in_heat = np.bincount(heat, top.astype(int), N_HEATS)[heat]
    lost = top & ~sel_rule
    return dict(miss_rule=miss_rule, miss_time=miss_time, extra=miss_rule - miss_time,
                miss_both=int((top & ~sel_rule & ~sel_time).sum()),
                lost_rule_only=int((top & ~sel_rule & sel_time).sum()),
                lost_time_only=int((top & sel_rule & ~sel_time).sum()),
                in_by_rule_only=int((~top & sel_rule & ~sel_time).sum()),
                place_adv_not_top=int((by_place & ~top).sum()),
                worst_true_rank_rule=int(true_rank[sel_rule].max()),
                worst_true_rank_time=int(true_rank[sel_time].max()),
                lost_rule_only_mean_true_rank=round(float(true_rank[top & ~sel_rule & sel_time].mean()), 4) if (top & ~sel_rule & sel_time).any() else np.nan,
                lost_heat_top_count=round(float(n_top_in_heat[lost].mean()), 4) if lost.any() else np.nan,
                top20_lost_rule=int(((true_rank <= 20) & ~sel_rule).sum()),
                top20_lost_time=int(((true_rank <= 20) & ~sel_time).sum()))


rng = np.random.default_rng(SEED)

# ---- 最初の記録会（data）
r0 = one_day(rng)
tt0, act0, heat0, tr0, top0, sr0, st0, pl0 = r0
df0 = pd.DataFrame({"bib": np.arange(1, N + 1), "heat": heat0 + 1, "true_s": np.round(tt0, 3), "true_rank": tr0,
                    "day_s": act0, "place_in_heat": pl0, "adv_rule": sr0.astype(int), "adv_time_only": st0.astype(int)})
df0.sort_values(["heat", "place_in_heat"]).to_csv(DATA / "meet_first.csv", index=False)
m0 = metrics(*r0)

# ---- 2,000回
rows = []
p_rule = np.zeros(N); p_time = np.zeros(N)
heat_top = []  # (同じ組の本当の上位48人の数, 進めなかったか) を本当の上位48人ごとに
for k in range(N_REP):
    r = one_day(rng)
    m = metrics(*r); m["rep"] = k + 1
    rows.append(m)
    tt, actual, heat, true_rank, top, sel_rule, sel_time, place = r
    p_rule[true_rank - 1] += sel_rule; p_time[true_rank - 1] += sel_time
    nth = np.bincount(heat, top.astype(int), N_HEATS)[heat]
    for c, lost_r, lost_t in zip(nth[top], ~sel_rule[top], ~sel_time[top]):
        heat_top.append((c, lost_r, lost_t))
rep = pd.DataFrame(rows)
cols = ["rep"] + [c for c in rep.columns if c != "rep"]
rep[cols].round(4).to_csv(RES / "repeat_base.csv", index=False)
p_rule /= N_REP; p_time /= N_REP
curve = pd.DataFrame({"true_rank": np.arange(1, N + 1), "adv_pct_rule": np.round(100 * p_rule, 2), "adv_pct_time": np.round(100 * p_time, 2)})
curve.to_csv(RES / "adv_by_true_rank.csv", index=False)
ht = pd.DataFrame(heat_top, columns=["n_top_in_heat", "lost_rule", "lost_time"])
ht_s = ht.groupby("n_top_in_heat").agg(people=("lost_rule", "size"), lost_rule_pct=("lost_rule", "mean"), lost_time_pct=("lost_time", "mean")).reset_index()
ht_s["lost_rule_pct"] = (100 * ht_s.lost_rule_pct).round(2); ht_s["lost_time_pct"] = (100 * ht_s.lost_time_pct).round(2)
ht_s["people_share_pct"] = (100 * ht_s.people / ht_s.people.sum()).round(2)
ht_s.to_csv(RES / "lost_by_heat_strength.csv", index=False)


def summ(df):
    out = {c: round(float(df[c].mean()), 4) for c in df.columns if c != "rep"}
    out["extra_p5_p95"] = [float(np.percentile(df.extra, 5)), float(np.percentile(df.extra, 95))]
    out["miss_rule_p5_p95"] = [float(np.percentile(df.miss_rule, 5)), float(np.percentile(df.miss_rule, 95))]
    out["extra_pos_pct"] = round(float(100 * (df.extra > 0).mean()), 2)
    out["extra_neg_pct"] = round(float(100 * (df.extra < 0).mean()), 2)
    out["extra_zero_pct"] = round(float(100 * (df.extra == 0).mean()), 2)
    return out


base = summ(rep)

# ---- 確かめ：24通り
rob = []
for sd in (15.0, 25.0, 35.0):
    for form in (0.0, 0.0075, 0.015, 0.03):
        for kp, kt in ((1, 28), (2, 8)):
            rr = [metrics(*one_day(rng, sd=sd, form=form, k_place=kp, k_time=kt), k_place=kp) for _ in range(N_ROB)]
            q = pd.DataFrame(rr)
            rob.append(dict(true_sd_s=sd, form_sd_pct=round(100 * form, 2), rule=f"各組{kp}人＋タイム{kt}人",
                            miss_rule=round(q.miss_rule.mean(), 4), miss_time=round(q.miss_time.mean(), 4),
                            extra=round(q.extra.mean(), 4), extra_pos_pct=round(100 * (q.extra > 0).mean(), 2),
                            worst_true_rank_rule=round(q.worst_true_rank_rule.mean(), 2)))
rob = pd.DataFrame(rob)
rob.to_csv(RES / "robust.csv", index=False)

main = {
    "setting": {"n": N, "heats": N_HEATS, "per_heat": HEAT, "advance": ADV, "by_place_per_heat": K_PLACE, "by_time": K_TIME,
                "true_1000m_mean_s": MU, "true_1000m_sd_s": SD, "range_s": [LO, HI], "form_sd_pct": 100 * FORM,
                "n_rep": N_REP, "n_rob_each": N_ROB},
    "first_meet": m0,
    "base_repeat": base,
    "top48_in_heat3plus_pct": round(float(100 * (ht.n_top_in_heat >= 3).mean()), 2),
    "adv_pct_examples": {str(r): {"rule": float(curve.adv_pct_rule[r - 1]), "time": float(curve.adv_pct_time[r - 1])} for r in (10, 30, 40, 45, 48, 50, 55, 60, 70, 80)},
    "robust_range": {
        "top2plus8_extra_min_max": [float(rob[rob.rule == "各組2人＋タイム8人"].extra.min()), float(rob[rob.rule == "各組2人＋タイム8人"].extra.max())],
        "top1plus28_extra_min_max": [float(rob[rob.rule == "各組1人＋タイム28人"].extra.min()), float(rob[rob.rule == "各組1人＋タイム28人"].extra.max())],
    },
}
with open(RES / "a1607_main.json", "w", encoding="utf-8") as f:
    json.dump(main, f, ensure_ascii=False, indent=1)

# ---- 図1：落ちた本当の上位48人の数
fig, ax = plt.subplots(figsize=(7.4, 4.2))
mx = int(max(rep.miss_rule.max(), rep.miss_time.max()))
bins = np.arange(-0.5, mx + 1.5, 1)
cr = np.histogram(rep.miss_rule, bins)[0] / N_REP * 100
ct = np.histogram(rep.miss_time, bins)[0] / N_REP * 100
x = np.arange(0, mx + 1)
ax.bar(x - 0.2, ct, 0.4, color=BLUE, label=f"タイムだけで48人（平均 {base['miss_time']:g}人）")
ax.bar(x + 0.2, cr, 0.4, color=ORANGE, label=f"各組2人＋タイム8人（平均 {base['miss_rule']:g}人）")
ax.set_xticks(x)
ax.set_xlabel("落ちた本当の上位48人の数")
ax.set_ylabel("回の割合（%、2,000回）")
ax.set_title("本当の速さの上位48人のうち、次へ進めなかった人の数")
ax.legend(frameon=False)
save(fig, "a1607_missed_hist.png", SRC)

# ---- 図2：本当の順位ごとの進んだ割合
fig, ax = plt.subplots(figsize=(7.4, 4.2))
ax.plot(curve.true_rank, curve.adv_pct_time, color=BLUE, label="タイムだけで48人")
ax.plot(curve.true_rank, curve.adv_pct_rule, color=ORANGE, label="各組2人＋タイム8人")
ax.axvline(48.5, color=GRAY, lw=0.8, ls="--")
ax.text(49.5, 92, "本当の48位と49位の境", fontsize=9, color=GRAY)
ax.set_xlim(0, 120)
ax.set_ylim(0, 105)
ax.set_xlabel("本当の速さの順位")
ax.set_ylabel("次へ進んだ割合（%）")
ax.set_title("本当の順位ごとの、次へ進んだ割合（2,000回）")
ax.legend(frameon=False, loc="lower left")
save(fig, "a1607_adv_by_rank.png", SRC)

# ---- 図3：確かめ（多く落ちた人数）
fig, axes = plt.subplots(1, 3, figsize=(10.6, 4.0), sharey=True)
ymax = rob.extra.max() * 1.25
for ax, sd in zip(axes, (15.0, 25.0, 35.0)):
    q = rob[rob.true_sd_s == sd]
    xs = np.arange(4)
    for j, (rule, col) in enumerate((("各組1人＋タイム28人", GREEN), ("各組2人＋タイム8人", ORANGE))):
        s = q[q.rule == rule]
        ax.bar(xs + (j - 0.5) * 0.38, s.extra, 0.38, color=col, label=rule)
        for xx, v in zip(xs + (j - 0.5) * 0.38, s.extra):
            ax.text(xx, max(v, 0), f"{v:g}", ha="center", va="bottom", fontsize=7)
    ax.axhline(0, color=INK, lw=0.8)
    ax.set_xticks(xs); ax.set_xticklabels(["0%", "0.75%", "1.5%", "3%"])
    ax.set_xlabel("その日の調子の振れ（標準偏差）")
    ax.set_title(f"本当のタイムの標準偏差 {sd:.0f}秒" + ("（共通の場）" if sd == 25 else ""), fontsize=11)
    ax.set_ylim(min(0, rob.extra.min() * 1.3), ymax)
axes[0].set_ylabel("タイムだけより多く落ちた人数（平均）")
axes[2].legend(frameon=False, fontsize=8.5, loc="upper right")
fig.suptitle("決まりで多く落ちた本当の上位48人の数（タイムだけで選ぶときとの差、各300回）", y=1.03)
save(fig, "a1607_robust.png", SRC)

print(json.dumps(m0, ensure_ascii=False))
print(json.dumps(base, ensure_ascii=False))
print(json.dumps(main["adv_pct_examples"], ensure_ascii=False))
print(ht_s.to_string())
print("sec", round(time.time() - T0, 1))
