"""A1606 1,000mのタイムを0.1秒に切り捨てて記録すると、200人の中で同着は何組出て、
0.001秒まで測った順位とどれだけ入れかわるのか。
企画68の共通の場（架空の地域の大人の記録会、参加者200人、1,000m を10人ずつ20組）。seed 1606"""
import time, json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.special import ndtr
from common import save, RES, DATA, BLUE, ORANGE, GRAY, INK, LIGHT, GREEN

T0 = time.time()
SEED = 1606
N = 200
HEAT = 10
MU, SD, LO, HI = 240.0, 25.0, 190.0, 330.0
FORM = 0.015
UNITS_MS = [10, 50, 100, 200, 500, 1000]     # 記録の単位（0.001秒が1）
BASE_MS = 100
N_REP = 1000
N_ROB = 200
ROB_UNITS_MS = [10, 100, 1000]
SRC = "出典：架空の記録会の参加者200人・1,000m（作成者が置いた本当のタイム・その日の調子の振れからの乱数、seed 1606）"


def true_times(rng, n, mu=MU, sd=SD):
    t = rng.normal(mu, sd, n)
    bad = (t < LO) | (t > HI)
    while bad.any():
        t[bad] = rng.normal(mu, sd, bad.sum())
        bad = (t < LO) | (t > HI)
    return t


def one_day(rng, n=N, sd=SD):
    tt = true_times(rng, n, sd=sd)
    actual = tt * (1 + FORM * rng.normal(0, 1, n))
    ms = np.round(actual * 1000).astype(np.int64)            # 機械の時計（0.001秒まで）
    heat = rng.permutation(np.repeat(np.arange(n // HEAT), HEAT))
    return tt, ms, heat


def comp_rank(v):
    """小さいほど上。同じ値は同じ順位（1,2,2,4）"""
    order = np.argsort(v, kind="stable")
    s = v[order]
    first = np.r_[True, s[1:] != s[:-1]]
    pos = np.arange(1, len(v) + 1)
    rk = np.maximum.accumulate(np.where(first, pos, 0))
    r = np.empty(len(v), int); r[order] = rk
    return r


def tie_stats(ms, heat, unit_ms, bib):
    rec = ms // unit_ms                                         # 切り捨て
    r_ok = comp_rank(ms)
    r_rec = comp_rank(rec)
    vals, cnt = np.unique(rec, return_counts=True)
    groups = cnt[cnt >= 2]
    # 同着の組の中の2人ずつ：同じ組（同じレース）か別の組か
    same_heat_pairs = cross_pairs = 0
    cross_groups = 0
    for v in vals[cnt >= 2]:
        idx = np.where(rec == v)[0]
        h = heat[idx]
        _, hc = np.unique(h, return_counts=True)
        sp = int((hc * (hc - 1) // 2).sum())
        tp = len(idx) * (len(idx) - 1) // 2
        same_heat_pairs += sp; cross_pairs += tp - sp
        if len(hc) >= 2:
            cross_groups += 1
    # 同着を番号の小さい順で分けたとき・同じ組の中は着順で分けたときに逆になる組
    ok_less = ms[:, None] < ms[None, :]
    tie = rec[:, None] == rec[None, :]
    bib_after = bib[:, None] > bib[None, :]
    rev_bib = int((ok_less & tie & bib_after).sum())
    diff_heat = heat[:, None] != heat[None, :]
    rev_heat_order = int((ok_less & tie & bib_after & diff_heat).sum())
    rev_strict = int((ok_less & (rec[:, None] > rec[None, :])).sum())   # 記録で逆になった組（切り捨てでは0のはず）
    # 上位10位
    top10_tie = int(np.isin(rec[r_ok <= 10], vals[cnt >= 2]).sum())
    return dict(groups=int(len(groups)), people_in_ties=int(groups.sum()),
                tied_pairs=int((cnt * (cnt - 1) // 2).sum()),
                max_group=int(cnt.max()), same_heat_pairs=same_heat_pairs, cross_heat_pairs=cross_pairs,
                cross_groups=cross_groups,
                rank_changed=int((r_rec != r_ok).sum()),
                rank_diff_mean=float(np.abs(r_rec - r_ok).mean()), rank_diff_max=int(np.abs(r_rec - r_ok).max()),
                rev_by_bib=rev_bib, rev_after_heat_order=rev_heat_order, rev_strict=rev_strict, top10_in_ties=top10_tie)


# ---- 式：その日のタイムの出方から、単位ごとの区切りに入る確率を出し、同着の組と2人ずつの組の数の平均を計算
def bin_probs(unit_ms, sd=SD):
    t = np.arange(LO, HI + 1e-9, 0.02)
    w = np.exp(-0.5 * ((t - MU) / sd) ** 2); w /= w.sum()
    u = unit_ms / 1000.0
    edges = np.arange(np.floor(LO * 0.9 / u) * u, HI * 1.1 + u, u)
    # 0.001秒に丸めてから切り捨てるので、区切りは edge−0.0005 秒
    e = edges - 0.0005
    cdf = np.zeros(len(e))
    for i in range(0, len(e), 4000):
        z = (e[i:i + 4000, None] / t[None, :] - 1) / FORM
        cdf[i:i + 4000] = (ndtr(z) * w[None, :]).sum(1)
    p = np.diff(cdf)
    return p[p > 0]


def formula(unit_ms, n=N, sd=SD):
    p = bin_probs(unit_ms, sd)
    g = float((1 - (1 - p) ** n - n * p * (1 - p) ** (n - 1)).sum())
    pairs = float(n * (n - 1) / 2 * (p ** 2).sum())
    return g, pairs


rng = np.random.default_rng(SEED)
bib = np.arange(1, N + 1)

# ---- 最初の記録会（data）
tt0, ms0, heat0 = one_day(rng)
rec0 = ms0 // BASE_MS
df0 = pd.DataFrame({"bib": bib, "heat": heat0 + 1, "true_s": np.round(tt0, 3), "machine_s": ms0 / 1000,
                    "recorded_s": rec0 * BASE_MS / 1000, "rank_machine": comp_rank(ms0), "rank_recorded": comp_rank(rec0)})
cnt0 = df0.groupby("recorded_s")["bib"].transform("size")
df0["tie_size"] = cnt0.where(cnt0 >= 2, 1)
df0.sort_values(["rank_machine", "bib"]).to_csv(DATA / "meet_first.csv", index=False)
first = {u: tie_stats(ms0, heat0, u, bib) for u in UNITS_MS}

# ---- 1,000回（単位ごと）
rows = []
for k in range(N_REP):
    _, ms, heat = one_day(rng)
    for u in UNITS_MS:
        s = tie_stats(ms, heat, u, bib); s["rep"] = k + 1; s["unit_s"] = u / 1000
        rows.append(s)
rep = pd.DataFrame(rows)
cols = ["rep", "unit_s"] + [c for c in rep.columns if c not in ("rep", "unit_s")]
rep[cols].round(4).to_csv(RES / "repeat_by_unit.csv", index=False)

by_unit = []
for u in UNITS_MS:
    q = rep[rep.unit_s == u / 1000]
    g_f, p_f = formula(u)
    by_unit.append(dict(unit_s=u / 1000, groups=round(q.groups.mean(), 4), groups_formula=round(g_f, 4),
                        tied_pairs=round(q.tied_pairs.mean(), 4), tied_pairs_formula=round(p_f, 4),
                        people_in_ties=round(q.people_in_ties.mean(), 4), max_group=round(q.max_group.mean(), 4),
                        same_heat_pairs=round(q.same_heat_pairs.mean(), 4), cross_heat_pairs=round(q.cross_heat_pairs.mean(), 4),
                        cross_groups=round(q.cross_groups.mean(), 4),
                        rank_changed=round(q.rank_changed.mean(), 4), rank_diff_mean=round(q.rank_diff_mean.mean(), 4),
                        rank_diff_max=round(q.rank_diff_max.mean(), 4),
                        rev_by_bib=round(q.rev_by_bib.mean(), 4), rev_after_heat_order=round(q.rev_after_heat_order.mean(), 4),
                        top10_in_ties=round(q.top10_in_ties.mean(), 4),
                        zero_groups_pct=round(100 * (q.groups == 0).mean(), 2)))
by_unit = pd.DataFrame(by_unit)
by_unit.to_csv(RES / "by_unit.csv", index=False)
b = by_unit[by_unit.unit_s == BASE_MS / 1000].iloc[0]
qb = rep[rep.unit_s == BASE_MS / 1000]

# 四捨五入と切り捨ての比べ（同じ乱数の作り方で別に500回）
rng2 = np.random.default_rng(SEED + 1)
rd = []
for k in range(500):
    _, ms, heat = one_day(rng2)
    a = ms // BASE_MS
    r = (ms + BASE_MS // 2) // BASE_MS
    _, ca = np.unique(a, return_counts=True); _, cr = np.unique(r, return_counts=True)
    rd.append(((ca >= 2).sum(), (cr >= 2).sum(), int((comp_rank(a) != comp_rank(ms)).sum()), int((comp_rank(r) != comp_rank(ms)).sum())))
rd = np.array(rd, float)

# ---- 確かめ：27通り
rob = []
for n in (100, 200, 400):
    for sd in (15.0, 25.0, 35.0):
        for u in ROB_UNITS_MS:
            rr = []
            bb = np.arange(1, n + 1)
            for k in range(N_ROB):
                _, ms, heat = one_day(rng, n=n, sd=sd)
                rr.append(tie_stats(ms, heat, u, bb))
            q = pd.DataFrame(rr)
            g_f, p_f = formula(u, n=n, sd=sd)
            rob.append(dict(n=n, sd_s=sd, unit_s=u / 1000, groups=round(q.groups.mean(), 4), groups_formula=round(g_f, 4),
                            tied_pairs=round(q.tied_pairs.mean(), 4), tied_pairs_formula=round(p_f, 4),
                            people_in_ties_pct=round(100 * q.people_in_ties.mean() / n, 2),
                            rank_changed_pct=round(100 * q.rank_changed.mean() / n, 2),
                            rev_by_bib=round(q.rev_by_bib.mean(), 4),
                            rev_after_heat_order=round(q.rev_after_heat_order.mean(), 4)))
rob = pd.DataFrame(rob)
rob.to_csv(RES / "robust.csv", index=False)

main = {
    "setting": {"n": N, "heats": N // HEAT, "per_heat": HEAT, "true_1000m_mean_s": MU, "true_1000m_sd_s": SD,
                "range_s": [LO, HI], "form_sd_pct": 100 * FORM, "machine_unit_s": 0.001, "base_unit_s": BASE_MS / 1000,
                "units_s": [u / 1000 for u in UNITS_MS], "n_rep": N_REP, "n_rob_each": N_ROB},
    "base_unit_repeat": {k: (float(v) if not isinstance(v, str) else v) for k, v in b.items()},
    "base_unit_extra": {
        "groups_p5_p95": [float(np.percentile(qb.groups, 5)), float(np.percentile(qb.groups, 95))],
        "rank_changed_pct": round(100 * float(qb.rank_changed.mean()) / N, 2),
        "people_in_ties_pct": round(100 * float(qb.people_in_ties.mean()) / N, 2),
        "cross_pair_share_pct": round(100 * float(qb.cross_heat_pairs.sum() / qb.tied_pairs.sum()), 2),
        "rev_share_of_tied_pairs_pct": round(100 * float(qb.rev_by_bib.sum() / qb.tied_pairs.sum()), 2),
        "groups_size_max_max": int(qb.max_group.max()),
        "rev_strict_max_all_units": int(rep.rev_strict.max()),
    },
    "first_meet": {str(u / 1000): first[u] for u in UNITS_MS},
    "floor_vs_round_500": {"groups_floor": round(float(rd[:, 0].mean()), 4), "groups_round": round(float(rd[:, 1].mean()), 4),
                           "rank_changed_floor": round(float(rd[:, 2].mean()), 4), "rank_changed_round": round(float(rd[:, 3].mean()), 4)},
    "robust_range": {
        "unit0.1_groups_min_max": [float(rob[rob.unit_s == 0.1].groups.min()), float(rob[rob.unit_s == 0.1].groups.max())],
        "unit0.1_rank_changed_pct_min_max": [float(rob[rob.unit_s == 0.1].rank_changed_pct.min()), float(rob[rob.unit_s == 0.1].rank_changed_pct.max())],
        "groups_formula_absdiff_max": round(float((rob.groups - rob.groups_formula).abs().max()), 4),
        "pairs_formula_reldiff_max_pct": round(float(100 * ((rob.tied_pairs - rob.tied_pairs_formula).abs() / rob.tied_pairs_formula).max()), 2),
    },
}
with open(RES / "a1606_main.json", "w", encoding="utf-8") as f:
    json.dump(main, f, ensure_ascii=False, indent=1)

# ---- 図1：単位ごとの同着の組の数
fig, ax = plt.subplots(figsize=(7.4, 4.2))
x = np.arange(len(UNITS_MS))
bars = ax.bar(x, by_unit.groups, color=[ORANGE if u == BASE_MS else LIGHT for u in UNITS_MS])
ax.plot(x, by_unit.groups_formula, "o", color=INK, ms=5, label="式で出した平均")
for xx, v in zip(x, by_unit.groups):
    ax.text(xx, v + by_unit.groups.max() * 0.03, f"{v:g}", ha="center", va="bottom", fontsize=9)
ax.set_xticks(x); ax.set_xticklabels([f"{u/1000:g}秒" for u in UNITS_MS])
ax.set_xlabel("記録の単位（切り捨て）")
ax.set_ylabel("同着の組の数（200人、1,000回の平均）")
ax.set_ylim(0, by_unit.groups.max() * 1.2)
ax.set_title("200人の1,000mで、記録の単位ごとの同着の組の数")
ax.legend(frameon=False, loc="upper left")
save(fig, "a1606_ties_by_unit.png", SRC)

# ---- 図2：0.1秒で、同着の2人ずつの組が同じ組か別の組か、と分け方で逆になった組
fig, ax = plt.subplots(figsize=(8.2, 4.2))
lab = ["同着の2人ずつの組（全部）", "　うち同じ組で走った2人", "　うち別の組で走った2人",
       "同着を番号の小さい順で分けると逆になった組", "同じ組の中だけ着順で分けると逆になった組"]
vals = [b.tied_pairs, b.same_heat_pairs, b.cross_heat_pairs, b.rev_by_bib, b.rev_after_heat_order]
cols_ = [GRAY, BLUE, ORANGE, ORANGE, GREEN]
y = np.arange(5)[::-1]
ax.barh(y, vals, color=cols_)
for yy, v in zip(y, vals):
    ax.text(v, yy, f" {v:g}", ha="left", va="center", fontsize=9)
ax.set_yticks(y); ax.set_yticklabels(lab, fontsize=9.5)
ax.set_xlim(0, max(vals) * 1.18)
ax.set_xlabel("2人ずつの組の数（1回の平均）")
ax.set_title("0.1秒に切り捨てたとき：同着の中身と、分け方で逆になる組（1,000回）")
save(fig, "a1606_tie_pairs.png", SRC)

# ---- 図3：確かめ（0.1秒、人数と散らばり）
fig, ax = plt.subplots(figsize=(7.4, 4.2))
q = rob[rob.unit_s == 0.1]
for sd, col in zip((15.0, 25.0, 35.0), (ORANGE, BLUE, GREEN)):
    s = q[q.sd_s == sd]
    ax.plot(s.n, s.rank_changed_pct, marker="o", color=col, label=f"本当のタイムの標準偏差 {sd:.0f}秒" + ("（共通の場）" if sd == 25 else ""))
    for xx, yy in zip(s.n, s.rank_changed_pct):
        ax.text(xx, yy, f" {yy:g}%", fontsize=8, color=col, va=("top" if sd == 35 else "bottom"))
ax.set_xticks([100, 200, 400])
ax.set_xlabel("参加者の数")
ax.set_ylabel("順位の数字が変わった人の割合（%）")
ax.set_ylim(0, q.rank_changed_pct.max() * 1.2)
ax.set_title("0.1秒に切り捨てたとき、順位の数字が変わった人の割合（各200回）")
ax.legend(frameon=False, fontsize=9, loc="upper left")
save(fig, "a1606_robust.png", SRC)

print(json.dumps(main["base_unit_repeat"], ensure_ascii=False))
print(json.dumps(main["base_unit_extra"], ensure_ascii=False))
print(json.dumps(main["floor_vs_round_500"], ensure_ascii=False), json.dumps(main["robust_range"], ensure_ascii=False))
print("sec", round(time.time() - T0, 1))
