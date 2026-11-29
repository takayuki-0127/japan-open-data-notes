"""A1605 手で押す時計の始めの遅れと止めの遅れは打ち消し合うのか。
手の時計のタイムを機械の時計のタイムとまぜて並べると、手で測った人はどれだけ上に来るのか。
企画68の共通の場（架空の地域の大人の記録会、参加者200人、1,000m を10人ずつ20組）。seed 1605"""
import time, json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from common import save, RES, DATA, BLUE, ORANGE, GRAY, INK, LIGHT, GREEN

T0 = time.time()
SEED = 1605
N = 200
HEAT = 10
N_HEATS = 20
MU, SD, LO, HI = 240.0, 25.0, 190.0, 330.0
FORM = 0.015
START_MU, START_SD = 0.20, 0.05
STOP_MU, STOP_SD = 0.05, 0.06
N_HAND_HEATS = 10
N_REP = 1000
N_ROB = 300
SRC = "出典：架空の記録会の参加者200人・1,000m（作成者が置いた本当のタイム・手で押す遅れからの乱数、seed 1605）"


def true_times(rng, n=N, mu=MU, sd=SD):
    t = rng.normal(mu, sd, n)
    bad = (t < LO) | (t > HI)
    while bad.any():
        t[bad] = rng.normal(mu, sd, bad.sum())
        bad = (t < LO) | (t > HI)
    return t


def one_day(rng, sd=SD, start_mu=START_MU, stop_mu=STOP_MU, n_hand_heats=N_HAND_HEATS):
    tt = true_times(rng, sd=sd)
    actual = tt * (1 + FORM * rng.normal(0, 1, N))          # その日のタイム（機械の時計＝正しい答え）
    heat = rng.permutation(np.repeat(np.arange(N_HEATS), HEAT))  # くじで組を決める
    hand_heats = rng.choice(N_HEATS, n_hand_heats, replace=False)
    hand = np.isin(heat, hand_heats)
    d_start = rng.normal(start_mu, START_SD, N)                 # 合図を聞いてから押すまで
    d_stop = rng.normal(stop_mu, STOP_SD, N)                    # 線を越えてから押すまで
    hand_time = np.round(actual - d_start + d_stop, 2)         # 手の時計は0.01秒まで
    machine = np.round(actual, 3)
    rec = np.where(hand, hand_time, machine)
    return dict(true=tt, actual=actual, heat=heat, hand=hand, d_start=d_start, d_stop=d_stop,
                hand_time=hand_time, machine=machine, rec=rec)


def rank_of(x):
    """小さいほど上。同じ値は同じ順位（1,2,2,4）"""
    order = np.argsort(x, kind="stable")
    r = np.empty(len(x), int)
    r[order] = np.arange(1, len(x) + 1)
    # 同じ値は小さい方の順位に
    s = x[order]
    for i in range(1, len(s)):
        if s[i] == s[i - 1]:
            r[order[i]] = r[order[i - 1]]
    return r


def pair_counts(rec, actual, hand):
    """入れかわった組（正しい順と記録の順が逆）を、手が前に出た組と機械が前に出た組に分けて数える"""
    A = actual[:, None] < actual[None, :]          # i が本当に速い
    R = rec[:, None] > rec[None, :]                # 記録では i が遅い
    rev = A & R
    hand_ahead = rev & (~hand[:, None]) & hand[None, :]   # 本当は機械の人が速いのに、手の人が前
    mach_ahead = rev & hand[:, None] & (~hand[None, :])
    same = rev & (hand[:, None] == hand[None, :])
    return int(hand_ahead.sum()), int(mach_ahead.sum()), int(same.sum())


def metrics(d, corr=0.0):
    rec = d["rec"] + np.where(d["hand"], corr, 0.0)
    r_ok = rank_of(d["machine"])
    r_mix = rank_of(np.round(rec, 3))
    up = r_ok - r_mix
    h = d["hand"]
    off = d["hand_time"] - d["actual"]
    ha, ma, same = pair_counts(np.round(rec, 3), d["actual"], h)
    top10_ok = (r_ok <= 10)
    top10_mix = (r_mix <= 10)
    return dict(
        off_mean=off[h].mean(), off_sd=off[h].std(ddof=1), off_neg_pct=100 * (off[h] < 0).mean(),
        hand_up_mean=up[h].mean(), mach_down_mean=-up[~h].mean(),
        hand_up1_pct=100 * (up[h] >= 1).mean(), hand_up_max=int(up[h].max()),
        hand_down1_pct=100 * (up[h] <= -1).mean(),
        rev_hand_ahead=ha, rev_mach_ahead=ma, rev_same=same,
        top10_hand_ok=int((top10_ok & h).sum()), top10_hand_mix=int((top10_mix & h).sum()),
        top10_changed=int((top10_ok != top10_mix).sum() // 2),
    )


def norm_cdf(x):
    from math import erf, sqrt
    return 0.5 * (1 + erf(x / sqrt(2)))


rng = np.random.default_rng(SEED)

# ---- 最初の記録会（data）
d0 = one_day(rng)
r_ok0 = rank_of(d0["machine"]); r_mix0 = rank_of(d0["rec"])
df0 = pd.DataFrame({"bib": np.arange(1, N + 1), "heat": d0["heat"] + 1,
                    "clock": np.where(d0["hand"], "hand", "machine"),
                    "true_s": np.round(d0["true"], 3), "machine_s": d0["machine"],
                    "start_delay_s": np.round(np.where(d0["hand"], d0["d_start"], np.nan), 3),
                    "stop_delay_s": np.round(np.where(d0["hand"], d0["d_stop"], np.nan), 3),
                    "hand_s": np.where(d0["hand"], d0["hand_time"], np.nan),
                    "recorded_s": d0["rec"], "rank_machine": r_ok0, "rank_mixed": r_mix0})
df0.to_csv(DATA / "meet_first.csv", index=False)
m0 = metrics(d0)

# ---- 1,000回
rows, rows_c = [], []
offs_all = []
for k in range(N_REP):
    d = one_day(rng)
    m = metrics(d); m["rep"] = k + 1
    mc = metrics(d, corr=START_MU - STOP_MU); mc["rep"] = k + 1
    rows.append(m); rows_c.append(mc)
    if k < 50:
        offs_all.append((d["hand_time"] - d["actual"])[d["hand"]])
rep = pd.DataFrame(rows); repc = pd.DataFrame(rows_c)
cols = ["rep"] + [c for c in rep.columns if c != "rep"]
rep[cols].round(4).to_csv(RES / "repeat_base.csv", index=False)
offs_all = np.concatenate(offs_all)


def summ(df):
    out = {}
    for c in df.columns:
        if c == "rep":
            continue
        out[c] = round(float(df[c].mean()), 4)
    out["hand_up_mean_p5_p95"] = [round(float(np.percentile(df["hand_up_mean"], 5)), 4),
                                  round(float(np.percentile(df["hand_up_mean"], 95)), 4)]
    tot = df["rev_hand_ahead"] + df["rev_mach_ahead"]
    out["rev_hand_ahead_share_pct"] = round(float(100 * df["rev_hand_ahead"].sum() / tot.sum()), 2)
    out["top10_hand_more_pct"] = round(float(100 * (df["top10_hand_mix"] > df["top10_hand_ok"]).mean()), 2)
    out["top10_changed_any_pct"] = round(float(100 * (df["top10_changed"] > 0).mean()), 2)
    return out


base = summ(rep)
corr = summ(repc)

# 式どおりの値
f_mean = -(START_MU - STOP_MU)
f_sd = float(np.sqrt(START_SD ** 2 + STOP_SD ** 2))
f_neg = 100 * norm_cdf(-f_mean / f_sd)

# ---- 確かめ：18通り
rob = []
for sd in (25.0, 8.0):
    for smu in (0.10, 0.20, 0.30):
        for pmu in (0.00, 0.05, 0.10):
            rr = []
            for k in range(N_ROB):
                d = one_day(rng, sd=sd, start_mu=smu, stop_mu=pmu)
                rr.append(metrics(d))
            q = pd.DataFrame(rr)
            tot = q["rev_hand_ahead"] + q["rev_mach_ahead"]
            rob.append(dict(field_sd_s=sd, start_delay_mean_s=smu, stop_delay_mean_s=pmu,
                            offset_formula_s=round(pmu - smu, 3) + 0.0,
                            offset_mean_s=round(float(q["off_mean"].mean()), 4),
                            hand_up_mean=round(float(q["hand_up_mean"].mean()), 4),
                            hand_up1_pct=round(float(q["hand_up1_pct"].mean()), 2),
                            rev_hand_ahead=round(float(q["rev_hand_ahead"].mean()), 2),
                            rev_mach_ahead=round(float(q["rev_mach_ahead"].mean()), 2),
                            rev_hand_ahead_share_pct=round(float(100 * q["rev_hand_ahead"].sum() / max(tot.sum(), 1)), 2),
                            top10_changed_any_pct=round(float(100 * (q["top10_changed"] > 0).mean()), 2)))
rob = pd.DataFrame(rob)
rob.to_csv(RES / "robust.csv", index=False)

main = {
    "setting": {"n": N, "heats": N_HEATS, "per_heat": HEAT, "hand_heats": N_HAND_HEATS,
                "true_1000m_mean_s": MU, "true_1000m_sd_s": SD, "range_s": [LO, HI], "form_sd_pct": 100 * FORM,
                "start_delay_mean_sd_s": [START_MU, START_SD], "stop_delay_mean_sd_s": [STOP_MU, STOP_SD],
                "hand_unit_s": 0.01, "n_pairs": N * (N - 1) // 2, "machine_unit_s": 0.001, "n_rep": N_REP, "n_rob_each": N_ROB},
    "formula": {"offset_mean_s": round(f_mean, 3), "offset_sd_s": round(f_sd, 4), "offset_neg_pct": round(f_neg, 2)},
    "first_meet": {k: (round(float(v), 4) if not isinstance(v, int) else v) for k, v in m0.items()},
    "base_repeat": base,
    "corrected_repeat": {"correction_s": round(START_MU - STOP_MU, 3), **corr},
    "robust_range": {
        "sd25_hand_up_mean_min_max": [float(rob[rob.field_sd_s == 25]["hand_up_mean"].min()), float(rob[rob.field_sd_s == 25]["hand_up_mean"].max())],
        "sd8_hand_up_mean_min_max": [float(rob[rob.field_sd_s == 8]["hand_up_mean"].min()), float(rob[rob.field_sd_s == 8]["hand_up_mean"].max())],
        "share_min_max": [float(rob["rev_hand_ahead_share_pct"].min()), float(rob["rev_hand_ahead_share_pct"].max())],
        "offset_formula_absdiff_max_s": round(float((rob["offset_mean_s"] - rob["offset_formula_s"]).abs().max()), 4),
    },
}
with open(RES / "a1605_main.json", "w", encoding="utf-8") as f:
    json.dump(main, f, ensure_ascii=False, indent=1)

# ---- 図1：手の時計のずれ
fig, ax = plt.subplots(figsize=(7.2, 4.2))
bins = np.arange(-0.45, 0.16, 0.01)
ax.hist(offs_all, bins=bins, color=LIGHT, edgecolor="white")
ax.axvline(0, color=INK, lw=1)
ax.axvline(f_mean, color=ORANGE, lw=1.6, ls="--")
ax.text(f_mean - 0.005, ax.get_ylim()[1] * 0.92, f"平均 {f_mean:.2f}秒（式どおり）", color=ORANGE, ha="right", fontsize=10)
ax.text(0.005, ax.get_ylim()[1] * 0.92, "0（機械と同じ）", color=INK, ha="left", fontsize=10)
ax.set_xlabel("手の時計のタイム − 機械の時計のタイム（秒）")
ax.set_ylabel("人数（50回分の手で測った人）")
ax.set_title(f"手の時計は {base['off_neg_pct']:.2f}%の人で短く出た（始めの遅れ0.20秒・止めの遅れ0.05秒）")
save(fig, "a1605_offset_hist.png", SRC)

# ---- 図2：入れかわった組の向き
fig, ax = plt.subplots(figsize=(7.2, 4.2))
lab = ["そのまま並べる", f"手の時計に+{START_MU - STOP_MU:.2f}秒を足す"]
ha = [base["rev_hand_ahead"], corr["rev_hand_ahead"]]
ma = [base["rev_mach_ahead"], corr["rev_mach_ahead"]]
x = np.arange(2); w = 0.36
b1 = ax.bar(x - w / 2, ha, w, color=ORANGE, label="手で測った人が前に出た")
b2 = ax.bar(x + w / 2, ma, w, color=BLUE, label="機械で測った人が前に出た")
for b, v in list(zip(b1, ha)) + list(zip(b2, ma)):
    ax.text(b.get_x() + b.get_width() / 2, v, f"{v:g}", ha="center", va="bottom", fontsize=10)
ax.set_xticks(x); ax.set_xticklabels(lab)
ax.set_ylim(0, max(ha + ma) * 1.2)
ax.set_ylabel("機械の時計の順と逆に並んだ組の数（1回の平均）")
ax.set_title("手の時計とまぜた表で、機械の時計の順と逆に並んだ組（1,000回の平均）")
ax.legend(frameon=False, loc="upper right")
save(fig, "a1605_reversed_pairs.png", SRC)

# ---- 図3：確かめ
fig, axes = plt.subplots(1, 2, figsize=(9.6, 4.2), sharey=False)
for ax, sd in zip(axes, (25.0, 8.0)):
    q = rob[rob.field_sd_s == sd]
    for pmu, col in zip((0.00, 0.05, 0.10), (BLUE, GREEN, ORANGE)):
        s = q[q.stop_delay_mean_s == pmu]
        ax.plot(s["start_delay_mean_s"], s["hand_up_mean"], marker="o", color=col, label=f"止めの遅れ {pmu:.2f}秒")
        for xx, yy in zip(s["start_delay_mean_s"], s["hand_up_mean"]):
            ax.text(xx, yy, f" {yy:g}", fontsize=7.5, color=col, va="bottom")
    ax.axhline(0, color=GRAY, lw=0.8)
    ax.set_xticks([0.10, 0.20, 0.30])
    ax.set_xlabel("始めの遅れの平均（秒）")
    ax.set_title(f"本当のタイムの標準偏差 {sd:.0f}秒" + ("（共通の場）" if sd == 25 else "（顔ぶれが近い）"))
axes[0].set_ylabel("手で測った人が上がった順位（平均）")
axes[1].legend(frameon=False, fontsize=9, loc="upper left")
fig.suptitle("手で測った人が上がった順位：遅れの差とタイムの散らばりを変えた18通り（各300回）", y=1.02)
save(fig, "a1605_robust.png", SRC)

print(json.dumps(main["base_repeat"], ensure_ascii=False))
print("sec", round(time.time() - T0, 1))
