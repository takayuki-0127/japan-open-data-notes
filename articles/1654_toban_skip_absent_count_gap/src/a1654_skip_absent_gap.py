"""1654 休んだ人を飛ばして次の人に回すと、1年の回数は人によってどれだけ偏るのか（当番の回り方）

企画72の共通の場：架空の職場の大人の集まりの当番（1営業日に1人、記号 A〜I の9人）。
暦は 52週×月〜金＝260日、休業日10日で営業日250日。休みは1人1営業日あたり4%で、人・日ごとに別々にでたらめ（人どうしで差を付けない）。
回し方は「飛ばす」決まり：札の人から順（A→…→I→A）に見て最初に休んでいない人が当番、札はその人の次へ進む。
飛ばされた人は、その回の番をなくす。
"""
import json
import time

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from common import DATA, RES, BLUE, ORANGE, GRAY, INK, LIGHT, GREEN, save

SEED = 1654            # 場面の乱数（記事番号）
FIELD_SEED = 1653      # 共通の場の乱数（企画72の最初の記事番号）
N_DAYS = 260
P_ABS = 0.04
N_BASE = 9
YEARS = 10_000
NAMES = list("ABCDEFGHIJ")
WD = ["月", "火", "水", "木", "金"]
SRC = "出典：架空の職場の当番（企画72の共通の場。作成者が置いた暦・休業日と、休みの乱数 seed 1653・1654）"


def holidays():
    mon = [5 * (w - 1) + 1 for w in (10, 20, 30, 40, 50)]
    w26 = [5 * 25 + 4, 5 * 25 + 5]
    w52 = [5 * 51 + 3, 5 * 51 + 4, 5 * 51 + 5]
    return sorted(mon + w26 + w52)


HOL = holidays()
OPEN = np.ones(N_DAYS, bool)
OPEN[np.array(HOL) - 1] = False
WEEKDAY = np.arange(N_DAYS) % 5


def example_absent():
    rng = np.random.default_rng(FIELD_SEED)
    return rng.random((N_DAYS, 10)) < P_ABS


def quant(x, p):
    """小さい順に並べて累積の割合が初めて p 以上になる値（補間しない）"""
    s = np.sort(np.asarray(x).ravel())
    k = int(np.ceil(p * len(s))) - 1
    return s[max(k, 0)]


def rotate_skip(absent):
    """absent: (Y, 260, n)。返す：回数 (Y, n)、飛ばされた回数 (Y, n)、当番 (Y, 260)、当番なしの日数"""
    Y, _, n = absent.shape
    ar = np.arange(Y)
    ptr = np.zeros(Y, int)
    cnt = np.zeros((Y, n), int)
    lost = np.zeros((Y, n), int)
    duty = np.full((Y, N_DAYS), -1, int)
    nobody = 0
    for d in np.nonzero(OPEN)[0]:
        ab = absent[:, d, :]
        who = np.full(Y, -1, int)
        for k in range(n):
            c = (ptr + k) % n
            free = who < 0
            isab = ab[ar, c]
            sk = free & isab
            lost[ar[sk], c[sk]] += 1
            ok = free & ~isab
            who[ok] = c[ok]
        has = who >= 0
        nobody += int((~has).sum())
        duty[ar[has], d] = who[has]
        cnt[ar[has], who[has]] += 1
        ptr[has] = (who[has] + 1) % n
    return cnt, lost, duty, nobody


def within_corr(a, b):
    a = a - a.mean(axis=1, keepdims=True)
    b = b - b.mean(axis=1, keepdims=True)
    return float(np.corrcoef(a.ravel(), b.ravel())[0, 1])


def summarize(cnt, lost, absdays):
    n = cnt.shape[1]
    tot = cnt.sum(axis=1)
    gap = cnt.max(axis=1) - cnt.min(axis=1)
    ratio = cnt.max(axis=1) / (tot / n)
    passes = cnt + lost
    pgap = passes.max(axis=1) - passes.min(axis=1)
    out = {
        "people": n,
        "count_mean": float(cnt.mean()),
        "gap_mean": float(gap.mean()),
        "gap_q10": int(quant(gap, 0.1)), "gap_q50": int(quant(gap, 0.5)), "gap_q90": int(quant(gap, 0.9)),
        "gap_max": int(gap.max()),
        "share_gap_ge3": float((gap >= 3).mean()),
        "share_gap_le1": float((gap <= 1).mean()),
        "share_gap_ge7": float((gap >= 7).mean()),
        "max_over_mean_mean": float(ratio.mean()),
        "max_over_mean_q10": float(quant(ratio, 0.1)), "max_over_mean_q50": float(quant(ratio, 0.5)),
        "max_over_mean_q90": float(quant(ratio, 0.9)),
        "lost_per_person_mean": float(lost.mean()),
        "lost_per_person_sd": float(lost.std()),
        "passes_gap_mean": float(pgap.mean()),
        "passes_gap_max": int(pgap.max()),
        "share_gap_from_lost": float(1 - pgap.mean() / gap.mean()) if gap.mean() > 0 else float("nan"),
        "corr_count_lost_within_year": within_corr(cnt, lost),
        "corr_count_absent_days_within_year": within_corr(cnt, absdays),
        "absent_days_per_person_mean": float(absdays.mean()),
        "share_lost_over_absent_days": float(lost.sum() / absdays.sum()),
    }
    return out, gap, ratio


def main():
    t0 = time.time()
    ex = example_absent()
    res = {"field_check": { "holidays_day_numbers": HOL,
                           "open_days": int(OPEN.sum()),
                           "example_absent_total_260x10": int(ex.sum()),
                           "example_absent_open_AtoI": int(ex[OPEN][:, :9].sum()),
                           "expected_total_260x10": 132, "expected_open_AtoI": 118}}

    # 休みのない年（決まりどおり）
    c0, l0, _, _ = rotate_skip(np.zeros((1, N_DAYS, N_BASE), bool))
    res["no_absence_counts"] = dict(zip(NAMES[:N_BASE], c0[0].tolist()))
    res["no_absence_gap"] = int(c0.max() - c0.min())
    res["no_absence_max_over_mean"] = float(c0.max() / (250 / N_BASE))
    res["mean_count_per_person"] = 250 / N_BASE

    # 例の1年（共通の場の休み、A〜I の列）
    ce, le, de, nb = rotate_skip(ex[None, :, :N_BASE])
    ex_tab = pd.DataFrame({"person": NAMES[:N_BASE], "count": ce[0], "no_absence_count": c0[0], "lost": le[0],
                           "absent_open_days": ex[OPEN][:, :N_BASE].sum(axis=0)})
    ex_tab["passes"] = ex_tab["count"] + ex_tab["lost"]
    ex_tab.to_csv(RES / "example_year_counts.csv", index=False)
    res["example_year"] = {"counts": dict(zip(NAMES[:N_BASE], ce[0].tolist())),
                           "lost": dict(zip(NAMES[:N_BASE], le[0].tolist())),
                           "gap": int(ce.max() - ce.min()),
                           "max_over_mean": float(ce.max() / (ce.sum() / N_BASE)),
                           "days_without_duty": nb}
    df_abs = pd.DataFrame(ex[:, :N_BASE].astype(int), columns=NAMES[:N_BASE])
    df_abs.insert(0, "open", OPEN.astype(int))
    df_abs.insert(0, "weekday", [WD[k] for k in WEEKDAY])
    df_abs.insert(0, "day", np.arange(1, N_DAYS + 1))
    df_abs["duty"] = [NAMES[x] if x >= 0 else "" for x in de[0]]
    df_abs.to_csv(DATA / "example_year_9people.csv", index=False)

    # 10,000年（人数ごとに種 1654 から引き直す。休みの割合は同じ乱数のしきい値だけ変える）
    rows = []
    gaps_base = None
    ratio_base = None
    per_person = None
    for n in [9, 7, 10]:
        U = np.random.default_rng(SEED).random((YEARS, N_DAYS, n))
        for p in [0.02, 0.04, 0.08]:
            A = U < p
            cnt, lost, _, nobody = rotate_skip(A)
            absdays = A[:, OPEN, :].sum(axis=1)
            s, gap, ratio = summarize(cnt, lost, absdays)
            rows.append({"p_absent": p, "years": YEARS, "days_without_duty": nobody, **s})
            if n == N_BASE and p == P_ABS:
                gaps_base, ratio_base = gap, ratio
                per_person = pd.DataFrame({"person": NAMES[:n], "count_mean": cnt.mean(axis=0),
                                           "lost_mean": lost.mean(axis=0),
                                           "count_q10": [int(quant(cnt[:, i], 0.1)) for i in range(n)],
                                           "count_q90": [int(quant(cnt[:, i], 0.9)) for i in range(n)],
                                           "share_years_max_person": [float((cnt[:, i] == cnt.max(axis=1)).mean())
                                                                      for i in range(n)]})
    sim = pd.DataFrame(rows)
    sim.to_csv(RES / "sim_summary.csv", index=False)
    per_person.to_csv(RES / "per_person_base.csv", index=False)
    gd = pd.Series(gaps_base).value_counts().sort_index()
    pd.DataFrame({"gap": gd.index, "years": gd.values, "share": gd.values / YEARS}).to_csv(
        RES / "gap_distribution_base.csv", index=False)
    res["sim_base"] = sim[(sim.people == N_BASE) & (sim.p_absent == P_ABS)].iloc[0].to_dict()
    res["years"] = YEARS

    # ---------- 図1：例の1年の回数 ----------
    fig, ax = plt.subplots(figsize=(7.5, 4.2))
    x = np.arange(N_BASE)
    ax.bar(x, ex_tab["count"], color=BLUE, label="例の1年（休み4%）")
    ax.scatter(x, ex_tab["no_absence_count"], marker="_", s=500, color=ORANGE, lw=2.5, zorder=3,
               label="休みがない年")
    for xi, v in zip(x, ex_tab["count"]):
        ax.text(xi, v + 0.5, str(v), ha="center", fontsize=9)
    ax.set_xticks(x)
    ax.set_xticklabels(NAMES[:N_BASE])
    ax.set_ylabel("1年の当番の回数")
    ax.set_title("例の1年：休んだ人を飛ばして回したときの回数（9人）")
    ax.set_ylim(0, 37)
    ax.legend(frameon=False, loc="upper center", ncol=2)
    save(fig, "a1654_example_counts.png", SRC)

    # ---------- 図2：いちばん多い人と少ない人の差の分布 ----------
    fig, ax = plt.subplots(figsize=(7.5, 4.2))
    ax.bar(gd.index, gd.values / YEARS * 100, color=BLUE, width=0.7)
    for g, v in zip(gd.index, gd.values / YEARS * 100):
        if v >= 0.5:
            ax.text(g, v + 0.6, f"{v:.2f}", ha="center", fontsize=9)
    ax.axvline(1, color=ORANGE, ls="--", lw=1.2)
    ax.set_ylim(0, 56)
    ax.text(1.1, 53, "休みがなければ差は1回", color=ORANGE, fontsize=9, ha="left")
    ax.set_xticks(range(0, int(gd.index.max()) + 1))
    ax.set_xlabel("いちばん多い人の回数 − いちばん少ない人の回数（回）")
    ax.set_ylabel("年の割合（%）")
    ax.set_title("9人・休み4%で10,000年回したときの回数の差")
    save(fig, "a1654_gap_hist.png", SRC)

    # ---------- 図3：人数・休みの割合での差の平均 ----------
    fig, ax = plt.subplots(figsize=(7.5, 4.2))
    ps = [0.02, 0.04, 0.08]
    xx = np.arange(len(ps))
    w = 0.26
    cols = {7: GREEN, 9: BLUE, 10: ORANGE}
    for k, n in enumerate([7, 9, 10]):
        v = [sim[(sim.people == n) & (sim.p_absent == p)].gap_mean.iloc[0] for p in ps]
        ax.bar(xx + (k - 1) * w, v, w, color=cols[n], label=f"{n}人")
        for xi, vi in zip(xx, v):
            ax.text(xi + (k - 1) * w, vi + 0.05, f"{vi:.2f}", ha="center", fontsize=8)
    ax.set_xticks(xx)
    ax.set_xticklabels(["休み2%", "休み4%", "休み8%"])
    ax.set_ylabel("回数の差の平均（回）")
    ax.set_ylim(0, None)
    ax.set_title("いちばん多い人と少ない人の回数の差（10,000年の平均）")
    ax.legend(frameon=False, loc="upper left")
    save(fig, "a1654_gap_by_setting.png", SRC)

    with open(RES / "a1654_main.json", "w", encoding="utf-8") as f:
        json.dump(res, f, ensure_ascii=False, indent=1, default=float)
    print(f"{time.time() - t0:.1f} 秒")


if __name__ == "__main__":
    main()
