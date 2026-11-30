"""1747 初めの数か月の新規は多くが外から来た人なので、そこだけを見ると、まわりから広がる力をどれだけ小さく読むのか？
企画79の共通の場（common.py）。場面の種 1747。"""
import json
import numpy as np
import pandas as pd
import common as c

SEED = 1747
READ_MONTHS = [1, 2, 3, 4, 6, 9, 12, 18, 24, 36, 60]   # 「◯か月目までを見る」
SHOW = [3, 6]                                          # 本文の主な読み方
P_LIST = [0.005, 0.01, 0.02]                           # 確かめ：外から来る割合
Q_LIST = [0.15, 0.25, 0.35]                            # 確かめ：まわりから来る割合
SRC = "出典：架空の会員制のサービス（企画79の共通の場、作成者が乱数で作成、共通の場 seed 1737、場面 seed 1747）"


def shares(path):
    """月ごとのまわりから来た割合・◯か月目までの累計の割合・1人あたりのまわりから連れてきた人数"""
    new = np.asarray(path["new"], float); nb = np.asarray(path["nb"], float); cum = np.asarray(path["cum"], float)
    with np.errstate(invalid="ignore", divide="ignore"):
        monthly = np.where(new > 0, nb / new, np.nan)
        cumshare = np.cumsum(nb) / np.cumsum(new)
        prev = np.concatenate([[0.0], cum[:-1]])
        per_member = np.where(prev > 0, nb / prev, np.nan)   # 前の月までの会員1人あたり、その月にまわりから来た人数
    return monthly, cumshare, per_member


def first_ge(x, v):
    idx = np.nonzero(np.nan_to_num(x, nan=-1) >= v)[0]
    return int(idx[0] + 1) if idx.size else None


def main():
    chk = c.field_check()
    ex = c.expected_path(); fd = c.make_field()
    m_ex, cs_ex, pm_ex = shares(ex)
    m_fd, cs_fd, pm_fd = shares(fd)
    final_ex = cs_ex[-1]

    # ---- 式の道と場の道：◯か月目までを見たときの割合 ----
    rows = []
    for m in READ_MONTHS:
        rows.append({"read_until_month": m, "expected_cum_share_pct": 100 * cs_ex[m - 1],
                     "expected_monthly_share_pct": 100 * m_ex[m - 1],
                     "expected_final_over_read": final_ex / cs_ex[m - 1] if cs_ex[m - 1] > 0 else None,
                     "expected_cum_members": ex["cum"][m - 1], "expected_cum_share_of_ceiling_pct": 100 * ex["cum"][m - 1] / c.CEIL,
                     "field_cum_share_pct": 100 * cs_fd[m - 1], "field_monthly_share_pct": 100 * m_fd[m - 1]})
    read = pd.DataFrame(rows)
    read.to_csv(c.RES / "read_until_month.csv", index=False, float_format="%.6f")
    monthly = pd.DataFrame({"month": np.arange(1, 61), "expected_monthly_share_pct": 100 * m_ex,
                            "expected_cum_share_pct": 100 * cs_ex, "expected_per_member_nb": pm_ex,
                            "field_monthly_share_pct": 100 * m_fd, "field_cum_share_pct": 100 * cs_fd,
                            "field_per_member_nb": pm_fd})

    # ---- 1,000回（種1747） ----
    runs = c.make_runs(SEED)
    R = np.array([shares(r)[0] for r in runs])      # 月ごと
    CS = np.array([shares(r)[1] for r in runs])     # 累計
    PM = np.array([shares(r)[2] for r in runs])     # 1人あたり
    q = lambda x, p: float(c.quantile_step(x[~np.isnan(x)], p))
    for j, nm in [(0.1, "q10"), (0.5, "q50"), (0.9, "q90")]:
        monthly[f"runs_monthly_share_{nm}_pct"] = [100 * q(R[:, t], j) for t in range(60)]
        monthly[f"runs_per_member_nb_{nm}"] = [q(PM[:, t], j) if t > 0 else np.nan for t in range(60)]
    monthly.to_csv(c.RES / "by_month.csv", index=False, float_format="%.6f")
    runs_read = {}
    for m in READ_MONTHS:
        x = CS[:, m - 1]
        runs_read[m] = {"cum_share_q10_pct": 100 * q(x, .1), "cum_share_q50_pct": 100 * q(x, .5),
                        "cum_share_q90_pct": 100 * q(x, .9)}
        if m >= 2:   # 1か月目はまわりから来た人が0人なので、比は出さない
            rat = CS[:, -1] / x
            runs_read[m].update({"final_over_read_q10": q(rat, .1), "final_over_read_q50": q(rat, .5),
                                 "final_over_read_q90": q(rat, .9)})
    m50 = np.array([first_ge(R[i], 0.5) for i in range(len(runs))])
    runs_out = {"n": len(runs), "seed": SEED, "read": runs_read,
                "final_share_q10_pct": 100 * q(CS[:, -1], .1), "final_share_q50_pct": 100 * q(CS[:, -1], .5),
                "final_share_q90_pct": 100 * q(CS[:, -1], .9),
                "per100_members_nb_month2": {nm: 100 * q(PM[:, 1], j) for j, nm in [(0.1, "q10"), (0.5, "q50"), (0.9, "q90")]},
                "month_monthly_share_ge50_counts": {int(k): int(v) for k, v in zip(*np.unique(m50, return_counts=True))}}

    # ---- 確かめ：外から来る割合・まわりから来る割合を変える（式の道） ----
    sens = []
    for p in P_LIST:
        for qq in Q_LIST:
            e = c.expected_path(p=p, q=qq)
            mm, cs, pm = shares(e)
            sens.append({"p_out": p, "q_nb": qq, "cum_share_3_pct": 100 * cs[2], "cum_share_6_pct": 100 * cs[5],
                         "cum_share_12_pct": 100 * cs[11], "final_share_pct": 100 * cs[-1],
                         "final_over_3": cs[-1] / cs[2], "final_over_6": cs[-1] / cs[5],
                         "month_monthly_ge50": first_ge(mm, 0.5), "peak_month": c.peak_index(e["new"]),
                         "per_member_nb_month2": pm[1], "per_member_nb_month3": pm[2]})
    sens = pd.DataFrame(sens)
    sens.to_csv(c.RES / "sensitivity_p_q.csv", index=False, float_format="%.6f")

    pd.DataFrame({"month": np.arange(1, 61), "expected_new": ex["new"], "expected_ext": ex["ext"], "expected_nb": ex["nb"],
                  "expected_cum": ex["cum"], "field_new": fd["new"], "field_ext": fd["ext"], "field_nb": fd["nb"],
                  "field_cum": fd["cum"]}).to_csv(c.DATA / "paths_expected_and_field.csv", index=False, float_format="%.6f")

    out = {"field_check": chk,
           "expected": {"final_share_pct": 100 * final_ex, "final_nb_members": float(ex["nb"].sum()),
                        "final_ext_members": float(ex["ext"].sum()),
                        "monthly_share_pct": {m: 100 * m_ex[m - 1] for m in (1, 2, 3, 6, 10, 14, 24)},
                        "cum_share_pct": {m: 100 * cs_ex[m - 1] for m in READ_MONTHS},
                        "final_over_read": {m: final_ex / cs_ex[m - 1] for m in READ_MONTHS if cs_ex[m - 1] > 0},
                        "month_monthly_share_ge50": first_ge(m_ex, 0.5), "month_cum_share_ge50": first_ge(cs_ex, 0.5),
                        "per_member_nb": {m: pm_ex[m - 1] for m in (2, 3, 4, 6, 10, 14, 24)},
                        "per100_members_nb": {m: 100 * pm_ex[m - 1] for m in (2, 3, 4, 6, 10, 14, 24)},
                        "monthly_share_pct_4": 100 * m_ex[3],
                        "q_nb_set": c.Q_NB, "p_out_set": c.P_OUT},
           "field": {"final_share_pct": 100 * cs_fd[-1], "cum_share_pct": {m: 100 * cs_fd[m - 1] for m in READ_MONTHS},
                     "month_monthly_share_ge50": first_ge(m_fd, 0.5),
                     "per_member_nb": {m: pm_fd[m - 1] for m in (2, 3, 4, 6)}},
           "runs": runs_out,
           "kbrief_scene11_check": {"monthly_share_pct_1_3_6_10_14_24": [round(100 * m_ex[m - 1], 1) for m in (1, 3, 6, 10, 14, 24)],
                                    "kbrief": [0.0, 35.9, 66.4, 84.8, 92.0, 95.9]},
           "sensitivity": sens.to_dict("records")}
    with open(c.RES / "a1747_main.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1, default=float)

    # ---- 図 ----
    plt = c.plt
    t = np.arange(1, 61)
    fig, ax = plt.subplots(figsize=(7.6, 4.4))
    lo = monthly["runs_monthly_share_q10_pct"].to_numpy(); hi = monthly["runs_monthly_share_q90_pct"].to_numpy()
    ax.fill_between(t[:36], lo[:36], hi[:36], color=c.LIGHT, alpha=0.7, label="1,000回の10%点〜90%点")
    ax.plot(t[:36], 100 * m_ex[:36], color=c.BLUE, lw=2, label="式の道（期待値どおり）")
    ax.scatter(t[:36], 100 * m_fd[:36], color=c.INK, s=10, zorder=5, label="場の道（種1737）")
    ax.axhline(50, color=c.GRAY, lw=0.8, ls=":")
    ax.set_ylim(0, 100); ax.set_xlabel("か月目"); ax.set_ylabel("その月の新規のうち、まわりから来た人（%）")
    ax.set_title("まわりから来た人の割合は、月を追って入れかわる")
    ax.legend(fontsize=8.5, frameon=False, loc="lower right")
    c.save(fig, "a1747_monthly_share.png", SRC)

    fig, ax = plt.subplots(figsize=(7.6, 4.4))
    labs = [f"{m}か月目\nまで" for m in READ_MONTHS]
    vals = [100 * cs_ex[m - 1] for m in READ_MONTHS]
    ax.bar(range(len(READ_MONTHS)), vals, color=[c.ORANGE if m in SHOW else c.BLUE for m in READ_MONTHS])
    for i, v in enumerate(vals):
        ax.text(i, v + 1.2, f"{v:.2f}%", ha="center", fontsize=8)
    ax.set_xticks(range(len(READ_MONTHS))); ax.set_xticklabels(labs, fontsize=8)
    ax.set_ylim(0, 100); ax.set_ylabel("新規の累計のうち、まわりから来た人（%）")
    ax.set_title("どこまでを見るかで、まわりから来た人の割合の読みが変わる（式の道）")
    c.save(fig, "a1747_read_until.png", SRC)

    fig, ax = plt.subplots(figsize=(7.6, 4.4))
    ax.bar(t[:30], fd["ext"][:30] / 1e3, color=c.GRAY, label="外から来た人")
    ax.bar(t[:30], fd["nb"][:30] / 1e3, bottom=fd["ext"][:30] / 1e3, color=c.BLUE, label="まわりから来た人")
    ax.set_xlabel("か月目"); ax.set_ylabel("月の新規（千人）"); ax.set_ylim(0, None)
    ax.set_title("場の道の新規を、来た経路で分けた（1〜30か月目）")
    ax.legend(fontsize=9, frameon=False)
    c.save(fig, "a1747_route_bars.png", SRC)


if __name__ == "__main__":
    main()
