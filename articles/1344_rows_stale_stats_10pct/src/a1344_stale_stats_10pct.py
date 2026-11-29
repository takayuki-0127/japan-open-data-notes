"""1344 統計を取り直すのを「行の1割が変わったとき」と決めると、取り直す直前の見込みの件数は実際の件数とどれだけずれているのか？（架空のデータ）

架空の店の注文の表。1日ごとに新しい注文が「受付」で入り、受付→準備中→発送済→完了と状態が書き換わる（一部は取消）。
統計（行数と状態ごとの件数）を取ったあと、足した行と書き換えた行の合計が、統計を取ったときの行数の1割に届いたら取り直す。
「状態＝○○」の件数の見込みを、統計のときの件数のまま（決まりA）と、統計のときの割合×今の行数（決まりB）で出し、
実際の件数と比べる。実機では測らず、すべてシミュレーション。
"""
import json
import time
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from common import RES, DATA, save, BLUE, ORANGE, GRAY, INK, LIGHT, GREEN

SEED = 1344
SRC = "架空の店の注文の表（作成者が置いた注文の入り方と状態の書き換わり方からの乱数、seed 1344）"
STATES = ["受付", "準備中", "発送済", "完了", "取消"]
P_TO_PREP, P_CANCEL, P_TO_SHIP, P_TO_DONE = 0.6, 0.02, 0.5, 0.35
BASE = 1000          # 1日の新しい注文の基本の数
WEEK = np.array([1.0, 1.0, 1.0, 1.0, 1.1, 1.4, 1.3])
BUSY_EVERY, BUSY_X = 30, 3.0   # 30日に1日、注文が3倍になる日


def simulate(rng, n0=200_000, theta=0.10, sigma=0.3, days=360, burn=30, keep_daily=False):
    # 初めの表：n0 行。燃やし込み 30 日で状態の並びを落ち着かせてから 0 日目とする
    c = np.zeros(5, dtype=np.int64)
    c[3] = n0 - BASE * burn
    for t in range(-burn, 0):
        c = step(rng, c, BASE)[0]
    stats_c = c.copy(); stats_rows = int(c.sum()); changes = 0
    rows, before, daily = [], [], []
    for t in range(days):
        n_new = int(round(BASE * WEEK[t % 7] * rng.lognormal(0, sigma) * (BUSY_X if t % BUSY_EVERY == BUSY_EVERY - 1 else 1)))
        c, moved = step(rng, c, n_new)
        changes += n_new + moved
        now_rows = int(c.sum())
        estA = np.maximum(stats_c, 1).astype(float)
        estB = np.maximum(stats_c / stats_rows * now_rows, 1)
        trig = changes >= theta * stats_rows
        rec = {"day": t, "new_orders": n_new, "changes_since_stats": changes, "rows": now_rows,
               "stats_rows": stats_rows, "retake": int(trig)}
        for i, s in enumerate(STATES):
            rec[f"actual_{s}"] = int(c[i]); rec[f"estA_{s}"] = float(estA[i]); rec[f"estB_{s}"] = float(estB[i])
        if keep_daily:
            daily.append(rec)
        rows.append(rec)
        if trig:
            before.append(rec)
            stats_c = c.copy(); stats_rows = now_rows; changes = 0
    return pd.DataFrame(rows), pd.DataFrame(before)


def step(rng, c, n_new):
    """1日分：状態を書き換えてから、新しい注文を受付で入れる。書き換えた行の数も返す"""
    c = c.copy()
    to_prep = rng.binomial(c[0], P_TO_PREP)
    cancel = rng.binomial(c[0] - to_prep, P_CANCEL / (1 - P_TO_PREP))
    to_ship = rng.binomial(c[1], P_TO_SHIP)
    to_done = rng.binomial(c[2], P_TO_DONE)
    c[0] -= to_prep + cancel; c[1] += to_prep - to_ship; c[2] += to_ship - to_done
    c[3] += to_done; c[4] += cancel; c[0] += n_new
    return c, int(to_prep + cancel + to_ship + to_done)


def off(act, est):
    """何倍外れたか（大きい方÷小さい方）と、実際÷見込み"""
    act = np.maximum(np.asarray(act, float), 1)
    est = np.asarray(est, float)
    return np.maximum(act / est, est / act), act / est


def summarize(df, label):
    out = {"when": label, "n": int(len(df))}
    a = np.maximum(df["rows"] / df["stats_rows"], df["stats_rows"] / df["rows"])
    out["rows_off_median"] = round(float(np.median(a)), 4); out["rows_off_max"] = round(float(a.max()), 4)
    for s in STATES:
        for r in ["A", "B"]:
            x, ratio = off(df[f"actual_{s}"], df[f"est{r}_{s}"])
            out[f"{s}_{r}_off_median"] = round(float(np.median(x)), 4)
            out[f"{s}_{r}_off_p90"] = round(float(np.quantile(x, 0.9)), 4)
            out[f"{s}_{r}_off_max"] = round(float(x.max()), 4)
            out[f"{s}_{r}_actual_over_est_min"] = round(float(ratio.min()), 4)
            out[f"{s}_{r}_actual_over_est_max"] = round(float(ratio.max()), 4)
    return out


def main():
    t0 = time.time()
    rng = np.random.default_rng(SEED)
    daily, before = simulate(rng, keep_daily=True)
    daily.to_csv(DATA / "daily_counts_and_estimates.csv", index=False, float_format="%.2f")

    # 状態ごとの「取り直す直前」と「毎日」のずれ
    sb, sd = summarize(before, "取り直す直前"), summarize(daily, "毎日")
    tab = []
    for s in STATES:
        for r, rn in [("A", "統計のときの件数のまま"), ("B", "統計のときの割合×今の行数")]:
            tab.append({"state": s, "rule": rn,
                        "share_of_rows_pct_day359": round(float(daily[f"actual_{s}"].iloc[-1] / daily["rows"].iloc[-1] * 100), 3),
                        "before_off_median": sb[f"{s}_{r}_off_median"], "before_off_p90": sb[f"{s}_{r}_off_p90"],
                        "before_off_max": sb[f"{s}_{r}_off_max"],
                        "before_actual_over_est_min": sb[f"{s}_{r}_actual_over_est_min"],
                        "before_actual_over_est_max": sb[f"{s}_{r}_actual_over_est_max"],
                        "daily_off_median": sd[f"{s}_{r}_off_median"], "daily_off_max": sd[f"{s}_{r}_off_max"]})
    tab = pd.DataFrame(tab); tab.to_csv(RES / "by_state.csv", index=False)
    gaps = np.diff(np.r_[-1, before["day"].values])
    retake = {"n_retakes": int(len(before)), "gap_days_min": int(gaps.min()), "gap_days_median": float(np.median(gaps)),
              "gap_days_max": int(gaps.max()), "rows_day0": int(daily["stats_rows"].iloc[0]),
              "rows_day359": int(daily["rows"].iloc[-1]),
              "rows_off_before_max": sb["rows_off_max"], "rows_off_before_median": sb["rows_off_median"],
              "changes_per_day_mean": round(float((daily["changes_since_stats"] - daily["changes_since_stats"].shift(1).where(daily["retake"].shift(1) == 0, 0).fillna(0)).mean()), 1),
              "new_orders_per_day_mean": round(float(daily["new_orders"].mean()), 1)}

    # 注文が3倍の日の直後に取り直しが来なかった分：受付の見込みの外れがいちばん大きかった日
    xA, _ = off(before["actual_受付"], before["estA_受付"])
    worst = before.iloc[int(np.argmax(xA))]
    worst_rec = {"day": int(worst["day"]), "actual": int(worst["actual_受付"]), "estA": float(worst["estA_受付"]),
                 "estB": round(float(worst["estB_受付"]), 1), "changes": int(worst["changes_since_stats"]),
                 "stats_rows": int(worst["stats_rows"]), "changes_pct_of_stats_rows": round(float(worst["changes_since_stats"] / worst["stats_rows"] * 100), 2)}

    # 取り直しの決まり（閾値）を変える
    th = []
    for theta in [0.01, 0.02, 0.05, 0.10, 0.20, 0.50]:
        d, b = simulate(np.random.default_rng(SEED), theta=theta)  # 同じ注文の並びで決まりだけ変える
        s = summarize(b, "直前")
        g = np.diff(np.r_[-1, b["day"].values])
        th.append({"theta_pct": theta * 100, "n_retakes": int(len(b)), "gap_days_median": float(np.median(g)),
                   "rows_off_max": s["rows_off_max"],
                   "受付_A_off_median": s["受付_A_off_median"], "受付_A_off_max": s["受付_A_off_max"],
                   "発送済_A_off_median": s["発送済_A_off_median"], "発送済_A_off_max": s["発送済_A_off_max"],
                   "完了_A_off_max": s["完了_A_off_max"],
                   "受付_A_daily_off_median": summarize(d, "毎日")["受付_A_off_median"],
                   "受付_A_daily_off_max": summarize(d, "毎日")["受付_A_off_max"]})
    th = pd.DataFrame(th); th.to_csv(RES / "by_threshold.csv", index=False)

    # 27通り：閾値 × 初めの行数 × 1日の注文の振れ
    grid = []
    k = 0
    for theta in [0.02, 0.10, 0.20]:
        for n0 in [50_000, 200_000, 1_000_000]:
            for sigma in [0.1, 0.3, 0.6]:
                k += 1
                d, b = simulate(np.random.default_rng(SEED * 100 + k), n0=n0, theta=theta, sigma=sigma)
                s = summarize(b, "直前") if len(b) else None
                g = np.diff(np.r_[-1, b["day"].values]) if len(b) else np.array([360])
                grid.append({"theta_pct": theta * 100, "n0": n0, "sigma": sigma, "n_retakes": int(len(b)),
                             "gap_days_median": float(np.median(g)),
                             "rows_off_max": s["rows_off_max"] if s else None,
                             "受付_A_off_median": s["受付_A_off_median"] if s else None,
                             "受付_A_off_max": s["受付_A_off_max"] if s else None,
                             "受付_B_off_max": s["受付_B_off_max"] if s else None,
                             "完了_A_off_max": s["完了_A_off_max"] if s else None})
    grid = pd.DataFrame(grid); grid.to_csv(RES / "grid.csv", index=False)

    out = {"setup": {"n0": 200000, "theta": 0.10, "base_orders_per_day": BASE, "sigma": 0.3, "days": 360,
                     "busy_day_every": BUSY_EVERY, "busy_x": BUSY_X, "p_to_prep": P_TO_PREP, "p_cancel": P_CANCEL,
                     "p_to_ship": P_TO_SHIP, "p_to_done": P_TO_DONE},
           "retake": retake, "worst_before_受付": worst_rec,
           "by_state": tab.to_dict("records"), "by_threshold": th.to_dict("records"),
           "grid_summary": {"受付_A_off_max_min": float(grid["受付_A_off_max"].min()), "受付_A_off_max_max": float(grid["受付_A_off_max"].max()),
                            "受付_A_off_median_min": float(grid["受付_A_off_median"].min()), "受付_A_off_median_max": float(grid["受付_A_off_median"].max()),
                            "rows_off_max_max": float(grid["rows_off_max"].max()), "完了_A_off_max_max": float(grid["完了_A_off_max"].max()),
                            "受付_B_off_max_min": float(grid["受付_B_off_max"].min()), "受付_B_off_max_max": float(grid["受付_B_off_max"].max()),
                            "n_grid_受付_over_rows": int((grid["受付_A_off_max"] > grid["rows_off_max"]).sum())}}
    json.dump(out, open(RES / "a1344_main.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)

    # 図1：受付の件数（実際）と見込み（決まりA）、120日
    d = daily[daily.day < 120]
    fig, ax = plt.subplots(figsize=(7.6, 4.0))
    ax.plot(d.day, d["actual_受付"], color=BLUE, lw=1.4, label="実際の件数")
    ax.step(d.day, d["estA_受付"], where="post", color=ORANGE, lw=1.2, label="見込み（統計のときの件数のまま）")
    for x in d.day[d.retake == 1]:
        ax.axvline(x, color=GRAY, lw=0.5, alpha=.5)
    ax.set_ylim(0, None); ax.set_xlabel("日（灰色の線は統計を取り直した日）"); ax.set_ylabel("「状態＝受付」の件数")
    ax.legend(frameon=False, fontsize=9, loc="upper left")
    ax.set_title("行の1割で取り直しても、受付の件数は取り直しの間に見込みから離れる（はじめの120日）")
    save(fig, "a1344_timeline.png", SRC)

    # 図2：状態ごとの、取り直す直前の外れ（最大）
    fig, ax = plt.subplots(figsize=(7.6, 3.9))
    x = np.arange(len(STATES)); w = 0.38
    ta = tab[tab.rule == "統計のときの件数のまま"].set_index("state").loc[STATES]
    tb = tab[tab.rule != "統計のときの件数のまま"].set_index("state").loc[STATES]
    ax.bar(x - w / 2, ta.before_off_max, w, color=BLUE, label="統計のときの件数のまま")
    ax.bar(x + w / 2, tb.before_off_max, w, color=LIGHT, label="統計のときの割合×今の行数")
    for i in range(len(STATES)):
        ax.text(x[i] - w / 2, ta.before_off_max.iloc[i] + .03, f"{ta.before_off_max.iloc[i]:g}", ha="center", fontsize=8)
        ax.text(x[i] + w / 2, tb.before_off_max.iloc[i] + .03, f"{tb.before_off_max.iloc[i]:g}", ha="center", fontsize=8)
    ax.axhline(1, color=GRAY, lw=.8)
    ax.set_xticks(x, [f"{s}\n（行の{v:g}%）" for s, v in zip(STATES, ta.share_of_rows_pct_day359)])
    ax.set_ylim(0, None); ax.set_ylabel("何倍外れたか（大きい方÷小さい方）")
    ax.legend(frameon=False, fontsize=9)
    ax.set_title("取り直す直前の外れ（いちばん大きかった回）：日々入れかわる状態で大きい")
    save(fig, "a1344_by_state.png", SRC)

    # 図3：閾値ごとの、受付の外れ（中央値・最大）と行数の外れ
    fig, ax = plt.subplots(figsize=(7.6, 3.9))
    lab = [f"{v:g}%" for v in th.theta_pct]
    xx = np.arange(len(th))
    ax.plot(xx, th["受付_A_off_max"], "o-", color=BLUE, label="受付（取り直す直前で、いちばん大きかった回）")
    ax.plot(xx, th["受付_A_daily_off_median"], "o--", color=ORANGE, label="受付（毎日の中央値）")
    ax.plot(xx, th["rows_off_max"], "s-", color=GRAY, label="表の行数（取り直す直前で、いちばん大きかった回）")
    ax.set_xticks(xx, lab); ax.set_xlabel("取り直す決まり（変わった行が、統計のときの行数の何%に届いたら）")
    ax.set_ylim(0, None); ax.set_ylabel("何倍外れたか")
    ax.legend(frameon=False, fontsize=9)
    ax.set_title("決まりを厳しくしても、受付の外れは行数の外れより大きいまま")
    save(fig, "a1344_threshold.png", SRC)
    out["run_sec"] = round(time.time() - t0, 1)
    print(json.dumps(out, ensure_ascii=False, indent=1)[:6000])


if __name__ == "__main__":
    main()
