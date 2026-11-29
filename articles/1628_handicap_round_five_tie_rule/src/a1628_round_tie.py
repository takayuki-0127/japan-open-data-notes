"""1628 ハンデを5点刻みに丸め、同点は「ハンデの小さい人の勝ち」とする決まりにすると、勝つ割合は5割からどれだけ離れ、
刻みと同点の決まりのどちらがどれだけ効くのか？（ハンディキャップ）

共通の場（企画69、tourney.py）：参加者50人、記録20回、基本のハンデ＝記録の平均の点の差を点の低い人に足す。
この記事で足したもの：ハンデを刻み（基本5点）に丸める（いちばん近い刻み）。同点のときの決まり
（半分ずつ／ハンデの小さい人＝足してもらわない方の勝ち）。2人とも丸めたハンデが0点なら、同点は半分ずつ。
正しい答え：標準の会場で、2人の1回の点の分布から式で出す勝つ割合。
"""
import json
import time
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from common import save, RES, DATA, BLUE, ORANGE, GRAY, INK, GREEN, LIGHT
import tourney

T0 = time.time()
SEED = 1628
REPS = 300
REPS_GRID = 100
SRC = "出典：架空の大会の参加者50人（作成者が乱数で作成、seed 1628）"
N = tourney.N
K = tourney.KMAX
II, JJ = np.triu_indices(N, 1)


def tables(mu, sd):
    pm = [tourney.pmf(m, s) for m, s in zip(mu, sd)]
    dp = np.array([tourney.diff_pmf(pm[i], pm[j]) for i, j in zip(II, JJ)])
    return dp, np.cumsum(dp, axis=1)


def win_i(dp, cdf, h, tie_i):
    t = -h
    ft = np.floor(t + 1e-9).astype(int)
    isint = np.abs(t - np.round(t)) < 1e-9
    idx = np.clip(ft + K, 0, 2 * K)
    rows = np.arange(len(h))
    tie = np.where(isint, dp[rows, idx], 0.0)
    # P(差＋h ＞ 0)＝1−F(floor(t))（t が整数でないとき）。t が整数なら 1−F(t)、同点の分 tie に tie_i を掛けて足す
    return 1 - cdf[rows, idx] + tie_i * tie, tie


def round_step(h, step, mode="nearest"):
    a = np.abs(h)
    if step is None:
        r = a
    elif mode == "nearest":
        r = np.floor(a / step + 0.5) * step
    else:  # down
        r = np.floor(a / step + 1e-9) * step
    return np.sign(h) * r


def tie_credit(hr, rule):
    if rule == "half":
        return np.full(len(hr), 0.5)
    # ハンデの小さい人（足してもらわない方）の勝ち。hr＞0 なら i がもらう側
    return np.where(hr > 0, 0.0, np.where(hr < 0, 1.0, 0.5))


RULES = [("none_half", None, "half"), ("step5_half", 5, "half"), ("step1_small", 1, "small"), ("step5_small", 5, "small")]


def evaluate(dp, cdf, h, stronger_is_i, step, rule, mode="nearest"):
    hr = round_step(h, step, mode)
    w, tie = win_i(dp, cdf, hr, tie_credit(hr, rule))
    w_strong = np.where(stronger_is_i, w, 1 - w)
    return w, w_strong, tie


def run(rng, mu, sd, dp, cdf, reps, rules, mode="nearest", use_records=True):
    strong_i = mu[II] > mu[JJ]
    same = mu[II] == mu[JJ]
    acc = {r[0]: {"absdev": 0.0, "strong": 0.0, "tie": 0.0, "small": 0.0} for r in rules}
    n = reps if use_records else 1
    for _ in range(n):
        if use_records:
            est = tourney.scores(rng, mu, sd, tourney.RECORDS).mean(1)
        else:
            est = mu.copy()
        h = est[JJ] - est[II]
        for name, step, rule in rules:
            w, ws, tie = evaluate(dp, cdf, h, strong_i, step, rule, mode)
            hr = round_step(h, step, mode)
            # ハンデの小さい人（記録で上と見た人）の勝つ割合
            wsmall = np.where(hr < 0, w, np.where(hr > 0, 1 - w, 0.5))
            acc[name]["absdev"] += float(np.mean(np.abs(w - 0.5)))
            acc[name]["strong"] += float(np.mean(ws[~same]))
            acc[name]["tie"] += float(np.mean(tie))
            acc[name]["small"] += float(np.mean(wsmall[hr != 0])) if np.any(hr != 0) else 0.5
    return {k: {kk: vv / n for kk, vv in v.items()} for k, v in acc.items()}


def fmt(res):
    return {k: {"mean_abs_dev_pt": round(v["absdev"] * 100, 3), "stronger_win_pct": round(v["strong"] * 100, 3),
                "smaller_handicap_win_pct": round(v["small"] * 100, 3), "tie_pct": round(v["tie"] * 100, 3)}
            for k, v in res.items()}


def main():
    rng = np.random.default_rng(SEED)
    mu, sd = tourney.make_players(rng)
    rec = tourney.scores(rng, mu, sd, tourney.RECORDS)
    pd.DataFrame({"player": np.arange(1, N + 1), "true_mean": mu.astype(int), "true_sd": sd,
                  "record_mean_20_example": np.round(rec.mean(1), 2)}).to_csv(DATA / "players.csv", index=False)
    dp, cdf = tables(mu, sd)

    out = {"pairs": int(len(II)), "reps": REPS}
    # (1) 本当の腕の差（整数）をハンデにして、決まりだけの効き目を見る
    true_res = fmt(run(rng, mu, sd, dp, cdf, 1, RULES, use_records=False))
    # (2) 共通の場の基本：記録20回の平均の差
    rec_res = fmt(run(np.random.default_rng(SEED + 1), mu, sd, dp, cdf, REPS, RULES))
    out["true_gap"] = true_res
    out["records_20"] = rec_res

    # 本当の腕の差で、丸めた端数ごとの勝つ割合（上手な人）
    gap = np.abs(mu[II] - mu[JJ])
    strong_i = mu[II] > mu[JJ]
    h_true = mu[JJ] - mu[II]
    rows = []
    for name, step, rule in RULES:
        w, ws, tie = evaluate(dp, cdf, h_true, strong_i, step, rule)
        for rem in range(5):
            m = (gap % 5 == rem) & (gap > 0)
            rows.append({"rule": name, "gap_mod_5": rem, "pairs": int(m.sum()),
                         "stronger_win_pct": round(float(ws[m].mean()) * 100, 3),
                         "tie_pct": round(float(tie[m].mean()) * 100, 3)})
    rr = pd.DataFrame(rows)
    rr.to_csv(RES / "by_gap_remainder.csv", index=False)
    w5, ws5, _ = evaluate(dp, cdf, h_true, strong_i, 5, "small")
    pd.DataFrame({"a": II + 1, "b": JJ + 1, "true_gap": (mu[II] - mu[JJ]).astype(int),
                  "stronger_win_step5_small": np.round(ws5, 5),
                  "stronger_win_step5_half": np.round(evaluate(dp, cdf, h_true, strong_i, 5, "half")[1], 5),
                  "stronger_win_step1_small": np.round(evaluate(dp, cdf, h_true, strong_i, 1, "small")[1], 5)}
                 ).to_csv(RES / "pairs_true_gap.csv", index=False)
    out["true_gap_step5_small_stronger_min_max_pct"] = [round(float(ws5[gap > 0].min()) * 100, 2),
                                                         round(float(ws5[gap > 0].max()) * 100, 2)]

    # 確かめ：刻み（1・2・5・10点）×丸め方（いちばん近い／切り捨て）×ばらつきの範囲（10〜30・5〜15・20〜40）
    grid = []
    grng = np.random.default_rng(SEED + 2)
    for sd_lo, sd_hi in [(10.0, 30.0), (5.0, 15.0), (20.0, 40.0)]:
        sd_g = np.round(sd_lo + (sd - tourney.SD_LO) / (tourney.SD_HI - tourney.SD_LO) * (sd_hi - sd_lo), 1)
        dpg, cdfg = tables(mu, sd_g)
        for mode in ["nearest", "down"]:
            rules = [(f"step{s}_{t}", s, t) for s in [1, 2, 5, 10] for t in ["half", "small"]]
            for src, use in [("true_gap", False), ("records_20", True)]:
                res = fmt(run(grng, mu, sd_g, dpg, cdfg, REPS_GRID, rules, mode, use_records=use))
                for name, v in res.items():
                    step, rule = name.split("_")
                    grid.append({"sd_range": f"{int(sd_lo)}-{int(sd_hi)}", "rounding": mode, "handicap_from": src,
                                 "step": int(step[4:]), "tie_rule": rule, **v})
    gd = pd.DataFrame(grid)
    gd.to_csv(RES / "grid.csv", index=False)
    sel = gd[(gd.handicap_from == "true_gap") & (gd.step == 5) & (gd.tie_rule == "small")]
    out["grid_true_step5_small_stronger_range"] = [float(sel.stronger_win_pct.min()), float(sel.stronger_win_pct.max())]
    sel = gd[(gd.step == 5) & (gd.tie_rule == "small")]
    out["grid_step5_small_stronger"] = {f"{r.handicap_from}_{r.sd_range}_{r.rounding}": r.stronger_win_pct for r in sel.itertuples()}
    out["grid_step5_small_absdev"] = {f"{r.handicap_from}_{r.sd_range}_{r.rounding}": r.mean_abs_dev_pt for r in sel.itertuples()}
    sel2 = gd[(gd.handicap_from == "true_gap") & (gd.rounding == "nearest") & (gd.step == 1) & (gd.tie_rule == "small")]
    out["grid_tie_only_stronger_by_sd"] = {r.sd_range: r.stronger_win_pct for r in sel2.itertuples()}
    print("run_sec", round(time.time() - T0, 1))
    (RES / "a1628_main.json").write_text(json.dumps(out, ensure_ascii=False, indent=1))

    labels = ["丸めない\n同点は半分", "5点刻み\n同点は半分", "1点刻み\n同点は\nハンデの\n小さい人", "5点刻み\n同点は\nハンデの\n小さい人"]
    keys = [r[0] for r in RULES]
    # 図1：上手な人の勝つ割合の平均（5割との差）と5割からの離れ（本当の差のハンデ）
    fig, axs = plt.subplots(1, 2, figsize=(10.2, 4.3))
    x = np.arange(4)
    v1 = [true_res[k]["stronger_win_pct"] - 50 for k in keys]
    v2 = [true_res[k]["mean_abs_dev_pt"] for k in keys]
    axs[0].bar(x, v1, color=[GRAY, LIGHT, ORANGE, BLUE])
    axs[0].axhline(0, color=INK, lw=0.8)
    axs[0].set_xticks(x, labels, fontsize=9)
    axs[0].set_ylabel("上手な人の勝つ割合と50%の差（ポイント）")
    axs[0].set_title("片寄り（上手な人の側へ）", fontsize=11)
    axs[1].bar(x, v2, color=[GRAY, LIGHT, ORANGE, BLUE])
    axs[1].set_xticks(x, labels, fontsize=9)
    axs[1].set_ylim(0, None)
    axs[1].set_ylabel("5割からの離れの平均（ポイント）")
    axs[1].set_title("組ごとの離れ", fontsize=11)
    fig.suptitle("本当の腕の差をハンデにしたとき（1,225組）", y=1.02)
    save(fig, "a1628_rules_true_gap.png", SRC, y=-0.1)

    # 図2：差の5で割った余りごとの上手な人の勝つ割合（本当の差のハンデ）
    fig, ax = plt.subplots(figsize=(7.2, 4.4))
    for (name, _, _), c, lab in zip(RULES, [GRAY, LIGHT, ORANGE, BLUE], ["丸めない・同点は半分", "5点刻み・同点は半分", "1点刻み・同点はハンデの小さい人", "5点刻み・同点はハンデの小さい人"]):
        sub = rr[rr.rule == name]
        ax.plot(sub.gap_mod_5, sub.stronger_win_pct, marker="o", color=c, lw=2, label=lab)
    ax.axhline(50, color=INK, lw=0.8, ls=":")
    ax.set_xticks(range(5), ["0（5の倍数）", "1", "2", "3", "4"])
    ax.set_xlabel("本当の腕の差を5で割った余り（点）")
    ax.set_ylabel("上手な人の勝つ割合（%、組の平均）")
    ax.set_title("5点刻みでは、差の端数で勝つ割合が上下する")
    ax.legend(frameon=False, fontsize=8.5)
    save(fig, "a1628_by_remainder.png", SRC)

    # 図3：確かめ（本当の差、上手な人の勝つ割合−50）
    fig, axs = plt.subplots(1, 3, figsize=(10.8, 4.2), sharey=True)
    for ax, sr in zip(axs, ["5-15", "10-30", "20-40"]):
        xs = np.arange(4)
        for k, (mode, rule, c, lab) in enumerate([("nearest", "half", LIGHT, "近い刻みに丸め・同点は半分"),
                                                  ("nearest", "small", BLUE, "近い刻みに丸め・同点は小さい人"),
                                                  ("down", "half", GRAY, "切り捨て・同点は半分"),
                                                  ("down", "small", ORANGE, "切り捨て・同点は小さい人")]):
            sub = gd[(gd.sd_range == sr) & (gd.rounding == mode) & (gd.tie_rule == rule) & (gd.handicap_from == "true_gap")]
            ax.bar(xs + (k - 1.5) * 0.2, sub.stronger_win_pct - 50, 0.2, color=c, label=lab)
        ax.axhline(0, color=INK, lw=0.8)
        ax.set_xticks(xs, ["1点", "2点", "5点", "10点"])
        ax.set_xlabel("ハンデの刻み")
        ax.set_title(f"ばらつき {sr}点", fontsize=11)
    axs[0].set_ylabel("上手な人の勝つ割合と50%の差（ポイント）")
    axs[0].legend(frameon=False, fontsize=8, loc="upper left")
    fig.suptitle("本当の腕の差をハンデにしたとき、刻み・丸め方・同点の決まり・ばらつきを変える", y=1.02)
    save(fig, "a1628_grid.png", SRC)
    print(json.dumps(out, ensure_ascii=False, indent=1))
    print(rr.to_string())
    print(gd.to_string())


if __name__ == "__main__":
    main()
