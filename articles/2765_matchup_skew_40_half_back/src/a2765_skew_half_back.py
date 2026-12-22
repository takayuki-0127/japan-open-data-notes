"""2765 ある日1つの型の割合が40%に偏ったとき、その型に勝つ型の勝率は何%まで上がり、何日で偏りが半分に戻るのか？（相性表）

企画164の共通の場のうち、調整の前の表 TABLE3_BASE（A が B に・B が C に・C が A に、どれも60%）を使う。
1日目を A 4,000人・B 3,000人・C 3,000人にして200日動かす。A に勝つ型＝C。
「半分に戻った日」＝A の割合と1/3 の差の絶対値が、1日目の差の半分以下になった最初の日。
割合のくり返し（乱数なし）と、シミュレーション1,000回（種2765）を分けて数える。
"""
import csv
import json
import numpy as np
import matplotlib.pyplot as plt
from common import (simulate, iterate, eq_iter, equilibrium, settle_day, field_check, FIELD_EXPECTED, TABLE3_BASE,
                    choice_prob, q_inv, round_half_up, RES, DATA, save, BLUE, ORANGE, GRAY, GREEN, INK, LIGHT)

NO, REPS, T = 2765, 1000, 1 / 3
SRC = f"出典：作成者が置いた架空のデータ（記事{NO}）。企画164の共通の場、乱数 seed {NO}"
R = lambda x, nd=4: round_half_up(x, nd)
P = lambda v: [R(a * 100) for a in np.ravel(v)]
START = [4000, 3000, 3000]


def half_day(a, a0):
    """A の割合の道すじ（…×日）が、1日目の偏りの半分以下に初めて入る日。入らなければ nan"""
    ok = np.abs(a - T) <= abs(a0 - T) / 2 + 1e-12
    return np.where(ok.any(-1), ok.argmax(-1) + 1.0, np.nan)


def measure(start, m=0.05, H=0.01):
    a0 = start[0] / 10000
    It = iterate(TABLE3_BASE, start=start, m=m, H=H)
    S = simulate(TABLE3_BASE, start=start, m=m, H=H, reps=REPS, seed=NO)
    xi, wi, X, w = It["X"][0], It["w"][0], S["X"], S["w"]
    hd = half_day(X[:, :, 0], a0)
    far = np.argmin if a0 > T else np.argmax                 # 行き過ぎ：偏りと反対の側にいちばん離れた日
    fi, fs = int(far(xi[:, 0])), int(far(X[:, :, 0].mean(0)))
    row = {"start": "・".join(f"{v:,}" for v in start), "m_pct": R(m * 100, 1), "H_pt": R(H * 100, 1),
           "C_w_day1_formula": R((0.5 + 0.1 * (start[0] - start[1]) / 10000) * 100),
           "C_w_day1_iter": R(wi[0, 2] * 100), "C_w_max_iter": R(wi[:, 2].max() * 100), "C_w_max_iter_day": int(wi[:, 2].argmax() + 1),
           "C_w_day1_sim": R(w[:, 0, 2].mean() * 100),
           "half_iter": float(half_day(xi[None, :, 0], a0)[0]), "half_meanpath": float(half_day(X[:, :, 0].mean(0)[None], a0)[0]),
           "half_median": float(q_inv(hd, .5)), "half_q10": float(q_inv(hd, .1)), "half_q90": float(q_inv(hd, .9)),
           "half_nan": int(np.isnan(hd).sum()),
           "A_over_iter": R(xi[fi, 0] * 100), "A_over_iter_day": fi + 1,
           "A_over_sim": R(X[:, fs, 0].mean() * 100), "A_over_sim_day": fs + 1,
           "settle_iter_1pt": None if np.isnan(settle_day(xi, np.full(3, T), 0.01)) else float(settle_day(xi, np.full(3, T), 0.01))}
    return row, It, S, hd


def write(path, rows):
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)


def main():
    got = field_check()
    row, It, S, hd = measure(START)
    xi, wi, X, w = It["X"][0], It["w"][0], S["X"], S["w"]
    mx, mw = X.mean(0), w.mean(0)
    p1 = choice_prob(wi[:1], 0.01)[0]
    cmax = w[:, :, 2].max(1)
    days, cnt = np.unique(hd, return_counts=True)
    ext = lambda a: {t: {"max": R(a[:, k].max() * 100), "max_day": int(a[:, k].argmax() + 1),
                         "min": R(a[:, k].min() * 100), "min_day": int(a[:, k].argmin() + 1)} for k, t in enumerate("ABC")}
    out = {
        "field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED},
        "settled": {"formula": P(equilibrium(TABLE3_BASE)), "iter_5000": P(eq_iter(TABLE3_BASE, start=START)),
                    "sim_101_200": P(X[:, 100:].mean((0, 1)))},
        "main": row,
        "day1": {"w_formula": P(wi[0]), "choice_pct": P(p1), "day2_share_iter": P(xi[1]), "day2_share_sim": P(mx[1])},
        "C_w": {"meanpath_max": R(mw[:, 2].max() * 100), "meanpath_max_day": int(mw[:, 2].argmax() + 1),
                "per_run_max_mean": R(cmax.mean() * 100), "per_run_max_q10": R(q_inv(cmax, .1) * 100), "per_run_max_q90": R(q_inv(cmax, .9) * 100),
                "day1_sd_pt": R(w[:, 0, 2].std(ddof=1) * 100),
                "iter_below50_day": int(np.argmax(wi[:, 2] < 0.5) + 1), "iter_min": R(wi[:, 2].min() * 100), "iter_min_day": int(wi[:, 2].argmin() + 1)},
        "peaks_iter": ext(xi), "peaks_sim_meanpath": ext(mx),
        "iter_day6_w": P(wi[5]), "iter_day6_share": P(xi[5]),
        "half_day_dist": {str(int(d)): int(c) for d, c in zip(days, cnt)},
        "A_first_below_third_iter": int(np.argmax(xi[:, 0] < T) + 1),
        "A_second_peak_iter": {"max": R(xi[15:, 0].max() * 100), "day": int(xi[15:, 0].argmax() + 16)},
    }
    conf = [("主な置き方", START, .05, .01), ("選び直す人 1%", START, .01, .01), ("選び直す人 10%", START, .10, .01),
            ("1日目の A を30%", [3000, 3500, 3500], .05, .01), ("1日目の A を50%", [5000, 2500, 2500], .05, .01),
            ("残り6割を B 40%・C 20%", [4000, 4000, 2000], .05, .01), ("残り6割を B 20%・C 40%", [4000, 2000, 4000], .05, .01),
            ("0.5ポイントで2倍", START, .05, .005), ("2ポイントで2倍", START, .05, .02)]
    rob = [{"setting": nm, **(row if nm == "主な置き方" else measure(s, m, H)[0])} for nm, s, m, H in conf]
    out["robust"] = rob
    (RES / "a2765_main.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    write(RES / "robust.csv", rob)
    d = np.arange(1, 201)
    write(DATA / "daily_path.csv", [{"day": int(k), **{f"iter_share_{t}": R(xi[k - 1, i] * 100) for i, t in enumerate("ABC")},
          **{f"iter_w_{t}": R(wi[k - 1, i] * 100) for i, t in enumerate("ABC")},
          **{f"sim_share_{t}": R(mx[k - 1, i] * 100) for i, t in enumerate("ABC")},
          **{f"sim_w_{t}": R(mw[k - 1, i] * 100) for i, t in enumerate("ABC")}} for k in d])
    write(DATA / "half_day_runs.csv", [{"run": i + 1, "half_day": int(h), "C_w_max": R(c * 100)} for i, (h, c) in enumerate(zip(hd, cmax))])

    # 図1：使われる割合の道すじ
    fig, ax = plt.subplots(figsize=(9, 4.8)); n = 80
    qa = lambda q: np.quantile(X[:, :n, 0], q, axis=0, method="inverted_cdf") * 100
    ax.fill_between(d[:n], qa(.1), qa(.9), color=LIGHT, alpha=.5, lw=0, label="型Aの10%点〜90%点")
    for k, (t, c) in enumerate(zip("ABC", (BLUE, ORANGE, GREEN))):
        ax.plot(d[:n], mx[:n, k] * 100, color=c, lw=2, label=f"型{t}（1,000回の平均）")
        ax.plot(d[:n], xi[:n, k] * 100, color=INK, lw=.8, ls=":", label="割合のくり返し" if k == 2 else None)
    ax.axhline(100 / 3, color=GRAY, lw=1); ax.axhline(110 / 3, color=GRAY, lw=1, ls="--")
    ax.text(80, 110 / 3 + .15, "半分に戻る線 36.67%", ha="right", va="bottom", fontsize=9, color=INK)
    h = int(row["half_iter"])
    ax.plot([h], [xi[h - 1, 0] * 100], "o", color=INK, ms=6, zorder=5)
    ax.annotate(f"{h}日目に半分", (h, xi[h - 1, 0] * 100), xytext=(8.5, 40.6), fontsize=10, arrowprops=dict(arrowstyle="-", color=INK, lw=.8))
    ax.set_xlabel("日"); ax.set_ylabel("使われる割合（%）"); ax.set_xlim(1, n)
    ax.set_title("40%に偏った型Aは6日目に半分戻り、1/3 を下に行き過ぎる", loc="left")
    ax.legend(fontsize=9, frameon=False, loc="upper right", ncol=2)
    ax.set_ylim(27, 43.5)
    save(fig, "a2765_share_path.png", SRC)

    # 図2：勝率
    fig, ax = plt.subplots(figsize=(9, 4.6))
    for k, (t, c) in enumerate(zip("ABC", (BLUE, ORANGE, GREEN))):
        ax.plot(d[:n], mw[:n, k] * 100, color=c, lw=2.4 if t == "C" else 1.3, label=f"型{t}")
    ax.axhline(50, color=GRAY, lw=1)
    ax.annotate("型Cの1日目：式で51%", (1, mw[0, 2] * 100), xytext=(9, 51.15), fontsize=10, arrowprops=dict(arrowstyle="-", color=INK, lw=.8))
    ax.set_ylim(48.5, 51.5); ax.set_xlim(1, n)
    ax.set_xlabel("日"); ax.set_ylabel("その日の勝率（%、1,000回の平均）")
    ax.set_title("型Aに勝つ型Cの勝率は、上がっても約1ポイント", loc="left"); ax.legend(frameon=False, loc="upper right", ncol=3)
    save(fig, "a2765_winrate_path.png", SRC)

    # 図3：半分に戻った日の散らばり
    fig, ax = plt.subplots(figsize=(8, 4.2))
    ax.bar(days, cnt, color=[ORANGE if v == row["half_median"] else BLUE for v in days], width=.75)
    for a, b in zip(days, cnt):
        ax.text(a, b + 4, str(b), ha="center", fontsize=9)
    ax.set_xticks(days); ax.set_xlabel("型Aの偏りが半分に戻った日（日目）"); ax.set_ylabel("回数（1,000回のうち）")
    ax.set_title("1回ごとの半分に戻った日（オレンジは中央値）", loc="left")
    save(fig, "a2765_half_day_hist.png", SRC)
    print(json.dumps({k: v for k, v in out.items() if k != "field_check"}, ensure_ascii=False)); print("all_equal", out["field_check"]["all_equal"])


if __name__ == "__main__":
    main()
