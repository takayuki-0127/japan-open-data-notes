"""1321 第1希望を書きかえる人がいるときに集めた第1希望の数は、本当にその講座へいちばん行きたい人の数を
どれだけ少なく見せるのか？（架空のデータ）

作成者が置いた架空の社内研修：講座A〜Fの6つ、枠は各100（計600）、参加する人600人。
本当の好みは「講座の重み＋人ごとのでたらめな好み」（本当の第1希望になる確率が重みに比例する形）。
重みは A .35・B .20・C .15・D .12・E .10・F .08。書ける希望は3つ。決まりは第1希望の人を先に入れる決まり。
申し込みの前に、見込みの倍率（600人×重み÷枠：A 2.1倍・B 1.2倍・C 0.9倍…）を知らせると置く。
書きかえる決まり：本当の第1希望の講座の見込みの倍率が1倍を超える人は、本当の希望の順で上から見て、
見込みの倍率が1倍以下の最初の講座を「にげ先」とし、本当の第1希望とにげ先の好みの差が
g×（1−1÷見込みの倍率）（g は書きかえやすさ、基本2。見込みで第1希望に入れない人の割合が大きいほど書きかえやすい）
より小さければ、にげ先を第1希望に書き、本当の第1希望は書かない（残りは本当の順）。2,000回。
物差し：講座ごとに、集めた第1希望の数 ÷ 本当の第1希望の数。
確かめ：g（1・2・3）×Aの重み（.25・.35・.45）×1講座の枠（90・100・110）の27通り（各300回）。
"""
import json
import time
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from common import RES, DATA, save, BLUE, ORANGE, GRAY, INK, LIGHT, GREEN

SEED = 1321
SRC = "架空の社内研修の講座の希望の集計（作成者が置いた人数・枠・好みからの乱数、seed 1321）"
N, L, REPS, GREPS = 600, 3, 2000, 300
NAMES = list("ABCDEF")
W_BASE = np.array([.35, .20, .15, .12, .10, .08])
CAP_BASE, G_BASE = 100, 2.0


def weights(a):
    rest = W_BASE[1:] / W_BASE[1:].sum() * (1 - a)
    return np.r_[a, rest]


def make_lists(rng, w, cap_each, g):
    n_c = len(w)
    u = np.log(w)[None, :] - np.log(-np.log(rng.random((N, n_c))))
    rk = np.argsort(-u, 1)
    ratio = N * w / cap_each
    safe = ratio <= 1
    refuse = np.clip(1 - 1 / ratio, 0, None)  # 見込みで第1希望に入れない人の割合
    lists = rk[:, :L].copy()
    first = rk[:, 0]
    s_rk = safe[rk]
    has_safe = s_rk.any(1)
    d = rk[np.arange(N), np.argmax(s_rk, 1)]
    gap = u[np.arange(N), first] - u[np.arange(N), d]
    rewrite = (~safe[first]) & has_safe & (gap < g * refuse[first])
    target = np.where(rewrite, d, -1)
    keep = (rk != first[:, None]) & (rk != d[:, None])
    rest = np.take_along_axis(rk, np.argsort(~keep, 1, kind="stable"), 1)[:, :L - 1]
    lists[rewrite] = np.c_[d[rewrite], rest[rewrite]]
    return rk, lists, rewrite, target, ratio


def main():
    t0 = time.time()
    rng = np.random.default_rng(SEED)
    n_c = len(W_BASE)
    true_cnt, coll_cnt, rw, order_same, b_below_c, top_a, top_course = [], [], [], [], [], [], []
    for r in range(REPS):
        rk, lists, rewrite, target, ratio = make_lists(rng, W_BASE, CAP_BASE, G_BASE)
        tc = np.bincount(rk[:, 0], minlength=n_c); cc = np.bincount(lists[:, 0], minlength=n_c)
        true_cnt.append(tc); coll_cnt.append(cc)
        rw.append({"trial": r + 1, "rewrite_total": int(rewrite.sum()),
                   **{f"rewrite_from_{NAMES[c]}": int((rewrite & (rk[:, 0] == c)).sum()) for c in range(n_c)},
                   **{f"true_{NAMES[c]}": int(tc[c]) for c in range(n_c)},
                   **{f"collected_{NAMES[c]}": int(cc[c]) for c in range(n_c)}})
        order_same.append(bool((np.argsort(-tc, kind="stable") == np.argsort(-cc, kind="stable")).all()))
        b_below_c.append(bool(cc[1] < cc[2]))
        top_a.append(bool(cc[0] == cc.max()))
        top_course.append(NAMES[int(np.argmax(cc))])
        if r == 0:
            pd.DataFrame({"person": np.arange(1, N + 1),
                          **{f"true{k + 1}": [NAMES[c] for c in rk[:, k]] for k in range(L)},
                          "rewrite": rewrite.astype(int),
                          **{f"wrote{k + 1}": [NAMES[c] for c in lists[:, k]] for k in range(L)}}).to_csv(
                DATA / "trial1_people.csv", index=False)
    tri = pd.DataFrame(rw); tri.to_csv(RES / "base_trials.csv", index=False)
    tc = np.array(true_cnt); cc = np.array(coll_cnt)
    rat_runs = cc / tc
    by = pd.DataFrame({"course": NAMES, "weight": W_BASE, "cap": CAP_BASE,
                       "announced_ratio": (N * W_BASE / CAP_BASE).round(3),
                       "refuse_share": np.clip(1 - CAP_BASE / (N * W_BASE), 0, None).round(3),
                       "true_first_mean": tc.mean(0).round(2), "collected_first_mean": cc.mean(0).round(2),
                       "collected_over_true": (cc.mean(0) / tc.mean(0)).round(4),
                       "collected_over_true_p10": np.quantile(rat_runs, .1, 0).round(4),
                       "collected_over_true_p90": np.quantile(rat_runs, .9, 0).round(4),
                       "true_ratio": (tc.mean(0) / CAP_BASE).round(3), "collected_ratio": (cc.mean(0) / CAP_BASE).round(3),
                       "rewrite_out_mean": [round(float(tri[f"rewrite_from_{c}"].mean()), 2) for c in NAMES]})
    by["diff_mean"] = (by.collected_first_mean - by.true_first_mean).round(2)
    by.to_csv(RES / "by_course.csv", index=False)
    base = {"people": N, "cap_each": CAP_BASE, "g": G_BASE, "reps": REPS,
            "rewrite_total_mean": round(float(tri.rewrite_total.mean()), 2),
            "rewrite_share_of_A_first": round(float(tri.rewrite_from_A.sum() / tri.true_A.sum() * 100), 2),
            "rewrite_share_of_B_first": round(float(tri.rewrite_from_B.sum() / tri.true_B.sum() * 100), 2),
            "A_collected_over_true": float(by.collected_over_true[0]),
            "A_undercount_pct": round(float((1 - by.collected_over_true[0]) * 100), 2),
            "B_collected_over_true": float(by.collected_over_true[1]),
            "share_trials_order_same": round(float(np.mean(order_same) * 100), 2),
            "share_trials_B_below_C": round(float(np.mean(b_below_c) * 100), 2),
            "share_trials_A_still_top": round(float(np.mean(top_a) * 100), 2),
            "share_trials_top_course": {c: round(float(np.mean(np.array(top_course) == c) * 100), 2) for c in NAMES},
            "sum_true_equals_sum_collected": bool((tc.sum(1) == cc.sum(1)).all())}

    grid = []
    for i, g in enumerate([1.0, 2.0, 3.0]):
        for j, a in enumerate([.25, .35, .45]):
            for k, cap_each in enumerate([90, 100, 110]):
                gr = np.random.default_rng(SEED * 1000 + i * 100 + j * 10 + k)
                w = weights(a)
                t_, c_, sw = np.zeros(6), np.zeros(6), []
                for _ in range(GREPS):
                    rk, lists, rewrite, target, ratio = make_lists(gr, w, cap_each, g)
                    t_ += np.bincount(rk[:, 0], minlength=6); c_ += np.bincount(lists[:, 0], minlength=6)
                    sw.append(rewrite.sum())
                ratio = N * w / cap_each
                over = ratio > 1
                grid.append({"g": g, "weight_A": a, "cap_each": cap_each, "announced_ratio_A": round(float(ratio[0]), 3),
                             "n_courses_over_1": int(over.sum()), "rewrite_mean": round(float(np.mean(sw)), 2),
                             "A_collected_over_true": round(float(c_[0] / t_[0]), 4),
                             "A_undercount_pct": round(float((1 - c_[0] / t_[0]) * 100), 2),
                             "max_overcount_ratio": round(float((c_ / t_)[~over].max()), 4)})
    gd = pd.DataFrame(grid); gd.to_csv(RES / "grid.csv", index=False)
    gs = {"A_ratio_min": float(gd.A_collected_over_true.min()), "A_ratio_max": float(gd.A_collected_over_true.max()),
          "by_g": gd.groupby("g").A_collected_over_true.agg(["min", "max"]).round(4).reset_index().to_dict("records"),
          "by_weight_A": gd.groupby("weight_A").A_collected_over_true.agg(["min", "max"]).round(4).reset_index().to_dict("records"),
          "max_overcount_min": float(gd.max_overcount_ratio.min()), "max_overcount_max": float(gd.max_overcount_ratio.max())}
    out = {"base": base, "by_course": by.to_dict("records"), "grid_summary": gs}
    json.dump(out, open(RES / "a1321_main.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)

    # 図1：本当の第1希望の数と集めた第1希望の数
    fig, ax = plt.subplots(figsize=(7.4, 3.9))
    x = np.arange(n_c); wd = 0.38
    ax.bar(x - wd / 2, by.true_first_mean, wd, color=BLUE, label="本当にいちばん行きたい人")
    ax.bar(x + wd / 2, by.collected_first_mean, wd, color=ORANGE, label="集めた第1希望の数")
    for xi, v in zip(x - wd / 2, by.true_first_mean): ax.text(xi, v + 3, f"{v:.1f}", ha="center", fontsize=8)
    for xi, v in zip(x + wd / 2, by.collected_first_mean): ax.text(xi, v + 3, f"{v:.1f}", ha="center", fontsize=8)
    ax.axhline(CAP_BASE, color=GRAY, lw=1, ls="--"); ax.text(5.45, CAP_BASE + 3, "枠100", fontsize=8.5, color=GRAY, ha="right")
    ax.set_xticks(x); ax.set_xticklabels([f"講座{c}" for c in NAMES]); ax.set_ylim(0, 240); ax.set_ylabel("人数（2,000回の平均）")
    ax.legend(frameon=False, fontsize=9, loc="upper right")
    ax.set_title(f"集めた第1希望の数は、Aで本当の{base['A_collected_over_true']:.4f}倍（基本）")
    save(fig, "a1321_by_course.png", SRC)

    # 図2：集めた÷本当（講座ごと、10〜90%）
    fig, ax = plt.subplots(figsize=(7.2, 3.8))
    col = [ORANGE if v < 1 else BLUE for v in by.collected_over_true]
    ax.bar(x, by.collected_over_true, color=col)
    ax.errorbar(x, by.collected_over_true, yerr=[by.collected_over_true - by.collected_over_true_p10,
                by.collected_over_true_p90 - by.collected_over_true], fmt="none", ecolor=INK, capsize=3, lw=1)
    for xi, v in zip(x, by.collected_over_true): ax.text(xi + 0.22, v + 0.03, f"{v:.4f}", fontsize=8)
    ax.axhline(1, color=INK, lw=1)
    ax.set_xticks(x); ax.set_xticklabels([f"講座{c}\n見込み{r:g}倍" for c, r in zip(NAMES, by.announced_ratio)], fontsize=9)
    ax.set_ylim(0, 2.0); ax.set_ylabel("集めた第1希望 ÷ 本当の第1希望")
    ax.set_title("見込みの倍率が1倍を超える講座は少なく、1倍以下の講座は多く出た（線は10〜90%）", fontsize=11.5)
    save(fig, "a1321_ratio.png", SRC)

    # 図3：27通りのAの集めた÷本当
    fig, ax = plt.subplots(figsize=(7.6, 4.0))
    gds = gd.sort_values("A_collected_over_true").reset_index(drop=True)
    colmap = {1.0: LIGHT, 2.0: BLUE, 3.0: ORANGE}
    for g_, lab_ in [(1.0, "書きかえやすさ g=1"), (2.0, "g=2（基本）"), (3.0, "g=3")]:
        m = gds.g == g_
        ax.scatter(np.nonzero(m)[0], gds.A_collected_over_true[m], color=colmap[g_], s=30, label=lab_, zorder=3)
    ax.axhline(1, color=INK, lw=1)
    ax.set_ylim(0, 1.1); ax.set_xlabel("27通り（小さい順）"); ax.set_ylabel("Aの集めた第1希望 ÷ 本当")
    ax.set_title(f"Aの集めた第1希望は、27通りで本当の{gs['A_ratio_min']:.4f}〜{gs['A_ratio_max']:.4f}倍")
    ax.legend(frameon=False, fontsize=9, loc="lower right")
    save(fig, "a1321_grid.png", SRC)
    print(json.dumps(out, ensure_ascii=False, indent=1)); print("sec", round(time.time() - t0, 1))


if __name__ == "__main__":
    main()
