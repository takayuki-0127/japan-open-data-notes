"""1322 第1希望が1つの講座に集まるとき、枠の合計を1割増やすなら、その講座に足すのとほかの講座へ均等に足すのとで、
第1希望の通る割合とどこにも入れない人の数はどれだけ違うのか？（架空のデータ）

作成者が置いた架空の社内研修：講座A〜Fの6つ、枠は各100（計600）、参加する人660人。
本当の好みは「講座の重み＋人ごとのでたらめな好み」（本当の第1希望になる確率が重みに比例する形）。
重みは A .45、B〜F 各 .11。全員が本当の第1〜第3希望をそのまま書く（書ける希望は3つ）。
決まり：第1希望の人を先に入れる（1巡目に第1希望、枠より多ければ申し込みの番号の順、入れなかった人を
2巡目に第2希望の空いた枠へ、3巡目に第3希望へ。どれにも入れなければ「どこにも入れない」）。番号は回ごとにでたらめ。
枠の合計を1割（60）増やす3つの足し方を、同じ人・同じ番号で比べる：
 足さない／Aに60足す／B〜Fに12ずつ足す。2,000回。
確かめ：Aの重み（.30・.45・.60）×参加する人（600・660・750人、枠の合計600に対し1.0・1.1・1.25倍）
×B〜Fの重みのそろい方（そろう・ややばらつく・ばらつく）の27通り（各300回）。
"""
import json
import time
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from common import RES, DATA, save, BLUE, ORANGE, GRAY, INK, LIGHT, GREEN

SEED = 1322
SRC = "架空の社内研修の講座の割り当て（作成者が置いた人数・枠・好みからの乱数、seed 1322）"
N_BASE, L, REPS, GREPS, CAP, ADD = 660, 3, 2000, 300, 100, 60
NAMES = list("ABCDEF")
SPREAD = {"even": np.ones(5), "mild": np.sqrt([5, 4, 3, 2, 1.]), "uneven": np.array([5, 4, 3, 2, 1.])}
SPREAD_JA = {"even": "そろう", "mild": "ややばらつく", "uneven": "ばらつく"}
OPTS = {"none": np.zeros(6, int), "to_A": np.r_[ADD, 0, 0, 0, 0, 0], "to_others": np.r_[0, [ADD // 5] * 5]}
OPTS_JA = {"none": "足さない", "to_A": "Aに60足す", "to_others": "B〜Fに12ずつ"}


def weights(a, spread):
    s = SPREAD[spread]
    return np.r_[a, s / s.sum() * (1 - a)]


def prefs(rng, n, w):
    u = np.log(w)[None, :] - np.log(-np.log(rng.random((n, len(w)))))
    return np.argsort(-u, 1)


def first_round_rule(lists, prio, cap):
    n, k_max = lists.shape
    rem = cap.copy(); asg = np.full(n, -1)
    for k in range(k_max):
        un = asg < 0
        for c in range(len(cap)):
            idx = np.nonzero(un & (lists[:, k] == c))[0]
            if len(idx) == 0 or rem[c] == 0:
                continue
            if len(idx) > rem[c]:
                idx = idx[np.argsort(prio[idx])[:rem[c]]]
            asg[idx] = c; rem[c] -= len(idx)
    return asg


def measure(rk, asg, cap):
    n = len(asg)
    tr = np.full(n, 9); m = asg >= 0
    tr[m] = np.argmax(rk[m] == asg[m, None], 1) + 1
    used = np.bincount(asg[m], minlength=len(cap))
    return {"first_pct": (tr == 1).mean() * 100, "second_pct": (tr == 2).mean() * 100, "third_pct": (tr == 3).mean() * 100,
            "none_n": int((tr == 9).sum()), "empty_seats": int((cap - used).sum()),
            "afirst_none_n": int(((tr == 9) & (rk[:, 0] == 0)).sum()), "others_none_n": int(((tr == 9) & (rk[:, 0] != 0)).sum())}


def run(rng, n, w, reps):
    rows = []
    for r in range(reps):
        rk = prefs(rng, n, w); prio = rng.permutation(n)
        for k, a in OPTS.items():
            cap = np.full(6, CAP) + a
            asg = first_round_rule(rk[:, :L], prio, cap)
            rows.append({"trial": r + 1, "option": k, **measure(rk, asg, cap)})
        if r == 0:
            first = (rk, prio)
    return pd.DataFrame(rows), first


def main():
    t0 = time.time()
    rng = np.random.default_rng(SEED)
    w = weights(.45, "even")
    tri, (rk0, prio0) = run(rng, N_BASE, w, REPS)
    tri.round(4).to_csv(RES / "base_trials.csv", index=False)
    summ = tri.groupby("option").agg(first_pct=("first_pct", "mean"), second_pct=("second_pct", "mean"),
                                     third_pct=("third_pct", "mean"), none_n=("none_n", "mean"),
                                     none_p10=("none_n", lambda x: np.quantile(x, .1)),
                                     none_p90=("none_n", lambda x: np.quantile(x, .9)),
                                     empty_seats=("empty_seats", "mean"), afirst_none_n=("afirst_none_n", "mean"),
                                     others_none_n=("others_none_n", "mean")).reindex(list(OPTS)).round(2).reset_index()
    summ.to_csv(RES / "by_option.csv", index=False)
    piv = tri.pivot(index="trial", columns="option", values="none_n")
    pf = tri.pivot(index="trial", columns="option", values="first_pct")
    base = {"people": N_BASE, "cap_each": CAP, "add_total": ADD, "reps": REPS, "weights": [round(float(v), 4) for v in w],
            "first_gain_to_A_pt": round(float((pf.to_A - pf.none).mean()), 4),
            "first_gain_to_A_formula_pt": round(ADD / N_BASE * 100, 4),
            "share_trials_first_gain_to_A_equals_formula": round(float((np.isclose(pf.to_A - pf.none, ADD / N_BASE * 100)).mean() * 100), 2),
            "first_gain_to_others_pt": round(float((pf.to_others - pf.none).mean()), 4),
            "none_diff_others_minus_A": round(float((piv.to_others - piv.to_A).mean()), 2),
            "share_trials_A_fewer_none": round(float((piv.to_A < piv.to_others).mean() * 100), 2),
            "share_trials_others_fewer_none": round(float((piv.to_others < piv.to_A).mean() * 100), 2),
            "min_none_by_seats": N_BASE - 6 * CAP - ADD}
    base["a_first_mean"] = round(float((rk0[:, 0] == 0).mean() * N_BASE), 1)
    # 1回目のデータ
    asgs = {k: first_round_rule(rk0[:, :L], prio0, np.full(6, CAP) + a) for k, a in OPTS.items()}
    pd.DataFrame({"person": np.arange(1, N_BASE + 1), **{f"true{k + 1}": [NAMES[c] for c in rk0[:, k]] for k in range(L)},
                  "number": prio0 + 1,
                  **{f"assigned_{k}": [NAMES[c] if c >= 0 else "" for c in v] for k, v in asgs.items()}}).to_csv(
        DATA / "trial1_people.csv", index=False)

    # 確かめ：27通り
    grid = []
    for i, a in enumerate([.30, .45, .60]):
        for j, n in enumerate([600, 660, 750]):
            for k, sp in enumerate(SPREAD):
                gr = np.random.default_rng(SEED * 1000 + i * 100 + j * 10 + k)
                t, _ = run(gr, n, weights(a, sp), GREPS)
                s = t.groupby("option")[["first_pct", "none_n", "empty_seats"]].mean()
                grid.append({"weight_A": a, "people": n, "others_spread": sp,
                             "first_none": round(float(s.first_pct["none"]), 2), "first_to_A": round(float(s.first_pct["to_A"]), 2),
                             "first_to_others": round(float(s.first_pct["to_others"]), 2),
                             "first_gain_to_A_pt": round(float(s.first_pct["to_A"] - s.first_pct["none"]), 2),
                             "first_gain_to_others_pt": round(float(s.first_pct["to_others"] - s.first_pct["none"]), 2),
                             "none_none": round(float(s.none_n["none"]), 2), "none_to_A": round(float(s.none_n["to_A"]), 2),
                             "none_to_others": round(float(s.none_n["to_others"]), 2),
                             "none_diff_others_minus_A": round(float(s.none_n["to_others"] - s.none_n["to_A"]), 2),
                             "empty_to_A": round(float(s.empty_seats["to_A"]), 2),
                             "empty_to_others": round(float(s.empty_seats["to_others"]), 2)})
    gd = pd.DataFrame(grid); gd.to_csv(RES / "grid.csv", index=False)
    gd["first_gap_pt"] = gd.first_to_A - gd.first_to_others
    gs = {"first_gap_min": round(float(gd.first_gap_pt.min()), 2), "first_gap_max": round(float(gd.first_gap_pt.max()), 2),
          "n_first_A_higher": int((gd.first_gap_pt > 0).sum()),
          "none_diff_min": float(gd.none_diff_others_minus_A.min()), "none_diff_max": float(gd.none_diff_others_minus_A.max()),
          "n_A_fewer_none": int((gd.none_diff_others_minus_A > 0).sum()),
          "n_others_fewer_none": int((gd.none_diff_others_minus_A < 0).sum()),
          "n_none_diff_under_1": int((gd.none_diff_others_minus_A.abs() < 1).sum()),
          "first_gain_to_A_min": float(gd.first_gain_to_A_pt.min()), "first_gain_to_A_max": float(gd.first_gain_to_A_pt.max()),
          "first_gain_to_others_min": float(gd.first_gain_to_others_pt.min()),
          "first_gain_to_others_max": float(gd.first_gain_to_others_pt.max()), "n_total": len(gd)}
    out = {"base": base, "by_option": summ.to_dict("records"), "grid_summary": gs}
    json.dump(out, open(RES / "a1322_main.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)

    labs = [OPTS_JA[k] for k in OPTS]
    cols = [GRAY, ORANGE, BLUE]
    # 図1：第1希望の通る割合
    fig, ax = plt.subplots(figsize=(7.0, 3.8))
    ax.bar(labs, summ.first_pct, color=cols)
    for i, v in enumerate(summ.first_pct): ax.text(i, v + 1.5, f"{v:.2f}%", ha="center", fontsize=9.5)
    ax.set_ylim(0, 100); ax.set_ylabel("第1希望に入れた人の割合（%）")
    ax.set_title("第1希望の通る割合（基本：660人・枠600に60足す、2,000回）")
    save(fig, "a1322_first.png", SRC)
    # 図2：どこにも入れない人と空いたままの枠
    fig, ax = plt.subplots(figsize=(7.4, 3.9))
    x = np.arange(3); wd = .38
    ax.bar(x - wd / 2, summ.none_n, wd, color=[GRAY, ORANGE, BLUE], label="どこにも入れない人")
    ax.bar(x + wd / 2, summ.empty_seats, wd, color="white", edgecolor=INK, hatch="//", label="空いたままの枠")
    for xi, v in zip(x - wd / 2, summ.none_n): ax.text(xi, v + 1, f"{v:.2f}", ha="center", fontsize=9)
    for xi, v in zip(x + wd / 2, summ.empty_seats): ax.text(xi, v + 1, f"{v:.2f}", ha="center", fontsize=9)
    ax.set_xticks(x); ax.set_xticklabels(labs); ax.set_ylim(0, 85); ax.set_ylabel("人数・枠の数（2,000回の平均）")
    ax.legend(frameon=False, fontsize=9)
    ax.set_title("どこにも入れない人と空いたままの枠（基本）")
    save(fig, "a1322_none.png", SRC)
    # 図3：27通りのどこにも入れない人の差
    fig, ax = plt.subplots(figsize=(7.6, 4.0))
    gds = gd.sort_values("none_diff_others_minus_A").reset_index(drop=True)
    colmap = {"even": LIGHT, "mild": BLUE, "uneven": ORANGE}
    for sp in SPREAD:
        m = gds.others_spread == sp
        ax.scatter(np.nonzero(m)[0], gds.none_diff_others_minus_A[m], color=colmap[sp], s=30,
                   label=f"B〜Fの重みが{SPREAD_JA[sp]}", zorder=3)
    ax.axhline(0, color=INK, lw=1)
    ax.set_xlabel("27通り（差の小さい順）"); ax.set_ylabel("どこにも入れない人の差（人）")
    ax.set_title("どこにも入れない人の差（B〜Fに足す−Aに足す、正ならAに足すほうが少ない）", fontsize=11.5)
    ax.legend(frameon=False, fontsize=9)
    save(fig, "a1322_grid.png", SRC)
    print(json.dumps(out, ensure_ascii=False, indent=1)); print("sec", round(time.time() - t0, 1))


if __name__ == "__main__":
    main()
