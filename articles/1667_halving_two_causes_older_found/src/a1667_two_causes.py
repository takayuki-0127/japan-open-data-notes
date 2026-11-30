"""1667 原因が2件あると、半分ずつの探し方はどちらを見つけ、見つけた1件を直しても不具合が残る割合はどれだけで、
もう1件を見つけるまでに何回増えるのか？

企画73の共通の場（変更の履歴400件）を作り、確かめの値と照らしてから数える。
場面で足したもの：原因は2件（1〜400 から重ならないように同じ割合で選ぶ）。版は2件のどちらかを含めば悪い。
"""
import json
from itertools import combinations
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from common import save, RES, FIG, DATA, BLUE, ORANGE, GRAY, INK, GREEN, LIGHT

NO = 1667
FIELD_SEED = 1665
SIM_SEED = NO
N = 400
CHECK_MIN = 15
N_SIM = 10_000
SOURCE = "出典：架空の変更の履歴（企画73の共通の場。原因2件・どちらかを含めば悪い版は作成者がこの場面で足したもの、seed 1667）"


def build_field():
    rng = np.random.default_rng(FIELD_SEED)
    cost = rng.integers(1, 31, size=20)
    lines = np.clip(np.rint(np.exp(rng.normal(np.log(20), 1.0, size=400))), 1, 2000)
    return cost, lines


def is_bad(v, causes_left):
    """版 v（変更1〜v、直した原因は戻してある）が悪いか：残っている原因のどれかを含めば悪い"""
    return any(v >= c for c in causes_left)


def halving(causes_left, lo, hi):
    """良いと分かった版 lo、悪いと分かった版 hi から半分ずつ。見つけた変更と確かめた回数"""
    k = 0
    while hi - lo > 1:
        m = (lo + hi) // 2
        k += 1
        if is_bad(m, causes_left):
            hi = m
        else:
            lo = m
    return hi, k


def halving_fast(first, lo, hi):
    """残っている原因のうち最小が first のとき（版が悪い⇔ v ≥ first）の半分ずつ"""
    k = 0
    while hi - lo > 1:
        m = (lo + hi) // 2
        k += 1
        if m >= first:
            hi = m
        else:
            lo = m
    return hi, k


def linear_from_newest(causes_left, n=N):
    k = 0
    for v in range(n - 1, 0, -1):
        k += 1
        if not is_bad(v, causes_left):
            return v + 1, k
    return 1, k


def find_all(causes, n=N):
    """原因をすべて見つけるまで。見つけたら直し、版 n を1回確かめ直す（悪ければ次を探す）。
    戻り値：探しの回数（初回・2件目以降の続き／一から）、確かめ直しの回数、1件ずつの回数、見つけた順"""
    left = sorted(causes)
    found_order = []
    first_search = None
    reuse_more, restart_more, confirms, linear_total = 0, 0, 0, 0
    lo_known = 0
    while True:
        # 半分ずつ（続き：lo は直前に見つけた原因）
        found, k = halving(left, lo_known, n)
        _, k_restart = halving(left, 0, n)
        lin_found, k_lin = linear_from_newest(left, n)
        assert lin_found == found == min(left)
        linear_total += k_lin
        if first_search is None:
            first_search = k
        else:
            reuse_more += k
            restart_more += k_restart
        found_order.append(found)
        left.remove(found)
        lo_known = found
        confirms += 1          # 直したあと版 n を確かめ直す
        linear_total += 1
        if not left:
            break
    return first_search, reuse_more, restart_more, confirms, linear_total, found_order


def quantile(values, q):
    s = np.sort(np.asarray(values))
    idx = int(np.ceil(q * len(s))) - 1
    return s[max(idx, 0)].item()


def exact_pairs(n):
    """原因2件のすべての組（同じ割合）で数え上げ"""
    rows = []
    for c1, c2 in combinations(range(1, n + 1), 2):
        found1, k1 = halving_fast(c1, 0, n)
        assert found1 == c1
        found2, k2_reuse = halving_fast(c2, c1, n)
        _, k2_restart = halving_fast(c2, 0, n)
        assert found2 == c2
        lin1 = n + 1 - c1 if c1 >= 2 else n - 1
        lin2 = n + 1 - c2
        rows.append((c1, c2, k1, k2_reuse, k2_restart, lin1, lin2))
    return pd.DataFrame(rows, columns=["cause_old", "cause_new", "first_checks", "second_checks_reuse",
                                       "second_checks_restart", "linear_first_checks", "linear_second_checks"])


def summarize_pairs(df, n):
    one = [halving_fast(c, 0, n)[1] for c in range(1, n + 1)]
    one_lin = [(n + 1 - c) if c >= 2 else n - 1 for c in range(1, n + 1)]
    d = {
        "n": n, "pairs": int(len(df)),
        "found_older_share": 1.0,      # どちらを含めば悪いので、いつも番号の小さい方（下の assert で確かめた）
        "remain_after_fix_share": 1.0,  # 直したあとの版 n は、もう1件を含むのでいつも悪い
        "one_cause_halving_mean": float(np.mean(one)),
        "one_cause_linear_mean": float(np.mean(one_lin)),
        "first_checks_mean": float(df["first_checks"].mean()),
        "second_reuse_mean": float(df["second_checks_reuse"].mean()),
        "second_restart_mean": float(df["second_checks_restart"].mean()),
        "second_reuse_q10": quantile(df["second_checks_reuse"], 0.1),
        "second_reuse_q50": quantile(df["second_checks_reuse"], 0.5),
        "second_reuse_q90": quantile(df["second_checks_reuse"], 0.9),
        "second_reuse_min": int(df["second_checks_reuse"].min()),
        "second_reuse_max": int(df["second_checks_reuse"].max()),
        "second_restart_min": int(df["second_checks_restart"].min()),
        "second_restart_max": int(df["second_checks_restart"].max()),
        "linear_first_mean": float(df["linear_first_checks"].mean()),
        "linear_second_mean": float(df["linear_second_checks"].mean()),
        "cause_old_mean": float(df["cause_old"].mean()), "cause_new_mean": float(df["cause_new"].mean()),
        "gap_mean": float((df["cause_new"] - df["cause_old"]).mean()),
        "gap_q50": quantile(df["cause_new"] - df["cause_old"], 0.5),
        "gap_le_10_share": float(((df["cause_new"] - df["cause_old"]) <= 10).mean()),
    }
    # 1件のときは「探し＋確かめ直し1回」。2件では「探し＋確かめ直し（悪い）＋2件目の探し＋確かめ直し（良い）」
    d["one_cause_total_with_confirm"] = d["one_cause_halving_mean"] + 1
    d["two_total_reuse"] = d["first_checks_mean"] + 1 + d["second_reuse_mean"] + 1
    d["two_total_restart"] = d["first_checks_mean"] + 1 + d["second_restart_mean"] + 1
    d["increase_reuse"] = d["two_total_reuse"] - d["one_cause_total_with_confirm"]
    d["increase_restart"] = d["two_total_restart"] - d["one_cause_total_with_confirm"]
    d["one_cause_linear_total_with_confirm"] = d["one_cause_linear_mean"] + 1
    d["two_linear_total"] = d["linear_first_mean"] + 1 + d["linear_second_mean"] + 1
    d["increase_linear"] = d["two_linear_total"] - d["one_cause_linear_total_with_confirm"]
    d["second_saved_by_reuse_mean"] = d["second_restart_mean"] - d["second_reuse_mean"]
    d["one_cause_position_mean"] = (n + 1) / 2
    d["share_second_reuse_less_than_restart"] = float((df["second_checks_reuse"] < df["second_checks_restart"]).mean())
    d["share_second_reuse_more_than_restart"] = float((df["second_checks_reuse"] > df["second_checks_restart"]).mean())
    return d


def main():
    cost, lines = build_field()
    one = [halving_fast(c, 0, N)[1] for c in range(1, N + 1)]
    one_lin = [(N + 1 - c) if c >= 2 else N - 1 for c in range(1, N + 1)]
    field_check = {
        "cost": cost.tolist(), "cost_sum": int(cost.sum()),
        "cost_matches": cost.tolist() == [7, 2, 1, 14, 15, 9, 17, 20, 14, 25, 17, 28, 12, 6, 22, 3, 6, 12, 26, 29],
        "lines_min": float(lines.min()), "lines_max": float(lines.max()),
        "lines_median": float(np.median(lines)), "lines_sum": float(lines.sum()),
        "halving_mean_400": float(np.mean(one)), "linear_mean_400": float(np.mean(one_lin)),
        "halving_mean_800": float(np.mean([halving_fast(c, 0, 800)[1] for c in range(1, 801)])),
    }
    field_check["matches_expected"] = bool(
        field_check["cost_matches"] and field_check["cost_sum"] == 285
        and abs(field_check["halving_mean_400"] - 8.72) < 1e-9 and abs(field_check["linear_mean_400"] - 200.4975) < 1e-9
        and abs(field_check["halving_mean_800"] - 9.72) < 1e-9
        and field_check["lines_sum"] == 14411 and field_check["lines_max"] == 281)

    # ---- 式どおり（すべての組） ----
    pairs = exact_pairs(N)
    exact = summarize_pairs(pairs, N)
    pairs800 = exact_pairs(800)
    exact800 = summarize_pairs(pairs800, 800)
    # 位置ごとの割合（見つけた方＝古い方、残った方＝新しい方）
    pos = pd.DataFrame({"position": np.arange(1, N + 1)})
    tot = len(pairs)
    pos["found_share"] = pos["position"].map(pairs["cause_old"].value_counts()).fillna(0) / tot
    pos["missed_share"] = pos["position"].map(pairs["cause_new"].value_counts()).fillna(0) / tot
    pos["one_cause_share"] = 1 / N
    pos.to_csv(RES / "position_shares.csv", index=False)
    # 2件目の探しの回数の分布
    dist = pd.DataFrame({
        "checks": np.arange(0, 11),
        "second_reuse_share": [float((pairs["second_checks_reuse"] == k).mean()) for k in range(11)],
        "second_restart_share": [float((pairs["second_checks_restart"] == k).mean()) for k in range(11)],
    })
    dist.to_csv(RES / "second_search_distribution.csv", index=False)

    # ---- 10,000回の乱数：原因の数 1〜4 件 ----
    rng = np.random.default_rng(SIM_SEED)
    sim_rows, run_rows = [], []
    for k_causes in (1, 2, 3, 4):
        first_l, reuse_l, restart_l, conf_l, lin_l, older_ok = [], [], [], [], [], []
        for r in range(N_SIM):
            causes = (rng.choice(N, size=k_causes, replace=False) + 1).tolist()
            f, ru, rs, cf, lt, order = find_all(causes)
            older_ok.append(order == sorted(causes))
            first_l.append(f); reuse_l.append(ru); restart_l.append(rs); conf_l.append(cf); lin_l.append(lt)
            if k_causes == 2:
                run_rows.append((r + 1, min(causes), max(causes), f, ru, rs, lt))
        first_a, reuse_a, restart_a, conf_a, lin_a = map(np.array, (first_l, reuse_l, restart_l, conf_l, lin_l))
        tot_reuse = first_a + reuse_a + conf_a
        tot_restart = first_a + restart_a + conf_a
        sim_rows.append({
            "causes": k_causes, "runs": N_SIM, "found_in_old_to_new_order_share": float(np.mean(older_ok)),
            "remain_after_first_fix_share": 1.0 if k_causes >= 2 else 0.0,
            "first_checks_mean": float(first_a.mean()),
            "more_checks_reuse_mean": float(reuse_a.mean()), "more_checks_restart_mean": float(restart_a.mean()),
            "confirm_checks_mean": float(conf_a.mean()),
            "total_reuse_mean": float(tot_reuse.mean()), "total_restart_mean": float(tot_restart.mean()),
            "total_reuse_q90": quantile(tot_reuse, 0.9), "total_restart_q90": quantile(tot_restart, 0.9),
            "total_linear_mean": float(lin_a.mean()),
            "saved_by_reuse_mean": float(tot_restart.mean() - tot_reuse.mean()),
            "total_reuse_minutes_mean": float(tot_reuse.mean() * CHECK_MIN),
            "total_restart_minutes_mean": float(tot_restart.mean() * CHECK_MIN),
        })
    by_k = pd.DataFrame(sim_rows)
    by_k.to_csv(RES / "by_cause_count_sim.csv", index=False)
    pd.DataFrame(run_rows, columns=["run", "cause_old", "cause_new", "first_checks", "second_checks_reuse",
                                    "second_checks_restart", "linear_total_with_confirms"]).to_csv(
        DATA / "sim_two_causes.csv", index=False)
    pairs.to_csv(DATA / "all_pairs_400.csv", index=False)

    sim2 = by_k.set_index("causes").loc[2].to_dict()
    out = {"no": NO, "field_check": field_check, "check_minutes": CHECK_MIN,
           "exact_400": exact, "exact_800": exact800, "sim_two_causes": sim2,
           "minutes": {"one_cause_total_with_confirm": exact["one_cause_total_with_confirm"] * CHECK_MIN,
                       "two_total_reuse": exact["two_total_reuse"] * CHECK_MIN,
                       "two_total_restart": exact["two_total_restart"] * CHECK_MIN}}
    with open(RES / "a1667_main.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)

    # ---------- 図 ----------
    # 図1：見つけた原因・残った原因の位置
    fig, ax = plt.subplots(figsize=(8, 4.3))
    ax.plot(pos["position"], pos["found_share"] * 100, color=BLUE, lw=2, label="見つけた方（番号の小さい方）")
    ax.plot(pos["position"], pos["missed_share"] * 100, color=ORANGE, lw=2, label="残った方（番号の大きい方）")
    ax.plot(pos["position"], pos["one_cause_share"] * 100, color=GRAY, lw=1.2, ls="--", label="原因が1件のとき")
    ax.set_ylim(0, None)
    ax.set_xlim(0, 401)
    ax.set_xlabel("変更の番号（1＝いちばん古い、400＝いちばん新しい）")
    ax.set_ylabel("その番号である割合（%）")
    ax.set_title("原因2件のとき、半分ずつの探し方が見つける原因の位置（式どおり）")
    ax.legend(frameon=False, loc="upper center")
    save(fig, "a1667_found_position.png", SOURCE)

    # 図2：確かめる回数の内訳（平均）
    fig, ax = plt.subplots(figsize=(8.5, 4.4))
    labels = ["原因1件", "原因2件\n（2件目は続きから）", "原因2件\n（2件目も一から）"]
    first = [exact["one_cause_halving_mean"], exact["first_checks_mean"], exact["first_checks_mean"]]
    conf1 = [1, 1, 1]
    second = [0, exact["second_reuse_mean"], exact["second_restart_mean"]]
    conf2 = [0, 1, 1]
    x = np.arange(3)
    ax.bar(x, first, color=BLUE, width=0.55, label="1件目の探し")
    ax.bar(x, conf1, bottom=first, color=LIGHT, width=0.55, label="直したあとの確かめ直し")
    b2 = np.array(first) + np.array(conf1)
    ax.bar(x, second, bottom=b2, color=ORANGE, width=0.55, label="2件目の探し")
    b3 = b2 + np.array(second)
    ax.bar(x, conf2, bottom=b3, color=GRAY, width=0.55, label="2件目を直したあとの確かめ直し")
    totals = [exact["one_cause_total_with_confirm"], exact["two_total_reuse"], exact["two_total_restart"]]
    for xi, t in zip(x, totals):
        ax.text(xi, t + 0.3, f"計 {t:.3f}回", ha="center", va="bottom", fontsize=10)
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylim(0, max(totals) * 1.35)
    ax.set_ylabel("確かめる回数の平均")
    ax.legend(frameon=False, loc="upper left", fontsize=9, ncol=2)
    ax.set_title("半分ずつの探し方で、原因をすべて見つけるまでの回数（400件、式どおり）")
    save(fig, "a1667_checks_breakdown.png", SOURCE)

    # 図3：原因の数を変えた確かめ（10,000回の乱数）
    fig, ax = plt.subplots(figsize=(8, 4.3))
    w = 0.38
    xs = np.arange(4)
    r1 = ax.bar(xs - w / 2, by_k["total_reuse_mean"], w, color=BLUE, label="2件目以降は続きから")
    r2 = ax.bar(xs + w / 2, by_k["total_restart_mean"], w, color=ORANGE, label="2件目以降も一から")
    for bars in (r1, r2):
        for b in bars:
            ax.text(b.get_x() + b.get_width() / 2, b.get_height(), f"{b.get_height():.3f}", ha="center", va="bottom", fontsize=8.5)
    ax.set_xticks(xs)
    ax.set_xticklabels([f"原因{k}件" for k in (1, 2, 3, 4)])
    ax.set_ylim(0, by_k["total_restart_mean"].max() * 1.2)
    ax.set_ylabel("回数の平均（確かめ直しを含む）")
    ax.legend(frameon=False, loc="upper left")
    ax.set_title("原因の数を変えた確かめ（400件、各10,000回の乱数）")
    save(fig, "a1667_by_cause_count.png", SOURCE.replace("原因2件・どちらかを含めば", "原因1〜4件・どれかを含めば"))


if __name__ == "__main__":
    main()
