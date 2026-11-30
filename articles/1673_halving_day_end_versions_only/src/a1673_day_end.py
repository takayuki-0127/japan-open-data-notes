"""1673 確かめられる版が1日の終わりの版だけだと、半分ずつの探し方はどこまで絞れ、
その日の中を1件ずつ確かめるのと、その日の中も半分ずつにするのとで、回数と時間はどれだけ違うのか？

企画73の共通の場（変更の履歴400件＝1日20件×20日、原因は1〜400から同じ割合で1件）を作り、確かめの値と照らしてから、
(a) 日の終わりの版で半分ずつ1日に絞り、その日の中を新しい方から1件ずつ、(b) その日の中も半分ずつ、
(c) 全部の版がある場合（基本、1回15分）を、原因400通りの全部（式どおりの数え上げ）と10,000回のシミュレーション（seed 1673）で比べる。
"""
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from common import save, RES, FIG, DATA, BLUE, ORANGE, GRAY, INK, GREEN, LIGHT

NO = 1673
FIELD_SEED = 1665
SIM_SEED = NO
N_SIM = 10_000
N_CHANGES = 400
PER_DAY = 20
CHECK_MIN = 15      # 組み立て5分＋試験10分
EXTRA_MIN = 10      # 日の途中の版を作る手間（1回あたり）
SOURCE = "出典：架空の変更の履歴400件（企画73の共通の場。1日20件×20日、原因は同じ割合で1件、場の seed 1665、くり返し seed 1673）"
COST_EXPECTED = [7, 2, 1, 14, 15, 9, 17, 20, 14, 25, 17, 28, 12, 6, 22, 3, 6, 12, 26, 29]
METHOD_LABEL = {"a": "(a) 日で絞り、日の中は1件ずつ", "b": "(b) 日で絞り、日の中も半分ずつ",
                "c": "(c) 全部の版がある（基本）", "d": "(参考) 日の終わりを気にせず真ん中"}


# ---------- 共通の場 ----------
def build_field():
    rng = np.random.default_rng(FIELD_SEED)
    cost = rng.integers(1, 31, size=20)
    lines = np.clip(np.rint(np.exp(rng.normal(np.log(20), 1.0, size=400))), 1, 2000)
    return cost, lines


def make_prior(decay=0.75):
    p = decay ** np.arange(20)
    return p / p.sum()


def halving_versions(cause, lo, hi):
    """半分ずつ：lo（良い）・hi（悪い）から m=(lo+hi)//2 を確かめる。確かめた版の並びを返す"""
    seen = []
    while hi - lo > 1:
        m = (lo + hi) // 2
        seen.append(m)
        if m >= cause:
            hi = m
        else:
            lo = m
    assert hi == cause
    return seen


def linear_versions(cause, lo, hi):
    """1件ずつ：新しい方から hi−1, hi−2, …, lo+1 を確かめ、初めて良い版 v で原因 v+1。lo+1 まで悪ければ原因 lo+1"""
    seen = []
    for v in range(hi - 1, lo, -1):
        seen.append(v)
        if v < cause:
            assert v + 1 == cause
            return seen
    assert cause == lo + 1
    return seen


def field_check():
    cost, lines = build_field()
    prior = make_prior()
    s = np.sort(lines)
    bis = [len(halving_versions(c, 0, 400)) for c in range(1, 401)]
    lin = [len(linear_versions(c, 0, 400)) for c in range(1, 401)]
    bis8 = [len(halving_versions(c, 0, 800)) for c in range(1, 801)]
    fc = {
        "rng_lib_version": np.__version__,
        "cost": cost.tolist(), "cost_expected": COST_EXPECTED,
        "cost_sum": int(cost.sum()), "cost_mean": float(cost.mean()),
        "lines_min": float(s[0]), "lines_max": float(s[-1]),
        "lines_median_200th": float(s[199]), "lines_sum": float(lines.sum()),
        "prior_rank1_pct": float(prior[0] * 100), "prior_rank2_pct": float(prior[1] * 100),
        "halving_mean_400": float(np.mean(bis)), "halving_min_400": int(min(bis)), "halving_max_400": int(max(bis)),
        "linear_mean_400": float(np.mean(lin)), "halving_mean_800": float(np.mean(bis8)),
    }
    fc["matches_expected"] = bool(
        fc["cost"] == COST_EXPECTED and fc["cost_sum"] == 285
        and abs(fc["halving_mean_400"] - 8.72) < 1e-9 and abs(fc["linear_mean_400"] - 200.4975) < 1e-9
        and abs(fc["halving_mean_800"] - 9.72) < 1e-9 and fc["lines_min"] == 1 and fc["lines_max"] == 281
        and fc["lines_median_200th"] == 23 and fc["lines_sum"] == 14411
        and round(fc["prior_rank1_pct"], 2) == 25.08 and round(fc["prior_rank2_pct"], 2) == 18.81)
    return fc


# ---------- 4つの探し方 ----------
def search(cause, method, n=N_CHANGES, per_day=PER_DAY):
    """確かめた版の並びを返す。日の終わりの版は per_day の倍数"""
    if method in ("a", "b"):
        days = n // per_day
        lo_d, hi_d = 0, days
        seen = []
        while hi_d - lo_d > 1:                    # 日の終わりの版だけで半分ずつ
            m = (lo_d + hi_d) // 2
            seen.append(m * per_day)
            if m * per_day >= cause:
                hi_d = m
            else:
                lo_d = m
        lo, hi = lo_d * per_day, hi_d * per_day   # 原因は lo+1〜hi の1日分
        inner = linear_versions(cause, lo, hi) if method == "a" else halving_versions(cause, lo, hi)
        return seen, inner
    seen = halving_versions(cause, 0, n)
    return seen, []


def count(cause, method, n=N_CHANGES, per_day=PER_DAY, extra=EXTRA_MIN):
    day_part, inner = search(cause, method, n, per_day)
    allv = day_part + inner
    n_end = sum(1 for v in allv if v % per_day == 0)
    n_mid = len(allv) - n_end
    if method == "c":
        minutes = CHECK_MIN * len(allv)            # 全部の版がある：どの版も15分
    else:
        minutes = CHECK_MIN * n_end + (CHECK_MIN + extra) * n_mid
    return {"checks": len(allv), "day_end_checks": n_end, "mid_day_checks": n_mid,
            "day_stage_checks": len(day_part) if method in ("a", "b") else None, "minutes": minutes}


def squantile(values, q):
    """小さい順に並べて累積の割合が初めて q 以上になる値（補間しない）"""
    s = np.sort(np.asarray(values))
    idx = -(-int(round(q * 1000)) * len(s) // 1000) - 1
    return s[max(idx, 0)].item()


def summarize(df):
    return {"mean_checks": float(df.checks.mean()), "min_checks": int(df.checks.min()), "max_checks": int(df.checks.max()),
            "mean_day_end_checks": float(df.day_end_checks.mean()), "mean_mid_day_checks": float(df.mid_day_checks.mean()),
            "mean_min": float(df.minutes.mean()), "p50_min": squantile(df.minutes, 0.5),
            "p90_min": squantile(df.minutes, 0.9), "max_min": int(df.minutes.max())}


def r1(x):
    """図の文字：小数第1位に四捨五入（本文と同じ丸め）"""
    from decimal import Decimal, ROUND_HALF_UP
    return str(Decimal(repr(float(x))).quantize(Decimal("0.1"), rounding=ROUND_HALF_UP))


# ---------- 図 ----------
def fig_checks(ex):
    keys = ["a", "b", "c", "d"]
    fig, ax = plt.subplots(figsize=(8.2, 4.4))
    end = [ex[k]["mean_day_end_checks"] for k in keys]
    mid = [ex[k]["mean_mid_day_checks"] for k in keys]
    y = np.arange(4)[::-1]
    ax.barh(y, end, color=BLUE, label="日の終わりの版（15分）")
    ax.barh(y, mid, left=end, color=ORANGE, label="日の途中の版（a・b・参考は25分、c は15分）")
    for yi, e, m in zip(y, end, mid):
        ax.text(e + m + 0.15, yi, f"{e + m:.3f}回", va="center", fontsize=9)
    ax.set_yticks(y)
    ax.set_yticklabels([METHOD_LABEL[k] for k in keys])
    ax.set_xlim(0, 22)
    ax.set_xlabel("確かめる回数の平均（原因400通りの数え上げ）")
    ax.set_title("日の終わりの版で1日に絞ったあと、日の中をどう探すか")
    ax.legend(frameon=False, fontsize=8.5, loc="center right")
    save(fig, f"a{NO}_checks.png", SOURCE)


def fig_minutes(ex):
    keys = ["a", "b", "c", "d"]
    fig, ax = plt.subplots(figsize=(8.2, 4.4))
    y = np.arange(4)[::-1]
    mean = [ex[k]["mean_min"] for k in keys]
    p90 = [ex[k]["p90_min"] for k in keys]
    ax.barh(y + 0.18, mean, 0.36, color=BLUE, label="平均")
    ax.barh(y - 0.18, p90, 0.36, color=LIGHT, label="90%点")
    for yi, m, q in zip(y, mean, p90):
        ax.text(m + 3, yi + 0.18, f"{r1(m)}分", va="center", fontsize=9)
        ax.text(q + 3, yi - 0.18, f"{q}分", va="center", fontsize=9)
    ax.set_yticks(y)
    ax.set_yticklabels([METHOD_LABEL[k] for k in keys])
    ax.set_xlim(0, 600)
    ax.set_xlabel("見つかるまでの時間（分、原因400通りの数え上げ）")
    ax.set_title("見つかるまでの時間：平均と90%点")
    ax.legend(frameon=False, fontsize=9, loc="lower right")
    save(fig, f"a{NO}_minutes.png", SOURCE)


def fig_robust(rob):
    fig, ax = plt.subplots(figsize=(7.8, 4.4))
    for pd_, c in zip([10, 20, 40], [GREEN, BLUE, ORANGE]):
        d = rob[rob.per_day == pd_]
        ax.plot(d.extra_min, d.a_mean_min, marker="o", color=c, label=f"1日{pd_}件 (a) 日の中は1件ずつ")
        ax.plot(d.extra_min, d.b_mean_min, marker="s", ls="--", color=c, label=f"1日{pd_}件 (b) 日の中も半分ずつ")
    c15 = rob.c_mean_min.iloc[0]
    ax.axhline(c15, color=GRAY, lw=1)
    ax.text(20, c15 + 6, f"(c) 全部の版がある {r1(c15)}分", color=GRAY, ha="right", fontsize=9)
    ax.set_xticks([5, 10, 20])
    ax.set_ylim(0, None)
    ax.set_xlabel("日の途中の版を作る手間（分、1回あたり）")
    ax.set_ylabel("見つかるまでの時間の平均（分）")
    ax.set_title("1日の件数と、日の途中の版の手間を変える（400件、数え上げ）")
    ax.legend(frameon=False, fontsize=7.5, ncol=2, loc="upper left")
    save(fig, f"a{NO}_robust.png", SOURCE)


def main():
    fc = field_check()
    causes_all = np.arange(1, N_CHANGES + 1)

    rows = []
    for c in causes_all:
        for m in "abcd":
            rows.append({"cause": c, "day": (c - 1) // PER_DAY + 1, "pos_in_day": (c - 1) % PER_DAY + 1,
                         "method": m, **count(c, m)})
    allc = pd.DataFrame(rows)
    allc.to_csv(RES / "per_cause.csv", index=False)
    ex = {m: summarize(allc[allc.method == m]) for m in "abcd"}
    ab = allc[allc.method == "a"]
    ex["day_stage"] = {"mean_checks": float(ab.day_stage_checks.mean()), "min": int(ab.day_stage_checks.min()),
                       "max": int(ab.day_stage_checks.max()), "range_left_changes": PER_DAY}
    ia = allc[allc.method == "a"].reset_index(drop=True)
    ib = allc[allc.method == "b"].reset_index(drop=True)
    in_a = ia.checks - ia.day_stage_checks
    in_b = ib.checks - ib.day_stage_checks
    ex["inner"] = {"a_mean_checks": float(in_a.mean()), "a_max": int(in_a.max()),
                   "b_mean_checks": float(in_b.mean()), "b_min": int(in_b.min()), "b_max": int(in_b.max()),
                   "a_fewer_or_equal_share_pct": float((in_a <= in_b).mean() * 100),
                   "a_fewer_share_pct": float((in_a < in_b).mean() * 100),
                   "a_fewer_positions": sorted(set(ia.pos_in_day[in_a < in_b].tolist())),
                   "a_equal_positions": sorted(set(ia.pos_in_day[in_a == in_b].tolist()))}
    ex["diff"] = {"a_minus_b_checks": ex["a"]["mean_checks"] - ex["b"]["mean_checks"],
                  "a_minus_b_min": ex["a"]["mean_min"] - ex["b"]["mean_min"],
                  "a_over_b_min": ex["a"]["mean_min"] / ex["b"]["mean_min"],
                  "b_minus_c_checks": ex["b"]["mean_checks"] - ex["c"]["mean_checks"],
                  "b_minus_c_min": ex["b"]["mean_min"] - ex["c"]["mean_min"],
                  "b_over_c_min": ex["b"]["mean_min"] / ex["c"]["mean_min"],
                  "a_over_c_min": ex["a"]["mean_min"] / ex["c"]["mean_min"],
                  "d_minus_b_min": ex["d"]["mean_min"] - ex["b"]["mean_min"]}

    # シミュレーション（原因を同じ割合で引く）
    rng = np.random.default_rng(SIM_SEED)
    causes = rng.integers(1, N_CHANGES + 1, size=N_SIM)
    look = allc.set_index(["cause", "method"])
    sim = {}
    simdata = {"search": np.arange(1, N_SIM + 1), "cause": causes}
    for m in "abcd":
        d = look.xs(m, level="method").loc[causes]
        sim[m] = summarize(d.reset_index())
        simdata[f"{m}_checks"] = d.checks.values
        simdata[f"{m}_min"] = d.minutes.values
    pd.DataFrame(simdata).to_csv(DATA / "sim_searches.csv", index=False)

    # 確かめ：1日の件数と、日の途中の版の手間を変える（数え上げ）
    rob = []
    for per_day in [10, 20, 40]:
        for extra in [5, 10, 20]:
            row = {"per_day": per_day, "days": N_CHANGES // per_day, "extra_min": extra}
            for m in "abcd":
                cc = pd.DataFrame([count(c, m, N_CHANGES, per_day, extra) for c in causes_all])
                row[f"{m}_mean_checks"] = float(cc.checks.mean())
                row[f"{m}_mean_min"] = float(cc.minutes.mean())
                row[f"{m}_p90_min"] = squantile(cc.minutes, 0.9)
            row["a_over_b_min"] = row["a_mean_min"] / row["b_mean_min"]
            row["b_over_c_min"] = row["b_mean_min"] / row["c_mean_min"]
            rob.append(row)
    rob = pd.DataFrame(rob)
    rob.to_csv(RES / "robust.csv", index=False)

    pd.DataFrame([{"pos_in_day": j, "inner_a_checks": int(in_a[ia.pos_in_day == j].iloc[0]),
                   "inner_b_checks": int(in_b[ib.pos_in_day == j].iloc[0])} for j in range(1, PER_DAY + 1)]
                 ).to_csv(RES / "inner_by_position.csv", index=False)

    res = {"field_check": fc, "exact_all_400_causes": ex, "sim": sim,
           "robust_range": {"a_over_b_min_min": float(rob.a_over_b_min.min()), "a_over_b_min_max": float(rob.a_over_b_min.max()),
                            "b_over_c_min_min": float(rob.b_over_c_min.min()), "b_over_c_min_max": float(rob.b_over_c_min.max())}}
    (RES / f"a{NO}_main.json").write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")

    fig_checks(ex)
    fig_minutes(ex)
    fig_robust(rob)
    print(json.dumps(res, ensure_ascii=False, indent=1)[1200:])
    pd.set_option("display.width", 250)
    print(rob.round(3).to_string())


if __name__ == "__main__":
    main()
