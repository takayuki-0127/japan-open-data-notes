"""1666 まとめて戻す変更が多いほど組み立てに時間がかかるとき、半分ずつの探し方はいつも1件ずつより速いのか、
原因が新しい方の何件以内なら1件ずつのほうが早く終わるのか？

企画73の共通の場（変更の履歴400件）を作り、確かめの値と照らしてから数える。
場面で足したもの：版 v を確かめるときの組み立て＝5分＋（400−v）×a 分（a＝0.1 を基本、0.5・1.0 にも変える）。試験は10分。
"""
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from common import save, RES, FIG, DATA, BLUE, ORANGE, GRAY, INK, GREEN

NO = 1666
FIELD_SEED = 1665
SIM_SEED = NO
N = 400
BUILD_BASE, TEST = 5.0, 10.0
A_MAIN = [0.0, 0.1, 0.5, 1.0]
A_GRID = [0.0, 0.02, 0.05, 0.1, 0.2, 0.3, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0]
N_SIM = 10_000
SOURCE = "出典：架空の変更の履歴（企画73の共通の場。組み立ての時間＝5分＋戻す変更の数×a分は作成者がこの場面で足したもの、seed 1666）"


def build_field():
    rng = np.random.default_rng(FIELD_SEED)
    cost = rng.integers(1, 31, size=20)
    lines = np.clip(np.rint(np.exp(rng.normal(np.log(20), 1.0, size=400))), 1, 2000)
    return cost, lines


def halving_versions(cause, n=N):
    lo, hi, vs = 0, n, []
    while hi - lo > 1:
        m = (lo + hi) // 2
        vs.append(m)
        if m >= cause:
            hi = m
        else:
            lo = m
    assert hi == cause
    return vs


def linear_versions(cause, n=N):
    vs = []
    for v in range(n - 1, 0, -1):
        vs.append(v)
        if v < cause:
            return vs
    return vs


def check_time(v, a, test=TEST, n=N):
    return BUILD_BASE + (n - v) * a + test


def quantile(values, q):
    s = np.sort(np.asarray(values))
    idx = int(np.ceil(q * len(s))) - 1
    return s[max(idx, 0)].item()


def per_cause_table(a, test=TEST):
    rows = []
    for c in range(1, N + 1):
        bv, lv = halving_versions(c), linear_versions(c)
        rows.append({"cause": c, "from_newest": N + 1 - c,
                     "halving_checks": len(bv), "linear_checks": len(lv),
                     "halving_minutes": float(sum(check_time(v, a, test) for v in bv)),
                     "linear_minutes": float(sum(check_time(v, a, test) for v in lv))})
    return pd.DataFrame(rows)


def summarize(df, a, test=TEST):
    lin_faster = df["linear_minutes"] < df["halving_minutes"]
    tie = df["linear_minutes"] == df["halving_minutes"]
    # 新しい方から何件目まで「どれも1件ずつが速い」か
    d_sorted = df.sort_values("from_newest")
    k_contig = 0
    for f in d_sorted.itertuples():
        if f.linear_minutes < f.halving_minutes:
            k_contig = f.from_newest
        else:
            break
    k_outer = int(df.loc[lin_faster, "from_newest"].max()) if lin_faster.any() else 0
    return {
        "a": a, "test_minutes": test,
        "halving_minutes_mean": float(df["halving_minutes"].mean()),
        "linear_minutes_mean": float(df["linear_minutes"].mean()),
        "halving_minutes_min": float(df["halving_minutes"].min()), "halving_minutes_max": float(df["halving_minutes"].max()),
        "halving_minutes_q10": quantile(df["halving_minutes"], 0.1),
        "halving_minutes_q50": quantile(df["halving_minutes"], 0.5),
        "halving_minutes_q90": quantile(df["halving_minutes"], 0.9),
        "linear_minutes_q50": quantile(df["linear_minutes"], 0.5),
        "linear_faster_count": int(lin_faster.sum()), "tie_count": int(tie.sum()),
        "linear_faster_share": float(lin_faster.mean()),
        "linear_faster_contiguous_from_newest": int(k_contig),
        "linear_faster_outermost_from_newest": k_outer,
        "halving_first_check_minutes": float(check_time(N // 2, a, test)),
        "halving_over_linear_mean": float(df["halving_minutes"].mean() / df["linear_minutes"].mean()),
    }


def main():
    cost, lines = build_field()
    base = per_cause_table(0.0)
    field_check = {
        "cost": cost.tolist(), "cost_sum": int(cost.sum()),
        "cost_matches": cost.tolist() == [7, 2, 1, 14, 15, 9, 17, 20, 14, 25, 17, 28, 12, 6, 22, 3, 6, 12, 26, 29],
        "lines_min": float(lines.min()), "lines_max": float(lines.max()),
        "lines_median": float(np.median(lines)), "lines_sum": float(lines.sum()),
        "halving_mean_400": float(base["halving_checks"].mean()),
        "linear_mean_400": float(base["linear_checks"].mean()),
    }
    field_check["matches_expected"] = bool(
        field_check["cost_matches"] and field_check["cost_sum"] == 285
        and abs(field_check["halving_mean_400"] - 8.72) < 1e-9 and abs(field_check["linear_mean_400"] - 200.4975) < 1e-9
        and field_check["lines_sum"] == 14411 and field_check["lines_max"] == 281)

    tables = {a: per_cause_table(a) for a in A_GRID}
    for a in A_MAIN:
        tables[a].to_csv(DATA / f"per_cause_a{a:g}.csv", index=False)
    grid = pd.DataFrame([summarize(tables[a], a) for a in A_GRID])
    grid.to_csv(RES / "by_build_slope.csv", index=False)

    # 確かめ：試験の時間を変える（a=0.1）
    test_rows = []
    for test in (5.0, 10.0, 30.0, 60.0):
        for a in (0.1, 0.5, 1.0):
            test_rows.append(summarize(per_cause_table(a, test), a, test))
    by_test = pd.DataFrame(test_rows)
    by_test.to_csv(RES / "by_test_minutes.csv", index=False)

    # 10,000回の乱数（原因を同じ割合で選ぶ）
    rng = np.random.default_rng(SIM_SEED)
    causes = rng.integers(1, N + 1, size=N_SIM)
    sim = {}
    sim_rows = {"run": np.arange(1, N_SIM + 1), "cause": causes}
    for a in A_MAIN:
        t = tables[a].set_index("cause")
        b = t.loc[causes, "halving_minutes"].to_numpy()
        l = t.loc[causes, "linear_minutes"].to_numpy()
        sim[f"{a:g}"] = {"runs": N_SIM, "halving_minutes_mean": float(b.mean()), "linear_minutes_mean": float(l.mean()),
                         "linear_faster_share": float((l < b).mean()),
                         "halving_minutes_q10": quantile(b, 0.1), "halving_minutes_q50": quantile(b, 0.5),
                         "halving_minutes_q90": quantile(b, 0.9)}
        sim_rows[f"halving_minutes_a{a:g}"] = b
        sim_rows[f"linear_minutes_a{a:g}"] = l
    pd.DataFrame(sim_rows).to_csv(DATA / "sim_causes.csv", index=False)

    main_summary = {f"{a:g}": summarize(tables[a], a) for a in A_MAIN}
    # 原因の位置ごとの半分ずつの時間（a=0.1）：古い方・新しい方
    t01 = tables[0.1]
    halves = {
        "halving_minutes_mean_cause_1_200": float(t01.loc[t01.cause <= 200, "halving_minutes"].mean()),
        "halving_minutes_mean_cause_201_400": float(t01.loc[t01.cause > 200, "halving_minutes"].mean()),
    }
    for a in A_MAIN:
        t = tables[a]
        halves[f"a{a:g}_halving_minutes_cause_1"] = float(t.loc[t.cause == 1, "halving_minutes"].iloc[0])
        halves[f"a{a:g}_halving_minutes_cause_400"] = float(t.loc[t.cause == 400, "halving_minutes"].iloc[0])
    out = {"no": NO, "field_check": field_check, "exact": main_summary, "sim": sim, "halving_by_position": halves}
    with open(RES / "a1666_main.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)

    # ---------- 図 ----------
    # 図1：原因の位置ごとの時間（新しい方の60件、a=0・0.1・0.5・1.0）
    fig, axes = plt.subplots(1, 4, figsize=(13, 4.2), sharey=False)
    for ax, a in zip(axes, A_MAIN):
        t = tables[a].sort_values("from_newest")
        t = t[t.from_newest <= 60]
        ax.plot(t["from_newest"], t["linear_minutes"], color=ORANGE, lw=1.8, label="1件ずつ")
        ax.plot(t["from_newest"], t["halving_minutes"], color=BLUE, lw=1.4, label="半分ずつ")
        k = main_summary[f"{a:g}"]["linear_faster_contiguous_from_newest"]
        ax.axvline(k + 0.5, color=GRAY, lw=1, ls="--")
        ax.text(k + 1.5, ax.get_ylim()[1] * 0.06, f"{k}件目まで\n1件ずつが速い", fontsize=8.5, color=INK)
        ax.set_ylim(0, None)
        ax.set_xlim(0, 60)
        ax.set_title(f"a＝{a:g}分" + ("（共通の場）" if a == 0 else "（基本）" if a == 0.1 else ""), fontsize=11)
        ax.set_xlabel("原因は新しい方から何件目か")
    axes[0].set_ylabel("見つかるまでの時間（分）")
    axes[0].legend(frameon=False, loc="upper left")
    fig.suptitle("組み立て＝5分＋戻す変更の数×a分、試験10分のときの時間（式どおり、新しい方の60件）", fontsize=12)
    fig.tight_layout()
    save(fig, "a1666_recent_window.png", SOURCE)

    # 図2：a ごとの「1件ずつが速い」件数（新しい方から続く範囲）
    fig, ax = plt.subplots(figsize=(8, 4.2))
    xs = np.arange(len(A_GRID))
    vals = grid["linear_faster_contiguous_from_newest"].to_numpy()
    bars = ax.bar(xs, vals, color=ORANGE, width=0.6)
    for b, v in zip(bars, vals):
        ax.text(b.get_x() + b.get_width() / 2, v, f"{v}件", ha="center", va="bottom", fontsize=9)
    ax.set_xticks(xs)
    ax.set_xticklabels([f"{a:g}" for a in A_GRID])
    ax.set_ylim(0, vals.max() * 1.18)
    ax.set_xlabel("戻す変更1件あたりの組み立ての延び a（分）")
    ax.set_ylabel("新しい方から何件目まで1件ずつが速いか")
    ax.set_title("原因が新しい方のこの件数以内なら、1件ずつのほうが早く終わる（式どおり）")
    save(fig, "a1666_window_by_slope.png", SOURCE)

    # 図3：平均の時間（原因は同じ割合）
    fig, ax = plt.subplots(figsize=(8, 4.2))
    w = 0.38
    xs = np.arange(len(A_MAIN))
    bm = [main_summary[f"{a:g}"]["halving_minutes_mean"] for a in A_MAIN]
    lm = [main_summary[f"{a:g}"]["linear_minutes_mean"] for a in A_MAIN]
    b1 = ax.bar(xs - w / 2, bm, w, color=BLUE, label="半分ずつ")
    b2 = ax.bar(xs + w / 2, lm, w, color=ORANGE, label="1件ずつ（新しい方から）")
    for bars, vals in [(b1, bm), (b2, lm)]:
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, v, f"{v:,.1f}", ha="center", va="bottom", fontsize=8.5)
    ax.set_xticks(xs)
    ax.set_xticklabels([f"a＝{a:g}分" for a in A_MAIN])
    ax.set_ylabel("見つかるまでの時間の平均（分）")
    ax.set_ylim(0, max(lm) * 1.15)
    ax.legend(frameon=False, loc="upper left")
    ax.set_title("原因が400件のどこにも同じ割合であるときの平均（式どおり）")
    save(fig, "a1666_mean_time.png", SOURCE)


if __name__ == "__main__":
    main()
