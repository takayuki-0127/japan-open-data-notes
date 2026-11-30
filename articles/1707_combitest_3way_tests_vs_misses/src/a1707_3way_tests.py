"""1707 3つずつの組までそろえると、件数はどれだけ増え、3項目の不具合の見逃しはどれだけ減るのか（組み合わせテスト）

企画76の共通の場（種1701）：架空のプログラムの設定10項目（3通り×8・2通り×2）、置いた不具合（1つの値10件・
2項目20件・3項目5件）、基本のテスト（2つずつの組をそろえた20件）。
場面の乱数（seed 1707、場とは別の生成器）で、3つずつの組をそろえる作り方（2つずつと同じ決まりで、数える組を
3つずつにしたもの）を100回、くらべる2つずつの作り方を100回作る。確かめに候補の数を10・200にして同じく100回ずつ。
"""
import json
import time

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from common import (DATA, RES, BLUE, ORANGE, GRAY, INK, LIGHT, save, make_field, field_check, FIELD_EXPECTED,
                    build_cover, Tuples, found, fault_text, n_tuples, LEVELS)

SEED = 1707
REPS = 100
SRC = "出典：架空のプログラムの設定と不具合（作成者が置いた値。共通の場は乱数 seed 1701、作り直しは seed 1707 の別の生成器）"


def r4(x):
    return float(round(float(x), 4))


def stats(a):
    a = np.asarray(a)
    return {"mean": r4(a.mean()), "min": int(a.min()), "max": int(a.max()), "median": r4(np.median(a))}


def main():
    t0 = time.time()
    f = make_field()
    chk = field_check(f)
    assert chk == FIELD_EXPECTED, chk
    base = f["base"]
    T2, T3, T4 = Tuples(2), Tuples(3), Tuples(4)
    allf = [((i, v),) for i, v in f["singles"]] + list(f["pairs"]) + list(f["triples"])
    triples = f["triples"]

    def summary(tests):
        return {"tests": int(len(tests)),
                "pairs_covered": int(T2.covered(tests).sum()),
                "triples_covered": int(T3.covered(tests).sum()),
                "quads_covered": int(T4.covered(tests).sum()),
                "triple_faults_found": int(sum(found(tests, x) for x in triples)),
                "all_faults_found": int(sum(found(tests, x) for x in allf))}

    rng = np.random.default_rng(SEED)
    rows = []
    first3 = None
    for t in (3, 2):                          # 既定の候補50件：3つずつ100回 → 2つずつ100回（この順で引く）
        for r in range(REPS):
            tests = build_cover(rng, t=t)
            if t == 3 and r == 0:
                first3 = tests
            rows.append({"cand": 50, "t": t, "rep": r + 1, **summary(tests)})
    for nc in (10, 200):                      # 確かめ：候補10件・200件（3つずつ100回 → 2つずつ100回）
        for t in (3, 2):
            for r in range(REPS):
                rows.append({"cand": nc, "t": t, "rep": r + 1, **summary(build_cover(rng, t=t, n_cand=nc))})
    df = pd.DataFrame(rows)
    df.to_csv(RES / "rebuild_counts.csv", index=False)

    # 場の基本のテストと、3つずつの1回目（この記事の「3つずつのテスト」）
    b = summary(base)
    s3 = summary(first3)
    # 件数を増やしながら、含む3つずつの組と見つかる3項目の不具合
    curve = []
    for name, tests in (("2つずつ（基本のテスト）", base), ("3つずつ（1回目）", first3)):
        cov = np.zeros(T3.size, bool)
        for k in range(len(tests)):
            cov[T3.codes(tests[k:k + 1]).ravel()] = True
            curve.append({"tests_kind": name, "n": k + 1, "triples_covered": int(cov.sum()),
                          "triple_faults_found": int(sum(found(tests[:k + 1], x) for x in triples)),
                          "pairs_covered": int(T2.covered(tests[:k + 1]).sum())})
    cdf = pd.DataFrame(curve)
    cdf.to_csv(RES / "curve_by_tests.csv", index=False)
    c3 = cdf[cdf.tests_kind == "3つずつ（1回目）"].reset_index(drop=True)
    first_all5 = int(c3.n[c3.triple_faults_found == 5].min())
    first_all_pairs = int(c3.n[c3.pairs_covered == 352].min())
    at20 = c3[c3.n == 20].iloc[0]

    def block(nc, t):
        d = df[(df.cand == nc) & (df.t == t)]
        miss = 5 - d.triple_faults_found
        return {"tests": stats(d.tests), "triples_covered_pct_mean": r4(100 * d.triples_covered.mean() / 2616),
                "quads_covered_pct_mean": r4(100 * d.quads_covered.mean() / 12726),
                "triple_missed_mean": r4(miss.mean()), "triple_missed_max": int(miss.max()),
                "share_missed_ge1_pct": r4(100 * (miss >= 1).mean()),
                "missed_dist": {str(k): int((miss == k).sum()) for k in range(6)},
                "all_pairs_always": bool((d.pairs_covered == 352).all()),
                "all_triples_always": bool((d.triples_covered == 2616).all()) if t == 3 else None}

    reb = {f"cand{nc}_t{t}": block(nc, t) for nc in (50, 10, 200) for t in (3, 2)}
    ratio = {f"cand{nc}": r4(reb[f"cand{nc}_t3"]["tests"]["mean"] / reb[f"cand{nc}_t2"]["tests"]["mean"])
             for nc in (50, 10, 200)}
    lb2, lb3 = 3 * 3, 3 * 3 * 3
    res = {
        "field_check": chk, "field_expected_match": True,
        "lower_bound": {"pairs": lb2, "triples": lb3, "expr_pairs": "3×3", "expr_triples": "3×3×3",
                        "pairs_per_test": 45, "triples_per_test": 120, "quads_per_test": 210,
                        "triples_over_per_test": r4(2616 / 120)},
        "base_2way": {**b, "triples_covered_pct": r4(100 * b["triples_covered"] / 2616),
                      "quads_covered_pct": r4(100 * b["quads_covered"] / 12726),
                      "missed_triple_faults": [fault_text(x) for x in triples if not found(base, x)]},
        "first_3way": {**s3, "over_base": r4(s3["tests"] / b["tests"]),
                       "over_lower_bound": r4(s3["tests"] / lb3),
                       "quads_covered_pct": r4(100 * s3["quads_covered"] / 12726),
                       "first_n_all_5_found": first_all5, "first_n_all_pairs": first_all_pairs,
                       "at20_triples_covered": int(at20.triples_covered),
                       "at20_triples_covered_pct": r4(100 * at20.triples_covered / 2616),
                       "at20_triple_faults_found": int(at20.triple_faults_found),
                       "at20_pairs_covered": int(at20.pairs_covered),
                       "at20_more_triples_than_base": int(at20.triples_covered - b["triples_covered"]),
                       "at50_triples_covered_pct": r4(100 * c3[c3.n == 50].triples_covered.iloc[0] / 2616),
                       "last20_new_triples": int(c3.triples_covered.iloc[-1] - c3.triples_covered.iloc[-21])},
        "rebuild": reb, "ratio_t3_over_t2_mean": ratio,
        "extra_tests_mean": {f"cand{nc}": r4(reb[f"cand{nc}_t3"]["tests"]["mean"] - reb[f"cand{nc}_t2"]["tests"]["mean"])
                             for nc in (50, 10, 200)},
        "over_lower_bound_mean": {"t2": r4(reb["cand50_t2"]["tests"]["mean"] / lb2),
                                  "t3": r4(reb["cand50_t3"]["tests"]["mean"] / lb3)},
        "miss_prob_one_triple_t2_pct": {f"cand{nc}": r4(100 - reb[f"cand{nc}_t2"]["triples_covered_pct_mean"])
                                        for nc in (50, 10, 200)},
        "extra_tests_per_missed_fault_avoided": r4(
            (reb["cand50_t3"]["tests"]["mean"] - reb["cand50_t2"]["tests"]["mean"]) / reb["cand50_t2"]["triple_missed_mean"]),
    }
    # data：3つずつの1回目のテスト（値は1から）
    pd.DataFrame(first3 + 1, columns=[f"item{i + 1}" for i in range(len(LEVELS))]).rename_axis("test").rename(
        index=lambda x: x + 1).to_csv(DATA / "tests_3way_first.csv")
    pd.DataFrame(base + 1, columns=[f"item{i + 1}" for i in range(len(LEVELS))]).rename_axis("test").rename(
        index=lambda x: x + 1).to_csv(DATA / "base_tests_2way.csv")
    fr = []
    for x in triples:
        fr.append({"fault": fault_text(x), "found_by_base_2way": int(found(base, x)),
                   "found_by_3way_first": int(found(first3, x)),
                   "first_n_in_3way": int(c3.n[[found(first3[:k], x) for k in c3.n]].min())})
    pd.DataFrame(fr).to_csv(DATA / "triple_faults.csv", index=False)
    res["triple_faults"] = fr

    figs(df, cdf, res)
    with open(RES / "a1707_main.json", "w", encoding="utf-8") as fp:
        json.dump(res, fp, ensure_ascii=False, indent=1)
    print(json.dumps({k: res[k] for k in ("base_2way", "first_3way", "ratio_t3_over_t2_mean")}, ensure_ascii=False, indent=1))
    print("sec", round(time.time() - t0, 1))


def figs(df, cdf, res):
    # 図1：件数（100回の平均と最小〜最大）
    fig, ax = plt.subplots(figsize=(7.2, 4.2))
    labels, means, lo, hi, cols = [], [], [], [], []
    for nc in (10, 50, 200):
        for t, col in ((2, BLUE), (3, ORANGE)):
            d = df[(df.cand == nc) & (df.t == t)].tests
            labels.append(f"{'2つずつ' if t == 2 else '3つずつ'}\n候補{nc}件")
            means.append(d.mean()); lo.append(d.mean() - d.min()); hi.append(d.max() - d.mean()); cols.append(col)
    x = np.arange(len(labels))
    ax.bar(x, means, color=cols, width=0.62)
    ax.errorbar(x, means, yerr=[lo, hi], fmt="none", ecolor=INK, capsize=4, lw=1)
    for xi, m, h in zip(x, means, hi):
        ax.text(xi, m + h + 1.5, f"{m:.2f}", ha="center", fontsize=9)
    ax.axhline(9, color=GRAY, ls=":", lw=1, label="2つずつの下限（9件）")
    ax.axhline(27, color=GRAY, ls="--", lw=1, label="3つずつの下限（27件）")
    ax.legend(loc="upper center", fontsize=8, frameon=False)
    ax.set_xticks(x); ax.set_xticklabels(labels, fontsize=9)
    ax.set_ylim(0, max(df.tests.max(), 1) * 1.12)
    ax.set_ylabel("テストの件数")
    ax.set_title("そろえる組を3つずつにした件数（100回の平均、線は最小〜最大）")
    save(fig, "a1707_test_counts.png", SRC)

    # 図2：件数を増やしながら含む3つずつの組
    fig, ax = plt.subplots(figsize=(7.2, 4.2))
    for name, col in (("2つずつ（基本のテスト）", BLUE), ("3つずつ（1回目）", ORANGE)):
        d = cdf[cdf.tests_kind == name]
        ax.plot(d.n, 100 * d.triples_covered / 2616, color=col, lw=2, label=f"{name}・{len(d)}件")
    ax.axvline(20, color=GRAY, ls=":", lw=1)
    a = res["first_3way"]
    ax.text(22, 30, f"20件の時点：2つずつ {res['base_2way']['triples_covered_pct']:.2f}%、"
                   f"3つずつ {a['at20_triples_covered_pct']:.2f}%", fontsize=8.5, color=INK)
    ax.set_ylim(0, 105); ax.set_xlim(0, len(cdf[cdf.tests_kind == '3つずつ（1回目）']) + 2)
    ax.set_xlabel("テストの件数（作った順に足す）"); ax.set_ylabel("含む3つずつの組（2,616組のうち、%）")
    ax.set_title("件数を増やしながら含む3つずつの組の割合")
    ax.legend(frameon=False, loc="lower right", fontsize=9)
    save(fig, "a1707_triple_coverage_curve.png", SRC)

    # 図3：3項目の不具合5件のうち見逃した件数（100回ずつ）
    fig, ax = plt.subplots(figsize=(7.2, 4.0))
    ks = np.arange(6)
    w = 0.38
    for off, t, col in ((-w / 2, 2, BLUE), (w / 2, 3, ORANGE)):
        d = 5 - df[(df.cand == 50) & (df.t == t)].triple_faults_found
        cnt = np.bincount(d, minlength=6)[:6]
        ax.bar(ks + off, cnt, width=w, color=col,
               label=f"{'2つずつ' if t == 2 else '3つずつ'}（平均{df[(df.cand == 50) & (df.t == t)].tests.mean():.2f}件）")
        for k, c in zip(ks, cnt):
            ax.text(k + off, c + 1.5, str(int(c)), ha="center", fontsize=8.5)
    ax.set_xticks(ks); ax.set_xticklabels([f"{k}件" for k in ks])
    ax.set_xlabel("置いた3項目の不具合5件のうち見逃した件数"); ax.set_ylabel("100回のうちの回数")
    ax.set_ylim(0, 112)
    ax.set_title("作り直した100回ごとの見逃し（候補50件）")
    ax.legend(frameon=False, fontsize=9)
    save(fig, "a1707_missed_dist.png", SRC)


if __name__ == "__main__":
    main()
