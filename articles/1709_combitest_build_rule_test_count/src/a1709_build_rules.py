"""1709 作り方（候補の数、1項目ずつ決める作り方とその項目の並べ順）で、組をそろえるテストの件数はどれだけ違うのか（組み合わせテスト）

企画76の共通の場（種1701）：架空のプログラムの設定10項目（3通り×8・2通り×2）、2つずつの値の組352組、
基本のテスト（候補50件の作り方で作った20件）。
場面の乱数（seed 1709、場とは別の生成器）で、この順に引く：
  ① 候補の数 1・10・50・200 の作り方を100回ずつ（候補1 → 10 → 50 → 200）
  ② 1項目ずつ決める作り方の、でたらめな項目の順100通り（rng.permutation(10) を100回）
②の「1→10」「10→1」は乱数を使わない。
"""
import json

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from common import (DATA, RES, BLUE, ORANGE, GRAY, INK, LIGHT, GREEN, save, make_field, field_check, FIELD_EXPECTED,
                    build_cover, Tuples, LEVELS)

SEED = 1709
REPS = 100
CANDS = (1, 10, 50, 200)
SRC = "出典：架空のプログラムの設定（作成者が置いた値。共通の場は乱数 seed 1701、作り直しは seed 1709 の別の生成器）"
T2 = Tuples(2)
K = len(LEVELS)
PAIR_IDX = {c: n for n, c in enumerate(T2.combos)}


def r4(x):
    return float(round(float(x), 4))


def pcode(i, a, j, b):
    if i > j:
        i, a, j, b = j, b, i, a
    n = PAIR_IDX[(i, j)]
    return int(T2.off[n] + a * LEVELS[j] + b)


def build_item_by_item(order):
    """1項目ずつ決める作り方：まだ含まない組のうち辞書順（項目の番号、値の順）でいちばん先の組の2つの値で始め、
    残りの項目を order の順に、すでに決めた値との新しい組がいちばん多くなる値にする（同じなら小さい値）"""
    unc = np.ones(T2.size, bool)
    # 組の番号 → (i, a, j, b)
    dec = []
    for (i, j) in T2.combos:
        for a in range(LEVELS[i]):
            for b in range(LEVELS[j]):
                dec.append((i, a, j, b))
    tests = []
    while unc.any():
        c = int(np.argmax(unc))              # 辞書順でいちばん先の、まだ含まない組
        i, a, j, b = dec[c]
        row = [-1] * K
        row[i], row[j] = a, b
        done = [i, j]
        for k in order:
            if k in done:
                continue
            best, bv = -1, 0
            for v in range(LEVELS[k]):
                s = sum(unc[pcode(d, row[d], k, v)] for d in done)
                if s > best:
                    best, bv = s, v
            row[k] = bv
            done.append(k)
        row = np.array(row, dtype=np.int64)
        unc[T2.codes(row).ravel()] = False
        tests.append(row)
    return np.array(tests)


def curve(tests):
    cov = np.zeros(T2.size, bool)
    out = []
    for t in tests:
        cov[T2.codes(t).ravel()] = True
        out.append(int(cov.sum()))
    return out


def main():
    f = make_field()
    chk = field_check(f)
    assert chk == FIELD_EXPECTED, chk
    base = f["base"]
    rng = np.random.default_rng(SEED)

    rows, firsts = [], {}
    for nc in CANDS:
        for r in range(REPS):
            tests = build_cover(rng, n_cand=nc)
            if r == 0:
                firsts[nc] = tests
            rows.append({"cand": nc, "rep": r + 1, "tests": len(tests)})
    cdf = pd.DataFrame(rows)
    cdf.to_csv(RES / "cand_rebuild.csv", index=False)

    fixed = {"1→10": list(range(K)), "10→1": list(range(K))[::-1]}
    item_rows = []
    fixed_tests = {}
    for name, order in fixed.items():
        t = build_item_by_item(order)
        fixed_tests[name] = t
        item_rows.append({"order_kind": name, "order": "-".join(str(k + 1) for k in order), "tests": len(t)})
    for r in range(REPS):
        order = [int(x) for x in rng.permutation(K)]
        t = build_item_by_item(order)
        item_rows.append({"order_kind": "でたらめ", "order": "-".join(str(k + 1) for k in order), "tests": len(t)})
    idf = pd.DataFrame(item_rows)
    idf.to_csv(RES / "item_by_item_orders.csv", index=False)
    pd.DataFrame(fixed_tests["1→10"] + 1, columns=[f"item{i + 1}" for i in range(K)]).rename_axis("test").rename(
        index=lambda x: x + 1).to_csv(DATA / "tests_item_by_item_1to10.csv")

    def st(a):
        a = np.asarray(a)
        return {"mean": r4(a.mean()), "min": int(a.min()), "max": int(a.max()), "median": r4(np.median(a)),
                "sd": r4(a.std(ddof=1)) if len(a) > 1 else None,
                "dist": {str(int(k)): int(v) for k, v in zip(*np.unique(a, return_counts=True))}}

    rnd = idf[idf.order_kind == "でたらめ"].tests
    res = {
        "field_check": chk, "field_expected_match": True,
        "lower_bound": 9, "base_tests": int(len(base)),
        "cand": {str(nc): st(cdf[cdf.cand == nc].tests) for nc in CANDS},
        "cand_over_lower_bound": {str(nc): r4(cdf[cdf.cand == nc].tests.mean() / 9) for nc in CANDS},
        "cand_mean_drop": {"1_to_10": r4(cdf[cdf.cand == 1].tests.mean() - cdf[cdf.cand == 10].tests.mean()),
                           "10_to_50": r4(cdf[cdf.cand == 10].tests.mean() - cdf[cdf.cand == 50].tests.mean()),
                           "50_to_200": r4(cdf[cdf.cand == 50].tests.mean() - cdf[cdf.cand == 200].tests.mean())},
        "cand_mean_1_over_200": r4(cdf[cdf.cand == 1].tests.mean() / cdf[cdf.cand == 200].tests.mean()),
        "item_by_item": {"1→10": int(idf.tests[0]), "10→1": int(idf.tests[1]), "random100": st(rnd),
                         "random_unique_orders": int(idf[idf.order_kind == "でたらめ"].order.nunique()),
                         "random_le_1to10_pct": r4(100 * (rnd <= idf.tests[0]).mean()),
                         "random_le_base_pct": r4(100 * (rnd <= len(base)).mean()),
                         "random_gt_1to10_count": int((rnd > idf.tests[0]).sum()),
                         "random_min_orders": idf[(idf.order_kind == "でたらめ") & (idf.tests == rnd.min())].order.tolist(),
                         "random_max_orders": idf[(idf.order_kind == "でたらめ") & (idf.tests == rnd.max())].order.tolist()},
        "all_min": int(min(cdf.tests.min(), idf.tests.min())),
        "all_max": int(max(cdf.tests.max(), idf.tests.max())),
    }
    # どの作り方も、最後の数件で少しずつしか組が増えない（件数を増やしながら含む組）
    cv = {f"候補{nc}件（1回目）": curve(firsts[nc]) for nc in (1, 200)}
    cv["1項目ずつ（1→10）"] = curve(fixed_tests["1→10"])
    cv["基本のテスト（候補50件）"] = curve(base)
    crow = [{"method": k, "n": n + 1, "pairs_covered": v} for k, vs in cv.items() for n, v in enumerate(vs)]
    pd.DataFrame(crow).to_csv(RES / "curve_pairs.csv", index=False)
    res["curve"] = {k: {"tests": len(v), "at9": v[8], "at9_pct": r4(100 * v[8] / 352),
                        "n_for_90pct": int(np.argmax(np.array(v) >= 0.9 * 352)) + 1,
                        "last_quarter_new_pairs": int(v[-1] - v[-1 - len(v) // 4]),
                        "tests_after_90pct": len(v) - (int(np.argmax(np.array(v) >= 0.9 * 352)) + 1)} for k, v in cv.items()}
    with open(RES / "a1709_main.json", "w", encoding="utf-8") as fp:
        json.dump(res, fp, ensure_ascii=False, indent=1)
    print(json.dumps({k: res[k] for k in ("cand", "item_by_item", "curve", "cand_mean_1_over_200")}, ensure_ascii=False, indent=1))
    figs(cdf, idf, cv, res)


def figs(cdf, idf, cv, res):
    # 図1：候補の数ごとの件数（100回）と1項目ずつの作り方
    fig, ax = plt.subplots(figsize=(7.2, 4.2))
    labels, means, lo, hi, cols = [], [], [], [], []
    for nc in CANDS:
        d = cdf[cdf.cand == nc].tests
        labels.append(f"候補\n{nc}件"); means.append(d.mean()); lo.append(d.mean() - d.min()); hi.append(d.max() - d.mean())
        cols.append(BLUE)
    rnd = idf[idf.order_kind == "でたらめ"].tests
    for name in ("1→10", "10→1"):
        v = int(idf[idf.order_kind == name].tests.iloc[0])
        labels.append(f"1項目ずつ\n{name}"); means.append(v); lo.append(0); hi.append(0); cols.append(ORANGE)
    labels.append("1項目ずつ\nでたらめな順"); means.append(rnd.mean()); lo.append(rnd.mean() - rnd.min())
    hi.append(rnd.max() - rnd.mean()); cols.append(ORANGE)
    x = np.arange(len(labels))
    ax.bar(x, means, color=cols, width=0.62)
    ax.errorbar(x, means, yerr=[lo, hi], fmt="none", ecolor=INK, capsize=4, lw=1)
    for xi, m, h in zip(x, means, hi):
        ax.text(xi, m + h + 0.6, f"{m:.2f}" if m != int(m) else f"{int(m)}", ha="center", fontsize=9)
    ax.axhline(9, color=GRAY, ls=":", lw=1, label="下限（9件）")
    ax.legend(loc="upper right", fontsize=8, frameon=False)
    ax.set_xticks(x); ax.set_xticklabels(labels, fontsize=8.5)
    ax.set_ylim(0, max(np.array(means) + np.array(hi)) * 1.15)
    ax.set_ylabel("2つずつの組352組をそろえた件数")
    ax.set_title("作り方ごとのテストの件数（線は100回・100通りの最小〜最大）", fontsize=12)
    save(fig, "a1709_counts_by_rule.png", SRC)

    # 図2：1項目ずつ決める作り方の、項目の順100通りの件数
    fig, ax = plt.subplots(figsize=(7.2, 4.0))
    vals = np.arange(rnd.min(), rnd.max() + 1)
    cnt = [int((rnd == v).sum()) for v in vals]
    ax.bar(vals, cnt, color=ORANGE, width=0.7)
    for v, c in zip(vals, cnt):
        ax.text(v, c + 0.6, str(c), ha="center", fontsize=8.5)
    for name, col, dy in (("1→10", INK, 1.12), ("10→1", BLUE, 1.12)):
        v = int(idf[idf.order_kind == name].tests.iloc[0])
        h = cnt[int(v - vals[0])] if vals[0] <= v <= vals[-1] else 0
        ax.vlines(v, h + 3, max(cnt) * dy + 1.5, color=col, ls="--", lw=1.2)
        ax.text(v, max(cnt) * dy + 2.5, f"{name}：{v}件", ha="center", color=col, fontsize=9, va="bottom")
    ax.set_xticks(vals)
    ax.set_xlabel("そろえるのに要った件数"); ax.set_ylabel("100通りのうちの数")
    ax.set_ylim(0, max(cnt) * 1.3)
    ax.set_title("1項目ずつ決める作り方：項目の順をでたらめに100通り")
    save(fig, "a1709_item_order_hist.png", SRC)

    # 図3：件数を増やしながら含む2つずつの組
    fig, ax = plt.subplots(figsize=(7.2, 4.2))
    styles = {"候補1件（1回目）": (GRAY, "-"), "候補200件（1回目）": (BLUE, "-"),
              "1項目ずつ（1→10）": (ORANGE, "-"), "基本のテスト（候補50件）": (GREEN, "--")}
    for k, v in cv.items():
        col, ls = styles[k]
        ax.plot(np.arange(1, len(v) + 1), 100 * np.array(v) / 352, color=col, ls=ls, lw=2, label=f"{k}：{len(v)}件")
    ax.axhline(90, color=GRAY, ls=":", lw=1)
    ax.set_ylim(0, 105); ax.set_xlim(0, max(len(v) for v in cv.values()) + 1)
    ax.set_xlabel("テストの件数（作った順に足す）"); ax.set_ylabel("含む2つずつの組（352組のうち、%）")
    ax.set_title("件数を増やしながら含む2つずつの組の割合")
    ax.legend(frameon=False, loc="lower right", fontsize=9)
    save(fig, "a1709_pair_curve.png", SRC)


if __name__ == "__main__":
    main()
