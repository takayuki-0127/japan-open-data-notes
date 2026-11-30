"""1708 2つずつの組をそろえたテストが全部通ったとき、まだ一度も試していない3つずつ・4つずつの値の組はいくつ残るのか（組み合わせテスト）

企画76の共通の場（種1701）：架空のプログラムの設定10項目（3通り×8・2通り×2）と、基本のテスト（2つずつの組を
そろえた20件）。この記事では置いた不具合を使わず、テストが含まない3つずつ・4つずつの値の組の数を数える。
確かめ（場面の乱数 seed 1708、場とは別の生成器）：2つずつの作り方を100回作り直す → でたらめに選ぶ20件を1,000回。
"""
import json
import itertools

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from common import (DATA, RES, BLUE, ORANGE, GRAY, INK, LIGHT, GREEN, save, make_field, field_check, FIELD_EXPECTED,
                    build_cover, Tuples, n_all, decode, LEVELS)

SEED = 1708
REPS = 100
RAND = 1000
SRC = "出典：架空のプログラムの設定（作成者が置いた値。共通の場は乱数 seed 1701、確かめは seed 1708 の別の生成器）"
KIND_NAME = {9: "3通り×3通り", 6: "3通り×2通り", 4: "2通り×2通り",
             27: "3通り×3つ", 18: "3通り×2つ＋2通り", 12: "3通り＋2通り×2つ",
             81: "3通り×4つ", 54: "3通り×3つ＋2通り", 36: "3通り×2つ＋2通り×2つ"}


def r4(x):
    return float(round(float(x), 4))


def stats(a):
    a = np.asarray(a, dtype=float)
    return {"mean": r4(a.mean()), "min": r4(a.min()), "max": r4(a.max())}


def main():
    f = make_field()
    chk = field_check(f)
    assert chk == FIELD_EXPECTED, chk
    base = f["base"]
    TT = {t: Tuples(t) for t in (2, 3, 4)}
    n_items = len(LEVELS)

    # 基本のテストで、含む組・含まない組（式どおりの上限もならべる）
    main_rows, kind_rows = [], []
    hits = {}
    for t, T in TT.items():
        cd = T.codes(base)
        cnt = np.bincount(cd.ravel(), minlength=T.size)
        hits[t] = cnt
        per_test = len(T.combos)
        slots = len(base) * per_test
        cov = int((cnt > 0).sum())
        main_rows.append({"t": t, "total": T.size, "per_test": per_test, "slots_20": slots,
                          "covered": cov, "untested": T.size - cov,
                          "untested_pct": r4(100 * (T.size - cov) / T.size),
                          "untested_lower_bound": max(T.size - slots, 0),
                          "untested_lower_bound_pct": r4(100 * max(T.size - slots, 0) / T.size),
                          "max_testable_pct_20": r4(100 * min(slots, T.size) / T.size),
                          "repeat_slots": slots - cov,
                          "tested_once": int((cnt == 1).sum()),
                          "tested_once_pct_of_covered": r4(100 * (cnt == 1).sum() / cov),
                          "tested_ge2": int((cnt >= 2).sum())})
        for k in sorted(set(T.kind), reverse=True):
            m = T.kind == k
            kind_rows.append({"t": t, "kind": KIND_NAME[k], "values_per_items": int(k),
                              "item_sets": int(m.sum() // k), "total": int(m.sum()),
                              "untested": int(((cnt == 0) & m).sum()),
                              "untested_pct": r4(100 * ((cnt == 0) & m).sum() / m.sum()),
                              "untested_lb_20": int(m.sum() // k) * max(int(k) - len(base), 0),
                              "untested_lb_20_pct": r4(100 * int(m.sum() // k) * max(int(k) - len(base), 0) / m.sum())})
    kdf = pd.DataFrame(kind_rows)
    for r in main_rows:   # 項目の組ごとの上限（20件で項目の組1つが含める値の組は20まで）を足した下限
        lb = int(kdf[kdf.t == r["t"]].untested_lb_20.sum())
        r["untested_lb_itemsets"] = lb
        r["untested_lb_itemsets_pct"] = r4(100 * lb / r["total"])
        best = max(lb, r["untested_lower_bound"])
        r["max_testable_20_count"] = r["total"] - best
        r["max_testable_20_pct"] = r4(100 * (r["total"] - best) / r["total"])
        r["untested_over_lb"] = r4(r["untested"] / best) if best else None
    mdf = pd.DataFrame(main_rows)
    mdf.to_csv(RES / "untested_base.csv", index=False)
    kdf.to_csv(RES / "untested_by_kind.csv", index=False)

    # 項目の組ごとに、含まない値の組の数（3つずつ）→ data
    T3 = TT[3]
    rows = []
    for ci, c in enumerate(T3.combos):
        sz = int(np.prod([LEVELS[i] for i in c]))
        seg = hits[3][T3.off[ci]:T3.off[ci] + sz]
        rows.append({"items": "-".join(str(i + 1) for i in c), "value_sets": sz,
                     "untested": int((seg == 0).sum())})
    pd.DataFrame(rows).to_csv(DATA / "untested_triples_by_items.csv", index=False)
    item3 = pd.DataFrame(rows)
    pd.DataFrame(base + 1, columns=[f"item{i + 1}" for i in range(n_items)]).rename_axis("test").rename(
        index=lambda x: x + 1).to_csv(DATA / "base_tests.csv")

    # 確かめ：作り直した2つずつのテスト100回 → でたらめに選ぶ20件 1,000回
    rng = np.random.default_rng(SEED)
    reb = []
    for r in range(REPS):
        tests = build_cover(rng)
        reb.append({"rep": r + 1, "tests": len(tests),
                    **{f"untested_t{t}": int(TT[t].size - TT[t].covered(tests).sum()) for t in (2, 3, 4)}})
    rdf = pd.DataFrame(reb)
    rdf.to_csv(RES / "rebuild_100.csv", index=False)
    rnd = []
    for r in range(RAND):
        tests = decode(rng.choice(n_all(), len(base), replace=False))
        rnd.append({"rep": r + 1, **{f"untested_t{t}": int(TT[t].size - TT[t].covered(tests).sum()) for t in (2, 3, 4)}})
    ndf = pd.DataFrame(rnd)
    ndf.to_csv(RES / "random20_1000.csv", index=False)

    # 件数でそろえた見方：作り直した100回を件数ごとに
    by_n = rdf.groupby("tests").agg(reps=("rep", "size"), untested_t3=("untested_t3", "mean"),
                                    untested_t4=("untested_t4", "mean")).reset_index()
    by_n["untested_t3_pct"] = (100 * by_n.untested_t3 / TT[3].size).round(4)
    by_n["untested_t4_pct"] = (100 * by_n.untested_t4 / TT[4].size).round(4)
    by_n["untested_t3"] = by_n.untested_t3.round(4); by_n["untested_t4"] = by_n.untested_t4.round(4)

    def pct_stats(s, t):
        return {"count": stats(s), "pct": stats(100 * np.asarray(s) / TT[t].size)}

    res = {
        "field_check": chk, "field_expected_match": True,
        "base": {str(r["t"]): r for r in main_rows},
        "by_kind": kind_rows,
        "triples_by_item_set": {"item_sets": len(item3), "with_0_untested": int((item3.untested == 0).sum()),
                                "max_untested": int(item3.untested.max()),
                                "max_untested_items": item3.loc[item3.untested.idxmax(), "items"],
                                "max_untested_of": int(item3.loc[item3.untested.idxmax(), "value_sets"])},
        "rebuild": {"reps": REPS, "tests": stats(rdf.tests),
                    "untested_t2_all_zero": bool((rdf.untested_t2 == 0).all()),
                    "t3": pct_stats(rdf.untested_t3, 3), "t4": pct_stats(rdf.untested_t4, 4),
                    "by_tests": by_n.to_dict(orient="records")},
        "random20": {"reps": RAND, "t2": pct_stats(ndf.untested_t2, 2), "t3": pct_stats(ndf.untested_t3, 3),
                     "t4": pct_stats(ndf.untested_t4, 4),
                     "share_all_pairs_covered_pct": r4(100 * (ndf.untested_t2 == 0).mean())},
    }
    with open(RES / "a1708_main.json", "w", encoding="utf-8") as fp:
        json.dump(res, fp, ensure_ascii=False, indent=1)
    print(mdf.to_string()); print(kdf.to_string()); print(json.dumps(res["rebuild"]["t3"]), json.dumps(res["rebuild"]["t4"]))
    print(json.dumps(res["random20"], ensure_ascii=False)); print(res["triples_by_item_set"])
    figs(mdf, kdf, rdf, ndf, TT)


def figs(mdf, kdf, rdf, ndf, TT):
    # 図1：含む組と含まない組
    fig, ax = plt.subplots(figsize=(7.2, 4.2))
    x = np.arange(3)
    cov = 100 * mdf.covered / mdf.total
    unt = 100 * mdf.untested / mdf.total
    ax.bar(x, cov, color=BLUE, width=0.55, label="試した組")
    ax.bar(x, unt, bottom=cov, color=ORANGE, width=0.55, label="一度も試していない組")
    for xi, r in zip(x, mdf.itertuples()):
        ax.text(xi, 100 * r.covered / r.total / 2, f"{r.covered:,}組", ha="center", va="center", color="white", fontsize=9)
        if r.untested:
            ax.text(xi, 100 * r.covered / r.total + 100 * r.untested / r.total * 0.3,
                    f"{r.untested:,}組\n（{r.untested_pct:.2f}%）", ha="center", va="center", color="white", fontsize=9)
        lb = 100 - max(r.untested_lower_bound_pct, r.untested_lb_itemsets_pct)
        if lb < 100:
            ax.plot([xi - 0.33, xi + 0.33], [lb, lb], color=INK, lw=1.5, ls="--")
            ax.text(xi + 0.35, lb, f"20件で試せる上限\n{lb:.2f}%", fontsize=7.5, va="center", color=INK)
    ax.set_xticks(x); ax.set_xticklabels([f"{t}つずつ\n全部{n:,}組" for t, n in zip(mdf.t, mdf.total)])
    ax.set_ylim(0, 100); ax.set_xlim(-0.5, 2.95)
    ax.set_ylabel("全部の組のうちの割合（%）")
    ax.set_title("2つずつをそろえた20件が試した組・試していない組")
    ax.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=2, fontsize=9)
    save(fig, "a1708_untested_share.png", SRC, y=-0.1)

    # 図2：項目の通り数の組み合わせごとの、試していない割合
    fig, ax = plt.subplots(figsize=(7.2, 4.2))
    d = kdf[kdf.t >= 3].reset_index(drop=True)
    cols = [BLUE if t == 3 else ORANGE for t in d.t]
    y = np.arange(len(d))[::-1]
    ax.barh(y, d.untested_pct, color=cols, height=0.6)
    for yi, r in zip(y, d.itertuples()):
        ax.text(r.untested_pct + 1, yi, f"{r.untested_pct:.2f}%（{r.untested:,}/{r.total:,}組）", va="center", fontsize=8.5)
    ax.set_yticks(y); ax.set_yticklabels([f"{r.t}つずつ：{r.kind}" for r in d.itertuples()], fontsize=9)
    ax.set_xlim(0, 100); ax.set_xlabel("一度も試していない組の割合（%）")
    ax.set_title("項目の通り数の組み合わせごとの、試していない割合")
    save(fig, "a1708_untested_by_kind.png", SRC)

    # 図3：作り直した100回とでたらめに選ぶ20件1,000回の、試していない3つずつの組
    fig, axs = plt.subplots(1, 2, figsize=(8.6, 3.8))
    for ax, t in zip(axs, (3, 4)):
        a = 100 * rdf[f"untested_t{t}"] / TT[t].size
        b = 100 * ndf[f"untested_t{t}"] / TT[t].size
        lo, hi = min(a.min(), b.min()), max(a.max(), b.max())
        bins = np.linspace(np.floor(lo), np.ceil(hi), 26)
        ax.hist(b, bins=bins, color=LIGHT, weights=np.full(len(b), 100 / len(b)), label="でたらめに選ぶ20件（1,000回）")
        ax.hist(a, bins=bins, color=BLUE, alpha=0.8, weights=np.full(len(a), 100 / len(a)), label=f"2つずつをそろえた作り直し（{rdf.tests.min()}〜{rdf.tests.max()}件、100回）")
        ax.set_xlabel(f"試していない{t}つずつの組の割合（%）")
        ax.set_title(f"{t}つずつ（全部{TT[t].size:,}組）", fontsize=11)
    axs[0].set_ylabel("回数の割合（%）")
    axs[0].legend(frameon=False, fontsize=8, loc="upper center", bbox_to_anchor=(1.1, -0.2), ncol=2)
    fig.suptitle("作り直したとき・でたらめに選んだときの、試していない組の割合", fontsize=13, y=1.04)
    save(fig, "a1708_rebuild_random.png", SRC, y=-0.12)


if __name__ == "__main__":
    main()
