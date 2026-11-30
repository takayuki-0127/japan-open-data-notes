"""1706 値の数の多い項目が1つあると、テストの件数はなぜ「その値の数×2番目に多い値の数」より少なくならず、
作ったテストはその下限にどこまで近づくのか？（架空のデータ）

企画76の共通の場（種1701）：架空のプログラムの設定10項目（3通り×8、2通り×2）と基本のテスト20件。
場面6では項目1の通り数を 3・4・6・8・10 に変える（ほかは場のまま）。場面の乱数は種1706（場を作った生成器とは別）。
"""
import json
import time
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from common import (RES, DATA, save, BLUE, ORANGE, GRAY, INK, LIGHT, GREEN, LEVELS, make_field, field_check,
                    write_field_data, build_cover, n_all, n_tuples)

SEED = 1706
SRC = "架空のプログラムの設定（作成者が置いた値。共通の場は乱数 seed 1701、場面は seed 1706）"
REPS = 100


def bound(levels):
    s = sorted(levels, reverse=True)
    return s[0] * s[1]


def construct(rng, L1, tries=5000):
    """確かめ：下限ちょうどの件数で全部の組を含む並べ方を探す。項目1の値ごとに3件の塊を作り、塊の中で
    項目2は1・2・3、項目3〜8 は1・2・3 をでたらめに並べかえ、項目9・10 は1と2が両方入るように置く。
    全部の2つずつの組を含むまで、塊をでたらめに作り直す（tries 回まで）。見つかれば (何回目か, テスト) を返す"""
    lv = [L1] + LEVELS[1:]
    for a in range(tries):
        blocks = []
        for v in range(L1):
            blk = np.zeros((3, 10), dtype=np.int64)
            blk[:, 0] = v
            blk[:, 1] = [0, 1, 2]
            for k in range(2, 8):
                blk[:, k] = rng.permutation(3)
            for k in (8, 9):
                blk[:, k] = rng.permutation([0, 1, int(rng.integers(0, 2))])
            blocks.append(blk)
        T = np.vstack(blocks)
        if all(len(set(zip(T[:, i], T[:, j]))) == lv[i] * lv[j] for i in range(10) for j in range(i + 1, 10)):
            return a + 1, T
    return None, None


def run(rng, levels, label):
    rows, first = [], None
    for r in range(REPS):
        T = build_cover(rng, levels=levels)
        # 項目1と項目2の値の組ごとの件数：どの組も1件以上、1件のテストは1組だけを含む
        cnt = np.zeros((levels[0], levels[1]), int)
        np.add.at(cnt, (T[:, 0], T[:, 1]), 1)
        rows.append({"condition": label, "item1_levels": levels[0], "item2_levels": levels[1], "rep": r + 1,
                     "tests": len(T), "item12_min_count": int(cnt.min()), "item12_extra_tests": int(len(T) - cnt.size)})
        if first is None:
            first = (T, cnt)
    return pd.DataFrame(rows), first


def main():
    t0 = time.time()
    f = make_field()
    chk = field_check(f)
    write_field_data(f)

    rng = np.random.default_rng(SEED)
    runs, firsts = [], {}
    # 項目1の通り数 3・4・6・8・10 の順に100回ずつ
    for L1 in (3, 4, 6, 8, 10):
        lv = [L1] + LEVELS[1:]
        d, fst = run(rng, lv, f"項目1が{L1}通り")
        runs.append(d)
        firsts[L1] = fst
    # 確かめ：項目1を10通りにしたまま、項目2を4・6通りに変える
    for L2 in (4, 6):
        lv = [10, L2] + LEVELS[2:]
        d, _ = run(rng, lv, f"項目1が10通り・項目2が{L2}通り")
        runs.append(d)
    # 確かめ：下限ちょうどの件数で全部の組を含む並べ方を探す（項目1が4・6・8・10通り、各5,000回まで）
    cons = []
    for L1 in (4, 6, 8, 10):
        a, T = construct(rng, L1)
        ok = T is not None and len(T) == 3 * L1
        cons.append({"item1_levels": L1, "lower_bound": 3 * L1, "found": bool(ok), "try_no": a if ok else None,
                     "tests": int(len(T)) if ok else None,
                     "pairs_covered": (sum(len(set(zip(T[:, i], T[:, j])))
                                           for i in range(10) for j in range(i + 1, 10)) if ok else None)})
        if ok and L1 == 10:
            dfc = pd.DataFrame(T + 1, columns=[f"item{i + 1}" for i in range(10)])
            dfc.insert(0, "test", np.arange(1, len(dfc) + 1))
            dfc.to_csv(DATA / "bound_tests_item1_10levels_30.csv", index=False)
    pd.DataFrame(cons).astype({"try_no": "Int64", "tests": "Int64", "pairs_covered": "Int64"}).to_csv(RES / "bound_construct.csv", index=False)
    allc = pd.concat(runs, ignore_index=True)
    allc.to_csv(RES / "rebuild_counts.csv", index=False)

    rows = []
    for lab, d in allc.groupby("condition", sort=False):
        L1, L2 = int(d.item1_levels.iloc[0]), int(d.item2_levels.iloc[0])
        lv = [L1, L2] + LEVELS[2:]
        npair = n_tuples(lv, 2)
        b = bound(lv)
        rows.append({"condition": lab, "item1_levels": L1, "item2_levels": L2, "all_combinations": n_all(lv),
                     "pairs": npair, "count_bound": int(-(-npair // 45)), "lower_bound": b,
                     "mean": round(float(d.tests.mean()), 2), "min": int(d.tests.min()), "max": int(d.tests.max()),
                     "mean_over_bound": round(float(d.tests.mean()) / b, 4),
                     "mean_extra": round(float(d.tests.mean()) - b, 2),
                     "hit_bound_pct": round(100 * float((d.tests == b).mean()), 2),
                     "below_bound_reps": int((d.tests < b).sum()),
                     "item12_extra_tests_mean": round(float(d.item12_extra_tests.mean()), 2)})
    cond = pd.DataFrame(rows)
    cond.to_csv(RES / "conditions.csv", index=False)

    # data：項目1が10通りの1回目のテスト（値は1から）
    T10, cnt10 = firsts[10]
    dfx = pd.DataFrame(T10 + 1, columns=[f"item{i + 1}" for i in range(10)])
    dfx.insert(0, "test", np.arange(1, len(dfx) + 1))
    dfx.to_csv(DATA / "example_tests_item1_10levels.csv", index=False)
    pd.DataFrame(cnt10, index=[f"項目1={v + 1}" for v in range(10)],
                 columns=[f"項目2={v + 1}" for v in range(3)]).to_csv(RES / "item12_counts_item1_10levels_rep1.csv")

    main_c = cond[cond.item2_levels == 3]
    out = {
        "field_check": chk,
        "why": "項目1と項目2の値の組は L1×L2 組あり、1件のテストはそのうちちょうど1組しか含まないので、全部を含むには L1×L2 件以上要る（式どおり）",
        "conditions": cond.to_dict(orient="records"),
        "L3": main_c.iloc[0].to_dict(), "L10": main_c.iloc[-1].to_dict(),
        "item1_10_rep1": {"tests": int(len(T10)), "item12_min": int(cnt10.min()), "item12_max": int(cnt10.max()),
                          "item12_cells_2plus": int((cnt10 >= 2).sum()),
                          "tests_over_bound": int(len(T10) - cnt10.size)},
        "below_bound_total": int(cond.below_bound_reps.sum()),
        "bound_construct": cons,
        # 9件で全部の組を含むなら、3通りの項目どうしのどの組も9件にちょうど1回ずつ入る。そう並べられる3通りの項目の数は
        # (9−1)÷(3−1)＝4 までなので、3通りの項目が8つある場では9件にならない（式どおり）
        "nine_tests_max_3level_items": (9 - 1) // (3 - 1), "three_level_items_in_field": 8,
    }
    (RES / "a1706_main.json").write_text(json.dumps(out, ensure_ascii=False, indent=1, default=float), encoding="utf-8")

    # 図1：項目1の通り数ごとの件数と下限
    fig, ax = plt.subplots(figsize=(7.6, 4.2))
    x = np.arange(len(main_c))
    ax.bar(x - 0.2, main_c.lower_bound, 0.4, color=ORANGE, label="下限（いちばん多い通り数×2番目に多い通り数）")
    ax.bar(x + 0.2, main_c["mean"], 0.4, color=BLUE, label="作ったテスト（100回の平均、線は最小〜最大）")
    ax.errorbar(x + 0.2, main_c["mean"], yerr=[main_c["mean"] - main_c["min"], main_c["max"] - main_c["mean"]],
                fmt="none", ecolor=INK, capsize=3, lw=1)
    for i in range(len(main_c)):
        ax.text(i - 0.2, main_c.lower_bound.iloc[i] + 0.6, f"{main_c.lower_bound.iloc[i]}", ha="center", fontsize=9)
        ax.text(i + 0.2, main_c["max"].iloc[i] + 0.6, f"{main_c['mean'].iloc[i]}", ha="center", fontsize=9)
    ax.set_xticks(x, [f"{v}通り" for v in main_c.item1_levels])
    ax.set_ylim(0, main_c["max"].max() * 1.25)
    ax.set_xlabel("項目1の通り数（ほかの項目は3通り×7、2通り×2のまま）")
    ax.set_ylabel("テストの件数")
    ax.set_title("項目1の通り数を増やしたときの下限と作ったテストの件数")
    ax.legend(frameon=False, loc="upper left", fontsize=9)
    save(fig, "a1706_bound_vs_tests.png", SRC, y=-0.03)

    # 図2：作ったテストの件数÷下限
    fig, ax = plt.subplots(figsize=(7.6, 4))
    labs = [f"項目1が{a}通り" + ("" if b == 3 else f"\n項目2が{b}通り") for a, b in zip(cond.item1_levels, cond.item2_levels)]
    ax.bar(np.arange(len(cond)), cond.mean_over_bound, color=[BLUE if b == 3 else GRAY for b in cond.item2_levels], width=0.6)
    for i, v in enumerate(cond.mean_over_bound):
        ax.text(i, v + 0.03, f"{v:.4f}倍", ha="center", fontsize=8.5)
    ax.axhline(1, color=ORANGE, ls="--", lw=1)
    ax.set_xticks(np.arange(len(cond)), labs, fontsize=8.5)
    ax.set_ylim(0, cond.mean_over_bound.max() * 1.2)
    ax.set_ylabel("作ったテストの件数（平均）÷下限")
    ax.set_title("作ったテストは下限の何倍か（1倍の点線が下限）")
    save(fig, "a1706_ratio_to_bound.png", SRC, y=-0.03)

    # 図3：項目1が10通りの1回目で、項目1と項目2の値の組ごとのテストの件数
    fig, ax = plt.subplots(figsize=(5.2, 6))
    im = ax.imshow(cnt10, cmap="Blues", vmin=0, vmax=cnt10.max() + 1, aspect="auto")
    for (i, j), v in np.ndenumerate(cnt10):
        ax.text(j, i, f"{v}件", ha="center", va="center", color=INK, fontsize=10)
    ax.set_xticks(range(3), [f"項目2={v + 1}" for v in range(3)])
    ax.set_yticks(range(10), [f"項目1={v + 1}" for v in range(10)])
    ax.spines[:].set_visible(False)
    ax.set_title(f"項目1が10通りの1回目（{len(T10)}件）\n項目1と項目2の値の組ごとの件数", fontsize=12)
    save(fig, "a1706_item12_cells.png", SRC, y=-0.01)

    print(cond.to_string())
    print(cons); print(out["item1_10_rep1"], out["below_bound_total"])
    print("sec", round(time.time() - t0, 1))


if __name__ == "__main__":
    main()
