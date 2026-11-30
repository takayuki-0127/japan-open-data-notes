"""1705 項目を1つ足すと全部の組み合わせは3倍になるが、組をそろえたテストは何件増えるのか？（架空のデータ）

企画76の共通の場（種1701）：架空のプログラムの設定10項目（3通り×8、2通り×2）と基本のテスト20件。
場面5では項目11（3通り）を足す。場面の乱数は種1705（場を作った生成器とは別）。
"""
import json
import time
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from common import (RES, DATA, save, BLUE, ORANGE, GRAY, INK, LIGHT, GREEN, LEVELS, make_field, field_check,
                    write_field_data, build_cover, n_all, n_tuples)

SEED = 1705
SRC = "架空のプログラムの設定（作成者が置いた値。共通の場は乱数 seed 1701、場面は seed 1705）"
REPS = 100


def summarize(c):
    c = np.asarray(c)
    return {"mean": round(float(c.mean()), 2), "min": int(c.min()), "max": int(c.max())}


def run(rng, levels, label):
    rows, curves = [], []
    for r in range(REPS):
        T = build_cover(rng, levels=levels)
        rows.append({"condition": label, "items": len(levels), "rep": r + 1, "tests": len(T),
                     "first_test_new_pairs": len(levels) * (len(levels) - 1) // 2})
        # 何件目までで何組を含んだか（1件ずつ足したときの含む組の数）
        seen = set()
        cum = []
        for t in T:
            for i in range(len(levels)):
                for j in range(i + 1, len(levels)):
                    seen.add((i, int(t[i]), j, int(t[j])))
            cum.append(len(seen))
        curves.append(cum)
    return pd.DataFrame(rows), curves


def main():
    t0 = time.time()
    f = make_field()
    chk = field_check(f)
    write_field_data(f)

    rng = np.random.default_rng(SEED)
    # ① 10項目 100回 → ② 11項目（項目11は3通り）100回
    d10, c10 = run(rng, LEVELS, "10項目")
    L11 = LEVELS + [3]
    d11, c11 = run(rng, L11, "11項目")
    # 確かめ：3通りの項目を足し続ける（12〜16項目）→ 足す項目11を2通りにする
    rob = []
    for k in range(12, 17):
        d, _ = run(rng, LEVELS + [3] * (k - 10), f"{k}項目")
        rob.append(d)
    d11b, _ = run(rng, LEVELS + [2], "11項目（2通り）")
    allc = pd.concat([d10, d11] + rob + [d11b], ignore_index=True)
    allc.drop(columns="first_test_new_pairs").to_csv(RES / "rebuild_counts.csv", index=False)

    rows = []
    for lab, d in allc.groupby("condition", sort=False):
        k = int(d["items"].iloc[0])
        lv = LEVELS + ([2] if "2通り" in lab else [3] * (k - 10))
        np_ = n_tuples(lv, 2)
        per = k * (k - 1) // 2
        rows.append({"condition": lab, "items": k, "all_combinations": n_all(lv), "pairs": np_,
                     "pairs_per_test": per, "count_bound": int(-(-np_ // per)), "lower_bound": 9,
                     **summarize(d.tests)})
    cond = pd.DataFrame(rows)
    cond.to_csv(RES / "conditions.csv", index=False)

    # 1件ずつ足したときの、含む組の割合の平均（10項目・11項目）
    def curve_mean(curves, total):
        n = max(len(c) for c in curves)
        arr = np.array([c + [c[-1]] * (n - len(c)) for c in curves], float) / total
        return arr.mean(0)
    m10, m11 = curve_mean(c10, 352), curve_mean(c11, 436)
    cv = pd.DataFrame({"test_no": np.arange(1, max(len(m10), len(m11)) + 1)})
    cv["share_10items_pct"] = np.round(100 * np.r_[m10, [1.0] * (len(cv) - len(m10))], 2)
    cv["share_11items_pct"] = np.round(100 * np.r_[m11, [1.0] * (len(cv) - len(m11))], 2)
    cv.to_csv(RES / "coverage_curve.csv", index=False)

    # data：11項目で作った1回目のテスト（値は1から）
    ex = build_cover(rng, levels=L11)
    dfx = pd.DataFrame(ex + 1, columns=[f"item{i + 1}" for i in range(11)])
    dfx.insert(0, "test", np.arange(1, len(dfx) + 1))
    dfx.to_csv(DATA / "example_tests_11items.csv", index=False)

    s10, s11 = summarize(d10.tests), summarize(d11.tests)
    r16 = cond[cond.condition == "16項目"].iloc[0]
    out = {
        "field_check": chk,
        "all_combinations": {"10": n_all(LEVELS), "11": n_all(L11), "ratio": n_all(L11) / n_all(LEVELS)},
        "pairs": {"10": 352, "11": n_tuples(L11, 2), "added": n_tuples(L11, 2) - 352,
                  "ratio": round(n_tuples(L11, 2) / 352, 4)},
        "pairs_per_test": {"10": 45, "11": 55},
        "lower_bound": 9, "base_tests_10items": int(len(f["base"])),
        "rebuild": {"10": s10, "11": s11, "mean_diff": round(s11["mean"] - s10["mean"], 2),
                    "ratio": round(s11["mean"] / s10["mean"], 4)},
        "share_first9_pct": {"10": float(cv.share_10items_pct[8]), "11": float(cv.share_11items_pct[8])},
        "robust": cond.to_dict(orient="records"),
        "robust_16": {"all_ratio_vs10": int(r16.all_combinations // n_all(LEVELS)), "mean": float(r16["mean"]),
                      "mean_ratio_vs10": round(float(r16["mean"]) / s10["mean"], 4)},
        "example_tests_11items": int(len(ex)),
        "per_added_item_mean_increase_10to16": round((float(r16["mean"]) - s10["mean"]) / 6, 2),
        "count_table": {lab: {str(k): int(v) for k, v in d.tests.value_counts().sort_index().items()}
                        for lab, d in (("10項目", d10), ("11項目", d11))},
        "item11_2levels": {"pairs_added": n_tuples(LEVELS + [2], 2) - 352,
                           "mean": float(cond[cond.condition == "11項目（2通り）"]["mean"].iloc[0]),
                           "mean_diff_vs10": round(float(cond[cond.condition == "11項目（2通り）"]["mean"].iloc[0]) - s10["mean"], 2)},
    }
    (RES / "a1705_main.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")

    # 図1：項目の数と、全部の組み合わせ（何倍）・テストの件数
    main_c = cond[~cond.condition.str.contains("2通り")]
    fig, axs = plt.subplots(1, 2, figsize=(10, 4))
    axs[0].plot(main_c["items"], main_c.all_combinations / n_all(LEVELS), "o-", color=ORANGE, label="全部の組み合わせ")
    axs[0].plot(main_c["items"], main_c["mean"] / s10["mean"], "o-", color=BLUE, label="組をそろえたテスト（平均）")
    axs[0].set_yscale("log")
    axs[0].set_xlabel("項目の数（11項目目からは3通りを足す）")
    axs[0].set_ylabel("10項目のときの何倍か（対数の目盛り）")
    axs[0].set_title("10項目を1とした増え方")
    axs[0].legend(frameon=False)
    x = np.arange(len(main_c))
    axs[1].bar(x, main_c["mean"], color=[BLUE if k == 11 else GRAY for k in main_c["items"]], width=0.6)
    axs[1].errorbar(x, main_c["mean"], yerr=[main_c["mean"] - main_c["min"], main_c["max"] - main_c["mean"]],
                    fmt="none", ecolor=INK, capsize=3, lw=1)
    for i, m in enumerate(main_c["mean"]):
        axs[1].text(i, main_c["max"].iloc[i] + 0.5, f"{m}", ha="center", fontsize=8.5)
    axs[1].axhline(9, color=ORANGE, ls="--", lw=1)
    axs[1].text(-0.45, 9.4, "下限9件", color=ORANGE, ha="left", fontsize=9, backgroundcolor="white")
    axs[1].set_xticks(x, main_c["items"])
    axs[1].set_ylim(0, main_c["max"].max() * 1.2)
    axs[1].set_xlabel("項目の数")
    axs[1].set_ylabel("テストの件数（100回の平均、線は最小〜最大）")
    axs[1].set_title("組をそろえたテストの件数")
    save(fig, "a1705_growth_items.png", SRC, y=-0.03)

    # 図2：10項目と11項目の件数の分布
    fig, ax = plt.subplots(figsize=(7.2, 4))
    xs = np.arange(min(d10.tests.min(), d11.tests.min()), max(d10.tests.max(), d11.tests.max()) + 1)
    a = d10.tests.value_counts().reindex(xs, fill_value=0)
    b = d11.tests.value_counts().reindex(xs, fill_value=0)
    ax.bar(xs - 0.2, a.values, 0.4, color=GRAY, label=f"10項目（平均{s10['mean']}件）")
    ax.bar(xs + 0.2, b.values, 0.4, color=BLUE, label=f"11項目（平均{s11['mean']}件）")
    ax.set_xticks(xs)
    ax.set_ylim(0, None)
    ax.set_xlabel("2つずつの組をそろえたテストの件数")
    ax.set_ylabel("回数（100回のうち）")
    ax.set_title("項目11（3通り）を足す前と後の件数（各100回）")
    ax.legend(frameon=False)
    save(fig, "a1705_count_10_vs_11.png", SRC, y=-0.03)

    # 図3：1件ずつ足したときの含む組の割合
    fig, ax = plt.subplots(figsize=(7.2, 4))
    ax.plot(cv.test_no, cv.share_10items_pct, "o-", ms=3, color=GRAY, label="10項目（352組）")
    ax.plot(cv.test_no, cv.share_11items_pct, "o-", ms=3, color=BLUE, label="11項目（436組）")
    ax.set_ylim(0, 105)
    ax.set_xlabel("何件目のテストまでか")
    ax.set_ylabel("含んだ組の割合（100回の平均、%）")
    ax.set_title("1件ずつ足したときに含んだ2つずつの組の割合")
    ax.legend(frameon=False, loc="lower right")
    save(fig, "a1705_coverage_curve.png", SRC, y=-0.03)

    print(json.dumps({k: out[k] for k in ("all_combinations", "pairs", "rebuild", "share_first9_pct", "robust_16")}, ensure_ascii=False))
    print(cond.to_string())
    print("sec", round(time.time() - t0, 1))


if __name__ == "__main__":
    main()
