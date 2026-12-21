"""2620 軽さあたりで選ぶ人と働きで選ぶ人とで、詰めた重さの平均は上限の何%で、余らせた重さはどれだけ違うのか？（持ち物の重さ）

企画152の共通の場（場の種2613、物20種・各1個まで・上限50・10,000組）のまま。
選ぶ人A＝軽さあたり（働き÷重さ）の大きい順、選ぶ人B＝働きの大きい順。どちらも順に入れ、初めて入らない物でやめる。
詰めた重さ÷上限×100 の平均と、余らせた重さ（上限−詰めた重さ）の平均を比べ、最良（重さごとの表）と並べる。
確かめ：飛ばして詰める決め方、関係ごと、上限100、物の組の作り直し（2620×100＋1〜5）。場面の乱数は使わない。
"""
import json
import time
import numpy as np
import matplotlib.pyplot as plt
from common import (make_field, best_set, order_ratio, order_value, greedy, gap_pct, field_check, q_inv, round_half_up,
                    FIELD_EXPECTED, RELS, W_CAP, RES, DATA, save, BLUE, ORANGE, GRAY, INK, LIGHT, GREEN)

NO = 2620
SRC = f"出典：作成者が置いた架空のデータ（記事{NO}）。企画152の共通の場（乱数 seed 2613）"


def rules(F, cap):
    b = best_set(F, cap)
    oR, oV = order_ratio(F), order_value(F)
    return {"A": greedy(F, oR, cap), "B": greedy(F, oV, cap), "A_skip": greedy(F, oR, cap, skip=True),
            "B_skip": greedy(F, oV, cap, skip=True), "best": b}


def summ(R, cap, mask=None):
    out = {}
    for k, r in R.items():
        w = r["weight"] if mask is None else r["weight"][mask]
        val = r["value"] if mask is None else r["value"][mask]
        best = R["best"]["value"] if mask is None else R["best"]["value"][mask]
        left = cap - w
        out[k] = {"fill_pct": float(w.mean() / cap * 100), "left_mean": float(left.mean()),
                  "left_q50": float(q_inv(left, 0.5)), "left_q90": float(q_inv(left, 0.9)), "left_max": float(left.max()),
                  "left_zero_share_pct": float((left < 1e-9).mean() * 100),
                  "value_mean": float(val.mean()), "gap_mean_pct": float(gap_pct(best, val).mean()),
                  "items_mean": float((r["sel"] if mask is None else r["sel"][mask]).sum(1).mean())}
    return out


def main():
    t0 = time.time()
    got = field_check()
    out = {"field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}}
    F = make_field()
    rel = F["rel"]
    R = rules(F, W_CAP)
    S = summ(R, W_CAP)
    lA, lB = W_CAP - R["A"]["weight"], W_CAP - R["B"]["weight"]
    lAs, lBs = W_CAP - R["A_skip"]["weight"], W_CAP - R["B_skip"]["weight"]
    main_ = {"cap": W_CAP, "rules": S,
             "left_diff_B_minus_A": S["B"]["left_mean"] - S["A"]["left_mean"],
             "fill_diff_pt_A_minus_B": S["A"]["fill_pct"] - S["B"]["fill_pct"],
             "share_B_leaves_more_pct": float((lB > lA + 1e-9).mean() * 100),
             "share_same_left_pct": float((np.abs(lB - lA) < 1e-9).mean() * 100),
             "share_A_leaves_more_pct": float((lA > lB + 1e-9).mean() * 100),
             "skip_left_diff_B_minus_A": S["B_skip"]["left_mean"] - S["A_skip"]["left_mean"],
             "skip_share_B_leaves_more_pct": float((lBs > lAs + 1e-9).mean() * 100),
             "skip_share_A_leaves_more_pct": float((lAs > lBs + 1e-9).mean() * 100),
             # 余らせた重さが少ない方が働きも多いか（組ごと）
             "share_less_left_and_more_value_pct": float((((lA < lB - 1e-9) & (R["A"]["value"] > R["B"]["value"])) |
                                                          ((lB < lA - 1e-9) & (R["B"]["value"] > R["A"]["value"]))).mean() * 100),
             "share_diff_left_pct": float((np.abs(lA - lB) > 1e-9).mean() * 100),
             "skip_share_less_left_and_more_value_pct": float((((lAs < lBs - 1e-9) & (R["A_skip"]["value"] > R["B_skip"]["value"])) |
                                                               ((lBs < lAs - 1e-9) & (R["B_skip"]["value"] > R["A_skip"]["value"]))).mean() * 100),
             "skip_share_diff_left_pct": float((np.abs(lAs - lBs) > 1e-9).mean() * 100),
             "share_items1_pct": {k: float((R[k]["sel"].sum(1) == 1).mean() * 100) for k in ("A", "B")},
             "share_left_ge20_pct": {"A": float((lA >= 20).mean() * 100), "B": float((lB >= 20).mean() * 100)}}
    main_["by_rel"] = [{"rel": RELS[k], "n_sets": int((rel == k).sum()), **{kk: {"fill_pct": vv["fill_pct"], "left_mean": vv["left_mean"],
                                                                                  "gap_mean_pct": vv["gap_mean_pct"]}
                                                                             for kk, vv in summ(R, W_CAP, rel == k).items()}}
                       for k in range(3)]
    out["main"] = main_
    print("main", round(time.time() - t0, 1))

    # ---- 確かめ：上限100、物の組の作り直し ----
    R100 = rules(F, 100)
    S100 = summ(R100, 100)
    out["cap100"] = S100
    out["cap100_left_diff_B_minus_A"] = S100["B"]["left_mean"] - S100["A"]["left_mean"]
    reg = []
    for kk in range(1, 6):
        Fk = make_field(seed=NO * 100 + kk)
        Sk = summ(rules(Fk, W_CAP), W_CAP)
        reg.append({"seed": NO * 100 + kk, "A_fill_pct": Sk["A"]["fill_pct"], "B_fill_pct": Sk["B"]["fill_pct"],
                    "best_fill_pct": Sk["best"]["fill_pct"], "A_left": Sk["A"]["left_mean"], "B_left": Sk["B"]["left_mean"],
                    "left_diff_B_minus_A": Sk["B"]["left_mean"] - Sk["A"]["left_mean"],
                    "A_skip_fill_pct": Sk["A_skip"]["fill_pct"], "B_skip_fill_pct": Sk["B_skip"]["fill_pct"]})
    out["robust_refield"] = reg
    print("robust", round(time.time() - t0, 1))

    # ---- 書き出し ----
    with open(RES / f"a{NO}_main.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)

    def wcsv(path, rows):
        with open(path, "w", encoding="utf-8") as f:
            ks = list(rows[0].keys()); f.write(",".join(ks) + "\n")
            for x in rows:
                f.write(",".join(f"{x[q]:.6f}" if isinstance(x[q], float) else str(x[q]) for q in ks) + "\n")
    NAMES = {"A": "選ぶ人A（軽さあたりの順・やめる）", "B": "選ぶ人B（働きの順・やめる）",
             "A_skip": "選ぶ人A（軽さあたりの順・飛ばして詰める）", "B_skip": "選ぶ人B（働きの順・飛ばして詰める）", "best": "最良"}
    rows = []
    for cap, SS in ((W_CAP, S), (100, S100)):
        for k in ("A", "B", "A_skip", "B_skip", "best"):
            rows.append({"cap": cap, "rule": NAMES[k], **SS[k]})
    wcsv(RES / "by_rule.csv", rows)
    rows = []
    for r in main_["by_rel"]:
        for k in ("A", "B", "A_skip", "B_skip", "best"):
            rows.append({"rel": r["rel"], "n_sets": r["n_sets"], "rule": NAMES[k], **r[k]})
    wcsv(RES / "by_rel.csv", rows)
    wcsv(RES / "refield.csv", reg)
    edges = np.arange(0, 51, 1)
    hA, hB = np.histogram(lA, bins=edges)[0], np.histogram(lB, bins=edges)[0]
    hb = np.histogram(W_CAP - R["best"]["weight"], bins=edges)[0]
    with open(DATA / "left_hist.csv", "w", encoding="utf-8") as f:
        f.write("left_from,left_to,sets_A,sets_B,sets_best\n")
        for i in range(len(edges) - 1):
            f.write(f"{edges[i]},{edges[i + 1]},{hA[i]},{hB[i]},{hb[i]}\n")

    # ---- 図1：詰めた重さの平均（上限の%） ----
    fig, axes = plt.subplots(1, 2, figsize=(9.5, 4.3), sharey=True)
    for ax, (ka, kb), tt in ((axes[0], ("A", "B"), "初めて入らない物でやめる"), (axes[1], ("A_skip", "B_skip"), "飛ばして詰める")):
        vals = [S[ka]["fill_pct"], S[kb]["fill_pct"], S["best"]["fill_pct"]]
        ax.bar([0, 1, 2], vals, color=[BLUE, ORANGE, GRAY], width=0.6)
        for i, vv in enumerate(vals):
            ax.text(i, vv + 1, f"{round_half_up(vv, 3):.3f}%", ha="center", fontsize=9)
        ax.set_xticks([0, 1, 2]); ax.set_xticklabels(["選ぶ人A\n軽さあたりの順", "選ぶ人B\n働きの順", "最良"], fontsize=9)
        ax.set_ylim(0, 110); ax.set_title(tt, fontsize=11.5)
    axes[0].set_ylabel("詰めた重さの平均（上限50 の何%か）")
    fig.suptitle("詰めた重さの平均（10,000組）：飛ばして詰めると A と B の順が入れかわる", y=1.02)
    save(fig, f"a{NO}_fill_pct.png", SRC + "。最良は2つの図で同じ値")

    # ---- 図2：余らせた重さの分かれ方 ----
    fig, ax = plt.subplots(figsize=(8.5, 4.3))
    cen = edges[:-1]
    ax.step(cen, hA, where="post", color=BLUE, lw=1.8, label=f"選ぶ人A（平均 {round_half_up(S['A']['left_mean'], 3):.3f}）")
    ax.step(cen, hB, where="post", color=ORANGE, lw=1.8, label=f"選ぶ人B（平均 {round_half_up(S['B']['left_mean'], 3):.3f}）")
    ax.set_xlim(0, 31); ax.set_ylim(0, None)
    ax.set_xlabel("余らせた重さ（上限50−詰めた重さ、幅1ごと）"); ax.set_ylabel("組の数（10,000組のうち）")
    ax.legend(frameon=False, fontsize=9)
    ax.set_title("余らせた重さ（初めて入らない物でやめる決め方）")
    save(fig, f"a{NO}_left_hist.png", SRC + "。もとの数は data/left_hist.csv")

    # ---- 図3：関係ごとの余らせた重さ ----
    fig, ax = plt.subplots(figsize=(8.5, 4.3))
    x = np.arange(3); wdt = 0.27
    for j, (k, col, lab) in enumerate((("A", BLUE, "選ぶ人A"), ("B", ORANGE, "選ぶ人B"), ("best", GRAY, "最良"))):
        vals = [r[k]["left_mean"] for r in main_["by_rel"]]
        ax.bar(x + (j - 1) * wdt, vals, wdt, color=col, label=lab)
        for xi, vv in zip(x, vals):
            ax.text(xi + (j - 1) * wdt, vv + 0.2, f"{round_half_up(vv, 2):.2f}", ha="center", fontsize=8)
    ax.set_xticks(x); ax.set_xticklabels([f"{r['rel']}\n（{r['n_sets']:,}組）" for r in main_["by_rel"]])
    ax.set_ylabel("余らせた重さの平均"); ax.set_ylim(0, 21)
    ax.legend(frameon=False, fontsize=9)
    ax.set_title("重さと働きの関係ごとの余らせた重さ（初めて入らない物でやめる）")
    save(fig, f"a{NO}_left_by_rel.png", SRC)
    print("done", round(time.time() - t0, 1))


if __name__ == "__main__":
    main()
