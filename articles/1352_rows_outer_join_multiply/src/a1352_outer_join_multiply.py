"""1352 相手のない行も残すつなぎ方で、相手の表の条件の見込みをそのまま掛けると、件数はどれだけ少なく出るのか？（架空のデータ）

作成者が置いた架空の通販の会員の表（10万人）と注文の表。会員のうち3割（基本）は注文が0件、残りの会員の注文の件数は平均3件（1件以上で、1件多くなるごとに同じ比で減る右に長い乱数）。
注文が「返品」になる割合は2%（基本）で、どの注文にも同じ確率で乱数で決める（会員ごとの違いなし）。
問い合わせ：会員の表に、注文の表を「返品の注文だけ」という条件でつなぐ。返品の注文がない会員も、注文の側を空欄にした1行で残す。
実際の件数＝会員ごとの max(1, 返品の注文の件数) の合計。
見込み①（そのまま掛ける）：条件なしでつないだ件数（会員ごとの max(1, 注文の件数) の合計）×返品の割合。
見込み②（足し戻す）：返品の注文の件数の見込み（注文の件数×返品の割合）＋返品の注文が1件もない会員の見込み（会員ごとの (1−返品の割合)^注文の件数 の合計）。
返品をどの注文にも同じ確率で決めているので、②は作りどおりにほぼ当たる。
確かめ：返品の割合（0.5%・2%・10%・30%・60%）× 注文0件の会員の割合（0・30%・60%）× 注文のある会員の平均の件数（1.5・3・10件）の45通り（各20回）。
返品しやすい会員がいる場合（会員ごとの返品の割合を、平均は同じで散らばる乱数にする）でも、②がどれだけ外れるかを数える。
"""
import json
import time
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from common import RES, DATA, save, BLUE, ORANGE, GRAY, INK, LIGHT, GREEN

SEED = 1352
SRC = "架空の通販の会員と注文（作成者が置いた注文の件数・返品の割合からの乱数、seed 1352）"
L = 100_000
REPS, GRID_REPS = 200, 20


def r(x, d=4):
    return round(float(x), d)


def make(rng, zero, mean_orders, s, spread=None):
    n = np.zeros(L, dtype=np.int64)
    buy = rng.random(L) >= zero
    extra = mean_orders - 1
    # 1件＋右に長い件数（0件から始まり、1件多くなるごとに同じ比で減る乱数。平均 extra）
    n[buy] = rng.geometric(1 / (1 + extra), buy.sum())  # 1件以上で平均 1+extra
    if spread is None:
        p = np.full(L, s)
    else:  # 会員ごとの返品の割合：平均 s、散らばり spread（0〜1の範囲の乱数。平均はそのまま）
        a = s * (1 / spread - 1)
        b = (1 - s) * (1 / spread - 1)
        p = rng.beta(a, b, L)
    ret = rng.binomial(n, p)
    return n, ret, p


def counts(n, ret, s):
    actual = np.maximum(1, ret).sum()
    joined = np.maximum(1, n).sum()
    est1 = joined * s
    est2 = n.sum() * s + ((1 - s) ** n).sum()
    return {"actual_rows": int(actual), "joined_rows_no_cond": int(joined), "orders": int(n.sum()),
            "returns": int(ret.sum()), "members_no_return": int((ret == 0).sum()),
            "est_multiply": r(est1, 1), "est_add_back": r(est2, 1),
            "multiply_div_actual": r(est1 / actual, 4), "add_back_div_actual": r(est2 / actual, 4)}


def agg(rows):
    d = pd.DataFrame(rows)
    out = {k: r(d[k].mean(), 4) for k in d.columns}
    out["multiply_div_actual_min"] = r(d.multiply_div_actual.min(), 4)
    out["multiply_div_actual_max"] = r(d.multiply_div_actual.max(), 4)
    out["add_back_div_actual_min"] = r(d.add_back_div_actual.min(), 4)
    out["add_back_div_actual_max"] = r(d.add_back_div_actual.max(), 4)
    return out


def main():
    t0 = time.time()
    zero, mo, s = 0.3, 3.0, 0.02
    rows = []
    for i in range(REPS):
        n, ret, _ = make(np.random.default_rng([SEED, 1, i]), zero, mo, s)
        rows.append(counts(n, ret, s))
        if i == 0:
            pd.DataFrame({"member_id": np.arange(L), "orders": n, "returns": ret}).to_csv(DATA / "members_rep1.csv", index=False)
            rep1 = rows[0]
    base = agg(rows)
    pd.DataFrame(rows).to_csv(RES / "base_reps.csv", index_label="rep")

    # 返品の割合を変える（基本のほかの値）
    by_s = []
    for j, ss in enumerate([0.005, 0.02, 0.10, 0.30, 0.60]):
        if ss == s:
            rr = rows  # 基本と同じ200回
        else:
            rr = [counts(*make(np.random.default_rng([SEED, 2, j, i]), zero, mo, ss)[:2], ss) for i in range(GRID_REPS)]
        by_s.append({"return_pct": ss * 100, **agg(rr)})
    by_s = pd.DataFrame(by_s)
    by_s.to_csv(RES / "by_return_rate.csv", index=False)

    # 確かめ：45通り
    grid = []
    for j, ss in enumerate([0.005, 0.02, 0.10, 0.30, 0.60]):
        for zi, zz in enumerate([0.0, 0.3, 0.6]):
            for mi, mm in enumerate([1.5, 3.0, 10.0]):
                rr = [counts(*make(np.random.default_rng([SEED, 3, j, zi, mi, i]), zz, mm, ss)[:2], ss) for i in range(GRID_REPS)]
                a = agg(rr)
                grid.append({"return_pct": ss * 100, "zero_order_pct": zz * 100, "mean_orders_buyers": mm,
                             "actual_rows": a["actual_rows"], "est_multiply": a["est_multiply"],
                             "est_add_back": a["est_add_back"],
                             "multiply_div_actual": a["multiply_div_actual"], "add_back_div_actual": a["add_back_div_actual"]})
    grid = pd.DataFrame(grid)
    grid.to_csv(RES / "grid.csv", index=False)

    # 返品しやすい会員がいる場合（基本の置き方で、会員ごとの返品の割合を散らばらせる）
    by_spread = []
    for k, sp in enumerate([None, 0.05, 0.2, 0.5]):
        rr = [counts(*make(np.random.default_rng([SEED, 4, k, i]), zero, mo, s, sp)[:2], s) for i in range(GRID_REPS)]
        by_spread.append({"spread": 0.0 if sp is None else sp, **agg(rr)})
    by_spread = pd.DataFrame(by_spread)
    by_spread.to_csv(RES / "by_member_spread.csv", index=False)

    def rg(x):
        return [r(x.min(), 4), r(x.max(), 4)]

    out = {"base": {"members": L, "zero_order_pct": zero * 100, "mean_orders_buyers": mo, "return_pct": s * 100,
                    "reps": REPS, **base, "actual_div_multiply": r(base["actual_rows"] / base["est_multiply"], 4)},
           "rep1": rep1,
           "by_return_rate": by_s.to_dict("records"),
           "grid_summary": {"n_configs": int(len(grid)),
                            "multiply_div_actual_range": rg(grid.multiply_div_actual),
                            "add_back_div_actual_range": rg(grid.add_back_div_actual),
                            "multiply_by_return_pct": {str(p): rg(grid[grid.return_pct == p].multiply_div_actual) for p in [0.5, 2.0, 10.0, 30.0, 60.0]},
                            "n_multiply_below_half": int((grid.multiply_div_actual < 0.5).sum())},
           "by_member_spread": by_spread.to_dict("records")}
    json.dump(out, open(RES / "a1352_main.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)

    # 図1：基本の実際の件数と2つの見込み
    fig, ax = plt.subplots(figsize=(7.2, 3.8))
    lab = ["実際の件数", "見込み①\nそのまま掛ける", "見込み②\n足し戻す"]
    vals = [base["actual_rows"], base["est_multiply"], base["est_add_back"]]
    ax.bar(range(3), vals, color=[INK, ORANGE, BLUE], width=0.6)
    for xi, v in enumerate(vals):
        ax.text(xi, v + 1500, f"{v:,}", ha="center", fontsize=9)
    ax.set_xticks(range(3), lab)
    ax.set_ylim(0, max(vals) * 1.15)
    ax.set_ylabel("行（200回の平均）")
    ax.set_title(f"そのまま掛けた見込みは、実際の件数の{base['multiply_div_actual']}倍だった")
    save(fig, "a1352_base.png", SRC + "。会員10万人、注文0件の会員3割、返品2%")

    # 図2：返品の割合ごとの、見込み÷実際
    fig, ax = plt.subplots(figsize=(7.2, 3.9))
    x = np.arange(len(by_s))
    ax.plot(x, by_s.multiply_div_actual, marker="o", color=ORANGE, label="見込み①そのまま掛ける")
    ax.plot(x, by_s.add_back_div_actual, marker="s", color=BLUE, label="見込み②足し戻す")
    for xi, v in zip(x, by_s.multiply_div_actual):
        ax.text(xi - 0.08, v + 0.03, f"{v}", fontsize=8, ha="right", va="bottom")
    ax.axhline(1, color=GRAY, lw=0.8, ls="--")
    ax.set_xticks(x, [f"{p:g}%" for p in by_s.return_pct])
    ax.set_ylim(0, 1.15)
    ax.set_xlabel("注文が返品になる割合")
    ax.set_ylabel("見込み÷実際の件数")
    ax.set_title("返品の割合が小さいほど、そのまま掛けた見込みは少なく出た")
    ax.legend(frameon=False, fontsize=9, loc="upper left", bbox_to_anchor=(0.02, 0.84))
    save(fig, "a1352_by_rate.png", SRC + "。注文0件の会員3割、注文のある会員は平均3件。2%は200回、ほかは各20回")

    # 図3：45通り
    fig, ax = plt.subplots(figsize=(7.4, 4.0))
    cols = {0.0: GREEN, 30.0: BLUE, 60.0: ORANGE}
    mk = {1.5: "o", 3.0: "s", 10.0: "^"}
    ps = [0.5, 2.0, 10.0, 30.0, 60.0]
    for zz in [0.0, 30.0, 60.0]:
        for mm in [1.5, 3.0, 10.0]:
            sub = grid[(grid.zero_order_pct == zz) & (grid.mean_orders_buyers == mm)].set_index("return_pct").loc[ps]
            ax.plot(range(len(ps)), sub.multiply_div_actual, marker=mk[mm], color=cols[zz], lw=1, ms=5, alpha=0.85,
                    label=f"0件{zz:g}%・平均{mm:g}件")
    ax.axhline(1, color=GRAY, lw=0.8, ls="--")
    ax.set_yscale("log")
    ax.set_xticks(range(len(ps)), [f"{p:g}%" for p in ps])
    ax.set_xlabel("注文が返品になる割合")
    ax.set_ylabel("見込み①÷実際の件数（対数）")
    ax.set_title("45通りで、そのまま掛けた見込みが実際を上回ることはなかった")
    ax.legend(frameon=False, fontsize=7.5, ncol=3, title="注文0件の会員の割合・注文のある会員の平均の件数",
              title_fontsize=8, loc="lower right")
    save(fig, "a1352_grid.png", SRC + "。45通り、各20回", y=-0.04)
    print("done", round(time.time() - t0, 1), "sec")


if __name__ == "__main__":
    main()
