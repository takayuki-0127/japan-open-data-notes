"""1443 客が選んだ返品の理由で数えた「不良」の割合は、倉庫で品を確かめた結果とどれだけ違うのか？（架空のデータ）

架空の通販の40商品・1年分の返品。返品ごとの本当の理由（不良・大きさが合わない・思っていたのと違う・いらなくなった）を
作成者が置き、客が返品の手続きで選ぶ理由は「本当の理由→選ぶ理由」の表（作成者が置く）から乱数で引く。
倉庫は戻った品を全部確かめ、不良を見つける確率と、不良でない品を不良とする確率を置く。
"""
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from common import RES, DATA, save, BLUE, ORANGE, GRAY, INK, LIGHT, GREEN

SEED = 1443
SRC = "出典：架空の通販の返品（作成者が置いた本当の理由・客の理由の選び方・倉庫の確かめからの乱数、seed 1443）"
N_PROD = 40
TRUE_NAMES = ["不良", "大きさが合わない", "思っていたのと違う", "いらなくなった"]
CHOSEN = ["不良・傷", "大きさが合わない", "思っていたのと違う", "いらなくなった", "その他"]
WH_SENS = {"visible": 0.95, "subtle": 0.85}   # 倉庫が本当の不良を見つける確率
WH_FP = 0.01                                    # 倉庫が不良でない品を不良とする確率


def choice_table(over=1.0, subtle_def=0.45):
    """本当の理由（行）→客が選ぶ理由（列）の確率。行は 不良（はっきり）・不良（分かりにくい）・大きさ・思っていたのと違う・いらなくなった"""
    t = np.array([
        [0.90, 0.00, 0.06, 0.00, 0.04],   # 不良（はっきり分かる：割れ・欠け）
        [0.45, 0.05, 0.35, 0.00, 0.15],   # 不良（分かりにくい：ほつれ・色むら・小さな傷）
        [0.03, 0.85, 0.07, 0.00, 0.05],   # 大きさが合わない
        [0.12, 0.08, 0.70, 0.03, 0.07],   # 思っていたのと違う
        [0.10, 0.05, 0.15, 0.60, 0.10],   # いらなくなった
    ])
    t = t.copy()
    # 分かりにくい不良で「不良・傷」を選ぶ確率を subtle_def にし、残りを元の比で配る
    rest = t[1, 1:] / t[1, 1:].sum()
    t[1] = np.r_[subtle_def, (1 - subtle_def) * rest]
    # 不良でない返品が「不良・傷」を選ぶ確率を over 倍にし、本当の理由の列から引く
    for i, diag in [(2, 1), (3, 2), (4, 3)]:
        add = t[i, 0] * (over - 1)
        t[i, 0] += add
        t[i, diag] -= add
    assert (t >= -1e-12).all() and np.allclose(t.sum(1), 1)
    return t


def make_products(rng, subtle_share=0.5):
    n_ret = np.round(np.exp(rng.uniform(np.log(150), np.log(800), N_PROD))).astype(int)
    d = rng.uniform(0.03, 0.25, N_PROD)                       # 返品のうち本当に不良の割合
    other = rng.dirichlet([3, 3, 2], N_PROD) * (1 - d)[:, None]  # 大きさ・思っていたのと違う・いらなくなった
    subtle = rng.random(N_PROD) < subtle_share
    return pd.DataFrame({"product": [f"商品{i+1:02d}" for i in range(N_PROD)], "n_returns": n_ret,
                         "true_defect": d, "true_size": other[:, 0], "true_image": other[:, 1],
                         "true_unneeded": other[:, 2], "subtle": subtle})


def simulate(rng, prods, table):
    """返品1件ずつ：本当の理由・客の選んだ理由・倉庫の判定"""
    rows = []
    for p in prods.itertuples():
        n = p.n_returns
        probs = [p.true_defect, p.true_size, p.true_image, p.true_unneeded]
        tr = rng.choice(4, size=n, p=np.array(probs) / sum(probs))
        row_idx = np.where(tr == 0, 1 if p.subtle else 0, tr + 1)
        cum = table[row_idx].cumsum(1)
        ch = (rng.random(n)[:, None] > cum).sum(1)
        ch = np.minimum(ch, 4)
        sens = WH_SENS["subtle" if p.subtle else "visible"]
        u = rng.random(n)
        wh = np.where(tr == 0, u < sens, u < WH_FP)
        rows.append(pd.DataFrame({"product": p.product, "subtle": p.subtle, "true_reason": tr,
                                  "chosen_reason": ch, "warehouse_defect": wh}))
    return pd.concat(rows, ignore_index=True)


def rank_corr(a, b):
    ra = pd.Series(a).rank().values
    rb = pd.Series(b).rank().values
    return float(np.corrcoef(ra, rb)[0, 1])


def per_product(rec):
    g = rec.groupby("product", sort=True)
    return pd.DataFrame({"subtle": g.subtle.first(), "n": g.size(),
                         "true": g.true_reason.apply(lambda s: (s == 0).mean()),
                         "customer": g.chosen_reason.apply(lambda s: (s == 0).mean()),
                         "warehouse": g.warehouse_defect.mean()})


def summarize(rec):
    pp = per_product(rec)
    top_true = set(pp.nlargest(5, "true").index)
    top_c = pp.nlargest(5, "customer").index
    top_w = pp.nlargest(5, "warehouse").index
    out = {"true": float((rec.true_reason == 0).mean()),
           "customer": float((rec.chosen_reason == 0).mean()),
           "warehouse": float(rec.warehouse_defect.mean())}
    for k, v in [("visible", False), ("subtle", True)]:
        s = rec[rec.subtle == v]
        out[f"{k}_true"] = float((s.true_reason == 0).mean())
        out[f"{k}_customer"] = float((s.chosen_reason == 0).mean())
        out[f"{k}_warehouse"] = float(s.warehouse_defect.mean())
    cdef = rec[rec.chosen_reason == 0]
    out["customer_defect_truly_defect"] = float((cdef.true_reason == 0).mean())
    tdef = rec[rec.true_reason == 0]
    out["true_defect_chosen_defect"] = float((tdef.chosen_reason == 0).mean())
    out["rankcorr_customer"] = rank_corr(pp.customer, pp.true)
    out["rankcorr_warehouse"] = rank_corr(pp.warehouse, pp.true)
    out["top5_hit_customer"] = len(top_true & set(top_c)) / 5
    out["top5_hit_warehouse"] = len(top_true & set(top_w)) / 5
    out["top5_customer_subtle_share"] = float(pp.loc[top_c, "subtle"].mean())
    out["top5_true_subtle_share"] = float(pp.loc[list(top_true), "subtle"].mean())
    return out


def formula(prods, table):
    """本当の割合と表から、客の選ぶ「不良・傷」の割合の見込み（式）"""
    n = prods.n_returns.values
    rows = np.stack([np.where(prods.subtle, 0, prods.true_defect), np.where(prods.subtle, prods.true_defect, 0),
                     prods.true_size, prods.true_image, prods.true_unneeded], 1)
    cust = (rows @ table[:, 0])
    return float((cust * n).sum() / n.sum()), float((prods.true_defect * n).sum() / n.sum())


def main():
    rng = np.random.default_rng(SEED)
    table = choice_table()
    prods = make_products(np.random.default_rng(SEED))
    rec = simulate(rng, prods, table)
    prods.round(4).to_csv(DATA / "products.csv", index=False)
    rec.to_csv(DATA / "returns_one_run.csv", index=False)

    # 1) 基本：商品は同じ、返品の記録を200回引き直す
    sims = [simulate(np.random.default_rng(SEED * 1000 + r), prods, table) for r in range(200)]
    reps = pd.DataFrame([summarize(s) for s in sims])
    reps.round(4).to_csv(RES / "reps200.csv", index=False)
    f_cust, f_true = formula(prods, table)

    # 2) 内訳：1回分×200回をまとめた件数で
    big = pd.concat(sims, ignore_index=True)
    cdef = big[big.chosen_reason == 0]
    comp_customer = (cdef.true_reason.value_counts(normalize=True).reindex(range(4), fill_value=0))
    comp_rows = []
    for t in range(4):
        comp_rows.append({"group": "客が「不良・傷」を選んだ返品", "true_reason": TRUE_NAMES[t],
                          "share": round(float(comp_customer[t]), 4)})
    where_rows = []
    for k, v in [("はっきり分かる不良の商品", False), ("分かりにくい不良の商品", True)]:
        s = big[(big.true_reason == 0) & (big.subtle == v)]
        vc = s.chosen_reason.value_counts(normalize=True).reindex(range(5), fill_value=0)
        for c in range(5):
            where_rows.append({"group": k, "chosen_reason": CHOSEN[c], "share": round(float(vc[c]), 4)})
    # 客の選んだ理由ごとの、倉庫の判定で不良だった割合
    by_chosen = big.groupby("chosen_reason").agg(n=("true_reason", "size"),
                                                 truly_defect=("true_reason", lambda s: (s == 0).mean()),
                                                 warehouse_defect=("warehouse_defect", "mean")).reset_index()
    by_chosen["chosen_reason"] = [CHOSEN[i] for i in by_chosen.chosen_reason]
    by_chosen["share_of_returns"] = by_chosen.n / by_chosen.n.sum()
    # 本当の不良が、客の選んだ理由のどこに入ったか（件数の割合）
    tdef = big[big.true_reason == 0]
    hidden = tdef.chosen_reason.value_counts(normalize=True).reindex(range(5), fill_value=0)
    pd.DataFrame(comp_rows).to_csv(RES / "customer_defect_true_reason.csv", index=False)
    pd.DataFrame(where_rows).to_csv(RES / "true_defect_chosen_reason.csv", index=False)
    by_chosen.round(4).to_csv(RES / "by_chosen_reason.csv", index=False)

    # 1回分の商品ごと
    pp1 = per_product(rec).round(4)
    pp1.to_csv(RES / "products_one_run.csv")

    # 3) 確かめ：27通り（商品も作り直す、各20回）
    grid = []
    for over in [0.5, 1.0, 2.0]:
        for sd in [0.3, 0.45, 0.7]:
            for ss in [0.25, 0.5, 0.75]:
                tb = choice_table(over, sd)
                res = []
                fc, ft = [], []
                for r in range(20):
                    rr = np.random.default_rng(SEED * 7 + r + int(over * 100) + int(sd * 1000) + int(ss * 10000))
                    pr = make_products(rr, ss)
                    a, b = formula(pr, tb)
                    fc.append(a); ft.append(b)
                    res.append(summarize(simulate(rr, pr, tb)))
                m = pd.DataFrame(res).mean()
                grid.append({"over_scale": over, "subtle_choose_defect": sd, "subtle_product_share": ss,
                             "true": round(m["true"], 4), "customer": round(m["customer"], 4),
                             "warehouse": round(m["warehouse"], 4),
                             "customer_over_true": round(m["customer"] / m["true"], 4),
                             "formula_customer_over_true": round(float(np.mean(fc) / np.mean(ft)), 4),
                             "warehouse_over_true": round(m["warehouse"] / m["true"], 4),
                             "visible_customer_over_true": round(m["visible_customer"] / m["visible_true"], 4),
                             "subtle_customer_over_true": round(m["subtle_customer"] / m["subtle_true"], 4),
                             "rankcorr_customer": round(m["rankcorr_customer"], 4),
                             "rankcorr_warehouse": round(m["rankcorr_warehouse"], 4),
                             "top5_hit_customer": round(m["top5_hit_customer"], 4),
                             "top5_hit_warehouse": round(m["top5_hit_warehouse"], 4)})
    grid = pd.DataFrame(grid)
    grid.to_csv(RES / "grid27.csv", index=False)

    mean = reps.mean()
    q = lambda c, p: round(float(reps[c].quantile(p)), 4)
    out = {
        "settings": {"n_products": N_PROD, "returns_per_product": "150〜800件（対数で一様）",
                     "true_defect_share_range": [0.03, 0.25], "subtle_product_share": 0.5,
                     "choice_table_rows": ["不良（はっきり）", "不良（分かりにくい）", "大きさが合わない", "思っていたのと違う", "いらなくなった"],
                     "choice_table_cols": CHOSEN, "choice_table": table.round(4).tolist(),
                     "warehouse_sensitivity": WH_SENS, "warehouse_false_positive": WH_FP,
                     "n_returns_total": int(prods.n_returns.sum()), "n_subtle_products": int(prods.subtle.sum()),
                     "n_visible_products": int((~prods.subtle).sum())},
        "formula": {"customer_defect": round(f_cust, 4), "true_defect": round(f_true, 4),
                    "customer_over_true": round(f_cust / f_true, 4)},
        "reps200_mean": {k: round(float(v), 4) for k, v in mean.items()},
        "reps200_p10_p90": {c: [q(c, .1), q(c, .9)] for c in ["customer", "warehouse", "rankcorr_customer",
                                                               "rankcorr_warehouse", "visible_customer", "subtle_customer"]},
        "share_reps_customer_above_true": round(float((reps.customer > reps["true"]).mean()), 4),
        "share_reps_visible_customer_above_true": round(float((reps.visible_customer > reps.visible_true).mean()), 4),
        "share_reps_subtle_customer_below_true": round(float((reps.subtle_customer < reps.subtle_true).mean()), 4),
        "share_reps_rankcorr_customer_below_warehouse": round(float((reps.rankcorr_customer < reps.rankcorr_warehouse).mean()), 4),
        "ratios": {"customer_over_true": round(mean.customer / mean["true"], 4),
                   "warehouse_over_true": round(mean.warehouse / mean["true"], 4),
                   "visible_customer_over_true": round(mean.visible_customer / mean.visible_true, 4),
                   "subtle_customer_over_true": round(mean.subtle_customer / mean.subtle_true, 4)},
        "pooled200": {"customer_defect_true_reason": {TRUE_NAMES[t]: round(float(comp_customer[t]), 4) for t in range(4)},
                      "true_defect_chosen_reason": {CHOSEN[c]: round(float(hidden[c]), 4) for c in range(5)},
                      "true_defect_not_chosen_defect": round(float(1 - hidden[0]), 4),
                      "customer_defect_not_truly_defect": round(float(1 - comp_customer[0]), 4)},
        "grid27_range": {c: [float(grid[c].min()), float(grid[c].max())] for c in
                         ["customer_over_true", "warehouse_over_true", "visible_customer_over_true",
                          "subtle_customer_over_true", "rankcorr_customer", "rankcorr_warehouse",
                          "top5_hit_customer", "top5_hit_warehouse"]},
        "grid27_count_customer_above_true": int((grid.customer_over_true > 1).sum()),
        "grid27_count_rankcorr_customer_below_warehouse": int((grid.rankcorr_customer < grid.rankcorr_warehouse).sum()),
        "grid27_count_visible_above_subtle": int((grid.visible_customer_over_true > grid.subtle_customer_over_true).sum()),
        "grid27_max_abs_diff_formula": round(float((grid.customer_over_true - grid.formula_customer_over_true).abs().max()), 4),
    }
    json.dump(out, open(RES / "a1443_main.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)

    # 図1：不良の割合（本当・客の選んだ理由・倉庫）、全体と商品の種類ごと
    fig, ax = plt.subplots(figsize=(7.4, 4.0))
    groups = [("全部の返品", "true", "customer", "warehouse"),
              ("はっきり分かる不良の商品", "visible_true", "visible_customer", "visible_warehouse"),
              ("分かりにくい不良の商品", "subtle_true", "subtle_customer", "subtle_warehouse")]
    x = np.arange(3); w = 0.26
    for j, (lab, col) in enumerate([("本当（作成者が置いた値）", INK), ("客が選んだ理由で数えた", ORANGE),
                                    ("倉庫で確かめた", BLUE)]):
        vals = [mean[g[j + 1]] * 100 for g in groups]
        ax.bar(x + (j - 1) * w, vals, w, color=col, label=lab, alpha=.85 if j else .6)
        for xi, v in zip(x, vals):
            ax.text(xi + (j - 1) * w, v + 0.3, f"{v:.2f}", ha="center", fontsize=8)
    ax.set_xticks(x); ax.set_xticklabels([g[0] for g in groups])
    ax.set_ylabel("返品のうち「不良」の割合（%、200回の平均）"); ax.set_ylim(0, max(mean[["customer", "visible_customer", "subtle_true"]]) * 100 * 1.3)
    ax.legend(frameon=False, fontsize=8.5, ncol=3, loc="upper left")
    ax.set_title("客が選んだ理由の「不良」は、はっきり分かる商品で多く、分かりにくい商品で少なく出た")
    save(fig, "a1443_share.png", SRC)

    # 図2：客が「不良・傷」を選んだ返品の本当の理由／本当の不良が選ばれた理由
    fig, axes = plt.subplots(1, 2, figsize=(9.4, 3.9))
    ax = axes[0]
    vals = [comp_customer[t] * 100 for t in range(4)]
    ax.barh(TRUE_NAMES[::-1], vals[::-1], color=[GRAY, GRAY, GRAY, ORANGE])
    for i, v in enumerate(vals[::-1]):
        ax.text(v + 1, i, f"{v:.2f}%", va="center", fontsize=8.5)
    ax.set_xlim(0, 100); ax.set_xlabel("割合（%）")
    ax.set_title("客が「不良・傷」を選んだ返品の本当の理由", fontsize=11)
    ax = axes[1]
    labs = ["はっきり分かる不良の商品", "分かりにくい不良の商品"]
    wr = pd.DataFrame(where_rows)
    left = np.zeros(2)
    cols = [ORANGE, LIGHT, BLUE, GREEN, GRAY]
    for c in range(5):
        v = np.array([wr[(wr.group == l) & (wr.chosen_reason == CHOSEN[c])].share.iloc[0] * 100 for l in labs])
        ax.barh(labs[::-1], v[::-1], left=left[::-1], color=cols[c], label=CHOSEN[c])
        left += v
    ax.set_xlim(0, 100); ax.set_xlabel("本当の不良のうち、客が選んだ理由の割合（%）")
    ax.legend(frameon=False, fontsize=7.5, ncol=3, loc="upper center", bbox_to_anchor=(0.45, -0.2))
    ax.set_title("本当の不良は、客がどの理由を選んだか", fontsize=11)
    fig.tight_layout()
    save(fig, "a1443_composition.png", SRC, y=-0.08)

    # 図3：27通りの客の数えた÷本当（商品の種類ごと）
    fig, ax = plt.subplots(figsize=(7.4, 4.0))
    gi = np.arange(len(grid))
    ax.scatter(gi, grid.visible_customer_over_true, color=ORANGE, s=22, label="はっきり分かる不良の商品")
    ax.scatter(gi, grid.subtle_customer_over_true, color=BLUE, s=22, label="分かりにくい不良の商品")
    ax.scatter(gi, grid.customer_over_true, color=INK, s=14, marker="x", label="全部の返品")
    ax.axhline(1, color=GRAY, lw=1, ls="--")
    ax.set_ylim(0, max(grid.visible_customer_over_true.max(), grid.customer_over_true.max()) * 1.3)
    ax.set_xticks(gi[::3]); ax.set_xticklabels([f"{o}倍\n{s}" for o, s in zip(grid.over_scale[::3], grid.subtle_choose_defect[::3])], fontsize=7)
    ax.set_xlabel("置き方27通り（上：不良でない返品が「不良」を選ぶ確率の倍率、下：分かりにくい不良で「不良」を選ぶ確率。\n各3つは分かりにくい商品の割合0.25・0.5・0.75）", fontsize=8.5)
    ax.set_ylabel("客が選んだ理由の「不良」÷本当（倍）")
    ax.legend(frameon=False, fontsize=8.5, loc="upper left", ncol=3)
    ax.set_title("置き方を変えると、全体の向きは変わり、商品の種類の差は残った")
    save(fig, "a1443_grid.png", SRC, y=-0.06)
    print(json.dumps(out, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
