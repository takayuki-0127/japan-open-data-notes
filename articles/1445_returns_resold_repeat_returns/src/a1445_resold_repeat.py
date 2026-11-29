"""1445 返ってきた品を売り直すと、同じ品が2回目・3回目に返ってくる分で、返品の件数と返品率はどれだけ押し上げられるのか？（架空のデータ）

架空の通販の50商品・1年分。品1つずつに「見えにくい傷があるか」を置き、傷のある品は返品の確率が高い。
返ってきた品は倉庫で確かめ、傷を見つけた品と、傷がなくても売り直せない品は捨て、残りを売り直す。
売り直した品も同じ確率で返ってくる。これを品が返ってこなくなるか捨てられるまでくり返す（1年の中で済むと置き、時期は数えない）。
"""
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from common import RES, DATA, save, BLUE, ORANGE, GRAY, INK, LIGHT, GREEN

SEED = 1445
SRC = "出典：架空の通販の売り直しと返品（作成者が置いた見えにくい傷・返品の確率・倉庫の確かめからの乱数、seed 1445）"
N_PROD = 50
BASE = {"flaw_return": 0.6, "catch": 0.6, "resell_ok": 0.9}
MAX_CYCLE = 30


def make_products(rng):
    n = np.round(np.exp(rng.uniform(np.log(500), np.log(4000), N_PROD))).astype(int)
    f = rng.uniform(0.01, 0.10, N_PROD)       # 見えにくい傷のある品の割合
    r = rng.uniform(0.04, 0.12, N_PROD)       # 傷のない品の返品の確率（大きさ・思っていたのと違うなど）
    return pd.DataFrame({"product": [f"商品{i+1:02d}" for i in range(N_PROD)], "first_sold": n,
                         "flaw_share": f, "ok_return": r})


def simulate(rng, pr, flaw_return=0.6, catch=0.6, resell_ok=0.9, flaw_scale=1.0, records=False):
    rows, recs = [], []
    for p in pr.itertuples():
        n = p.first_sold
        flaw = rng.random(n) < min(p.flaw_share * flaw_scale, 1)
        active = np.arange(n)
        sales = np.zeros(n, int); rets = np.zeros(n, int)
        sale_no = 1
        c = {"first_sold": n, "sales": 0, "returns": 0, "returns_first": 0, "returns_flaw": 0,
             "returns_first_flaw": 0}
        while len(active) and sale_no <= MAX_CYCLE:
            sales[active] += 1
            c["sales"] += len(active)
            fl = flaw[active]
            back = rng.random(len(active)) < np.where(fl, flaw_return, p.ok_return)
            ret_units = active[back]
            rets[ret_units] += 1
            c["returns"] += len(ret_units)
            c["returns_flaw"] += int(flaw[ret_units].sum())
            if sale_no == 1:
                c["returns_first"] = len(ret_units)
                c["returns_first_flaw"] = int(flaw[ret_units].sum())
            if records:
                recs.append(pd.DataFrame({"product": p.product, "unit": ret_units + 1, "return_no": sale_no,
                                          "flaw": flaw[ret_units]}))
            u = rng.random(len(ret_units))
            keep = np.where(flaw[ret_units], u >= catch, u < resell_ok)
            active = ret_units[keep]
            sale_no += 1
        c["units_returned"] = int((rets > 0).sum())
        c["units_returned_2plus"] = int((rets >= 2).sum())
        c["units_returned_2plus_flaw"] = int(((rets >= 2) & flaw).sum())
        c["product"] = p.product
        rows.append(c)
    out = pd.DataFrame(rows)
    if records:
        return out, pd.concat(recs, ignore_index=True)
    return out


def formula(pr, flaw_return=0.6, catch=0.6, resell_ok=0.9, flaw_scale=1.0):
    """品1つの売れた回・返ってきた回の見込み：続く確率 k＝返る確率×売り直す確率なら、売れた回＝1÷(1−k)、返った回＝返る確率÷(1−k)"""
    f = np.minimum(pr.flaw_share * flaw_scale, 1); r = pr.ok_return
    kf = flaw_return * (1 - catch); ko = r * resell_ok
    sales = pr.first_sold * (f / (1 - kf) + (1 - f) / (1 - ko))
    rets = pr.first_sold * (f * flaw_return / (1 - kf) + (1 - f) * r / (1 - ko))
    first = pr.first_sold * (f * flaw_return + (1 - f) * r)
    return pd.DataFrame({"sales": sales, "returns": rets, "returns_first": first})


def summarize(d):
    s = d.drop(columns="product").sum()
    resold = s.sales - s.first_sold
    out = {"rate_all": s.returns / s.sales, "rate_new": s.returns_first / s.first_sold,
           "rate_resold": (s.returns - s.returns_first) / resold,
           "count_inflation": s.returns / s.returns_first, "rate_inflation": (s.returns / s.sales) / (s.returns_first / s.first_sold),
           "sales_inflation": s.sales / s.first_sold,
           "repeat_share_of_returns": (s.returns - s.returns_first) / s.returns,
           "units_returned_rate": s.units_returned / s.first_sold,
           "flaw_share_first_returns": s.returns_first_flaw / s.returns_first,
           "flaw_share_all_returns": s.returns_flaw / s.returns,
           "flaw_share_repeat_returns": (s.returns_flaw - s.returns_first_flaw) / (s.returns - s.returns_first),
           "units_2plus_share_of_returned_units": s.units_returned_2plus / s.units_returned,
           "flaw_share_units_2plus": s.units_returned_2plus_flaw / max(s.units_returned_2plus, 1)}
    d = d.assign(rate_all=d.returns / d.sales, rate_new=d.returns_first / d.first_sold,
                 infl=d.returns / d.returns_first)
    out["rankcorr_all_new"] = float(np.corrcoef(d.rate_all.rank(), d.rate_new.rank())[0, 1])
    out["product_count_inflation_min"] = float(d.infl.min())
    out["product_count_inflation_max"] = float(d.infl.max())
    t_all = set(d.nlargest(10, "rate_all")["product"]); t_new = set(d.nlargest(10, "rate_new")["product"])
    out["top10_overlap"] = len(t_all & t_new) / 10
    return out


def main():
    pr = make_products(np.random.default_rng(SEED))
    pr.round(4).to_csv(DATA / "products.csv", index=False)
    one, recs = simulate(np.random.default_rng(SEED + 1), pr, records=True)
    recs.to_csv(DATA / "returns_one_run.csv", index=False)

    sims = [simulate(np.random.default_rng(SEED * 1000 + r), pr) for r in range(200)]
    reps = pd.DataFrame([summarize(d) for d in sims])
    reps.round(5).to_csv(RES / "reps200.csv", index=False)
    mean = reps.mean()

    fm = formula(pr)
    f_tot = fm.sum()
    f_out = {"rate_all": round(float(f_tot.returns / f_tot.sales), 4),
             "rate_new": round(float(f_tot.returns_first / pr.first_sold.sum()), 4),
             "count_inflation": round(float(f_tot.returns / f_tot.returns_first), 4),
             "rate_inflation": round(float((f_tot.returns / f_tot.sales) / (f_tot.returns_first / pr.first_sold.sum())), 4)}

    # 商品ごと（200回の合計から）
    tot = sum(d.set_index("product")[["first_sold", "sales", "returns", "returns_first"]] for d in sims)
    byp = pr.set_index("product")[["flaw_share", "ok_return"]].copy()
    byp["rate_new"] = tot.returns_first / tot.first_sold
    byp["rate_all"] = tot.returns / tot.sales
    byp["count_inflation"] = tot.returns / tot.returns_first
    byp["formula_count_inflation"] = (fm.returns / fm.returns_first).values
    byp["rank_new"] = byp.rate_new.rank(ascending=False, method="min").astype(int)
    byp["rank_all"] = byp.rate_all.rank(ascending=False, method="min").astype(int)
    byp.round(4).to_csv(RES / "by_product.csv")

    # 何回目の返品か（1回分の記録）
    by_no = recs.groupby("return_no").agg(n=("unit", "size"), flaw_share=("flaw", "mean")).reset_index()
    by_no.round(4).to_csv(RES / "by_return_no_one_run.csv", index=False)

    # 確かめ：27通り（式と各20回）
    grid = []
    for cat in [0.3, 0.6, 0.9]:
        for fr in [0.4, 0.6, 0.8]:
            for fs in [0.5, 1.0, 2.0]:
                kw = {"flaw_return": fr, "catch": cat, "flaw_scale": fs}
                m = pd.DataFrame([summarize(simulate(np.random.default_rng(SEED * 7 + r + int(cat * 10) * 100 + int(fr * 10) * 1000 + int(fs * 10) * 10000), pr, **kw))
                                  for r in range(20)]).mean()
                ff = formula(pr, **kw).sum()
                grid.append({"catch": cat, "flaw_return": fr, "flaw_scale": fs,
                             "rate_new": round(m.rate_new, 4), "rate_all": round(m.rate_all, 4),
                             "rate_resold": round(m.rate_resold, 4),
                             "count_inflation": round(m.count_inflation, 4),
                             "formula_count_inflation": round(float(ff.returns / ff.returns_first), 4),
                             "rate_inflation": round(m.rate_inflation, 4),
                             "repeat_share_of_returns": round(m.repeat_share_of_returns, 4),
                             "rankcorr_all_new": round(m.rankcorr_all_new, 4),
                             "top10_overlap": round(m.top10_overlap, 4)})
    grid = pd.DataFrame(grid)
    grid.to_csv(RES / "grid27.csv", index=False)

    q = lambda c, p: round(float(reps[c].quantile(p)), 4)
    out = {
        "settings": {"n_products": N_PROD, "first_sold_range": [500, 4000], "flaw_share_range": [0.01, 0.10],
                     "ok_return_range": [0.04, 0.12], **BASE, "total_first_sold": int(pr.first_sold.sum())},
        "formula": f_out,
        "reps200_mean": {k: round(float(v), 4) for k, v in mean.items()},
        "reps200_p10_p90": {k: [q(k, .1), q(k, .9)] for k in ["rate_all", "rate_new", "rate_resold", "count_inflation",
                                                             "rate_inflation", "rankcorr_all_new", "top10_overlap"]},
        "share_reps_rate_resold_above_new": round(float((reps.rate_resold > reps.rate_new).mean()), 4),
        "by_product_count_inflation_range": [round(float(byp.count_inflation.min()), 4), round(float(byp.count_inflation.max()), 4)],
        "by_product_max_abs_diff_formula": round(float((byp.count_inflation - byp.formula_count_inflation).abs().max()), 4),
        "by_product_corr_inflation_flaw": round(float(np.corrcoef(byp.count_inflation, byp.flaw_share)[0, 1]), 4),
        "by_product_rank_moves_max_up": int((byp.rank_new - byp.rank_all).max()),
        "by_product_rank_moves_max_down": int((byp.rank_all - byp.rank_new).max()),
        "one_run_by_return_no": by_no.round(4).to_dict("records"),
        "grid27_range": {c: [float(grid[c].min()), float(grid[c].max())] for c in grid.columns[3:]},
        "grid27_max_abs_diff_formula": round(float((grid.count_inflation - grid.formula_count_inflation).abs().max()), 4),
        "grid_by_catch": {str(c): {k: [float(grid[grid["catch"] == c][k].min()), float(grid[grid["catch"] == c][k].max())]
                                   for k in ["count_inflation", "rate_inflation", "repeat_share_of_returns"]} for c in [0.3, 0.6, 0.9]},
        "grid_count_inflation_decreasing_in_catch_all9": bool(((pv := grid.pivot_table(index=["flaw_return", "flaw_scale"], columns="catch", values="count_inflation"))[0.3] > pv[0.6]).all() and (pv[0.6] > pv[0.9]).all()),
        "grid_catch03_06_increasing_in_flaw_return_and_scale": bool(all(
            (np.diff(grid[(grid["catch"] == c) & (grid.flaw_scale == fs)].sort_values("flaw_return").count_inflation) > 0).all() and
            (np.diff(grid[(grid["catch"] == c) & (grid.flaw_return == fr)].sort_values("flaw_scale").count_inflation) > 0).all()
            for c in [0.3, 0.6] for fs in [0.5, 1.0, 2.0] for fr in [0.4, 0.6, 0.8])),
        "grid27_count_rate_resold_above_new": int((grid.rate_resold > grid.rate_new).sum()),
    }
    json.dump(out, open(RES / "a1445_main.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)

    # 図1：返品率の3つ（新品・売り直した品・記録どおり全部）と件数の押し上げ
    fig, ax = plt.subplots(figsize=(7.2, 3.9))
    labs = ["新品で売れた回だけ", "売り直した品の\n売れた回だけ", "売れた回すべて\n（記録どおり）"]
    vals = [mean.rate_new * 100, mean.rate_resold * 100, mean.rate_all * 100]
    ax.bar(labs, vals, color=[BLUE, ORANGE, GRAY], width=.55)
    for i, v in enumerate(vals):
        ax.text(i, v + 0.2, f"{v:.2f}%", ha="center", fontsize=9)
    ax.set_ylabel("返ってきた回÷売れた回（%、200回の平均）"); ax.set_ylim(0, max(vals) * 1.25)
    ax.set_title("売り直した品は新品より多く返ってきた")
    save(fig, "a1445_rates.png", SRC)

    # 図2：商品ごとの件数の押し上げと傷のある品の割合
    fig, ax = plt.subplots(figsize=(7.2, 4.0))
    ax.scatter(byp.flaw_share * 100, byp.count_inflation, color=ORANGE, s=22, label="200回の合計から数えた値")
    ax.scatter(byp.flaw_share * 100, byp.formula_count_inflation, color=INK, s=14, marker="x", lw=.8, label="式の値（商品ごと）")
    ax.axhline(1, color=GRAY, lw=1, ls="--")
    ax.set_xlim(0, 11); ax.set_ylim(0.9, byp.count_inflation.max() * 1.08)
    ax.set_xlabel("見えにくい傷のある品の割合（%、作成者が置いた値）")
    ax.set_ylabel("返品の件数÷新品の返品の件数（倍）")
    ax.legend(frameon=False, fontsize=8.5, loc="upper left")
    ax.set_title("傷のある品の多い商品ほど、くり返しの返品で件数が押し上げられた")
    save(fig, "a1445_by_product.png", SRC)

    # 図3：27通りの件数の押し上げ
    fig, ax = plt.subplots(figsize=(7.4, 4.0))
    for cat, c in zip([0.3, 0.6, 0.9], [ORANGE, BLUE, GRAY]):
        g = grid[grid["catch"] == cat]
        ax.scatter(np.arange(9) + {0.3: -0.2, 0.6: 0, 0.9: 0.2}[cat], g.count_inflation, color=c, s=24,
                   label=f"倉庫で傷を見つける確率 {cat}")
    ax.axhline(1, color=GRAY, lw=1, ls="--")
    ax.set_xticks(np.arange(9)); ax.set_xticklabels([f"{fr}\n×{fs}" for fr in [0.4, 0.6, 0.8] for fs in [0.5, 1.0, 2.0]], fontsize=8)
    ax.set_xlabel("上：傷のある品が返ってくる確率、下：傷のある品の割合の倍率", fontsize=9)
    ax.set_ylabel("返品の件数÷新品の返品の件数（倍）"); ax.set_ylim(0, grid.count_inflation.max() * 1.15)
    ax.legend(frameon=False, fontsize=8.5, loc="upper left")
    ax.set_title("返品の件数の押し上げは、倉庫で傷を見逃すほど大きい")
    save(fig, "a1445_grid.png", SRC, y=-0.05)
    print(json.dumps(out, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
