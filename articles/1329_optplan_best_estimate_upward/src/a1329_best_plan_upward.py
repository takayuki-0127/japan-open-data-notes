"""1329 見込みの数字でいちばん良い作る量の計画を選ぶと、その計画の見込みの良さは、実際の数字で動かしたときの良さよりどれだけ高く出るのか？（架空のデータ）

作成者が置いた架空の工場。品A〜Eの5品を、材料X・Yを使って作る。
  1個あたりの材料：X＝3,2,4,1,2　Y＝1,3,2,4,2（品A〜E）。1か月の上限はX・Yとも1,200
  作る量は各品0〜200個を25個きざみ。材料の上限に収まる計画は22,900通り
計画の良さ＝良品の個数＝Σ（作る量×本当の良品の割合）
本当の良品の割合は、毎回、品ごとに0.80〜0.95の一様から作成者が引く。
見込みの数字＝品ごとに50個を試しに作った良品の割合（試作の個数を変えて確かめる）。
見込みでいちばん良い計画を選び、その計画の「見込みの良さ」と「実際の良さ」を比べる。
"""
import itertools
import json
import time
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from common import RES, DATA, save, BLUE, ORANGE, GRAY, INK, LIGHT, GREEN

SEED = 1329
SRC = "架空の工場の作る量の計画（作成者が置いた良品の割合と試作からの乱数、seed 1329）"
PRODUCTS = ["品A", "品B", "品C", "品D", "品E"]
USE = np.array([[3, 2, 4, 1, 2], [1, 3, 2, 4, 2]])
LIMIT = np.array([1200, 1200])
STEPS = np.arange(0, 201, 25)


USE_EVEN = np.array([[2, 2, 2, 2, 2], [2, 2, 2, 2, 2]])   # 確かめ：どの品も材料の使い方が同じ
LIMIT_EVEN = np.array([1000, 1000])


def feasible_plans(use=USE, limit=LIMIT):
    q = np.array(list(itertools.product(STEPS, repeat=5)))
    ok = (q @ use.T <= limit).all(1)
    return q[ok]


def run(rng, Q, R, n_trial, lo, hi, ks=None, chunk=100):
    """R 回くり返す。n_trial=None は見込みに誤差なし。ks は候補の数（乱数で選んだ候補の中から選ぶ）"""
    F = len(Q)
    ks = ks or [F]
    out = {k: {"est": [], "true": [], "best": [], "re": [], "hit": []} for k in ks}
    yields = []
    Qf = Q.astype(float)
    for s in range(0, R, chunk):
        r = min(chunk, R - s)
        p = rng.uniform(lo, hi, (r, 5))
        if n_trial is None:
            ph, ph2 = p.copy(), p.copy()
        else:
            g1 = rng.binomial(n_trial, p)
            ph = g1 / n_trial
            ph2 = rng.binomial(n_trial, p) / n_trial
            if s == 0:
                yields.append((p, g1, ph))
        est = ph @ Qf.T
        tru = p @ Qf.T
        re = ph2 @ Qf.T
        tbest = tru.max(1)
        rr = np.arange(r)
        for k in ks:
            if k >= F:
                c = est.argmax(1)
                tb = tbest
            else:
                idx = np.stack([rng.choice(F, k, replace=False) for _ in range(r)])
                c = idx[rr, np.take_along_axis(est, idx, 1).argmax(1)]
                tb = np.take_along_axis(tru, idx, 1).max(1)
            o = out[k]
            o["est"].append(est[rr, c]); o["true"].append(tru[rr, c]); o["best"].append(tb)
            o["re"].append(re[rr, c]); o["hit"].append(np.isclose(tru[rr, c], tb))
    res = {}
    for k in ks:
        o = {kk: np.concatenate(v) for kk, v in out[k].items()}
        up = o["est"] - o["true"]
        res[k] = {"est_mean": round(float(o["est"].mean()), 2), "true_mean": round(float(o["true"].mean()), 2),
                  "upward_mean": round(float(up.mean()), 2), "upward_p10": round(float(np.quantile(up, 0.1)), 2),
                  "upward_p90": round(float(np.quantile(up, 0.9)), 2),
                  "upward_pct_of_true": round(float(up.mean() / o["true"].mean() * 100), 2),
                  "share_est_above_true_pct": round(float((up > 0).mean() * 100), 2),
                  "shortfall_vs_true_best_mean": round(float((o["best"] - o["true"]).mean()), 2),
                  "chose_true_best_pct": round(float(o["hit"].mean() * 100), 2),
                  "retrial_minus_true_mean": round(float((o["re"] - o["true"]).mean()), 2),
                  "_up": up}
    return res, yields


def strip(d):
    return {k: v for k, v in d.items() if not k.startswith("_")}


def main():
    t0 = time.time()
    Q = feasible_plans()
    F = len(Q)
    pd.DataFrame(Q, columns=[f"make_{c}" for c in "ABCDE"]).assign(
        use_X=(Q @ USE[0]), use_Y=(Q @ USE[1])).to_csv(DATA / "plans_feasible.csv", index_label="plan_id")

    # 基本：試作50個・良品の割合0.80〜0.95・全部の計画から選ぶ。候補の数も変える
    R = 2000
    ks = [1, 10, 100, 1000, 10000, F]
    rng = np.random.default_rng([SEED, 1])
    base, yl = run(rng, Q, R, 50, 0.80, 0.95, ks=ks)
    p, g1, ph = yl[0]
    rows = []
    for i in range(20):
        for j, nm in enumerate(PRODUCTS):
            rows.append({"rep": i + 1, "product": nm, "true_yield": round(float(p[i, j]), 4),
                         "trial_good_of_50": int(g1[i, j]), "estimated_yield": round(float(ph[i, j]), 4)})
    pd.DataFrame(rows).to_csv(DATA / "yields_first20.csv", index=False)
    cand = pd.DataFrame([{"candidates": k, **strip(base[k])} for k in ks])
    cand.to_csv(RES / "by_candidates.csv", index=False)

    # 試作の個数（見込みの誤差）を変える
    by_n = []
    for n in [20, 50, 200, 1000, None]:
        rg = np.random.default_rng([SEED, 2, n or 0])
        r_, _ = run(rg, Q, R, n, 0.80, 0.95)
        sd = None if n is None else round(float(np.sqrt(0.875 * 0.125 / n)), 4)
        by_n.append({"trial_units": "誤差なし" if n is None else n, "yield_estimate_sd_guide": sd, **strip(r_[F])})
    pd.DataFrame(by_n).to_csv(RES / "by_trial_size.csv", index=False)

    # 確かめ：材料の使い方2通り×良品の割合の散らばり3通り×試作の個数4通り＝24通り
    grid = []
    QE = feasible_plans(USE_EVEN, LIMIT_EVEN)
    for mlab, QQ in [("品ごとに違う（基本）", Q), ("どの品も同じ", QE)]:
        for lab, lo, hi in [("狭い0.85〜0.90", 0.85, 0.90), ("基本0.80〜0.95", 0.80, 0.95), ("広い0.70〜0.98", 0.70, 0.98)]:
            for n in [20, 50, 200, 1000]:
                rg = np.random.default_rng([SEED, 3, len(QQ), int(lo * 100), n])
                r_, _ = run(rg, QQ, 1000, n, lo, hi)
                grid.append({"material_use": mlab, "feasible_plans": len(QQ), "true_yield_range": lab, "trial_units": n,
                             **strip(r_[len(QQ)])})
    gdf = pd.DataFrame(grid)
    gdf.to_csv(RES / "grid.csv", index=False)

    b = strip(base[F])
    main_json = {
        "setting": {"products": PRODUCTS, "use_per_unit": {"X": USE[0].tolist(), "Y": USE[1].tolist()},
                    "limit": LIMIT.tolist(), "make_steps": "0〜200個を25個きざみ", "feasible_plans": F,
                    "true_yield": "品ごとに0.80〜0.95の一様（毎回引き直す）", "trial_units_base": 50, "reps": R},
        "base_all_plans": b,
        "fixed_one_plan": strip(base[1]),
        "by_candidates": [{"candidates": k, **strip(base[k])} for k in ks],
        "by_trial_size": by_n,
        "grid_summary": {"settings": len(gdf),"upward_min": float(gdf.upward_mean.min()), "upward_max": float(gdf.upward_mean.max()),
                         "upward_pct_min": float(gdf.upward_pct_of_true.min()), "upward_pct_max": float(gdf.upward_pct_of_true.max()),
                         "chose_true_best_pct_min": float(gdf.chose_true_best_pct.min()),
                         "chose_true_best_pct_max": float(gdf.chose_true_best_pct.max()),
                         "retrial_abs_max": float(gdf.retrial_minus_true_mean.abs().max())},
    }

    # 図1：見込み−実際の分かれ方（候補を見ずに決めた1つ と いちばん良く見えた計画）
    fig, ax = plt.subplots(figsize=(7.4, 4.2))
    bins = np.arange(-60, 61, 5)
    ax.hist(base[1]["_up"], bins=bins, color=LIGHT, edgecolor="white", label=f"前もって決めた1つの計画（平均{base[1]['upward_mean']}個）")
    ax.hist(base[F]["_up"], bins=bins, color=BLUE, alpha=0.75, edgecolor="white", label=f"見込みでいちばん良い計画（平均{b['upward_mean']}個）")
    ax.axvline(0, color=INK, lw=1)
    ax.set_xlabel("見込みの良品の個数 − 実際の良品の個数（個）")
    ax.set_ylabel("回数（2,000回のうち）")
    ax.set_title("いちばん良く見えた計画の見込みは、実際より上に出やすい")
    ax.set_ylim(0, ax.get_ylim()[1] * 1.22)
    ax.legend(frameon=False, fontsize=9, loc="upper left")
    save(fig, "a1329_upward_hist.png", "出典：" + SRC + "。試作は品ごとに50個、計画は22,900通り")

    # 図2：候補の数ごとの上ぶれ
    fig, ax = plt.subplots(figsize=(7.4, 4.2))
    labs = [f"{k:,}" if k < F else f"全部\n{F:,}" for k in ks]
    vals = [base[k]["upward_mean"] for k in ks]
    ax.bar(range(len(ks)), vals, color=BLUE, width=0.6)
    for i, v in enumerate(vals):
        ax.text(i, max(v, 0) + max(vals) * 0.02, f"{v}", ha="center", fontsize=9, color=INK)
    ax.set_xticks(range(len(ks)), labs)
    ax.set_ylim(0, max(vals) * 1.18)
    ax.set_xlabel("見比べた計画の数（乱数で選んだ候補）")
    ax.set_ylabel("見込み − 実際（個、平均）")
    ax.set_title("見比べる計画が多いほど、選んだ計画の見込みは上に出る")
    save(fig, "a1329_by_candidates.png", "出典：" + SRC + "。2,000回の平均。試作は品ごとに50個", y=-0.06)

    # 図3：24通り（材料の使い方で2つに分ける）
    fig, axes = plt.subplots(1, 2, figsize=(9.6, 4.2), sharey=True)
    cols = {"狭い0.85〜0.90": ORANGE, "基本0.80〜0.95": BLUE, "広い0.70〜0.98": GREEN}
    for ax, (mlab, gm) in zip(axes, gdf.groupby("material_use", sort=False)):
        for lab, g in gm.groupby("true_yield_range", sort=False):
            ax.plot(range(4), g.upward_pct_of_true, marker="o", color=cols[lab], label=f"本当の良品の割合 {lab}")
        ax.set_xticks(range(4), ["20個", "50個", "200個", "1,000個"])
        ax.set_title(f"材料の使い方：{mlab}", fontsize=11)
        ax.set_xlabel("品ごとの試作の個数")
    axes[0].set_ylabel("見込み − 実際（実際の良さに対する%、平均）")
    axes[0].set_ylim(0, gdf.upward_pct_of_true.max() * 1.15)
    axes[1].legend(frameon=False, fontsize=8.5)
    fig.suptitle("上ぶれは、材料の使い方がそろい、試作が少ないほど大きい（24通り）", fontsize=13, y=1.04)
    save(fig, "a1329_grid.png", "出典：" + SRC + "。各1,000回の平均。候補は材料の上限に収まる全部の計画（品ごとに違う22,900通り・同じ31,500通り）")

    main_json["run_sec_note"] = "実行時間は環境で変わるため results には入れない"
    with open(RES / "a1329_main.json", "w", encoding="utf-8") as f:
        json.dump(main_json, f, ensure_ascii=False, indent=1)
    print(json.dumps(main_json, ensure_ascii=False, indent=1))
    print("sec", round(time.time() - t0, 1))


if __name__ == "__main__":
    main()
