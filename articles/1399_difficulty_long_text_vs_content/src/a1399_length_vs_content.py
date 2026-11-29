"""1399 問題文の長い問題ほど正答率が低いとき、それは長さのせいなのか、長い問題ほど中身も難しいからなのか？（架空のデータ）

作成者が置いた架空のB社の業務知識の確認問題（40問、300人）。
問題 j の中身の難しさ z_j ＝ √h × 分野の分 ＋ √(1−h) × 問題ごとの分（どちらも平均0・標準偏差1の左右対称の山の形の乱数、分野は4つで10問ずつ）。
問題文の長さ L_j（字）＝ 230 ＋ 100 ×（r × z_j ＋ √(1−r²) × 長さだけの分）、40〜500字に収める。r は長さと中身の結びつき（基本0.6）。
正解の確率＝1/(1+exp(−1.7(θ − z_j − β×(L_j−230)/100)))。β は長さの本当の効き目（100字長いと難しくなる分。基本0と0.15）。θ は答える人の力（平均0・標準偏差1）。
記録に残るのは、問題文の長さ・分野・正解かどうかだけで、中身の難しさは残らないと置いた。
数え方：①長さだけで正答率の傾き（100字あたりのポイント）、②分野をそろえて傾き、③同じ中身の10問を短い文（長さそのまま）と長い文（150字足す）で2通り書き、人をくじで半分ずつ分けて比べる、④中身の難しさも入れた傾き（記録に残らないので実際には使えない。作りどおり当たる）。
本当の効き目：長さだけを100字のばしたときの正答率の変化（力の分布と40問で平均、ポイント）。
確かめ：β 3通り × r 4通り × h 3通りの36通り。
"""
import json
import time
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from common import RES, DATA, save, BLUE, ORANGE, GRAY, INK, LIGHT, GREEN

SEED = 1399
SRC = "架空のB社の確認問題（作成者が置いた中身の難しさ・長さ・力からの乱数、seed 1399）"
NI, NP, NCAT, NAB, ADD = 40, 300, 4, 10, 150
REPS, GRID_REPS = 400, 150
TH = np.linspace(-6, 6, 241)
WTH = np.exp(-TH ** 2 / 2); WTH /= WTH.sum()


def r_(x, d=4):
    return round(float(x), d)


def logi(x):
    return 1 / (1 + np.exp(-x))


def ptrue(b):
    return (logi(1.7 * (TH[None, :] - b[:, None])) * WTH).sum(1)


def make(rng, beta, rr, h):
    cat = np.repeat(np.arange(NCAT), NI // NCAT)
    z = np.sqrt(h) * rng.normal(0, 1, NCAT)[cat] + np.sqrt(1 - h) * rng.normal(0, 1, NI)
    L = np.clip(np.round(230 + 100 * (rr * z + np.sqrt(1 - rr ** 2) * rng.normal(0, 1, NI))), 40, 500)
    b = z + beta * (L - 230) / 100
    return cat, z, L, b


def slope(y, X):
    coef, *_ = np.linalg.lstsq(X, y, rcond=None)
    return coef[1]


def one(rng, beta, rr, h, keep=False):
    cat, z, L, b = make(rng, beta, rr, h)
    th = rng.normal(0, 1, NP)
    x = (rng.random((NP, NI)) < logi(1.7 * (th[:, None] - b[None, :]))).astype(int)
    p = x.mean(0) * 100
    l100 = L / 100
    one_ = np.ones(NI)
    s1 = slope(p, np.column_stack([one_, l100]))
    D = np.eye(NCAT)[cat][:, 1:]
    s2 = slope(p, np.column_stack([one_, l100, D]))
    s4 = slope(p, np.column_stack([one_, l100, z]))
    # ③ 書き分け：はじめの10問を、短い文（L）と長い文（L＋150字）で書き、人を半分ずつ
    grp = rng.permutation(NP) < NP // 2  # True が長い文
    bl = b[:NAB] + beta * ADD / 100
    xs = rng.random((NP, NAB))
    prob = np.where(grp[:, None], logi(1.7 * (th[:, None] - bl[None, :])), logi(1.7 * (th[:, None] - b[None, :NAB])))
    xa = (xs < prob).astype(int)
    s3 = ((xa[grp].mean(0) - xa[~grp].mean(0)).mean() * 100) / (ADD / 100)
    truth = (ptrue(b + beta) - ptrue(b)).mean() * 100
    truth3 = ((ptrue(bl) - ptrue(b[:NAB])).mean() * 100) / (ADD / 100)
    res = {"truth": truth, "truth_rewrite": truth3, "m1_length_only": s1, "m2_same_field": s2,
           "m3_rewrite_split": s3, "m4_with_content": s4, "corr_length_content": np.corrcoef(L, z)[0, 1]}
    if keep:
        return res, (cat, z, L, b, x, p)
    return res


def summ(df, cols):
    out = {}
    for c in cols:
        out[c] = {"mean": r_(df[c].mean()), "p5": r_(df[c].quantile(0.05)), "p95": r_(df[c].quantile(0.95))}
    return out


M = ["m1_length_only", "m2_same_field", "m3_rewrite_split", "m4_with_content"]


def main():
    t0 = time.time()
    base_rows = []
    ex = None
    for bi, beta in enumerate([0.0, 0.15]):
        for k in range(REPS):
            rng = np.random.default_rng([SEED, 1, bi, k])
            if bi == 1 and k == 0:
                res, ex = one(rng, beta, 0.6, 0.5, keep=True)
            else:
                res = one(rng, beta, 0.6, 0.5)
            base_rows.append({"beta": beta, "rep": k + 1, **{kk: r_(v) for kk, v in res.items()}})
    bd = pd.DataFrame(base_rows)
    bd.to_csv(RES / "base_reps.csv", index=False)
    base = {}
    for beta in [0.0, 0.15]:
        d = bd[bd.beta == beta]
        base[str(beta)] = {"truth_mean": r_(d.truth.mean()), "truth_rewrite_mean": r_(d.truth_rewrite.mean()),
                           "corr_length_content_mean": r_(d.corr_length_content.mean()),
                           **summ(d, M),
                           "share_m1_below_truth_minus2": r_((d.m1_length_only < d.truth - 2).mean()),
                           "share_m2_below_truth_minus2": r_((d.m2_same_field < d.truth - 2).mean()),
                           "share_m3_below_truth_minus2": r_((d.m3_rewrite_split < d.truth - 2).mean()),
                           "share_m3_above_truth_plus2": r_((d.m3_rewrite_split > d.truth + 2).mean()),
                           "share_of_m1_from_length": r_(d.truth.mean() / d.m1_length_only.mean()) if beta > 0 else None}
    cat, z, L, b, x, p = ex
    ex_df = pd.DataFrame({"item": np.arange(1, NI + 1), "field": np.array(list("ABCD"))[cat], "length_chars": L.astype(int),
                          "content_difficulty": np.round(z, 4), "correct_rate": np.round(p, 2)})
    ex_df.to_csv(DATA / "example_items_40.csv", index=False)
    pd.DataFrame(x, columns=[f"q{j + 1}" for j in range(NI)]).to_csv(DATA / "example_answers_300.csv", index=False)

    grid = []
    gi = 0
    for beta in [0.0, 0.15, 0.3]:
        for rr in [0.0, 0.3, 0.6, 0.9]:
            for h in [0.0, 0.5, 0.8]:
                gi += 1
                rows = [one(np.random.default_rng([SEED, 2, gi, k]), beta, rr, h) for k in range(GRID_REPS)]
                d = pd.DataFrame(rows)
                grid.append({"beta": beta, "length_content_link": rr, "field_share": h,
                             "truth": r_(d.truth.mean()),
                             **{f"{c}_mean": r_(d[c].mean()) for c in M},
                             **{f"{c}_gap": r_(d[c].mean() - (d.truth_rewrite.mean() if c == "m3_rewrite_split" else d.truth.mean())) for c in M},
                             "m3_p5": r_(d.m3_rewrite_split.quantile(0.05)), "m3_p95": r_(d.m3_rewrite_split.quantile(0.95))})
    grid = pd.DataFrame(grid)
    grid.to_csv(RES / "grid.csv", index=False)
    gs = {}
    for c in M:
        gs[c] = {"gap_min": r_(grid[f"{c}_gap"].min()), "gap_max": r_(grid[f"{c}_gap"].max())}
    gs["m1_gap_by_link"] = grid.groupby("length_content_link").m1_length_only_gap.agg(["min", "max"]).round(4).reset_index().to_dict(orient="records")
    gs["m2_gap_by_field_share_link09"] = grid[grid.length_content_link == 0.9].groupby("field_share").m2_same_field_gap.agg(["min", "max"]).round(4).reset_index().to_dict(orient="records")
    gs["truth_by_beta"] = grid.groupby("beta").truth.agg(["min", "max"]).round(4).reset_index().to_dict(orient="records")
    out = {"setting": {"items": NI, "people": NP, "fields": NCAT, "rewrite_items": NAB, "added_chars": ADD,
                       "reps": REPS, "grid_reps": GRID_REPS, "seed": SEED, "base_link": 0.6, "base_field_share": 0.5},
           "base": base, "grid_summary": gs,
           "example": {"corr_length_content": r_(np.corrcoef(L, z)[0, 1]), "corr_length_rate": r_(np.corrcoef(L, p)[0, 1])}}
    with open(RES / "a1399_main.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)

    # 図1：例の40問
    fig, ax = plt.subplots(figsize=(6.8, 4.6))
    sc = ax.scatter(L, p, c=z, cmap="coolwarm", s=34, vmin=-2.5, vmax=2.5, zorder=3)
    cb = fig.colorbar(sc, ax=ax); cb.set_label("中身の難しさ（記録には残らない）", fontsize=9)
    co = np.polyfit(L / 100, p, 1)
    xs = np.array([L.min(), L.max()])
    ax.plot(xs, co[1] + co[0] * xs / 100, color=INK, lw=1)
    ax.set_xlim(0, 520); ax.set_ylim(0, 100)
    ax.set_xlabel("問題文の長さ（字）"); ax.set_ylabel("正答率（%）")
    ax.set_title(f"例の40問：長い問題ほど正答率が低く見えた（線の傾き{co[0]:.2f}ポイント／100字）。\n上下の並びは、おもに中身の難しさ（色）で決まっていた", fontsize=10)
    save(fig, "a1399_example.png", SRC + "。長さの本当の効き目0.15、結びつき0.6、分野の分0.5、300人")
    out["example"]["slope_line"] = r_(co[0])
    with open(RES / "a1399_main.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)

    # 図2：数え方ごとの傾き
    fig, axes = plt.subplots(1, 2, figsize=(9.6, 4.0), sharey=True)
    labels = ["①長さだけ", "②分野を\nそろえる", "③書き分けて\nくじで分ける", "④中身も入れる\n（使えない）"]
    for ax, beta in zip(axes, ["0.0", "0.15"]):
        bb = base[beta]
        means = [bb[c]["mean"] for c in M]
        lo = [bb[c]["mean"] - bb[c]["p5"] for c in M]
        hi = [bb[c]["p95"] - bb[c]["mean"] for c in M]
        ax.bar(range(4), means, color=[ORANGE, LIGHT, BLUE, GRAY], yerr=[lo, hi], capsize=3, ecolor=INK)
        for i, c in enumerate(M):
            ax.text(i, min(bb[c]["p5"], 0) - 0.5, f"{means[i]:.2f}", ha="center", va="top", fontsize=8.5, color=INK)
        ax.axhline(bb["truth_mean"], color=INK, ls="--", lw=1, label=f"本当の効き目{bb['truth_mean']:.2f}")
        ax.axhline(0, color=INK, lw=0.6)
        ax.legend(frameon=False, fontsize=8.5, loc="lower right")
        ax.set_xticks(range(4), labels, fontsize=8)
        ax.set_title(f"長さの本当の効き目{float(beta):g}", fontsize=10)
        ax.set_ylim(-24, 5)
    axes[0].set_ylabel("100字長いと正答率が何ポイント変わるか")
    fig.suptitle("①は長さの効き目がなくても大きく下がり、③は本当の値のまわりに出た（棒は400回の平均、ひげは5〜95%）", fontsize=10.5, y=1.02)
    save(fig, "a1399_methods.png", SRC + "。結びつき0.6、分野の分0.5、40問・300人、各400回", y=-0.03)

    # 図3：確かめ
    fig, axes = plt.subplots(1, 3, figsize=(9.8, 3.7), sharey=True)
    for ax, h in zip(axes, [0.0, 0.5, 0.8]):
        for c, col, lab in [("m1_length_only", ORANGE, "①長さだけ"), ("m2_same_field", LIGHT, "②分野をそろえる"), ("m3_rewrite_split", BLUE, "③書き分け")]:
            sub = grid[(grid.field_share == h) & (grid.beta == 0.15)]
            ax.plot(sub.length_content_link, sub[f"{c}_gap"], marker="o", ms=3.5, color=col, label=lab)
        ax.axhline(0, color=INK, lw=0.6)
        ax.set_title(f"分野の分{h:g}", fontsize=10)
        ax.set_xticks([0, 0.3, 0.6, 0.9]); ax.set_xlabel("長さと中身の結びつき", fontsize=9)
    axes[0].set_ylabel("本当の効き目からのずれ（ポイント／100字）")
    axes[2].legend(frameon=False, fontsize=8, loc="lower left")
    fig.suptitle("結びつきが強いほど①②のずれが大きく、③はどこでもほぼ0（長さの本当の効き目0.15）", fontsize=11, y=1.04)
    save(fig, "a1399_grid.png", SRC + "。36通りのうち効き目0.15の12通り、各150回", y=-0.03)
    print("done", round(time.time() - t0, 1), "sec")


if __name__ == "__main__":
    main()
