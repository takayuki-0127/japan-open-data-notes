"""1518 変更の行数で見直しの手間を見込むと、1か所の大きな書きかえと、多くのファイルに散った小さな変更とで、見込みはどれだけ外れるのか？（架空のデータ）

作成者が置いた架空のアプリの、1年分の変更の記録 3,000件（人の名前は持たせない）。
・変更の形を3つ置く（基本の割合）：
  集中（1か所の大きな書きかえ）15%：ファイル1つ、箇所は1つ（3割で2つ）、1か所の行数は中央値250行（対数の標準偏差0.5、50〜1,500行で切る）
  ふつう 60%：ファイルは 1＋平均2のでたらめな個数（数え上げの分布、8まで）、ファイルごとの箇所は 1＋平均1のでたらめな個数、1か所の行数は中央値12行（対数の標準偏差0.8、1〜400行で切る）
  散らばり（多くのファイルに散った小さな変更）25%：ファイルは15〜60の一様、ファイルごとの箇所は1つ（2割で2つ）、1か所の行数は 1＋平均2のでたらめな個数
  行数は「足した行＋消した行」
・見直しの手間（分）は作成者が置いた式：a×ファイルの数 ＋ b×箇所の数 ＋ c×行数 に、中央値1・対数の標準偏差0.25のぶれを掛ける
  基本 a=3分、b=1分、c=0.1分
・見込み①：行数だけ。全件の「手間の合計÷行数の合計」を1行あたりの分にして、行数に掛ける
・見込み②：行数とファイルの数。半分の件で2つの数に重みを付け（見込みと実際の差の2乗の合計が最小になるように、切片なし）、残りの半分で確かめる
・確かめ：a（1.5・3・6分）× c（0.05・0.1・0.2分）× 散らばりの割合（10・25・40%、集中は15%のまま、残りがふつう）の27通り
seed 1518
"""
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from common import RES, DATA, save, BLUE, ORANGE, GRAY, INK, LIGHT, GREEN

SEED = 1518
SRC = "架空のアプリの変更の記録と、作成者が置いた見直しの手間の式（乱数で作成、seed 1518）"
N = 3000
KINDS = ["集中", "ふつう", "散らばり"]
KLABEL = {"集中": "集中（1か所の大きな書きかえ）", "ふつう": "ふつう", "散らばり": "散らばり（多くのファイルに小さな変更）"}
BASE = {"a": 3.0, "b": 1.0, "c": 0.1, "scatter": 0.25, "conc": 0.15}


def r(x, d=2):
    return round(float(x), d) + 0.0


def make_changes(rng, scatter, conc, n=N):
    p = [conc, 1 - conc - scatter, scatter]
    kind = rng.choice(3, size=n, p=p)
    files = np.zeros(n, int); places = np.zeros(n, int); lines = np.zeros(n, int)
    for i in range(n):
        k = kind[i]
        if k == 0:
            f = 1
            pl = 1 + int(rng.random() < 0.3)
            ln = np.clip(np.round(np.exp(np.log(250) + 0.5 * rng.standard_normal(pl))), 50, 1500)
        elif k == 1:
            f = min(1 + rng.poisson(2), 8)
            per = 1 + rng.poisson(1, f)
            pl = int(per.sum())
            ln = np.clip(np.round(np.exp(np.log(12) + 0.8 * rng.standard_normal(pl))), 1, 400)
        else:
            f = int(rng.integers(15, 61))
            per = 1 + (rng.random(f) < 0.2)
            pl = int(per.sum())
            ln = 1 + rng.poisson(2, pl)
        files[i], places[i], lines[i] = f, pl, int(ln.sum())
    return pd.DataFrame({"kind": [KINDS[k] for k in kind], "files": files, "places": places, "lines": lines})


def effort(df, a, b, c, rng):
    core = a * df["files"] + b * df["places"] + c * df["lines"]
    return core * np.exp(0.25 * rng.standard_normal(len(df))), core


def evaluate(df):
    """見込み①②を作り、形ごとの数を返す"""
    rate = df["actual"].sum() / df["lines"].sum()
    df["pred1"] = rate * df["lines"]
    half = np.arange(len(df)) % 2 == 0          # 偶数番目で合わせ、奇数番目で確かめる
    X = df.loc[half, ["lines", "files"]].to_numpy(float)
    w, *_ = np.linalg.lstsq(X, df.loc[half, "actual"].to_numpy(float), rcond=None)
    df["pred2"] = w[0] * df["lines"] + w[1] * df["files"]
    df["ratio1"] = df["actual"] / df["pred1"]
    df["ratio2"] = df["actual"] / df["pred2"]
    test = df[~half]
    rows = []
    for k in KINDS:
        s = df[df["kind"] == k]; t = test[test["kind"] == k]
        rows.append({"kind": k, "n": len(s),
                     "median_files": r(s["files"].median(), 1), "median_places": r(s["places"].median(), 1),
                     "median_lines": r(s["lines"].median(), 1),
                     "median_actual_min": r(s["actual"].median(), 1), "median_pred1_min": r(s["pred1"].median(), 1),
                     "median_ratio1": r(s["ratio1"].median(), 3),
                     "within2_pct_1": r(100 * ((s["ratio1"] >= 0.5) & (s["ratio1"] <= 2)).mean(), 2),
                     "share_actual_pct": r(100 * s["actual"].sum() / df["actual"].sum(), 2),
                     "share_pred1_pct": r(100 * s["pred1"].sum() / df["pred1"].sum(), 2),
                     "test_median_ratio2": r(t["ratio2"].median(), 3),
                     "test_within2_pct_2": r(100 * ((t["ratio2"] >= 0.5) & (t["ratio2"] <= 2)).mean(), 2)})
    return rate, w, pd.DataFrame(rows), test


def top_overlap(df, col, q=0.1):
    k = int(len(df) * q)
    a = set(df["actual"].nlargest(k).index); p = set(df[col].nlargest(k).index)
    return 100 * len(a & p) / k


def run(a, b, c, scatter, conc, seed):
    rng = np.random.default_rng(seed)
    df = make_changes(rng, scatter, conc)
    df["actual"], df["core"] = effort(df, a, b, c, rng)
    rate, w, bk, test = evaluate(df)
    return df, rate, w, bk, test


def main():
    df, rate, w, bk, test = run(BASE["a"], BASE["b"], BASE["c"], BASE["scatter"], BASE["conc"], SEED)
    bk.to_csv(RES / "by_kind.csv", index=False)
    out = df[["kind", "files", "places", "lines"]].copy()
    out["actual_min"] = df["actual"].round(2); out["pred1_min"] = df["pred1"].round(2); out["pred2_min"] = df["pred2"].round(2)
    out.index.name = "change_id"
    out.to_csv(DATA / "changes.csv")

    all1 = ((df["ratio1"] >= 0.5) & (df["ratio1"] <= 2)).mean() * 100
    all2 = ((test["ratio2"] >= 0.5) & (test["ratio2"] <= 2)).mean() * 100
    # 式どおりの2つの例（ぶれなし）
    big = {"files": 1, "places": 1, "lines": 400}
    sca = {"files": 40, "places": 40, "lines": 200}
    def core(x):
        return BASE["a"] * x["files"] + BASE["b"] * x["places"] + BASE["c"] * x["lines"]
    pair = {"big_rewrite": {**big, "effort_formula_min": r(core(big), 1), "pred1_min": r(rate * big["lines"], 1)},
            "scattered": {**sca, "effort_formula_min": r(core(sca), 1), "pred1_min": r(rate * sca["lines"], 1)}}
    pair["pred1_big_over_scattered"] = r(pair["big_rewrite"]["pred1_min"] / pair["scattered"]["pred1_min"], 3)
    pair["actual_big_over_scattered"] = r(pair["big_rewrite"]["effort_formula_min"] / pair["scattered"]["effort_formula_min"], 3)
    # ぶれを除いた式だけの手間でも、行数だけの見込みの外れが残るか（形で決まる分）
    rate_core = df["core"].sum() / df["lines"].sum()
    core_ratio = df["core"] / (rate_core * df["lines"])
    core_by_kind = {k: r(core_ratio[df["kind"] == k].median(), 3) for k in KINDS}

    main_res = {
        "base": {**BASE, "n_changes": N,
                 "rate1_min_per_line": r(rate, 4),
                 "weights2_min_per_line": r(w[0], 4), "weights2_min_per_file": r(w[1], 3),
                 "within2_pct_all_1": r(all1, 2), "within2_pct_test_2": r(all2, 2),
                 "top10_overlap_pct_1": r(top_overlap(df, "pred1"), 2),
                 "top10_overlap_pct_2_test": r(top_overlap(test, "pred2"), 2),
                 "median_ratio1_formula_only": core_by_kind},
        "pair_formula": pair,
    }

    # 確かめ：27通り
    grid = []
    i = 0
    for a in [1.5, 3.0, 6.0]:
        for c in [0.05, 0.1, 0.2]:
            for sc in [0.10, 0.25, 0.40]:
                i += 1
                d2, rt, w2, b2, t2 = run(a, BASE["b"], c, sc, BASE["conc"], SEED + 100 + i)
                g = {"a_min_per_file": a, "c_min_per_line": c, "scatter_share": sc}
                for _, row in b2.iterrows():
                    g[f"ratio1_{row['kind']}"] = row["median_ratio1"]
                    g[f"ratio2_{row['kind']}"] = row["test_median_ratio2"]
                g["within2_pct_all_1"] = r(100 * ((d2["ratio1"] >= 0.5) & (d2["ratio1"] <= 2)).mean(), 2)
                g["within2_pct_test_2"] = r(100 * ((t2["ratio2"] >= 0.5) & (t2["ratio2"] <= 2)).mean(), 2)
                g["top10_overlap_pct_1"] = r(top_overlap(d2, "pred1"), 2)
                g["top10_overlap_pct_2_test"] = r(top_overlap(t2, "pred2"), 2)
                grid.append(g)
    grid = pd.DataFrame(grid)
    grid.to_csv(RES / "grid.csv", index=False)
    gs = {}
    for col in grid.columns[3:]:
        gs[col] = [r(grid[col].min(), 3), r(grid[col].max(), 3)]
    gs["n_ratio1_conc_below1"] = int((grid["ratio1_集中"] < 1).sum())
    gs["n_ratio1_scatter_above1"] = int((grid["ratio1_散らばり"] > 1).sum())
    gs["n_within2_2_gt_1"] = int((grid["within2_pct_test_2"] > grid["within2_pct_all_1"]).sum())
    main_res["grid_summary"] = gs
    with open(RES / "a1518_main.json", "w", encoding="utf-8") as f:
        json.dump(main_res, f, ensure_ascii=False, indent=1)

    # 図1：行数と実際の手間（対数の軸）
    col = {"集中": ORANGE, "ふつう": GRAY, "散らばり": BLUE}
    fig, ax = plt.subplots(figsize=(7.6, 5.0))
    for k in ["ふつう", "集中", "散らばり"]:
        s = df[df["kind"] == k]
        ax.scatter(s["lines"], s["actual"], s=7, alpha=0.45, color=col[k], label=KLABEL[k], edgecolors="none")
    xs = np.array([2, 5000])
    ax.plot(xs, rate * xs, color=INK, lw=1.3, ls="--", label=f"見込み①：行数×{rate:.4f}分")
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xlabel("変更の行数（足した行＋消した行、対数の軸）"); ax.set_ylabel("見直しの手間（分、作成者が置いた式、対数の軸）")
    ax.set_title("同じ行数でも、散らばった変更は手間が大きい（置いた式どおりの向き）")
    ax.legend(fontsize=8.5, loc="upper left", frameon=False)
    save(fig, "a1518_scatter.png", "出典：" + SRC)

    # 図2：形ごとの「実際÷見込み」の中央値
    fig, ax = plt.subplots(figsize=(7.6, 4.4))
    x = np.arange(3); wd = 0.36
    v1 = bk["median_ratio1"].to_numpy(); v2 = bk["test_median_ratio2"].to_numpy()
    b1 = ax.bar(x - wd / 2, v1, wd, color=ORANGE, label="見込み①：行数だけ")
    b2 = ax.bar(x + wd / 2, v2, wd, color=BLUE, label="見込み②：行数とファイルの数（確かめの半分）")
    for bars, vals in [(b1, v1), (b2, v2)]:
        for bb, v in zip(bars, vals):
            ax.text(bb.get_x() + bb.get_width() / 2, v + 0.05, f"{v:.3f}", ha="center", fontsize=9)
    ax.axhline(1, color=INK, lw=0.8, ls=":")
    ax.set_xticks(x); ax.set_xticklabels([KLABEL[k] for k in KINDS], fontsize=9)
    ax.set_ylim(0, max(v1.max(), v2.max()) * 1.18)
    ax.set_ylabel("実際の手間÷見込み（中央値）")
    ax.set_title("行数だけの見込みは、集中を多めに、散らばりを少なめに見込む")
    ax.legend(fontsize=8.5, frameon=False, loc="upper left")
    save(fig, "a1518_ratio_by_kind.png", "出典：" + SRC + "。1は見込みどおり")

    # 図3：27通り
    fig, ax = plt.subplots(figsize=(7.6, 4.4))
    for j, k in enumerate(KINDS):
        ax.scatter(np.full(len(grid), j - 0.12) + np.linspace(-0.08, 0.08, len(grid)), grid[f"ratio1_{k}"], s=14, color=ORANGE, alpha=0.8,
                   label="見込み①" if j == 0 else None)
        ax.scatter(np.full(len(grid), j + 0.12) + np.linspace(-0.08, 0.08, len(grid)), grid[f"ratio2_{k}"], s=14, color=BLUE, alpha=0.8,
                   label="見込み②" if j == 0 else None)
    ax.axhline(1, color=INK, lw=0.8, ls=":")
    ax.set_xticks(range(3)); ax.set_xticklabels([KLABEL[k] for k in KINDS], fontsize=9)
    ax.set_ylim(0, None)
    ax.set_ylabel("実際の手間÷見込み（中央値）")
    ax.set_title("置き方を変えた27通り：①の外れの向きはすべて同じ")
    ax.legend(fontsize=8.5, frameon=False, loc="upper left")
    save(fig, "a1518_grid.png", "出典：" + SRC + "。ファイル1つの手間・1行の手間・散らばりの割合を変えた27通り")
    print(json.dumps(main_res["base"], ensure_ascii=False))
    print(bk.to_string())
    print(json.dumps(gs, ensure_ascii=False))


if __name__ == "__main__":
    main()
