"""1517 関数ごとの分かれ道の数（複雑さ）を、ファイルで足して見るか、いちばん大きい関数で見るかで、見直しの先に選ぶファイルはどれだけ入れかわるのか？（架空のデータ）

作成者が置いた架空のアプリのソースのファイル（部分A〜H の記号だけ）と、その中の関数ごとの分かれ道の数。
・ファイルは500個。ファイルの関数の数 = 真ん中8個・対数の標準偏差0.9（基本）で、1〜300個に切る
・ファイルごとの入り組みやすさ = exp(0.5×標準正規) ×（関数の数÷8）^ρ（基本 ρ=0：ファイルの大きさと関係なし）
・関数の分かれ道の数 = 1 + でたらめに起きる数（平均 2 × ファイルの入り組みやすさ × 関数ごとの揺れ）。関数ごとの揺れは exp(0.7×標準正規−0.245)（平均1）
・分かれ道の数が15以上の関数を「入り組んだ関数」とする（基本）
・見直しの先として20ファイル（4%）を選ぶ：①ファイルで足した分かれ道の数の多い順、②いちばん大きい関数の分かれ道の数の多い順、
  ③1関数あたりの平均の多い順。同じ値のときは、作成者が乱数で決めた順で並べる
・参考：入り組んだ関数の数が多い順（答えを知っていた場合）
・基本は500ファイルのアプリを200回作り直して平均。確かめ：関数の数の散らばり（0.5・0.9・1.3）×ρ（−0.3・0・0.3）
  ×入り組んだ関数の線（10・15・20）の27通りを、それぞれ100回。選ぶ数（10・20・50）も変えた
seed 1517
"""
import json
import time
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from common import RES, DATA, save, BLUE, ORANGE, GRAY, INK, LIGHT, GREEN

SEED = 1517
SRC = "出典：架空のアプリのソースの関数ごとの分かれ道の数（作成者が置いた分布からの乱数、seed 1517）"
N_FILES = 500


def r(x, d=2):
    return round(float(x), d) + 0.0


def make(rng, sn=0.9, rho=0.0):
    n = np.clip(np.round(8 * np.exp(sn * rng.standard_normal(N_FILES))), 1, 300).astype(int)
    d = np.exp(0.5 * rng.standard_normal(N_FILES)) * (n / 8.0) ** rho
    fid = np.repeat(np.arange(N_FILES), n)
    g = np.exp(0.7 * rng.standard_normal(len(fid)) - 0.245)
    c = 1 + rng.poisson(2.0 * d[fid] * g)
    return n, fid, c


def file_table(n, fid, c, thr):
    s = np.bincount(fid, weights=c, minlength=N_FILES)
    mx = np.zeros(N_FILES); np.maximum.at(mx, fid, c)
    hard = np.bincount(fid, weights=(c >= thr), minlength=N_FILES)
    return s, mx, s / n, hard


def top(v, tie, k):
    return np.lexsort((tie, -v))[:k]


def spear(a, b):
    return float(pd.Series(a).rank().corr(pd.Series(b).rank()))


def one(rng, sn=0.9, rho=0.0, thr=15, ks=(20,)):
    n, fid, c = make(rng, sn, rho)
    s, mx, mean, hard = file_table(n, fid, c, thr)
    tie = rng.permutation(N_FILES)
    out = {"hard_total": hard.sum(), "hard_fn_pct": (c >= thr).mean() * 100,
           "files_with_hard_pct": (hard > 0).mean() * 100,
           "rank_sum_vs_n": spear(s, n), "rank_max_vs_n": spear(mx, n), "rank_mean_vs_n": spear(mean, n)}
    for k in ks:
        ps, pm, pa, po = top(s, tie, k), top(mx, tie, k), top(mean, tie, k), top(hard, tie, k)
        out[f"k{k}"] = {
            "overlap_sum_max": len(set(ps) & set(pm)), "overlap_sum_mean": len(set(ps) & set(pa)),
            "overlap_max_mean": len(set(pm) & set(pa)),
            "hard_sum": hard[ps].sum(), "hard_max": hard[pm].sum(), "hard_mean": hard[pa].sum(), "hard_oracle": hard[po].sum(),
            "zero_hard_sum": (hard[ps] == 0).sum(), "zero_hard_max": (hard[pm] == 0).sum(), "zero_hard_mean": (hard[pa] == 0).sum(),
            "nfun_med_sum": np.median(n[ps]), "nfun_med_max": np.median(n[pm]), "nfun_med_mean": np.median(n[pa]),
            "fns_sum": n[ps].sum(), "fns_max": n[pm].sum(), "fns_mean": n[pa].sum()}
    return out, (n, fid, c, s, mx, mean, hard, tie)


def avg(list_of, key, k=None):
    if k is None:
        return float(np.mean([o[key] for o in list_of]))
    return float(np.mean([o[f"k{k}"][key] for o in list_of]))


def main():
    t0 = time.time()
    rng = np.random.default_rng(SEED)
    reps = []
    ex = None
    for i in range(200):
        o, st = one(rng, ks=(10, 20, 50))
        reps.append(o)
        if i == 0:
            ex = (o, st)

    base = {"files": N_FILES, "reps": 200, "hard_fn_pct": r(avg(reps, "hard_fn_pct")),
            "hard_total": r(avg(reps, "hard_total"), 1), "files_with_hard_pct": r(avg(reps, "files_with_hard_pct")),
            "rank_sum_vs_nfun": r(avg(reps, "rank_sum_vs_n"), 3), "rank_max_vs_nfun": r(avg(reps, "rank_max_vs_n"), 3),
            "rank_mean_vs_nfun": r(avg(reps, "rank_mean_vs_n"), 3)}
    krows = []
    for k in (10, 20, 50):
        row = {"k": k}
        for key in ["overlap_sum_max", "overlap_sum_mean", "overlap_max_mean", "hard_sum", "hard_max", "hard_mean", "hard_oracle",
                    "zero_hard_sum", "zero_hard_max", "zero_hard_mean", "nfun_med_sum", "nfun_med_max", "nfun_med_mean",
                    "fns_sum", "fns_max", "fns_mean"]:
            row[key] = r(avg(reps, key, k), 2)
        row["overlap_sum_max_pct"] = r(row["overlap_sum_max"] / k * 100, 2)
        for m in ["sum", "max", "mean", "oracle"]:
            row[f"hard_{m}_share_pct"] = r(np.mean([o[f"k{k}"][f"hard_{m}"] / o["hard_total"] for o in reps]) * 100, 2)
        for m in ["sum", "max", "mean"]:
            row[f"hard_per_100fns_{m}"] = r(np.mean([o[f"k{k}"][f"hard_{m}"] / o[f"k{k}"][f"fns_{m}"] for o in reps]) * 100, 2)
        krows.append(row)
    kt = pd.DataFrame(krows)
    kt.to_csv(RES / "by_k.csv", index=False)
    b20 = krows[1]
    base["overlap_sum_max_range_20"] = [int(min(o["k20"]["overlap_sum_max"] for o in reps)), int(max(o["k20"]["overlap_sum_max"] for o in reps))]
    base["sum_more_hard_than_max_pct"] = r(np.mean([o["k20"]["hard_sum"] > o["k20"]["hard_max"] for o in reps]) * 100, 1)

    # 例のアプリ
    o, (n, fid, c, s, mx, mean, hard, tie) = ex
    parts = np.random.default_rng(SEED + 9).choice(list("ABCDEFGH"), size=N_FILES)
    ps, pm, pa = set(top(s, tie, 20)), set(top(mx, tie, 20)), set(top(mean, tie, 20))
    files = pd.DataFrame({"file": [f"f{i:03d}" for i in range(N_FILES)], "part": parts, "n_functions": n,
                          "branch_sum": s.astype(int), "branch_max": mx.astype(int), "branch_mean": np.round(mean, 3),
                          "hard_functions": hard.astype(int),
                          "pick_sum": [int(i in ps) for i in range(N_FILES)], "pick_max": [int(i in pm) for i in range(N_FILES)],
                          "pick_mean": [int(i in pa) for i in range(N_FILES)]})
    files.to_csv(DATA / "files_example.csv", index=False)
    pd.DataFrame({"file": [f"f{i:03d}" for i in fid], "branches": c}).to_csv(DATA / "functions_example.csv", index=False)
    exj = {"n_functions": int(len(c)), "hard_total": int(hard.sum()), "overlap_sum_max": len(ps & pm),
           "hard_sum": int(hard[list(ps)].sum()), "hard_max": int(hard[list(pm)].sum()), "hard_mean": int(hard[list(pa)].sum()),
           "zero_hard_sum": int((hard[list(ps)] == 0).sum()), "zero_hard_max": int((hard[list(pm)] == 0).sum()),
           "nfun_med_sum": r(np.median(n[list(ps)]), 1), "nfun_med_max": r(np.median(n[list(pm)]), 1),
           "nfun_med_all": r(np.median(n), 1),
           "max_of_sum_top_nohard_branch_max_min": int(mx[[i for i in ps if hard[i] == 0]].min()) if any(hard[i] == 0 for i in ps) else None}
    # 例：①だけに入ったファイルのうち関数の数がいちばん多いもの、②だけに入ったファイルのうち関数の数がいちばん少ないもの
    only_s = sorted(ps - pm, key=lambda i: -n[i]); only_m = sorted(pm - ps, key=lambda i: n[i])
    if only_s:
        i = only_s[0]; exj["example_sum_only"] = {"file": f"f{i:03d}", "n_functions": int(n[i]), "branch_sum": int(s[i]), "branch_max": int(mx[i]), "hard": int(hard[i])}
    if only_m:
        i = only_m[0]; exj["example_max_only"] = {"file": f"f{i:03d}", "n_functions": int(n[i]), "branch_sum": int(s[i]), "branch_max": int(mx[i]), "hard": int(hard[i])}

    # 確かめ：27通り
    grid = []
    for sn in [0.5, 0.9, 1.3]:
        for rho in [-0.3, 0.0, 0.3]:
            for thr in [10, 15, 20]:
                rr = [one(rng, sn, rho, thr)[0] for _ in range(100)]
                g = {"nfun_spread": sn, "rho": rho, "threshold": thr,
                     "hard_fn_pct": r(avg(rr, "hard_fn_pct"), 3),
                     "overlap_sum_max": r(avg(rr, "overlap_sum_max", 20)),
                     "hard_sum_share_pct": r(np.mean([o["k20"]["hard_sum"] / max(o["hard_total"], 1) for o in rr]) * 100),
                     "hard_max_share_pct": r(np.mean([o["k20"]["hard_max"] / max(o["hard_total"], 1) for o in rr]) * 100),
                     "hard_mean_share_pct": r(np.mean([o["k20"]["hard_mean"] / max(o["hard_total"], 1) for o in rr]) * 100),
                     "hard_oracle_share_pct": r(np.mean([o["k20"]["hard_oracle"] / max(o["hard_total"], 1) for o in rr]) * 100),
                     "zero_hard_sum": r(avg(rr, "zero_hard_sum", 20)), "zero_hard_max": r(avg(rr, "zero_hard_max", 20)),
                     "rank_sum_vs_nfun": r(avg(rr, "rank_sum_vs_n"), 3), "rank_max_vs_nfun": r(avg(rr, "rank_max_vs_n"), 3),
                     "nfun_med_sum": r(avg(rr, "nfun_med_sum", 20), 1), "nfun_med_max": r(avg(rr, "nfun_med_max", 20), 1)}
                g["sum_minus_max_share"] = r(g["hard_sum_share_pct"] - g["hard_max_share_pct"])
                grid.append(g)
    grid = pd.DataFrame(grid)
    grid.to_csv(RES / "grid.csv", index=False)

    def rg(c):
        return [r(grid[c].min(), 3), r(grid[c].max(), 3)]
    gs = {k_: rg(k_) for k_ in ["overlap_sum_max", "hard_sum_share_pct", "hard_max_share_pct", "hard_fn_pct", "zero_hard_sum",
                                "zero_hard_max", "rank_sum_vs_nfun", "rank_max_vs_nfun", "sum_minus_max_share"]}
    gs["n_sum_more_share"] = int((grid["sum_minus_max_share"] > 0).sum())
    gs["sum_more_share_cases"] = grid.loc[grid["sum_minus_max_share"] > 0, ["nfun_spread", "rho", "threshold"]].to_dict("records")
    gs["by_rho_sum_minus_max"] = {str(rh): [r(grid.loc[grid.rho == rh, "sum_minus_max_share"].min()), r(grid.loc[grid.rho == rh, "sum_minus_max_share"].max())] for rh in [-0.3, 0.0, 0.3]}
    gs["by_spread_overlap"] = {str(v): [r(grid.loc[grid.nfun_spread == v, "overlap_sum_max"].min()), r(grid.loc[grid.nfun_spread == v, "overlap_sum_max"].max())] for v in [0.5, 0.9, 1.3]}

    out = {"base": base, "by_k": krows, "example": exj, "grid_summary": gs}
    with open(RES / "a1517_main.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1, default=lambda v: v.item() if hasattr(v, "item") else str(v))

    # 図1：例のアプリ。関数の数と、足した値・いちばん大きい関数
    fig, axs = plt.subplots(1, 2, figsize=(10, 4.2), sharex=True)
    for ax, v, nm, pk in [(axs[0], s, "ファイルで足した分かれ道の数", ps), (axs[1], mx, "いちばん大きい関数の分かれ道の数", pm)]:
        sel = np.array([i in pk for i in range(N_FILES)])
        ax.scatter(n[~sel], v[~sel], s=8, color=LIGHT, label="選ばれなかった")
        ax.scatter(n[sel], v[sel], s=22, color=ORANGE, label="上位20ファイル")
        ax.set_xscale("log"); ax.set_yscale("log")
        ax.set_xticks([1, 3, 10, 30, 100]); ax.set_xticklabels(["1", "3", "10", "30", "100"])
        ax.set_xlabel("ファイルの関数の数（対数の目盛り）"); ax.set_ylabel(nm + "（対数）")
        ax.legend(frameon=False, fontsize=8.5, loc="upper left")
    axs[0].set_title(f"①足す：選んだ20個の関数の数の真ん中 {exj['nfun_med_sum']}個", fontsize=10.5)
    axs[1].set_title(f"②いちばん大きい関数：同じく {exj['nfun_med_max']}個", fontsize=10.5)
    fig.suptitle(f"例のアプリ（500ファイル）：①と②の上位20ファイルの重なりは{exj['overlap_sum_max']}個", fontsize=12)
    fig.tight_layout()
    save(fig, "a1517_example_scatter.png", SRC)

    # 図2：選ぶ数ごと：重なりと、拾えた入り組んだ関数の割合
    fig, axs = plt.subplots(1, 2, figsize=(11, 4.2))
    ax = axs[0]
    xi = np.arange(3)
    ax.bar(xi, kt["overlap_sum_max_pct"], color=BLUE)
    for i_, v in enumerate(kt["overlap_sum_max_pct"]):
        ax.text(i_, v, f"{v}%", ha="center", va="bottom", fontsize=9)
    ax.set_xticks(xi); ax.set_xticklabels([f"{k}ファイル" for k in kt["k"]]); ax.set_ylim(0, 100)
    ax.set_ylabel("①と②の重なり（選んだ数のうち、%）"); ax.set_title("選ぶ数ごとの重なり（200回の平均）", fontsize=11)
    ax = axs[1]
    w = 0.2
    for j, (m, col, lab) in enumerate([("sum", ORANGE, "①足す"), ("max", BLUE, "②いちばん大きい関数"), ("mean", GREEN, "③1関数あたりの平均"), ("oracle", GRAY, "答えを知っていた場合")]):
        vals = kt[f"hard_{m}_share_pct"]
        ax.bar(xi + (j - 1.5) * w, vals, w, color=col, label=lab)
        for i_, v in enumerate(vals):
            ax.text(i_ + (j - 1.5) * w, v, f"{v}", ha="center", va="bottom", fontsize=6.3, rotation=90)
    ax.set_xticks(xi); ax.set_xticklabels([f"{k}ファイル" for k in kt["k"]]); ax.set_ylim(0, 100)
    ax.set_ylim(0, 122); ax.set_yticks(range(0, 101, 20))
    ax.set_ylabel("入り組んだ関数のうち拾えた割合（%）"); ax.set_title("選んだファイルに入っていた入り組んだ関数", fontsize=11)
    ax.legend(frameon=False, fontsize=8, loc="upper left")
    fig.tight_layout()
    save(fig, "a1517_by_k.png", SRC)

    # 図3：27通り
    fig, ax = plt.subplots(figsize=(9, 4.2))
    xs = np.arange(len(grid))
    ax.bar(xs - 0.2, grid["hard_sum_share_pct"], 0.4, color=ORANGE, label="①足す")
    ax.bar(xs + 0.2, grid["hard_max_share_pct"], 0.4, color=BLUE, label="②いちばん大きい関数")
    ax.set_xticks(xs)
    ax.set_xticklabels([f"{a}/{b:+.1f}/{c}" for a, b, c in zip(grid["nfun_spread"], grid["rho"], grid["threshold"])], rotation=90, fontsize=7)
    ax.set_xlabel("関数の数の散らばり／ファイルの大きさと入り組みやすさの結びつき／入り組んだ関数の線")
    ax.set_ylabel("入り組んだ関数のうち拾えた割合（%）"); ax.set_ylim(0, 118); ax.set_yticks(range(0, 101, 20))
    ax.set_title(f"27通り：①が②より多く拾えたのは{gs['n_sum_more_share']}通り（20ファイル、各100回の平均）", fontsize=11)
    ax.legend(frameon=False, fontsize=9, ncol=2, loc="upper center")
    save(fig, "a1517_grid.png", SRC, y=-0.1)

    print(json.dumps(base, ensure_ascii=False)); print(kt.to_string()); print(json.dumps(exj, ensure_ascii=False, default=str))
    print(grid.to_string()); print(json.dumps(gs, ensure_ascii=False))
    print("sec", round(time.time() - t0, 1))


if __name__ == "__main__":
    main()
