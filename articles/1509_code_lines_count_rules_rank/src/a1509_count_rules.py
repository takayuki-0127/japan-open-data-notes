"""1509 空いた行・説明の行・自動で作られたコードを入れるか除くかで、同じアプリの行数はどれだけ違い、
部分どうしの大きさの順はどれだけ入れかわるのか？（架空のデータ）

架空のアプリを部分A〜Hの8つに分け、部分ごとに「人が書いた中身の行」「空いた行」「説明の行」
「自動で作られたコード」を作成者が置いた割合から乱数で作る。3つを入れるか除くかの8通りの数え方で
行数を数え、3つとも除いた「中身だけ」の数え方と比べて、合計の違いと部分どうしの順の入れかわりを数える。
"""
import json
import time
import itertools
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from common import RES, DATA, save, BLUE, ORANGE, GRAY, INK, LIGHT, GREEN

SEED = 1509
SRC = "出典：架空のアプリの部分A〜Hのソースのファイル（作成者が置いた行の種類の割合からの乱数、seed 1509）"
PARTS = list("ABCDEFGH")
BASE = {"part_median_lines": 8000, "part_size_sd": 0.8, "part_min": 800, "part_max": 80000,
        "file_median_lines": 150, "file_sd": 0.7,
        "blank_lo": 0.10, "blank_hi": 0.25,
        "comment_lo": 0.05, "comment_hi": 0.60, "comment_file_cv": 0.5,
        "gen_prob": 0.35, "gen_lo": 0.5, "gen_hi": 4.0, "gen_blank": 0.03, "gen_comment": 0.02}
REPS = 1000
GRID_REPS = 300
GRID_COMMENT = {"narrow": (0.25, 0.40), "base": (0.05, 0.60), "wide": (0.0, 1.0)}
GRID_GEN = [0.0, 0.35, 0.7]
GRID_SIZE = [0.4, 0.8, 1.2]
# 数え方：(空いた行を入れる, 説明の行を入れる, 自動で作られたコードを入れる)
COMBOS = [(b, c, g) for b in (1, 0) for c in (1, 0) for g in (1, 0)]


def combo_label(b, c, g):
    if b and c and g:
        return "全部の行"
    if not (b or c or g):
        return "中身だけ（3つとも除く）"
    out = []
    if not b:
        out.append("空いた行")
    if not c:
        out.append("説明の行")
    if not g:
        out.append("自動の分")
    return "・".join(out) + "を除く"


def combo_key(b, c, g):
    return f"blank{b}_comment{c}_gen{g}"


def r(x, d=4):
    return round(float(x), d)


def make_app(rng, p):
    """部分ごとの行の種類の合計（8×7）と、ファイルの表を返す"""
    rows = []
    files = []
    for i, name in enumerate(PARTS):
        target = np.clip(p["part_median_lines"] * np.exp(rng.normal(0, p["part_size_sd"])), p["part_min"], p["part_max"])
        nf = max(3, int(round(target / (p["file_median_lines"] * np.exp(p["file_sd"] ** 2 / 2)))))
        code = np.maximum(5, np.round(p["file_median_lines"] * np.exp(rng.normal(0, p["file_sd"], nf)))).astype(int)
        bp = rng.uniform(p["blank_lo"], p["blank_hi"])
        cp = rng.uniform(p["comment_lo"], p["comment_hi"])
        k = 1 / p["comment_file_cv"] ** 2
        cf = rng.gamma(k, 1 / k, nf)
        blank = rng.poisson(bp * code)
        comment = rng.poisson(cp * cf * code)
        has_gen = rng.random() < p["gen_prob"]
        gcode = gblank = gcomm = 0
        ngf = 0
        if has_gen:
            gtot = code.sum() * rng.uniform(p["gen_lo"], p["gen_hi"])
            ngf = int(rng.integers(1, 6))
            share = rng.dirichlet(np.ones(ngf))
            gc = np.maximum(50, np.round(gtot * share)).astype(int)
            gb = rng.poisson(p["gen_blank"] * gc)
            gm = rng.poisson(p["gen_comment"] * gc)
            gcode, gblank, gcomm = gc.sum(), gb.sum(), gm.sum()
            for j in range(ngf):
                files.append((name, f"{name}_gen{j + 1:02d}", 1, int(gc[j]), int(gb[j]), int(gm[j])))
        for j in range(nf):
            files.append((name, f"{name}_{j + 1:03d}", 0, int(code[j]), int(blank[j]), int(comment[j])))
        rows.append([code.sum(), blank.sum(), comment.sum(), gcode, gblank, gcomm, bp, cp, int(has_gen)])
    return np.array(rows, dtype=float), files


def count(parts, b, c, g):
    """parts の列：0 人の中身 1 人の空行 2 人の説明 3 自動の中身 4 自動の空行 5 自動の説明"""
    tot = parts[:, 0] + b * parts[:, 1] + c * parts[:, 2]
    if g:
        tot = tot + parts[:, 3] + b * parts[:, 4] + c * parts[:, 5]
    return tot


def ranks(x):
    # 大きい順の順位（1がいちばん大きい）。同じ値は平均の順位
    return pd.Series(-x).rank(method="average").to_numpy()


def spearman(a, b):
    ra, rb = ranks(a), ranks(b)
    return float(np.corrcoef(ra, rb)[0, 1])


def compare(x, ref):
    rx, rr = ranks(x), ranks(ref)
    pairs = list(itertools.combinations(range(len(x)), 2))
    flip = np.mean([np.sign(x[i] - x[j]) != np.sign(ref[i] - ref[j]) for i, j in pairs])
    return {"spearman": spearman(x, ref), "top_differs": float(np.argmax(x) != np.argmax(ref)),
            "parts_rank_changed": float((rx != rr).sum()), "max_rank_shift": float(np.abs(rx - rr).max()),
            "pairs_flipped": float(flip), "total_ratio": float(x.sum() / ref.sum())}


def simulate(rng, p, reps):
    res = {combo_key(*cb): [] for cb in COMBOS}
    for _ in range(reps):
        parts, _ = make_app(rng, p)
        ref = count(parts, 0, 0, 0)
        for cb in COMBOS:
            res[combo_key(*cb)].append(compare(count(parts, *cb), ref))
    return {k: pd.DataFrame(v) for k, v in res.items()}


def summarize(df):
    return {"total_ratio_mean": r(df.total_ratio.mean(), 4), "total_ratio_p10": r(df.total_ratio.quantile(0.1), 4),
            "total_ratio_p90": r(df.total_ratio.quantile(0.9), 4),
            "spearman_mean": r(df.spearman.mean(), 4), "spearman_p10": r(df.spearman.quantile(0.1), 4),
            "top_differs_pct": r(df.top_differs.mean() * 100, 2),
            "parts_rank_changed_mean": r(df.parts_rank_changed.mean(), 3),
            "max_rank_shift_mean": r(df.max_rank_shift.mean(), 3),
            "max_rank_shift_ge2_pct": r((df.max_rank_shift >= 2).mean() * 100, 2),
            "pairs_flipped_pct": r(df.pairs_flipped.mean() * 100, 2),
            "no_change_pct": r((df.parts_rank_changed == 0).mean() * 100, 2)}


def main():
    t0 = time.time()
    rng = np.random.default_rng(SEED)

    # ---- 1回分のアプリ ----
    parts, files = make_app(rng, BASE)
    fdf = pd.DataFrame(files, columns=["part", "file", "generated", "code_lines", "blank_lines", "comment_lines"])
    fdf.to_csv(DATA / "files_one_app.csv", index=False)
    one = pd.DataFrame({"part": PARTS, "hand_code": parts[:, 0].astype(int), "hand_blank": parts[:, 1].astype(int),
                        "hand_comment": parts[:, 2].astype(int), "gen_code": parts[:, 3].astype(int),
                        "gen_blank": parts[:, 4].astype(int), "gen_comment": parts[:, 5].astype(int),
                        "blank_ratio_set": np.round(parts[:, 6], 4), "comment_ratio_set": np.round(parts[:, 7], 4),
                        "has_generated": parts[:, 8].astype(int)})
    for cb in COMBOS:
        one["lines_" + combo_key(*cb)] = count(parts, *cb).astype(int)
    one["rank_all"] = ranks(count(parts, 1, 1, 1)).astype(int)
    one["rank_no_blank_comment"] = ranks(count(parts, 0, 0, 1)).astype(int)
    one["rank_code_only"] = ranks(count(parts, 0, 0, 0)).astype(int)
    one.to_csv(RES / "parts_one_app.csv", index=False)
    one_cmp = {combo_label(*cb): {k: r(v, 4) for k, v in compare(count(parts, *cb), count(parts, 0, 0, 0)).items()} for cb in COMBOS}
    one_tot = {combo_label(*cb): int(count(parts, *cb).sum()) for cb in COMBOS}

    # ---- 基本の置き方で1000回 ----
    sims = simulate(rng, BASE, REPS)
    rows = []
    for cb in COMBOS:
        s = summarize(sims[combo_key(*cb)])
        rows.append({"rule": combo_label(*cb), "blank_in": cb[0], "comment_in": cb[1], "generated_in": cb[2], **s})
    base_tab = pd.DataFrame(rows)
    base_tab.to_csv(RES / "rules_base.csv", index=False)

    # 全部の行と、空いた行・説明の行だけ除いた数え方の比べ（自動の分を入れたまま）
    all_vs = sims[combo_key(1, 1, 1)]
    # 自動の分がある部分の数の分布
    # （別の乱数で数える：部分ごとの有無は gen_prob の割合）

    # ---- 確かめ：27通り ----
    grows = []
    for cname, (clo, chi) in GRID_COMMENT.items():
        for gp in GRID_GEN:
            for ss in GRID_SIZE:
                p = dict(BASE, comment_lo=clo, comment_hi=chi, gen_prob=gp, part_size_sd=ss)
                sm = simulate(rng, p, GRID_REPS)
                for cb in [(1, 1, 1), (0, 0, 1), (1, 1, 0)]:
                    s = summarize(sm[combo_key(*cb)])
                    grows.append({"comment_range": cname, "comment_lo": clo, "comment_hi": chi, "gen_prob": gp,
                                  "part_size_sd": ss, "rule": combo_label(*cb), **s})
    grid = pd.DataFrame(grows)
    grid.to_csv(RES / "grid.csv", index=False)

    def rng_of(df, col):
        return [r(df[col].min(), 4), r(df[col].max(), 4)]

    gsum = {}
    for rule in grid.rule.unique():
        g = grid[grid.rule == rule]
        gsum[rule] = {"top_differs_pct": rng_of(g, "top_differs_pct"), "spearman_mean": rng_of(g, "spearman_mean"),
                      "pairs_flipped_pct": rng_of(g, "pairs_flipped_pct"), "total_ratio_mean": rng_of(g, "total_ratio_mean"),
                      "parts_rank_changed_mean": rng_of(g, "parts_rank_changed_mean")}
    allg = grid[grid.rule == "全部の行"]
    by_gen = {str(gp): {"top_differs_pct": rng_of(allg[allg.gen_prob == gp], "top_differs_pct"),
                        "pairs_flipped_pct": rng_of(allg[allg.gen_prob == gp], "pairs_flipped_pct")} for gp in GRID_GEN}
    by_size = {str(ss): {"top_differs_pct": rng_of(allg[allg.part_size_sd == ss], "top_differs_pct"),
                         "pairs_flipped_pct": rng_of(allg[allg.part_size_sd == ss], "pairs_flipped_pct")} for ss in GRID_SIZE}
    nb = grid[grid.rule == "空いた行・説明の行を除く"]
    nb_by_comment = {c: {"top_differs_pct": rng_of(nb[nb.comment_range == c], "top_differs_pct"),
                         "pairs_flipped_pct": rng_of(nb[nb.comment_range == c], "pairs_flipped_pct")} for c in GRID_COMMENT}
    nb_gen0 = nb[nb.gen_prob == 0]
    ng = grid[grid.rule == "自動の分を除く"]
    ng_by_comment = {c: {"top_differs_pct": rng_of(ng[ng.comment_range == c], "top_differs_pct"),
                         "pairs_flipped_pct": rng_of(ng[ng.comment_range == c], "pairs_flipped_pct")} for c in GRID_COMMENT}
    out = {"base_setting": BASE, "reps": REPS, "grid_reps": GRID_REPS,
           "one_app": {"totals": one_tot, "compare_to_code_only": one_cmp},
           "expected_total_ratio": {
               "all_lines": r(1 + (BASE["blank_lo"] + BASE["blank_hi"]) / 2 + (BASE["comment_lo"] + BASE["comment_hi"]) / 2
                              + BASE["gen_prob"] * (BASE["gen_lo"] + BASE["gen_hi"]) / 2 * (1 + BASE["gen_blank"] + BASE["gen_comment"]), 4),
               "no_generated": r(1 + (BASE["blank_lo"] + BASE["blank_hi"]) / 2 + (BASE["comment_lo"] + BASE["comment_hi"]) / 2, 4),
               "note": "置いた割合の平均からの見込み（部分の大きさの重みは入れていない）"},
           "base": {row["rule"]: {k: row[k] for k in row.index if k not in ("rule",)} for _, row in base_tab.iterrows()},
           "grid_summary": gsum, "grid_all_lines_by_gen_prob": by_gen, "grid_all_lines_by_size_sd": by_size,
           "grid_no_blank_comment_by_comment_range": nb_by_comment,
           "grid_no_generated_by_comment_range": ng_by_comment,
           "grid_no_blank_comment_gen0": {"top_differs_pct": rng_of(nb_gen0, "top_differs_pct"),
                                          "pairs_flipped_pct": rng_of(nb_gen0, "pairs_flipped_pct")},
           "note": "比べる相手はどれも「中身だけ（3つとも除く）」の数え方。top_differs は、いちばん大きい部分がちがった割合。"
                   "pairs_flipped は、部分の28組のうち上下が入れかわった組の割合。total_ratio は合計の行数の比"}
    with open(RES / "a1509_main.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)

    # ---- 図 ----
    # 図1 1回分のアプリの行の種類
    fig, ax = plt.subplots(figsize=(7.8, 4.4))
    order = np.argsort(-count(parts, 0, 0, 0))
    y = np.arange(8)
    segs = [("人が書いた中身", parts[:, 0], BLUE), ("空いた行", parts[:, 1] + parts[:, 4], LIGHT),
            ("説明の行", parts[:, 2] + parts[:, 5], GREEN), ("自動で作られた中身", parts[:, 3], ORANGE)]
    left = np.zeros(8)
    for lab, v, col in segs:
        vv = v[order]
        ax.barh(y, vv, left=left, color=col, label=lab, height=0.65)
        left = left + vv
    ax.set_yticks(y)
    ax.set_yticklabels([f"部分{PARTS[i]}（中身{one.rank_code_only[i]}位・全部{one.rank_all[i]}位）" for i in order], fontsize=9)
    ax.invert_yaxis()
    ax.set_xlim(0, left.max() * 1.05)
    ax.set_xlabel("行数")
    ax.legend(frameon=False, fontsize=8.5, loc="lower right")
    ax.set_title("同じアプリでも、何を行に数えるかで部分の大きさの順が変わる（1回分）", fontsize=11.5)
    save(fig, "a1509_one_app.png", SRC + "。中身の行の多い順に並べた")

    # 図2 数え方ごとの、いちばん大きい部分がちがう割合と入れかわる組
    fig, ax = plt.subplots(figsize=(8.6, 4.4))
    bt = base_tab[base_tab.rule != "中身だけ（3つとも除く）"].reset_index(drop=True)
    xx = np.arange(len(bt))
    ax.bar(xx - 0.2, bt.top_differs_pct, 0.4, color=BLUE, label="いちばん大きい部分がちがった回（%）")
    ax.bar(xx + 0.2, bt.pairs_flipped_pct, 0.4, color=ORANGE, label="28組のうち上下が入れかわった組（%）")
    for i in range(len(bt)):
        ax.text(i - 0.2, bt.top_differs_pct[i] + 0.6, f"{bt.top_differs_pct[i]:.1f}", ha="center", fontsize=7.5)
        ax.text(i + 0.2, bt.pairs_flipped_pct[i] + 0.6, f"{bt.pairs_flipped_pct[i]:.1f}", ha="center", fontsize=7.5)
    ax.set_xticks(xx)
    ax.set_xticklabels([s.replace("・", "・\n").replace("を除く", "\nを除く").replace("\n\n", "\n") for s in bt.rule], fontsize=8)
    ax.set_ylim(0, max(bt.top_differs_pct.max(), bt.pairs_flipped_pct.max()) * 1.2)
    ax.set_ylabel("割合（%）")
    ax.legend(frameon=False, fontsize=8.5, loc="upper right")
    ax.set_title("「中身だけ」と比べた入れかわり（1000回の平均）", fontsize=12)
    save(fig, "a1509_rules.png", SRC + "。基本の置き方、アプリを作り直して1000回")

    # 図3 27通り：全部の行で、いちばん大きい部分がちがった割合
    fig, ax = plt.subplots(figsize=(7.8, 4.3))
    cols = {0.0: LIGHT, 0.35: BLUE, 0.7: ORANGE}
    labs_c = {"narrow": "説明の割合の幅：狭い", "base": "説明の割合の幅：基本", "wide": "説明の割合の幅：広い"}
    xs = []
    xt = []
    k = 0
    for cname in GRID_COMMENT:
        for ss in GRID_SIZE:
            for j, gp in enumerate(GRID_GEN):
                v = allg[(allg.comment_range == cname) & (allg.part_size_sd == ss) & (allg.gen_prob == gp)].top_differs_pct.iloc[0]
                ax.bar(k + (j - 1) * 0.27, v, 0.27, color=cols[gp], label=f"自動の分がある部分の割合 {gp:g}" if (cname == "narrow" and ss == 0.4) else None)
            xt.append(f"{ss}\n{labs_c[cname]}" if ss == 0.8 else f"{ss}\n")
            xs.append(k)
            k += 1
    ax.set_xticks(xs)
    ax.set_xticklabels(xt, fontsize=8)
    ax.set_xlabel("上の段：部分の大きさの差（対数の標準偏差）", fontsize=9)
    ax.set_ylim(0, allg.top_differs_pct.max() * 1.2)
    ax.set_ylabel("いちばん大きい部分がちがった回（%）")
    ax.legend(frameon=False, fontsize=8, loc="upper left", ncol=3)
    ax.set_title("「全部の行」と「中身だけ」で1位がちがう割合（27通り、各300回）", fontsize=12)
    save(fig, "a1509_grid.png", SRC + "。説明の割合の幅×部分の大きさの差×自動の分の割合")

    print(base_tab.to_string())
    print(json.dumps(gsum, ensure_ascii=False))
    print(json.dumps(by_gen, ensure_ascii=False), json.dumps(nb_by_comment, ensure_ascii=False))
    print(json.dumps(ng_by_comment, ensure_ascii=False), json.dumps(by_size, ensure_ascii=False))
    print("sec", round(time.time() - t0, 1))


if __name__ == "__main__":
    main()
