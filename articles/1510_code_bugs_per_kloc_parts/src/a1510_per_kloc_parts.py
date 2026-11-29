"""1510 千行あたりのバグ数で、大きさの違うコードの部分どうしを比べると、作りの確かな部分をどれだけ当てられるのか？（架空のデータ）

架空のアプリの部分A〜H（大きさが大きく違う8つ）。部分ごとに人が書いた中身の行・空いた行・説明の行・
自動で作られたコードの行と、作りの確かさ（作りこまれるバグの起こりやすさ）を作成者が置く。
作りこまれたバグは「確かさ×中身の千行（の β 乗）」を平均にした件数の乱数、見つかるバグはどの部分も同じ確率 0.7 で引く。
次の物差しで並べたとき、置いた確かさの順をどれだけ当てるかを数える。
 ① 見つかったバグ÷全部の行（千行）
 ② 見つかったバグ÷中身の行（千行）
 ③ ②を全体の率に寄せたもの（(見つかったバグ＋5千行分×全体の率)÷(中身の千行＋5)）
 ④ 作りこまれたバグ÷中身の行（実際には分からない、比べるための値）
"""
import json
import time
import itertools
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from common import RES, DATA, save, BLUE, ORANGE, GRAY, INK, LIGHT, GREEN

SEED = 1510
SRC = "出典：架空のアプリの部分A〜Hのコードとバグ（作成者が置いた大きさ・確かさ・見つかる確率からの乱数、seed 1510）"
PARTS = list("ABCDEFGH")
NP = 8
BASE = {"part_median_lines": 8000, "part_size_sd": 1.0, "part_min": 500, "part_max": 200000,
        "blank_lo": 0.10, "blank_hi": 0.25, "comment_lo": 0.05, "comment_hi": 0.60,
        "gen_prob": 0.35, "gen_lo": 0.5, "gen_hi": 4.0,
        "bugs_per_kloc": 2.0, "beta": 1.0, "quality_sd": 0.3, "find_prob": 0.7, "shrink_kloc": 5.0}
REPS = 4000
GRID_REPS = 600
GRID_SIZE = [0.5, 1.0, 1.5]
GRID_BETA = [0.8, 1.0, 1.2]
GRID_Q = [0.15, 0.3, 0.6]
SHRINK_W = [0, 1, 2, 5, 10, 20, 50, 200]
MEAS = ["m1_per_kloc_all_lines", "m2_per_kloc_code_lines", "m3_shrunk", "m4_true_bugs_per_kloc"]
MLAB = {"m1_per_kloc_all_lines": "① 見つかったバグ÷全部の行",
        "m2_per_kloc_code_lines": "② 見つかったバグ÷中身の行",
        "m3_shrunk": "③ ②を全体の率に寄せる（5千行分）",
        "m4_true_bugs_per_kloc": "④ 作りこまれたバグ÷中身の行（分からない値）"}


def r(x, d=4):
    return round(float(x), d)


def make(rng, p, reps, equal_quality=False):
    n = (reps, NP)
    H = np.clip(p["part_median_lines"] * np.exp(rng.normal(0, p["part_size_sd"], n)), p["part_min"], p["part_max"])
    H = np.round(H)
    blank = rng.poisson(rng.uniform(p["blank_lo"], p["blank_hi"], n) * H)
    comm = rng.poisson(rng.uniform(p["comment_lo"], p["comment_hi"], n) * H)
    gen = (rng.random(n) < p["gen_prob"]) * np.round(H * rng.uniform(p["gen_lo"], p["gen_hi"], n))
    allines = H + blank + comm + gen * 1.05
    q = np.ones(n) if equal_quality else np.exp(rng.normal(0, p["quality_sd"], n))
    lam = p["bugs_per_kloc"] * q * 8.0 * (H / 8000.0) ** p["beta"]
    true = rng.poisson(lam)
    found = rng.binomial(true, p["find_prob"])
    kH, kA = H / 1000, allines / 1000
    R = found.sum(1, keepdims=True) / kH.sum(1, keepdims=True)
    m = {"m1_per_kloc_all_lines": found / kA, "m2_per_kloc_code_lines": found / kH,
         "m3_shrunk": (found + p["shrink_kloc"] * R) / (kH + p["shrink_kloc"]),
         "m4_true_bugs_per_kloc": true / kH}
    return {"H": H, "all": allines, "q": q, "true": true, "found": found, "m": m}


def rank_rows(x):
    return pd.DataFrame(x).rank(axis=1, method="average").to_numpy()


def best_hit(meas, q):
    """いちばん確かな（q がいちばん小さい）部分を、物差しのいちばん小さい部分として当てた割合（同じ値は等分）"""
    tb = np.argmin(q, 1)
    mn = meas.min(1, keepdims=True)
    tie = np.isclose(meas, mn)
    return (tie[np.arange(len(q)), tb] / tie.sum(1)).mean()


def spearman_rows(a, b):
    ra, rb = rank_rows(a), rank_rows(b)
    ra = ra - ra.mean(1, keepdims=True)
    rb = rb - rb.mean(1, keepdims=True)
    den = np.sqrt((ra ** 2).sum(1) * (rb ** 2).sum(1))
    out = np.where(den > 0, (ra * rb).sum(1) / np.where(den > 0, den, 1), 0.0)
    return out


def pair_agree(meas, q):
    tot = 0.0
    for i, j in itertools.combinations(range(NP), 2):
        sm = np.sign(meas[:, i] - meas[:, j])
        sq = np.sign(q[:, i] - q[:, j])
        tot = tot + np.where(sm == 0, 0.5, (sm == sq).astype(float))
    return (tot / 28).mean()


def size_rank_of_extreme(meas, H, which="min"):
    """物差しで1番（いちばん少ない）になった部分が、大きさで何番目に小さい部分か（同じ値は等分）"""
    sr = rank_rows(H)  # 1 がいちばん小さい
    ext = meas.min(1, keepdims=True) if which == "min" else meas.max(1, keepdims=True)
    tie = np.isclose(meas, ext)
    w = tie / tie.sum(1, keepdims=True)
    out = np.zeros(NP)
    for k in range(1, NP + 1):
        out[k - 1] = (w * (np.round(sr) == k)).sum(1).mean()
    return out


def evaluate(s):
    q = s["q"]
    res = {}
    for k in MEAS:
        mm = s["m"][k]
        res[k] = {"best_hit_pct": r(best_hit(mm, q) * 100, 2), "spearman": r(spearman_rows(mm, q).mean(), 4),
                  "pairs_agree_pct": r(pair_agree(mm, q) * 100, 2)}
        sb = size_rank_of_extreme(mm, s["H"], "min")
        sw = size_rank_of_extreme(mm, s["H"], "max")
        res[k]["best_is_2_smallest_pct"] = r((sb[0] + sb[1]) * 100, 2)
        res[k]["worst_is_2_smallest_pct"] = r((sw[0] + sw[1]) * 100, 2)
    return res


def main():
    t0 = time.time()
    rng = np.random.default_rng(SEED)

    # ---- 1回分 ----
    one = make(rng, BASE, 1)
    od = pd.DataFrame({"part": PARTS, "code_lines": one["H"][0].astype(int), "all_lines": np.round(one["all"][0]).astype(int),
                       "quality_set": np.round(one["q"][0], 4), "true_bugs": one["true"][0], "found_bugs": one["found"][0]})
    for k in MEAS:
        od[k] = np.round(one["m"][k][0], 4)
    od["rank_quality"] = od.quality_set.rank(method="min").astype(int)
    od["rank_m1"] = od.m1_per_kloc_all_lines.rank(method="min").astype(int)
    od["rank_m2"] = od.m2_per_kloc_code_lines.rank(method="min").astype(int)
    od["rank_m3"] = od.m3_shrunk.rank(method="min").astype(int)
    od.to_csv(DATA / "parts_one_draw.csv", index=False)

    # ---- 基本 ----
    s = make(rng, BASE, REPS)
    base = evaluate(s)
    pd.DataFrame([{"measure": MLAB[k], "key": k, **v} for k, v in base.items()]).to_csv(RES / "measures_base.csv", index=False)
    # 大きさの順ごとの「いちばん確か」と出た割合（基本）
    sb2 = size_rank_of_extreme(s["m"]["m2_per_kloc_code_lines"], s["H"], "min")
    sw2 = size_rank_of_extreme(s["m"]["m2_per_kloc_code_lines"], s["H"], "max")
    sbq = size_rank_of_extreme(s["q"], s["H"], "min")
    zero_found_small = float((s["found"] == 0).mean() * 100)
    # 確かさを全部同じに置く
    e = make(rng, BASE, REPS, equal_quality=True)
    eq_rows = []
    for k in MEAS:
        sb = size_rank_of_extreme(e["m"][k], e["H"], "min")
        sw = size_rank_of_extreme(e["m"][k], e["H"], "max")
        for i in range(NP):
            eq_rows.append({"measure": MLAB[k], "key": k, "size_rank_from_smallest": i + 1,
                            "share_best_pct": r(sb[i] * 100, 2), "share_worst_pct": r(sw[i] * 100, 2)})
    eqdf = pd.DataFrame(eq_rows)
    eqdf.to_csv(RES / "equal_quality_size_rank.csv", index=False)
    m2r = e["m"]["m2_per_kloc_code_lines"]
    ratio = m2r.max(1) / np.maximum(m2r.min(1), 1e-9)
    eq_sum = {"m2_best_is_2_smallest_pct": r(eqdf[(eqdf.key == "m2_per_kloc_code_lines") & (eqdf.size_rank_from_smallest <= 2)].share_best_pct.sum(), 2),
              "m2_worst_is_2_smallest_pct": r(eqdf[(eqdf.key == "m2_per_kloc_code_lines") & (eqdf.size_rank_from_smallest <= 2)].share_worst_pct.sum(), 2),
              "m3_best_is_2_smallest_pct": r(eqdf[(eqdf.key == "m3_shrunk") & (eqdf.size_rank_from_smallest <= 2)].share_best_pct.sum(), 2),
              "m3_worst_is_2_smallest_pct": r(eqdf[(eqdf.key == "m3_shrunk") & (eqdf.size_rank_from_smallest <= 2)].share_worst_pct.sum(), 2),
              "m2_min_zero_pct": r((m2r.min(1) == 0).mean() * 100, 2),
              "m2_max_over_min_median": r(np.median(np.where(m2r.min(1) > 0, ratio, np.nan)[m2r.min(1) > 0]), 3),
              "m2_max_over_min_ge2_pct_of_nonzero": r((ratio[m2r.min(1) > 0] >= 2).mean() * 100, 2),
              "even_share_pct": r(100 / NP * 2, 2)}
    # ① と ② で「いちばん確か」が違う部分になった割合（基本）
    def argmin_unique(x):
        return np.argmin(x, 1)
    m1_vs_m2_best_differs = float((argmin_unique(s["m"]["m1_per_kloc_all_lines"]) != argmin_unique(s["m"]["m2_per_kloc_code_lines"])).mean() * 100)
    m1m2_spear = float(spearman_rows(s["m"]["m1_per_kloc_all_lines"], s["m"]["m2_per_kloc_code_lines"]).mean())

    # ---- 寄せる重さを変える（基本の置き方、同じ乱数の部分で） ----
    wrows = []
    kH = s["H"] / 1000
    Rw = s["found"].sum(1, keepdims=True) / kH.sum(1, keepdims=True)
    for w in SHRINK_W:
        mm = (s["found"] + w * Rw) / (kH + w)
        sb = size_rank_of_extreme(mm, s["H"], "min")
        wrows.append({"shrink_kloc": w, "best_hit_pct": r(best_hit(mm, s["q"]) * 100, 2),
                      "spearman": r(spearman_rows(mm, s["q"]).mean(), 4), "best_is_2_smallest_pct": r((sb[0] + sb[1]) * 100, 2)})
    shrink = pd.DataFrame(wrows)
    shrink.to_csv(RES / "shrink_weight.csv", index=False)

    # ---- 27通り ----
    grows = []
    for ss in GRID_SIZE:
        for b in GRID_BETA:
            for qs in GRID_Q:
                p = dict(BASE, part_size_sd=ss, beta=b, quality_sd=qs)
                g = make(rng, p, GRID_REPS)
                ev = evaluate(g)
                row = {"part_size_sd": ss, "beta": b, "quality_sd": qs}
                for k in MEAS:
                    for kk, vv in ev[k].items():
                        row[f"{k}__{kk}"] = vv
                grows.append(row)
    grid = pd.DataFrame(grows)
    grid.to_csv(RES / "grid.csv", index=False)

    def rg(df, col):
        return [r(df[col].min(), 4), r(df[col].max(), 4)]

    gsum = {k: {"best_hit_pct": rg(grid, f"{k}__best_hit_pct"), "spearman": rg(grid, f"{k}__spearman"),
                "best_is_2_smallest_pct": rg(grid, f"{k}__best_is_2_smallest_pct")} for k in MEAS}
    gsum["m3_minus_m2_spearman"] = rg(grid.assign(d=grid["m3_shrunk__spearman"] - grid["m2_per_kloc_code_lines__spearman"]), "d")
    gsum["m3_over_m2_spearman_count"] = int((grid["m3_shrunk__spearman"] > grid["m2_per_kloc_code_lines__spearman"]).sum())
    gsum["m2_over_m1_spearman_count"] = int((grid["m2_per_kloc_code_lines__spearman"] > grid["m1_per_kloc_all_lines__spearman"]).sum())
    gsum["by_beta_m2_best_is_2_smallest"] = {str(b): rg(grid[grid.beta == b], "m2_per_kloc_code_lines__best_is_2_smallest_pct") for b in GRID_BETA}
    gsum["by_beta_m3_best_is_2_smallest"] = {str(b): rg(grid[grid.beta == b], "m3_shrunk__best_is_2_smallest_pct") for b in GRID_BETA}
    gsum["by_beta_m2_spearman"] = {str(b): rg(grid[grid.beta == b], "m2_per_kloc_code_lines__spearman") for b in GRID_BETA}
    gsum["by_beta_m4_spearman"] = {str(b): rg(grid[grid.beta == b], "m4_true_bugs_per_kloc__spearman") for b in GRID_BETA}
    gsum["by_size_m2_best_hit"] = {str(x): rg(grid[grid.part_size_sd == x], "m2_per_kloc_code_lines__best_hit_pct") for x in GRID_SIZE}
    gsum["by_q_m2_best_hit"] = {str(x): rg(grid[grid.quality_sd == x], "m2_per_kloc_code_lines__best_hit_pct") for x in GRID_Q}

    out = {"base_setting": BASE, "reps": REPS, "grid_reps": GRID_REPS,
           "one_draw": od.to_dict(orient="records"),
           "base": base, "base_size_rank_of_best_m2_pct": [r(v * 100, 2) for v in sb2],
           "base_size_rank_of_worst_m2_pct": [r(v * 100, 2) for v in sw2],
           "base_size_rank_of_true_best_pct": [r(v * 100, 2) for v in sbq],
           "base_true_best_is_2_smallest_pct": r((sbq[0] + sbq[1]) * 100, 2),
           "base_found_zero_part_pct": r(zero_found_small, 2),
           "base_m1_vs_m2_best_differs_pct": r(m1_vs_m2_best_differs, 2), "base_m1_m2_spearman": r(m1m2_spear, 4),
           "equal_quality": eq_sum, "shrink_weight": shrink.to_dict(orient="records"), "grid_summary": gsum,
           "note": "best_hit はいちばん確かな部分を当てた割合（でたらめなら12.5%）。spearman は置いた確かさの順との順位相関。"
                   "best_is_2_smallest は「いちばん確か」と出た部分が大きさで小さい方の2つだった割合（大きさと関係なければ25%）。size_rank は1がいちばん小さい部分"}
    with open(RES / "a1510_main.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)

    # ---- 図 ----
    # 図1 1回分：中身の行と千行あたり
    fig, ax = plt.subplots(figsize=(7.6, 4.4))
    ax.scatter(od.code_lines, od.m2_per_kloc_code_lines, s=60, color=BLUE, zorder=3, label="② 見つかったバグ÷中身の千行")
    ax.scatter(od.code_lines, od.m1_per_kloc_all_lines, s=40, color=ORANGE, marker="s", zorder=3, label="① 見つかったバグ÷全部の千行")
    for _, row in od.iterrows():
        ax.annotate(f"{row.part}（確かさ{row.rank_quality}位）", (row.code_lines, row.m2_per_kloc_code_lines),
                    xytext=(6, 4), textcoords="offset points", fontsize=8.5)
    ax.set_xscale("log")
    from matplotlib.ticker import FuncFormatter, NullFormatter
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:,.0f}"))
    ax.xaxis.set_minor_formatter(FuncFormatter(lambda v, _: f"{v:,.0f}" if round(v / 10 ** np.floor(np.log10(v))) in (2, 3, 5) else ""))
    ax.tick_params(axis="x", which="minor", labelsize=8)
    ax.set_xlabel("部分の中身の行（対数の目盛り）")
    ax.set_ylabel("千行あたりの見つかったバグ（件）")
    ax.set_ylim(0, max(od.m2_per_kloc_code_lines.max(), od.m1_per_kloc_all_lines.max()) * 1.2)
    ax.legend(frameon=False, fontsize=8.5, loc="upper right")
    ax.set_title("1回分の8つの部分（確かさ1位＝作りこまれるバグがいちばん少ないと置いた部分）", fontsize=10.5)
    save(fig, "a1510_one_draw.png", SRC)

    # 図2 物差しごとの当たり
    fig, ax = plt.subplots(figsize=(7.6, 4.2))
    xx = np.arange(4)
    hits = [base[k]["best_hit_pct"] for k in MEAS]
    small = [base[k]["best_is_2_smallest_pct"] for k in MEAS]
    ax.bar(xx - 0.2, hits, 0.4, color=BLUE, label="いちばん確かな部分を当てた割合（%）")
    ax.bar(xx + 0.2, small, 0.4, color=ORANGE, label="「いちばん確か」が小さい方の2つの部分だった割合（%）")
    for i in range(4):
        ax.text(i - 0.2, hits[i] + 0.8, f"{hits[i]:.1f}", ha="center", fontsize=8)
        ax.text(i + 0.2, small[i] + 0.8, f"{small[i]:.1f}", ha="center", fontsize=8)
    ax.axhline(12.5, color=GRAY, lw=0.8, ls="--", label="でたらめに選んだときの当たり（12.5%）")
    ax.axhline(25, color=GRAY, lw=0.8, ls=":", label="大きさと関係なく選んだときの小さい方の2つ（25%）")
    ax.set_xticks(xx)
    ax.set_xticklabels(["① ÷全部の行", "② ÷中身の行", "③ ②を全体の率に\n寄せる", "④ 作りこまれた\nバグ÷中身の行"], fontsize=8.5)
    ax.set_ylim(0, max(max(hits), max(small)) * 1.45)
    ax.set_ylabel("割合（%）")
    ax.legend(frameon=False, fontsize=8, loc="upper left")
    ax.set_title(f"物差しごとの当たり（基本の置き方、{REPS}回）", fontsize=12)
    save(fig, "a1510_hit.png", SRC)

    # 図3 確かさを同じに置いたとき、いちばん確か・いちばん悪いと出た部分の大きさの順
    fig, axs = plt.subplots(1, 2, figsize=(8.4, 3.9), sharey=True)
    for ax, key, ttl in [(axs[0], "m2_per_kloc_code_lines", "② 見つかったバグ÷中身の行"), (axs[1], "m3_shrunk", "③ 全体の率に寄せる")]:
        sub = eqdf[eqdf.key == key]
        ax.bar(sub.size_rank_from_smallest - 0.2, sub.share_best_pct, 0.4, color=BLUE, label="いちばん確かと出た")
        ax.bar(sub.size_rank_from_smallest + 0.2, sub.share_worst_pct, 0.4, color=ORANGE, label="いちばん悪いと出た")
        ax.axhline(12.5, color=GRAY, lw=0.8, ls="--")
        ax.set_xticks(range(1, 9))
        ax.set_xlabel("部分の大きさの順（1がいちばん小さい）")
        ax.set_title(ttl, fontsize=10.5)
    axs[0].set_ylabel("割合（%）")
    axs[0].set_ylim(0, eqdf[eqdf.key.isin(["m2_per_kloc_code_lines", "m3_shrunk"])][["share_best_pct", "share_worst_pct"]].max().max() * 1.15)
    axs[0].legend(frameon=False, fontsize=8.5)
    fig.suptitle("確かさを全部の部分で同じに置くと、②では両端に小さい部分が出やすい（破線は12.5%）", fontsize=11.5, y=1.04)
    save(fig, "a1510_equal_quality.png", SRC + f"。確かさを同じに置いて{REPS}回", y=-0.04)

    print(json.dumps(base, ensure_ascii=False, indent=0))
    print(json.dumps(eq_sum, ensure_ascii=False))
    print(json.dumps(gsum, ensure_ascii=False))
    print(od.to_string())
    print("best size rank m2", out["base_size_rank_of_best_m2_pct"], "true", out["base_size_rank_of_true_best_pct"])
    print("m1 vs m2 differs", m1_vs_m2_best_differs, m1m2_spear, "zero", zero_found_small)
    print(shrink.to_string())
    print("sec", round(time.time() - t0, 1))


if __name__ == "__main__":
    main()
