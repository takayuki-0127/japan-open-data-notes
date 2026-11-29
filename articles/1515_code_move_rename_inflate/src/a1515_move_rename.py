"""1515 ファイルを別の場所に移したり名前を変えたりした変更が「全部消して全部足した」と数えられると、その月の変更の量はどれだけふくらむのか？（架空のデータ）

作成者が置いた架空のアプリのソースのファイル（部分A〜H の記号だけ）と、12か月の変更の記録。
・ファイルは600個。部分A〜H に、置いた割合で分ける。行数は真ん中180行・対数の標準偏差0.8（10〜5,000行で切る）
・ふつうの書きかえ：毎月 平均400件（でたらめに起きる数）。1件で1つのファイルに、足した行・消した行を置く
  （足した行 = 1 + 真ん中6行の対数の散らばり、消した行 = 足した行×0〜1.2 のでたらめ。ファイルの行数は足し引きで動く）
  書きかえるファイルは、行数の平方根に比べた確率で選ぶ
・まとめての整理：7月に、部分C のファイルを全部別の場所へ移す（基本）。移すときに、ファイルごとに 0〜数行の参照の行を書きかえる
  （書きかえる行数 = でたらめに起きる数（平均2））
・ばらばらの名前の変更：毎月、ファイルごとに 1% の確率で名前を変える。名前を変えるときに書きかえる行は
  でたらめに起きる数（平均3行）。さらに 30% の名前の変更では、行数の 0〜100%（真ん中50%の山の形）を書きかえる
  （消した行と同じくらいの行を足す：消した行×0.8〜1.2）
・数え方
  ①見分ける（正しい答え）：移した・名前を変えたファイルは、中で書きかえた行だけを数える
  ②全部消して全部足す：移す前の行数を「消した」、移した後の行数を「足した」に数える
  ③似ていれば移動とみなす：移す前と後で変わらなかった行 ÷ 大きい方の行数 が線（基本50%）以上なら①、未満なら②で数える
・変更の量 = 足した行 + 消した行
・確かめ：整理で移す部分の大きさ（部分の割合 5%・12%・25% 前後）×ふつうの書きかえの件数（200・400・800件/月）
  ×ファイルの行数の真ん中（80・180・400行）の27通り。それぞれ 1 回ずつ作る
seed 1515
"""
import json
import time
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from common import RES, DATA, save, BLUE, ORANGE, GRAY, INK, LIGHT, GREEN

SEED = 1515
SRC = "出典：架空のアプリのソースの変更の記録（作成者が置いた行数と変更の起き方からの乱数、seed 1515）"
PARTS = list("ABCDEFGH")
PART_W = np.array([0.18, 0.15, 0.12, 0.14, 0.10, 0.12, 0.09, 0.10])
N_FILES = 600
REORG_MONTH = 7
THRESHOLDS = [0.3, 0.5, 0.7, 0.9]


def r(x, d=2):
    return round(float(x), d) + 0.0


def make_files(rng, median, reorg_share):
    """reorg_share：整理で移す部分の大きさ。基本は部分C（12%）。確かめでは部分の割合を置き換える"""
    w = PART_W.copy()
    if reorg_share is not None:
        rest = 1 - reorg_share
        others = np.delete(w, 2)
        w = np.insert(others / others.sum() * rest, 2, reorg_share)
    part = rng.choice(8, size=N_FILES, p=w / w.sum())
    size = np.clip(np.round(median * np.exp(0.8 * rng.standard_normal(N_FILES))), 10, 5000).astype(int)
    return part, size


def simulate(seed, median=180, edits=400, reorg_share=None, keep_rows=False):
    rng = np.random.default_rng(seed)
    part, size = make_files(rng, median, reorg_share)
    size = size.astype(float)
    rows = []   # month, file, part, kind, add, del, size_before, size_after, keep
    for m in range(1, 13):
        n_e = rng.poisson(edits)
        p = np.sqrt(size); p = p / p.sum()
        fs = rng.choice(N_FILES, size=n_e, p=p)
        for f in fs:
            a = int(1 + np.round(6 * np.exp(0.9 * rng.standard_normal())))
            d = int(min(np.round(a * rng.uniform(0, 1.2)), size[f] - 1))
            b = size[f]
            size[f] = b + a - d
            rows.append((m, f, part[f], "edit", a, d, b, size[f], b - d))
        moved = set()
        if m == REORG_MONTH:
            for f in np.where(part == 2)[0]:
                k = int(min(rng.poisson(2), size[f] - 1))
                b = size[f]
                rows.append((m, f, part[f], "reorg", k, k, b, b, b - k))
                moved.add(f)
        ren = np.where(rng.random(N_FILES) < 0.01)[0]
        for f in ren:
            if f in moved:
                continue
            b = size[f]
            d = rng.poisson(3)
            if rng.random() < 0.3:
                d += int(np.round(rng.beta(2, 2) * b))
            d = int(min(d, b - 1))
            a = int(np.round(d * rng.uniform(0.8, 1.2)))
            size[f] = b - d + a
            rows.append((m, f, part[f], "rename", a, d, b, size[f], b - d))
    df = pd.DataFrame(rows, columns=["month", "file", "part", "kind", "add", "del", "size_before", "size_after", "kept"])
    df["true"] = df["add"] + df["del"]
    mv = df["kind"] != "edit"
    df["whole"] = np.where(mv, df["size_before"] + df["size_after"], df["true"])
    df["sim"] = np.where(mv, df["kept"] / np.maximum(df["size_before"], df["size_after"]), 1.0)
    for t in THRESHOLDS:
        df[f"sim{int(t*100)}"] = np.where(mv & (df["sim"] < t), df["whole"], df["true"])
    return df


def monthly(df):
    cols = ["true", "whole"] + [f"sim{int(t*100)}" for t in THRESHOLDS]
    g = df.groupby("month")[cols].sum()
    return g


def main():
    t0 = time.time()
    df = simulate(SEED, keep_rows=True)
    g = monthly(df)
    mv = df["kind"] != "edit"

    # 式どおりの確かめ：②−① = 移したファイルの（前の行数＋後の行数）−（中で書きかえた行）の合計
    extra = (df.loc[mv, "size_before"] + df.loc[mv, "size_after"] - df.loc[mv, "true"]).sum()
    assert abs((g["whole"].sum() - g["true"].sum()) - extra) < 1e-6

    mon = pd.DataFrame({
        "month": g.index,
        "true_lines": g["true"].astype(int).values,
        "whole_lines": g["whole"].astype(int).values,
        "sim50_lines": g["sim50"].astype(int).values,
        "whole_ratio": [r(x, 3) for x in (g["whole"] / g["true"]).values],
        "sim50_ratio": [r(x, 3) for x in (g["sim50"] / g["true"]).values],
        "n_edit": df[~mv].groupby("month").size().reindex(g.index, fill_value=0).values,
        "n_reorg": df[df["kind"] == "reorg"].groupby("month").size().reindex(g.index, fill_value=0).values,
        "n_rename": df[df["kind"] == "rename"].groupby("month").size().reindex(g.index, fill_value=0).values,
    })
    mon.to_csv(RES / "monthly.csv", index=False)

    tot = g.sum()
    reorg = df[df["kind"] == "reorg"]; ren = df[df["kind"] == "rename"]
    other = g.drop(index=REORG_MONTH)

    # 似ていれば移動とみなす：線ごと
    thr_rows = []
    for t in THRESHOLDS:
        c = f"sim{int(t*100)}"
        ren_miss = (ren["sim"] < t).mean() * 100
        reorg_miss = (reorg["sim"] < t).mean() * 100
        thr_rows.append({"threshold_pct": int(t * 100), "year_ratio": r(tot[c] / tot["true"], 3),
                         "reorg_month_ratio": r(g.loc[REORG_MONTH, c] / g.loc[REORG_MONTH, "true"], 3),
                         "other_months_ratio": r(other[c].sum() / other["true"].sum(), 3),
                         "rename_counted_whole_pct": r(ren_miss, 2), "reorg_counted_whole_pct": r(reorg_miss, 2)})
    thr = pd.DataFrame(thr_rows)
    thr.to_csv(RES / "by_threshold.csv", index=False)

    # ファイルごとの1年の変更の量の上位20
    fy = df.groupby("file")[["true", "whole"]].sum()
    moved_files = set(df.loc[mv, "file"])
    top_true = fy["true"].sort_values(ascending=False, kind="mergesort").index[:20]
    top_whole = fy["whole"].sort_values(ascending=False, kind="mergesort").index[:20]
    top = {"overlap_top20": int(len(set(top_true) & set(top_whole))),
           "moved_in_top20_true": int(sum(f in moved_files for f in top_true)),
           "moved_in_top20_whole": int(sum(f in moved_files for f in top_whole)),
           "renamed_in_top20_true": int(sum(f in set(df.loc[df["kind"] == "rename", "file"]) for f in top_true))}

    base = {
        "n_files": N_FILES, "n_edit_records": int((~mv).sum()), "n_reorg_files": int(len(reorg)), "n_rename_files": int(len(ren)),
        "reorg_part": "C", "reorg_month": REORG_MONTH,
        "reorg_files_lines": int(reorg["size_before"].sum()), "reorg_rewritten_lines": int(reorg["true"].sum()),
        "year_true": int(tot["true"]), "year_whole": int(tot["whole"]), "year_sim50": int(tot["sim50"]),
        "year_whole_ratio": r(tot["whole"] / tot["true"], 3), "year_sim50_ratio": r(tot["sim50"] / tot["true"], 3),
        "reorg_month_true": int(g.loc[REORG_MONTH, "true"]), "reorg_month_whole": int(g.loc[REORG_MONTH, "whole"]),
        "reorg_month_whole_ratio": r(g.loc[REORG_MONTH, "whole"] / g.loc[REORG_MONTH, "true"], 3),
        "reorg_month_sim50_ratio": r(g.loc[REORG_MONTH, "sim50"] / g.loc[REORG_MONTH, "true"], 3),
        "other_months_whole_ratio": r(other["whole"].sum() / other["true"].sum(), 3),
        "other_months_whole_ratio_min": r((other["whole"] / other["true"]).min(), 3),
        "other_months_whole_ratio_max": r((other["whole"] / other["true"]).max(), 3),
        "biggest_month_true": int(g["true"].idxmax()), "biggest_month_whole": int(g["whole"].idxmax()),
        "reorg_month_share_of_year_true_pct": r(g.loc[REORG_MONTH, "true"] / tot["true"] * 100, 2),
        "reorg_month_share_of_year_whole_pct": r(g.loc[REORG_MONTH, "whole"] / tot["whole"] * 100, 2),
        "reorg_month_vs_true_median_month": r(g.loc[REORG_MONTH, "whole"] / g["true"].median(), 3),
        "moved_share_of_whole_pct": r((df.loc[mv, "whole"].sum()) / tot["whole"] * 100, 2),
        "moved_share_of_true_pct": r((df.loc[mv, "true"].sum()) / tot["true"] * 100, 2),
        "rename_whole_ratio": r(ren["whole"].sum() / ren["true"].sum(), 3),
        "reorg_whole_ratio": r(reorg["whole"].sum() / reorg["true"].sum(), 3),
        "net_true": int((df["add"] - df["del"]).sum()),
        "net_whole": int((df["size_after"] - df["size_before"]).where(mv, df["add"] - df["del"]).sum()),
        "formula_extra_lines": int(extra),
        "top20_files": top,
    }

    # 確かめ：27通り
    grid = []
    i = 0
    for share in [0.05, 0.12, 0.25]:
        for ed in [200, 400, 800]:
            for med in [80, 180, 400]:
                i += 1
                d = simulate(SEED + 100 + i, median=med, edits=ed, reorg_share=share)
                gg = monthly(d); tt = gg.sum(); oth = gg.drop(index=REORG_MONTH)
                grid.append({"reorg_share": share, "edits_per_month": ed, "median_lines": med,
                             "n_reorg_files": int((d["kind"] == "reorg").sum()),
                             "reorg_month_whole_ratio": r(gg.loc[REORG_MONTH, "whole"] / gg.loc[REORG_MONTH, "true"], 3),
                             "year_whole_ratio": r(tt["whole"] / tt["true"], 3),
                             "other_months_whole_ratio": r(oth["whole"].sum() / oth["true"].sum(), 3),
                             "year_sim50_ratio": r(tt["sim50"] / tt["true"], 3),
                             "reorg_month_sim50_ratio": r(gg.loc[REORG_MONTH, "sim50"] / gg.loc[REORG_MONTH, "true"], 3),
                             "biggest_month_whole_is_reorg": int(gg["whole"].idxmax() == REORG_MONTH),
                             "biggest_month_true_is_reorg": int(gg["true"].idxmax() == REORG_MONTH)})
    grid = pd.DataFrame(grid)
    grid.to_csv(RES / "grid.csv", index=False)

    def rng_(c):
        return [r(grid[c].min(), 3), r(grid[c].max(), 3)]
    gs = {"reorg_month_whole_ratio": rng_("reorg_month_whole_ratio"), "year_whole_ratio": rng_("year_whole_ratio"),
          "other_months_whole_ratio": rng_("other_months_whole_ratio"), "year_sim50_ratio": rng_("year_sim50_ratio"),
          "reorg_month_sim50_ratio": rng_("reorg_month_sim50_ratio"),
          "biggest_month_whole_is_reorg_count": int(grid["biggest_month_whole_is_reorg"].sum()),
          "biggest_month_true_is_reorg_count": int(grid["biggest_month_true_is_reorg"].sum()),
          "reorg_month_whole_ratio_by_share": {str(s): rng_x for s, rng_x in
                                               ((s, [r(grid.loc[grid.reorg_share == s, "reorg_month_whole_ratio"].min(), 3),
                                                     r(grid.loc[grid.reorg_share == s, "reorg_month_whole_ratio"].max(), 3)])
                                                for s in [0.05, 0.12, 0.25])}}

    out = {"base": base, "by_threshold": thr_rows, "grid_summary": gs}
    with open(RES / "a1515_main.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)

    # データ
    dd = df[["month", "file", "part", "kind", "add", "del", "size_before", "size_after", "true", "whole", "sim"]].copy()
    dd["part"] = dd["part"].map(lambda k: PARTS[k])
    dd["file"] = dd["file"].map(lambda k: f"f{k:03d}")
    dd["sim"] = dd["sim"].round(4)
    dd["size_before"] = dd["size_before"].astype(int); dd["size_after"] = dd["size_after"].astype(int)
    dd["whole"] = dd["whole"].astype(int)
    dd.to_csv(DATA / "change_records.csv", index=False)

    # 図1：月ごとの変更の量
    fig, ax = plt.subplots(figsize=(8.2, 4.2))
    x = np.arange(1, 13)
    ax.bar(x - 0.2, g["true"] / 1000, 0.4, color=BLUE, label="①移動を見分ける（正しい答え）")
    ax.bar(x + 0.2, g["whole"] / 1000, 0.4, color=ORANGE, label="②全部消して全部足す")
    ax.set_xticks(x); ax.set_xticklabels([f"{m}月" for m in x])
    ax.set_ylabel("足した行＋消した行（千行）"); ax.set_ylim(0, None)
    ax.set_title(f"7月（部分Cを移した月）は②で{base['reorg_month_whole_ratio']}倍に数えられた")
    ax.legend(frameon=False, fontsize=9, loc="upper left")
    save(fig, "a1515_monthly.png", SRC)

    # 図2：線の高さと、名前の変更を「全部消して全部足す」に数えた割合（行数の大きさごと）
    fig, axs = plt.subplots(1, 2, figsize=(9.6, 3.9))
    ax = axs[0]
    ax.bar([f"{t}%" for t in thr["threshold_pct"]], thr["year_ratio"], color=BLUE)
    ax.axhline(1, color=GRAY, lw=1)
    for i_, v in enumerate(thr["year_ratio"]):
        ax.text(i_, v, f"{v}", ha="center", va="bottom", fontsize=9)
    ax.set_ylim(0, max(thr["year_ratio"].max(), base["year_whole_ratio"]) * 1.15)
    ax.set_xlabel("移動とみなす線（変わらなかった行の割合）"); ax.set_ylabel("1年の量 ÷ 正しい答え（倍）")
    ax.set_title(f"③の1年の量（②は{base['year_whole_ratio']}倍）", fontsize=11)
    ax = axs[1]
    ax.bar([f"{t}%" for t in thr["threshold_pct"]], thr["rename_counted_whole_pct"], color=ORANGE)
    for i_, v in enumerate(thr["rename_counted_whole_pct"]):
        ax.text(i_, v, f"{v}%", ha="center", va="bottom", fontsize=9)
    ax.set_ylim(0, 100); ax.set_ylabel("「全部消して全部足す」に数えた割合（%）")
    ax.set_xlabel("移動とみなす線（変わらなかった行の割合）")
    ax.set_title(f"名前の変更{base['n_rename_files']}件のうち（7月の整理は0%）", fontsize=11)
    fig.tight_layout()
    save(fig, "a1515_threshold.png", SRC)

    # 図3：27通りの7月のふくらみ
    fig, ax = plt.subplots(figsize=(8.2, 4.2))
    lab = [f"{int(s*100)}%" for s in grid["reorg_share"]]
    xs = np.arange(len(grid))
    cols = {0.05: LIGHT, 0.12: BLUE, 0.25: INK}
    ax.bar(xs, grid["reorg_month_whole_ratio"], color=[cols[s] for s in grid["reorg_share"]])
    ax.set_xticks(xs); ax.set_xticklabels([f"{e}/{m}" for e, m in zip(grid["edits_per_month"], grid["median_lines"])], rotation=90, fontsize=7)
    ax.set_xlabel("ふつうの書きかえの件数（月）／ファイルの行数の真ん中（行）")
    ax.set_ylabel("7月の量 ÷ 正しい答え（倍）"); ax.set_ylim(0, None)
    from matplotlib.patches import Patch
    ax.legend(handles=[Patch(color=c, label=f"移す部分 {int(s*100)}%前後") for s, c in cols.items()], frameon=False, fontsize=9)
    ax.set_title(f"27通りで、②の7月は{gs['reorg_month_whole_ratio'][0]}〜{gs['reorg_month_whole_ratio'][1]}倍")
    save(fig, "a1515_grid.png", SRC, y=-0.08)

    print(json.dumps(base, ensure_ascii=False, indent=1))
    print(thr.to_string()); print(json.dumps(gs, ensure_ascii=False))
    print("sec", round(time.time() - t0, 1))


if __name__ == "__main__":
    main()
