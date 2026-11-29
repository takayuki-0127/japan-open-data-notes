"""1519 枝分かれして作った変更を本線に取りこむと、同じ変更が2回数えられて、月ごとの変更の量はどれだけ多く出るのか？（架空のデータ）

作成者が置いた架空のアプリの変更の記録（人の名前は持たせない）。1年（365日、月の日数は平年どおり、平日だけ変更がある）と、
その前後60日を動かし、1年の分だけを数える。
・1件の変更の行数（足した行＋消した行）は中央値30行・対数の標準偏差1.0（1〜2,000行で切る）
・月ごとの作業の多さ（8月と12月を少なめ）：1月から 1.0, 1.0, 1.1, 1.0, 0.9, 1.0, 1.0, 0.6, 1.0, 1.1, 1.0, 0.7
・枝分かれ：平日1日あたり平均0.8本（でたらめな本数）が本線から分かれる。続く平日の日数は平均 L 日（基本8日、幾何の形）で、
  8%の枝は4倍長い。枝の中では平日1日あたり平均1.5件の変更。最後の日の終わりに本線へ取りこむ（取りこみの記録は、
  枝で足した行・消した行をまとめて1件に持つ）
・本線へ直に入れる変更は、枝の中の行の割合が p（基本60%）になるように1日あたりの件数を置く
・本線の変更を枝に取りこみ直す（追いつく）：枝の続く平日に、10日あたり平均 s 回（基本1回）。取りこみ直しの記録は、
  前に分かれた日（または前に取りこみ直した日）から前の日までに本線に入った行をすべて持つ。基本は0回、もう1つの場面として10日に1回（同じ乱数で、取りこみ直しだけを足す）
・本当の変更の量：書いた日に、1件の変更を1回だけ数えた行
・数え方 ① 記録をすべて足す（取りこみの記録・取りこみ直しの記録も入れる）
        ② 取りこみの記録と取りこみ直しの記録を除いて足す（作りどおり、本当の量と同じになる）
        ③ 本線の歩みだけを足す（本線に直に入れた変更と本線への取りこみの記録。枝の中の1件ずつは数えない）
・確かめ：p（30・60・90%）× s（0・1・3回）× L（3・8・20日）の27通り
seed 1519
"""
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from common import RES, DATA, save, BLUE, ORANGE, GRAY, INK, LIGHT, GREEN

SEED = 1519
SRC = "架空のアプリの変更の記録（作成者が置いた枝分かれと取りこみからの乱数、seed 1519）"
MDAYS = [31, 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31]
MFAC = [1.0, 1.0, 1.1, 1.0, 0.9, 1.0, 1.0, 0.6, 1.0, 1.1, 1.0, 0.7]
PAD = 60
BASE = {"p": 0.6, "s": 0.0, "L": 8.0}
SYNC = 1.0
BR_PER_DAY = 0.8
COMMITS_PER_DAY = 1.5


def r(x, d=2):
    return round(float(x), d) + 0.0


def month_of_day():
    """-PAD〜365+PAD の日ごとの月（1年の外は0）と作業の多さ"""
    n = 365 + 2 * PAD
    mon = np.zeros(n, int)
    fac = np.ones(n)
    edges = np.cumsum([0] + MDAYS)
    for m in range(12):
        mon[PAD + edges[m]:PAD + edges[m + 1]] = m + 1
        fac[PAD + edges[m]:PAD + edges[m + 1]] = MFAC[m]
    fac[:PAD] = MFAC[11]; fac[PAD + 365:] = MFAC[0]
    work = (np.arange(n) - PAD) % 7 < 5           # 1年の最初の日を月曜と置く
    return mon, fac, work


def lines_draw(rng, k):
    return np.clip(np.round(np.exp(np.log(30) + 1.0 * rng.standard_normal(k))), 1, 2000).astype(int)


def simulate(p, s, L, seed):
    rng = np.random.default_rng(seed)
    mon, fac, work = month_of_day()
    n = len(mon)
    wdays = np.flatnonzero(work)
    # 枝分かれ
    recs = []   # (day, kind, branch, lines)
    branch_tot = []
    main_add = np.zeros(n)          # 本線に入った行（直の変更＋取りこみ）
    br_id = 0
    branches = []
    for d in wdays:
        for _ in range(rng.poisson(BR_PER_DAY * fac[d])):
            length = int(rng.geometric(1.0 / L))
            if rng.random() < 0.08:
                length *= 4
            pos = np.searchsorted(wdays, d)
            life = wdays[pos:pos + length]
            if len(life) < length:
                continue                         # 動かす範囲の外で終わる枝は作らない
            tot = 0
            for t in life:
                k = rng.poisson(COMMITS_PER_DAY * fac[t])
                if k:
                    ls = lines_draw(rng, k)
                    for x in ls:
                        recs.append((t, "branch_commit", br_id, int(x)))
                    tot += int(ls.sum())
            end = life[-1]
            branches.append((br_id, d, end, tot, life))
            recs.append((end, "merge_to_main", br_id, tot))
            main_add[end] += tot
            br_id += 1
    # 本線に直に入れる変更：枝の行の割合が p になる件数
    e_len = L * (0.92 + 0.08 * 4)
    k_direct = BR_PER_DAY * e_len * COMMITS_PER_DAY * (1 - p) / p
    for d in wdays:
        k = rng.poisson(k_direct * fac[d])
        if k:
            ls = lines_draw(rng, k)
            for x in ls:
                recs.append((d, "direct", -1, int(x)))
            main_add[d] += ls.sum()
    cum = np.concatenate([[0.0], np.cumsum(main_add)])     # cum[t] = t より前の日までの本線の行
    # 本線の変更を枝に取りこみ直す
    for (bid, start, end, tot, life) in branches:
        base = start
        for t in life[:-1]:
            if s > 0 and rng.random() < s / 10.0:
                x = cum[t] - cum[base]
                if x > 0:
                    recs.append((t, "sync_from_main", bid, int(x)))
                base = t
    df = pd.DataFrame(recs, columns=["day_index", "kind", "branch_id", "lines"])
    df["month"] = mon[df["day_index"].to_numpy()]
    df = df[df["month"] > 0].copy()
    df["day"] = df["day_index"] - PAD + 1
    return df


def monthly(df):
    g = df.pivot_table(index="month", columns="kind", values="lines", aggfunc="sum", fill_value=0)
    for c in ["direct", "branch_commit", "merge_to_main", "sync_from_main"]:
        if c not in g:
            g[c] = 0
    g = g.reindex(range(1, 13), fill_value=0)
    out = pd.DataFrame({"month": range(1, 13)})
    out["true_lines"] = (g["direct"] + g["branch_commit"]).to_numpy()
    out["count1_all_records"] = (g["direct"] + g["branch_commit"] + g["merge_to_main"] + g["sync_from_main"]).to_numpy()
    out["count2_without_merge_records"] = out["true_lines"]
    out["count3_main_path_only"] = (g["direct"] + g["merge_to_main"]).to_numpy()
    out["of1_merge_to_main"] = g["merge_to_main"].to_numpy()
    out["of1_sync_from_main"] = g["sync_from_main"].to_numpy()
    out["ratio1"] = (out["count1_all_records"] / out["true_lines"]).round(3)
    out["ratio3"] = (out["count3_main_path_only"] / out["true_lines"]).round(3)
    return out


def summarize(df, mo):
    t = mo["true_lines"].sum()
    return {"true_total": int(t), "count1_total": int(mo["count1_all_records"].sum()),
            "count3_total": int(mo["count3_main_path_only"].sum()),
            "ratio1_year": r(mo["count1_all_records"].sum() / t, 3),
            "ratio3_year": r(mo["count3_main_path_only"].sum() / t, 3),
            "branch_share_pct": r(100 * df.loc[df["kind"] == "branch_commit", "lines"].sum() / t, 2),
            "merge_part_of_true": r(mo["of1_merge_to_main"].sum() / t, 3),
            "sync_part_of_true": r(mo["of1_sync_from_main"].sum() / t, 3),
            "ratio1_month_min": r(mo["ratio1"].min(), 3), "ratio1_month_max": r(mo["ratio1"].max(), 3),
            "ratio3_month_min": r(mo["ratio3"].min(), 3), "ratio3_month_max": r(mo["ratio3"].max(), 3),
            "ratio3_max_abs_dev_pct": r(100 * (mo["ratio3"] - 1).abs().max(), 2)}


def main():
    df = simulate(BASE["p"], BASE["s"], BASE["L"], SEED)
    mo = monthly(df)
    mo.to_csv(RES / "monthly.csv", index=False)
    df[["day", "month", "kind", "branch_id", "lines"]].sort_values(["day", "kind", "branch_id"], kind="stable") \
        .to_csv(DATA / "records.csv", index=False)
    base = summarize(df, mo)
    base.update(BASE)
    base["n_records"] = int(len(df))
    base["n_records_by_kind"] = {k: int(v) for k, v in df["kind"].value_counts().sort_index().items()}
    base["n_branches_merged_in_year"] = int((df["kind"] == "merge_to_main").sum())
    # 取りこみ直しのある場面（同じ乱数。取りこみ直しの乱数は最後に引くので、ほかの記録は基本と同じ）
    dfs = simulate(BASE["p"], SYNC, BASE["L"], SEED)
    mos = monthly(dfs)
    mos.to_csv(RES / "monthly_sync1.csv", index=False)
    sy = summarize(dfs, mos)
    sy["same_records_as_base_except_sync"] = bool(dfs[dfs["kind"] != "sync_from_main"].reset_index(drop=True)
                                                   .equals(df.reset_index(drop=True)))
    sy["n_sync_records"] = int((dfs["kind"] == "sync_from_main").sum())
    sy["s"] = SYNC
    i1 = int(mo["ratio1"].idxmax()); i0 = int(mo["ratio1"].idxmin())
    base["ratio1_max_month"] = int(mo.loc[i1, "month"]); base["ratio1_min_month"] = int(mo.loc[i0, "month"])
    j = int((mo["ratio3"] - 1).abs().idxmax())
    base["ratio3_max_dev_month"] = int(mo.loc[j, "month"])

    grid = []
    i = 0
    for p in [0.3, 0.6, 0.9]:
        for s in [0.0, 1.0, 3.0]:
            for L in [3.0, 8.0, 20.0]:
                i += 1
                d2 = simulate(p, s, L, SEED + 100 + i)
                m2 = monthly(d2)
                g = {"branch_share_set": p, "sync_per_10days": s, "branch_days_mean": L}
                g.update(summarize(d2, m2))
                grid.append(g)
    grid = pd.DataFrame(grid)
    grid.to_csv(RES / "grid.csv", index=False)
    gs = {c: [r(grid[c].min(), 3), r(grid[c].max(), 3)] for c in
          ["branch_share_pct", "ratio1_year", "merge_part_of_true", "sync_part_of_true", "ratio1_month_min", "ratio1_month_max",
           "ratio3_max_abs_dev_pct"]}
    gs["ratio3_year_all_one"] = bool((grid["ratio3_year"] != 1).sum() <= 27)
    gs["s0_ratio1_year"] = [r(grid.loc[grid["sync_per_10days"] == 0, "ratio1_year"].min(), 3),
                            r(grid.loc[grid["sync_per_10days"] == 0, "ratio1_year"].max(), 3)]
    gs["s0_merge_minus_branch_share_max_abs"] = r(((grid["merge_part_of_true"] - grid["branch_share_pct"] / 100)
                                                   .loc[grid["sync_per_10days"] == 0]).abs().max(), 3)
    for s in [1.0, 3.0]:
        gs[f"s{int(s)}_ratio1_year"] = [r(grid.loc[grid["sync_per_10days"] == s, "ratio1_year"].min(), 3),
                                        r(grid.loc[grid["sync_per_10days"] == s, "ratio1_year"].max(), 3)]
    for L in [3.0, 8.0, 20.0]:
        gs[f"L{int(L)}_ratio3_max_abs_dev_pct"] = [r(grid.loc[grid["branch_days_mean"] == L, "ratio3_max_abs_dev_pct"].min(), 2),
                                                  r(grid.loc[grid["branch_days_mean"] == L, "ratio3_max_abs_dev_pct"].max(), 2)]
    del gs["ratio3_year_all_one"]
    sel = (grid["branch_days_mean"] == 20.0) & (grid["sync_per_10days"] > 0)
    gs["L20_with_sync_ratio1_year"] = [r(grid.loc[sel, "ratio1_year"].min(), 3), r(grid.loc[sel, "ratio1_year"].max(), 3)]
    gs["all_months_ratio1_above1"] = bool((grid["ratio1_month_min"] > 1).all())
    res = {"base": base, "sync1": sy, "grid_summary": gs}
    with open(RES / "a1519_main.json", "w", encoding="utf-8") as f:
        json.dump(res, f, ensure_ascii=False, indent=1)

    # 図1：月ごとの量（本当・①・③）
    x = np.arange(12); w = 0.27
    fig, ax = plt.subplots(figsize=(8.4, 4.6))
    ax.bar(x - w, mo["true_lines"] / 1000, w, color=GRAY, label="本当の量（書いた日に1回ずつ）＝②")
    ax.bar(x, mo["count1_all_records"] / 1000, w, color=ORANGE, label="① 記録をすべて足す")
    ax.bar(x + w, mo["count3_main_path_only"] / 1000, w, color=BLUE, label="③ 本線の歩みだけ")
    ax.set_xticks(x); ax.set_xticklabels([f"{m}月" for m in range(1, 13)])
    ax.set_ylabel("変更の量（千行、足した行＋消した行）")
    ax.set_ylim(0, mo["count1_all_records"].max() / 1000 * 1.15)
    ax.set_title("記録をすべて足すと、どの月も本当の量より多く出る")
    ax.legend(fontsize=8.5, frameon=False, loc="upper left", ncol=3)
    save(fig, "a1519_monthly.png", "出典：" + SRC + "。枝の中の行の割合60%・枝の長さ平均8日・取りこみ直しなし（基本）")

    # 図2：①の中身（本当の量に対する倍率を積み上げ）
    fig, ax = plt.subplots(figsize=(8.4, 4.4))
    t = mos["true_lines"].to_numpy(float)
    a1 = np.ones(12); a2 = mos["of1_merge_to_main"] / t; a3 = mos["of1_sync_from_main"] / t
    ax.bar(x, a1, color=GRAY, label="書いた変更（本当の量）")
    ax.bar(x, a2, bottom=a1, color=ORANGE, label="本線への取りこみの記録")
    ax.bar(x, a3, bottom=a1 + a2, color=GREEN, label="本線の変更の取りこみ直しの記録")
    for xi, v in zip(x, mos["ratio1"]):
        ax.text(xi, v + 0.03, f"{v:.3f}", ha="center", fontsize=8.5)
    ax.set_xticks(x); ax.set_xticklabels([f"{m}月" for m in range(1, 13)])
    ax.set_ylabel("① の量 ÷ 本当の量")
    ax.set_ylim(0, mos["ratio1"].max() * 1.18)
    ax.set_title("取りこみ直しが10日に1回あると、① はさらに増える")
    ax.legend(fontsize=8.5, frameon=False, loc="upper left", ncol=3)
    save(fig, "a1519_breakdown_sync1.png", "出典：" + SRC + "。基本と同じ記録に、本線の変更の取りこみ直し（10日に1回）を足した場面")

    # 図3：27通りの1年の①の倍率
    fig, ax = plt.subplots(figsize=(8.0, 4.4))
    cols = {0.0: GRAY, 1.0: ORANGE, 3.0: GREEN}
    mk = {3.0: "o", 8.0: "s", 20.0: "^"}
    for _, g in grid.iterrows():
        jit = {3.0: -0.03, 8.0: 0.0, 20.0: 0.03}[g["branch_days_mean"]]
        ax.scatter(g["branch_share_set"] + jit, g["ratio1_year"], color=cols[g["sync_per_10days"]], marker=mk[g["branch_days_mean"]], s=34)
    for s, c in cols.items():
        ax.scatter([], [], color=c, marker="o", label=f"取りこみ直し 10日に{s:g}回")
    for L, m in mk.items():
        ax.scatter([], [], color=INK, marker=m, label=f"枝の長さ 平均{L:g}日")
    ax.plot([0.25, 0.95], [1.25, 1.95], color=INK, lw=0.8, ls=":")
    ax.text(0.45, 0.75, "点線：1＋枝の中の割合", fontsize=8.5, ha="center")
    ax.set_xticks([0.3, 0.6, 0.9]); ax.set_xticklabels(["30%", "60%", "90%"])
    ax.set_xlabel("置いた枝の中の行の割合")
    ax.set_ylabel("1年の ① の量 ÷ 本当の量")
    ax.set_ylim(0, None)
    ax.set_title("取りこみ直しがなければ 1＋枝の割合、あると枝が長いほど増える")
    ax.legend(fontsize=7.8, frameon=False, loc="upper left", ncol=2)
    save(fig, "a1519_grid.png", "出典：" + SRC + "。置き方を変えた27通り")
    print(json.dumps(res, ensure_ascii=False, indent=0))
    print(mo.to_string()); print(mos.to_string())


if __name__ == "__main__":
    main()
