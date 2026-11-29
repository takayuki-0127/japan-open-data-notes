"""A1514 似たコードの写しが何か所にもあるとき、写しを1つずつ数えるか1つにまとめて数えるかで、行数と、1つの直しに要る変更の行数はどれだけ違って見えるのか"""
import json, time
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from common import DATA, RES, BLUE, ORANGE, GRAY, INK, LIGHT, GREEN, save

SRC = "出典：架空のアプリのソースと直しの記録（作成者が置いた写しの数・行数・直しの大きさからの乱数、seed 1514）"
SEED = 1514
PARTS = list("ABCDEFGH")
UNIQUE = {"A": 9000, "B": 5000, "C": 7000, "D": 6000, "E": 4000, "F": 5500, "G": 8000, "H": 3000}   # 写しでないコードの行数
COPY_W = {"A": 1.0, "B": 4.0, "C": 1.0, "D": 1.5, "E": 1.0, "F": 3.5, "G": 0.5, "H": 2.0}         # 写しの置かれやすさ
N_FAM, L_MED, L_SD = 60, 35.0, 0.7          # 写しのもとの数、1つの長さ（中央値35行）
GEO_P, C_MAX = 0.35, 20                      # 写しの数＝2＋（成功まで失敗した回数、確率0.35）、上限20
DRIFT = 0.4                                  # 写しのあとで1〜3行だけ書きかえられた（似た写しになった）確率
N_FIX, FIX_MED, FIX_SD = 400, 3.0, 0.6       # 1年の直しの数、1つの直しで書きかえる行（中央値3行）


def make_app(rng, n_fam=N_FAM, geo_p=GEO_P, drift=DRIFT):
    pw_home = np.array([UNIQUE[p] for p in PARTS], float); pw_home /= pw_home.sum()
    pw_copy = np.array([COPY_W[p] for p in PARTS], float); pw_copy /= pw_copy.sum()
    L = np.maximum(5, np.round(np.exp(np.log(L_MED) + L_SD * rng.standard_normal(n_fam)))).astype(int)
    c = np.minimum(C_MAX, 2 + rng.geometric(geo_p, n_fam) - 1)
    rows = []
    for f in range(n_fam):
        home = rng.choice(8, p=pw_home)
        for k in range(c[f]):
            part = home if k == 0 else rng.choice(8, p=pw_copy)
            drifted = (k > 0) and (rng.random() < drift)
            rows.append((f, k, PARTS[part], PARTS[home], int(L[f]), int(c[f]), bool(drifted)))
    cp = pd.DataFrame(rows, columns=["family", "copy_no", "part", "home_part", "lines", "copies", "drifted"])
    return cp


def line_counts(cp):
    """部分ごとの行数：①写しを1つずつ ②まったく同じ写しだけまとめる ③似た写しもまとめる（作成者が知っている写しのもとで1つ）"""
    raw = cp.groupby("part").lines.sum()
    # ② まったく同じ写し（書きかえられていない写し）は、最初の1つ（copy_no 0）にまとめる
    exact = cp[(cp.copy_no == 0) | cp.drifted].groupby("part").lines.sum()
    fam = cp[cp.copy_no == 0].groupby("part").lines.sum()
    out = pd.DataFrame({"unique": pd.Series(UNIQUE)}).reindex(PARTS)
    out["raw"] = out.unique + raw.reindex(PARTS).fillna(0)
    out["exact_merged"] = out.unique + exact.reindex(PARTS).fillna(0)
    out["family_merged"] = out.unique + fam.reindex(PARTS).fillna(0)
    return out.astype(int)


def fixes(rng, cp, n_fix=N_FIX):
    """1年の直し。直しの場所は中身の行数に比例して選ぶ（写しのもとは1つと数える）"""
    fam = cp[cp.copy_no == 0][["family", "lines", "copies"]].reset_index(drop=True)
    n_drift = cp.groupby("family").drifted.sum().reindex(fam.family).to_numpy()
    uniq_total = sum(UNIQUE.values())
    w = np.concatenate([[uniq_total], fam.lines.to_numpy()]).astype(float); w /= w.sum()
    where = rng.choice(len(w), size=n_fix, p=w)
    f = np.maximum(1, np.round(np.exp(np.log(FIX_MED) + FIX_SD * rng.standard_normal(n_fix)))).astype(int)
    copies = np.where(where == 0, 1, fam.copies.to_numpy()[np.maximum(where - 1, 0)])
    drifted = np.where(where == 0, 0, n_drift[np.maximum(where - 1, 0)])
    df = pd.DataFrame({"fix_id": np.arange(1, n_fix + 1), "in_copied_code": where > 0, "family": np.where(where == 0, -1, where - 1),
                       "copies": copies, "content_lines": f, "recorded_lines": f * copies,
                       "copies_found_by_exact_text": copies - drifted})
    return df


def r3(x):
    return round(float(x), 3)


def summary(cp, lc, fx):
    s = {"raw_total": int(lc.raw.sum()), "exact_total": int(lc.exact_merged.sum()), "family_total": int(lc.family_merged.sum())}
    s["raw_over_family"] = r3(s["raw_total"] / s["family_total"]); s["exact_over_family"] = r3(s["exact_total"] / s["family_total"])
    s["copied_share_raw_pct"] = r3(100 * cp.lines.sum() / s["raw_total"])
    s["fix_recorded_over_content"] = r3(fx.recorded_lines.sum() / fx.content_lines.sum())
    cf = fx[fx.in_copied_code]
    s["fix_share_in_copied_pct"] = r3(100 * len(cf) / len(fx))
    s["fix_recorded_over_content_copied"] = r3(cf.recorded_lines.sum() / cf.content_lines.sum()) if len(cf) else None
    s["recorded_share_from_copies_pct"] = r3(100 * (fx.recorded_lines - fx.content_lines).sum() / fx.recorded_lines.sum())
    s["copies_missed_by_exact_text_pct"] = r3(100 * (cf.copies - cf.copies_found_by_exact_text).sum() / cf.copies.sum()) if len(cf) else None
    # 式どおり：直しが中身の行数に比例して写しのもとに落ちるなら、写しの部分の直しの記録は「行数で重みを付けた写しの数の平均」倍
    fam = cp[cp.copy_no == 0]
    s["formula_copied_ratio"] = r3((fam.lines * fam.copies).sum() / fam.lines.sum())
    rk_raw = lc.raw.rank(ascending=False); rk_fam = lc.family_merged.rank(ascending=False)
    s["rank_moves"] = int((rk_raw != rk_fam).sum())
    return s


def main():
    t0 = time.time()
    rng = np.random.default_rng(SEED)
    cp = make_app(rng); lc = line_counts(cp); fx = fixes(rng, cp)
    cp.to_csv(DATA / "copies.csv", index=False); fx.to_csv(DATA / "fixes.csv", index=False)
    lc2 = lc.copy()
    lc2["raw_over_family"] = (lc.raw / lc.family_merged).round(3)
    lc2["rank_raw"] = lc.raw.rank(ascending=False).astype(int); lc2["rank_family"] = lc.family_merged.rank(ascending=False).astype(int)
    lc2["copies_placed"] = cp.groupby("part").size().reindex(PARTS).fillna(0).astype(int)
    lc2.index.name = "part"; lc2.to_csv(RES / "by_part.csv")
    res = {"setup": {"unique_lines": UNIQUE, "copy_weight": COPY_W, "families": N_FAM, "family_lines_median": L_MED, "family_lines_logsd": L_SD,
                     "copies_rule": "2 + failures before success (p=0.35), cap 20", "drift_prob": DRIFT, "drift_lines": "1-3",
                     "fixes_per_year": N_FIX, "fix_lines_median": FIX_MED, "fix_lines_logsd": FIX_SD,
                     "fix_place": "proportional to content lines (a family counted once)"},
           "base": summary(cp, lc, fx)}
    res["base"]["copies_total"] = int(len(cp)); res["base"]["copies_mean"] = r3(cp[cp.copy_no == 0].copies.mean())
    res["base"]["copies_max"] = int(cp.copies.max())
    res["base"]["largest_part_raw"] = str(lc.raw.idxmax()); res["base"]["largest_part_family"] = str(lc.family_merged.idxmax())
    res["base"]["by_part"] = {p: {"raw": int(lc.loc[p, "raw"]), "family": int(lc.loc[p, "family_merged"]), "ratio": r3(lc.loc[p, "raw"] / lc.loc[p, "family_merged"]),
                                  "rank_raw": int(lc2.loc[p, "rank_raw"]), "rank_family": int(lc2.loc[p, "rank_family"])} for p in PARTS}
    # 写しの数ごとの直しの記録（1つの直しの平均）：基本の1年と、300回を合わせたもの
    fx["copies_band"] = pd.cut(fx.copies, [0, 1, 2, 3, 5, 9, 100], labels=["1（写しなし）", "2", "3", "4〜5", "6〜9", "10以上"])
    bb = fx.groupby("copies_band", observed=False).agg(fixes=("fix_id", "size"), content_mean=("content_lines", "mean"), recorded_mean=("recorded_lines", "mean")).reset_index()
    bb["content_mean"] = bb.content_mean.round(3); bb["recorded_mean"] = bb.recorded_mean.round(3)
    bb.to_csv(RES / "fix_by_copies.csv", index=False)
    res["fix_by_copies"] = {str(r.copies_band): {"fixes": int(r.fixes), "content_mean": None if pd.isna(r.content_mean) else float(r.content_mean),
                                                 "recorded_mean": None if pd.isna(r.recorded_mean) else float(r.recorded_mean)} for r in bb.itertuples()}
    res["base"]["fix_content_mean"] = r3(fx.content_lines.mean()); res["base"]["fix_recorded_mean"] = r3(fx.recorded_lines.mean())
    # くり返し（アプリと1年の直しを作り直して300回）
    reps, pool = [], []
    for i in range(300):
        c2 = make_app(rng); f2 = fixes(rng, c2); reps.append(summary(c2, line_counts(c2), f2)); pool.append(f2[["copies", "content_lines", "recorded_lines"]])
    rp = pd.DataFrame(reps); rp.to_csv(RES / "replicates.csv", index=False)
    pl = pd.concat(pool)
    pl["copies_band"] = pd.cut(pl.copies, [0, 1, 2, 3, 5, 9, 100], labels=["1（写しなし）", "2", "3", "4〜5", "6〜9", "10以上"])
    pb = pl.groupby("copies_band", observed=False).agg(fixes=("copies", "size"), copies_mean=("copies", "mean"), content_mean=("content_lines", "mean"), recorded_mean=("recorded_lines", "mean")).reset_index()
    pb["share_pct"] = (100 * pb.fixes / pb.fixes.sum()).round(3)
    for k in ["copies_mean", "content_mean", "recorded_mean"]:
        pb[k] = pb[k].round(3)
    pb.to_csv(RES / "fix_by_copies_300.csv", index=False)
    res["fix_by_copies_300"] = {str(r.copies_band): {"fixes": int(r.fixes), "share_pct": float(r.share_pct), "copies_mean": float(r.copies_mean),
                                                     "content_mean": float(r.content_mean), "recorded_mean": float(r.recorded_mean)} for r in pb.itertuples()}
    res["reps"] = {"n": 300}
    for k in ["raw_over_family", "exact_over_family", "fix_recorded_over_content", "fix_recorded_over_content_copied", "recorded_share_from_copies_pct", "copied_share_raw_pct"]:
        res["reps"][k] = {"mean": r3(rp[k].mean()), "p05": r3(rp[k].quantile(0.05)), "p95": r3(rp[k].quantile(0.95))}
    res["reps"]["rank_moves_mean"] = r3(rp.rank_moves.mean())
    # 確かめ：27通り
    grid = []
    for n_fam in (30, 60, 120):
        for geo_p in (0.6, 0.35, 0.2):
            for drift in (0.1, 0.4, 0.7):
                acc = []
                for i in range(30):
                    c2 = make_app(rng, n_fam=n_fam, geo_p=geo_p, drift=drift); acc.append(summary(c2, line_counts(c2), fixes(rng, c2)))
                a = pd.DataFrame(acc)
                grid.append({"families": n_fam, "copies_p": geo_p, "copies_mean_set": r3(2 + (1 - geo_p) / geo_p), "drift_prob": drift,
                             "raw_over_family": r3(a.raw_over_family.mean()), "exact_over_family": r3(a.exact_over_family.mean()),
                             "fix_recorded_over_content": r3(a.fix_recorded_over_content.mean()),
                             "fix_recorded_over_content_copied": r3(a.fix_recorded_over_content_copied.mean()),
                             "recorded_share_from_copies_pct": r3(a.recorded_share_from_copies_pct.mean()), "rank_moves_mean": r3(a.rank_moves.mean())})
    g = pd.DataFrame(grid); g.to_csv(RES / "grid.csv", index=False)
    res["grid_summary"] = {"n": len(g)}
    for k in ["raw_over_family", "exact_over_family", "fix_recorded_over_content", "fix_recorded_over_content_copied", "recorded_share_from_copies_pct"]:
        res["grid_summary"][f"{k}_min"] = r3(g[k].min()); res["grid_summary"][f"{k}_max"] = r3(g[k].max())
    res["grid_summary"]["by_drift"] = {f"{dp:g}": {"raw_over_family_min": r3(d.raw_over_family.min()), "raw_over_family_max": r3(d.raw_over_family.max()),
                                                 "exact_over_family_min": r3(d.exact_over_family.min()), "exact_over_family_max": r3(d.exact_over_family.max())}
                                       for dp, d in g.groupby("drift_prob")}
    res["grid_summary"]["by_copies_mean"] = {f"{cm:g}": {"fix_copied_min": r3(d.fix_recorded_over_content_copied.min()), "fix_copied_max": r3(d.fix_recorded_over_content_copied.max())}
                                             for cm, d in g.groupby("copies_mean_set")}
    res["grid_summary"]["recorded_share_by_families_copies"] = {f"{nf}_{cm:g}": r3(d.recorded_share_from_copies_pct.mean()) for (nf, cm), d in g.groupby(["families", "copies_mean_set"])}
    figs(lc, pb, g, res)
    (RES / "a1514_main.json").write_text(json.dumps(res, ensure_ascii=False, indent=1))
    print("done", round(time.time() - t0, 1), "sec")


def figs(lc, bb, g, res):
    # 図1：部分ごとの行数（3つの数え方）
    fig, ax = plt.subplots(figsize=(8.6, 4.6))
    x = np.arange(len(PARTS)); w = 0.26
    for j, (k, c, lab) in enumerate((("raw", ORANGE, "写しを1つずつ数える"), ("exact_merged", LIGHT, "まったく同じ写しだけまとめる"), ("family_merged", BLUE, "似た写しもまとめる"))):
        ax.bar(x + (j - 1) * w, lc[k], w, color=c, label=lab)
    ax.set_xticks(x); ax.set_xticklabels([f"部分{p}" for p in PARTS]); ax.set_ylim(0, None)
    ax.set_ylabel("行数")
    ax.set_title("写しの多く置かれた部分（B・F・H）は、1つずつ数えると大きく見えた", fontsize=12)
    ax.legend(fontsize=9, frameon=False, ncol=3, loc="upper center", bbox_to_anchor=(0.5, -0.08))
    save(fig, "a1514_lines_by_part.png", SRC, y=-0.08)
    # 図2：写しの数ごとの1つの直しの平均の行数
    fig, ax = plt.subplots(figsize=(7.6, 4.4))
    b = bb.dropna(); xx = np.arange(len(b))  # アプリと1年の直しを300回作り直して合わせたもの
    ax.bar(xx - 0.2, b.content_mean, 0.4, color=BLUE, label="直しの中身（書きかえた行）")
    ax.bar(xx + 0.2, b.recorded_mean, 0.4, color=ORANGE, label="変更の記録に出る行（写しの数だけ）")
    for xi, v in zip(xx, b.recorded_mean):
        ax.text(xi + 0.2, v, f"{v:.1f}", ha="center", va="bottom", fontsize=8.5)
    ax.set_xticks(xx); ax.set_xticklabels([f"{c}\n（{n}件）" for c, n in zip(b.copies_band, b.fixes)], fontsize=9)
    ax.set_xlabel("直した所の写しの数（300回を合わせた直しの件数）"); ax.set_ylabel("1つの直しの平均の行数"); ax.set_ylim(0, None)
    ax.set_title("中身は同じくらいの直しでも、記録の行数は写しの数の倍になった（作りどおり）", fontsize=11)
    ax.legend(fontsize=9, frameon=False, loc="upper left")
    save(fig, "a1514_fix_by_copies.png", SRC)
    # 図3：27通り
    fig, axes = plt.subplots(1, 3, figsize=(10.8, 4.2), sharey=True)
    for ax, nf in zip(axes, (30, 60, 120)):
        d = g[g.families == nf].reset_index(drop=True); xx = np.arange(len(d))
        ax.bar(xx - 0.27, d.raw_over_family, 0.27, color=ORANGE, label="行数：1つずつ÷似た写しもまとめる")
        ax.bar(xx, d.exact_over_family, 0.27, color=LIGHT, label="行数：同じ写しだけまとめる÷似た写しもまとめる")
        ax.bar(xx + 0.27, d.fix_recorded_over_content_copied, 0.27, color=GREEN, label="写しのある所の直し：記録の行÷中身の行")
        ax.axhline(1, color=GRAY, lw=0.8, ls="--")
        ax.set_xticks(xx); ax.set_xticklabels([f"{r.copies_mean_set:g}/{r.drift_prob:g}" for r in d.itertuples()], rotation=60, fontsize=8)
        ax.set_title(f"写しのもと：{nf}個", fontsize=10)
    axes[0].set_ylabel("何倍か（倍）"); axes[0].set_ylim(0, None)
    axes[1].set_xlabel("置いた写しの数の平均／似た写しになる確率")
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, fontsize=8.5, frameon=False, ncol=3, loc="lower center", bbox_to_anchor=(0.5, -0.17))
    fig.suptitle("27通り：行数のふくらみは小さくても、写しのある所の直しの記録は写しの数ほどふくらんだ", fontsize=11.5, y=1.03)
    save(fig, "a1514_grid.png", SRC, y=-0.21)


if __name__ == "__main__":
    main()
