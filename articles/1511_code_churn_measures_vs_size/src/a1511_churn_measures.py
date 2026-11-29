"""1511 変更の多いファイルほどバグが多いのは、変更のせいか、ファイルの大きさのせいか？
変更の量の数え方を変えても見え方は残るのか（架空のデータ）

架空のアプリのソースのファイル500本。ファイルの大きさ（行数）、1年の機能の変更の回数、変更1回ごとに足した行・消した行、
移動・名前の変更、枝分かれで作って本線に取りこんだかどうかを作成者が置き、バグを「大きさの分」と「機能の変更1回ごとの分」の
足し算で乱数から作る。見つかったバグには直しの変更が1回ずつ入る。
変更の量を6つの数え方で数え、(a) そのまま並べたときの見え方（順位の相関・上位20%のファイルのバグの割合）と、
(b) 行数もいっしょに入れて当てはめたとき、変更の量に「はっきりした効き目」が出るか（係数が標準誤差の2倍を超えるか）を、
変更1回あたりのバグを0（変更ではバグが増えない）と0.05に置いて数える。
"""
import json
import time
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from common import RES, DATA, save, BLUE, ORANGE, GRAY, INK, LIGHT, GREEN

SEED = 1511
SRC = "出典：架空のアプリのソースのファイルと変更の記録・バグ（作成者が置いた大きさ・変更の量・起こしやすさからの乱数、seed 1511）"
N_FILES = 500
BASE = {"median_lines": 300, "sigma_lines": 1.0, "min_lines": 20, "max_lines": 20000,
        "c0": 8.0, "alpha": 0.8, "cv_u": 0.7, "b0_per_kloc": 3.0,
        "add_median": 15.0, "add_size_pow": 0.2, "add_sd": 1.0,
        "fix_add_median": 4.0, "fix_add_sd": 0.7, "fix_del_share": 0.8,
        "move_prob": 0.15, "branch_prob": 0.3}
B1_MAIN = [0.0, 0.02]
REPS = 300
GRID_B1 = [0.0, 0.02, 0.05]
GRID_ALPHA = [0.5, 0.8, 1.1]
GRID_MOVE = [0.0, 0.15, 0.4]
GRID_REPS = 100
MEAS = ["m1_count_recorded", "m2_lines_add_plus_del", "m3_lines_add_minus_del", "m4_move_as_full",
        "m5_branch_twice", "m6_feature_count_only"]
MLAB = {"m1_count_recorded": "① 変更の回数（直しも入る）",
        "m2_lines_add_plus_del": "② 足した行＋消した行",
        "m3_lines_add_minus_del": "③ 足した行−消した行",
        "m4_move_as_full": "④ ②で、移動・名前の変更を全部消して全部足したと数える",
        "m5_branch_twice": "⑤ ②で、枝分かれの取りこみを2回数える",
        "m6_feature_count_only": "⑥ 機能の変更の回数だけ（直しを除く）"}
MSHORT = {"m1_count_recorded": "① 回数", "m2_lines_add_plus_del": "② 足す＋消す",
          "m3_lines_add_minus_del": "③ 足す−消す", "m4_move_as_full": "④ 移動を\n全部数える",
          "m5_branch_twice": "⑤ 取りこみを\n2回数える", "m6_feature_count_only": "⑥ 機能の\n回数だけ"}


def r(x, d=4):
    return round(float(x), d)


def make(rng, p, b1):
    n = N_FILES
    L = np.clip(np.round(p["median_lines"] * np.exp(rng.normal(0, p["sigma_lines"], n))), p["min_lines"], p["max_lines"])
    k = 1 / p["cv_u"] ** 2
    u = rng.gamma(k, 1 / k, n)
    feat = rng.poisson(p["c0"] * (L / 300) ** p["alpha"] * u)
    bugs = rng.poisson(p["b0_per_kloc"] * L / 1000 + b1 * feat)
    fixes = bugs.copy()
    # 機能の変更1回ずつの足した行・消した行
    fid = np.repeat(np.arange(n), feat)
    add = np.round(p["add_median"] * (L[fid] / 300) ** p["add_size_pow"] * np.exp(rng.normal(0, p["add_sd"], len(fid)))) + 1
    rho = rng.random(len(fid))
    dele = np.round(add * rho)
    # 直しの変更
    xid = np.repeat(np.arange(n), fixes)
    xadd = np.round(p["fix_add_median"] * np.exp(rng.normal(0, p["fix_add_sd"], len(xid)))) + 1
    xdel = np.round(xadd * p["fix_del_share"])
    A = np.bincount(fid, add, n) + np.bincount(xid, xadd, n)
    D = np.bincount(fid, dele, n) + np.bincount(xid, xdel, n)
    moved = rng.random(n) < p["move_prob"]
    branch = rng.random(n) < p["branch_prob"]
    m = {"m1_count_recorded": (feat + fixes).astype(float),
         "m2_lines_add_plus_del": A + D,
         "m3_lines_add_minus_del": A - D,
         "m4_move_as_full": A + D + moved * 2 * L,
         "m5_branch_twice": (A + D) * (1 + branch),
         "m6_feature_count_only": feat.astype(float)}
    return {"L": L, "feat": feat, "fixes": fixes, "bugs": bugs, "A": A, "D": D, "moved": moved, "branch": branch, "m": m}


def spearman(a, b):
    ra = pd.Series(a).rank().to_numpy()
    rb = pd.Series(b).rank().to_numpy()
    return float(np.corrcoef(ra, rb)[0, 1])


def top20_share(meas, bugs, L):
    idx = np.argsort(-meas, kind="stable")[: N_FILES // 5]
    return bugs[idx].sum() / bugs.sum(), L[idx].sum() / L.sum()


def ols_with_lines(meas, bugs, L):
    X = np.column_stack([np.ones(N_FILES), L, meas])
    beta, *_ = np.linalg.lstsq(X, bugs, rcond=None)
    res = bugs - X @ beta
    # 散らばりがファイルごとに違うことを許す標準誤差（残差の2乗で重みを付ける形、自由度で直す）
    XtXi = np.linalg.inv(X.T @ X)
    meat = (X * (res ** 2)[:, None]).T @ X
    cov = XtXi @ meat @ XtXi * N_FILES / (N_FILES - 3)
    se = np.sqrt(cov[2, 2])
    std = beta[2] * meas.std() / bugs.std()
    return beta[2], beta[2] / se, std


def run(rng, p, b1, reps):
    rows = []
    for rep in range(reps):
        s = make(rng, p, b1)
        for key in MEAS:
            mm = s["m"][key]
            sh, shL = top20_share(mm, s["bugs"], s["L"])
            coef, t, std = ols_with_lines(mm, s["bugs"], s["L"])
            rows.append({"rep": rep, "measure": key, "spearman_raw": spearman(mm, s["bugs"]),
                         "top20_bug_share": sh, "top20_line_share": shL, "coef_with_lines": coef, "t_with_lines": t,
                         "std_coef_with_lines": std, "clear_effect": float(t > 2)})
    return pd.DataFrame(rows)


def summarize(df):
    g = df.groupby("measure")
    out = pd.DataFrame({"spearman_raw": g.spearman_raw.mean(), "top20_bug_share_pct": g.top20_bug_share.mean() * 100,
                        "top20_line_share_pct": g.top20_line_share.mean() * 100,
                        "std_coef_with_lines": g.std_coef_with_lines.mean(),
                        "std_coef_p10": g.std_coef_with_lines.quantile(0.1), "std_coef_p90": g.std_coef_with_lines.quantile(0.9),
                        "clear_effect_pct": g.clear_effect.mean() * 100}).reindex(MEAS)
    return out


def main():
    t0 = time.time()
    rng = np.random.default_rng(SEED)

    # 1回分（変更ではバグが増えないと置いたとき）
    s = make(rng, BASE, 0.0)
    one = pd.DataFrame({"file": [f"F{i + 1:03d}" for i in range(N_FILES)], "lines": s["L"].astype(int),
                        "feature_changes": s["feat"], "fix_changes": s["fixes"], "added_lines": s["A"].astype(int),
                        "deleted_lines": s["D"].astype(int), "moved": s["moved"].astype(int), "branch": s["branch"].astype(int),
                        "bugs": s["bugs"]})
    one.to_csv(DATA / "files_b1_0_one_run.csv", index=False)

    tabs = {}
    rows = []
    for b1 in B1_MAIN:
        df = run(rng, BASE, b1, REPS)
        sm = summarize(df)
        tabs[str(b1)] = sm
        for key, row in sm.iterrows():
            rows.append({"b1_true": b1, "measure": MLAB[key], "key": key, **{c: r(v, 2 if c.endswith("pct") else 4) for c, v in row.items()}})
        if b1 == 0.0:
            base0 = df
    est = pd.DataFrame(rows)
    est.to_csv(RES / "measures_base.csv", index=False)

    # 千行あたりのバグ：①で上位20%とそれ以外（b1=0、300回の平均）
    # 移動のある・なしで④の上位20%に入る割合
    extra = []
    for rep in range(REPS):
        s0 = make(rng, BASE, 0.0)
        idx = np.argsort(-s0["m"]["m4_move_as_full"], kind="stable")[: N_FILES // 5]
        top = np.zeros(N_FILES, bool); top[idx] = True
        idx2 = np.argsort(-s0["m"]["m2_lines_add_plus_del"], kind="stable")[: N_FILES // 5]
        top2 = np.zeros(N_FILES, bool); top2[idx2] = True
        extra.append({"moved_share_in_top_m4": s0["moved"][top].mean(), "moved_share_in_top_m2": s0["moved"][top2].mean(),
                      "moved_share_all": s0["moved"].mean(),
                      "m4_total_over_m2": s0["m"]["m4_move_as_full"].sum() / s0["m"]["m2_lines_add_plus_del"].sum(),
                      "m5_total_over_m2": s0["m"]["m5_branch_twice"].sum() / s0["m"]["m2_lines_add_plus_del"].sum(),
                      "net_le0_share": (s0["m"]["m3_lines_add_minus_del"] <= 0).mean(),
                      "kloc_bugs_top_m1": s0["bugs"][np.argsort(-s0["m"]["m1_count_recorded"], kind="stable")[:100]].sum() /
                                          s0["L"][np.argsort(-s0["m"]["m1_count_recorded"], kind="stable")[:100]].sum() * 1000,
                      "kloc_bugs_rest_m1": s0["bugs"][np.argsort(-s0["m"]["m1_count_recorded"], kind="stable")[100:]].sum() /
                                           s0["L"][np.argsort(-s0["m"]["m1_count_recorded"], kind="stable")[100:]].sum() * 1000})
    ex = pd.DataFrame(extra).mean()
    extra_out = {k: (r(v * 100, 2) if k.endswith("share") or "share_" in k else r(v, 4)) for k, v in ex.items()}

    # ---- 27通り ----
    grows = []
    for b1 in GRID_B1:
        for a in GRID_ALPHA:
            for mp in GRID_MOVE:
                p = dict(BASE, alpha=a, move_prob=mp)
                sm = summarize(run(rng, p, b1, GRID_REPS))
                for key, row in sm.iterrows():
                    grows.append({"b1_true": b1, "alpha": a, "move_prob": mp, "measure": key, **{c: r(v, 2 if c.endswith("pct") else 4) for c, v in row.items()}})
    grid = pd.DataFrame(grows)
    grid.to_csv(RES / "grid.csv", index=False)

    def rg(df, col):
        return [r(df[col].min(), 4), r(df[col].max(), 4)]

    gsum = {}
    for key in MEAS:
        gk = grid[grid.measure == key]
        gsum[key] = {"spearman_raw_b0": rg(gk[gk.b1_true == 0], "spearman_raw"),
                     "top20_bug_share_b0": rg(gk[gk.b1_true == 0], "top20_bug_share_pct"),
                     "clear_effect_b0": rg(gk[gk.b1_true == 0], "clear_effect_pct"),
                     "clear_effect_b002": rg(gk[gk.b1_true == 0.02], "clear_effect_pct"),
                     "clear_effect_b005": rg(gk[gk.b1_true == 0.05], "clear_effect_pct"),
                     "std_coef_b0": rg(gk[gk.b1_true == 0], "std_coef_with_lines"),
                     "std_coef_b002": rg(gk[gk.b1_true == 0.02], "std_coef_with_lines")}
    gb0 = grid[grid.b1_true == 0]
    gsum["top20_bug_minus_line_b0_all"] = rg(gb0.assign(d=gb0.top20_bug_share_pct - gb0.top20_line_share_pct), "d")
    gsum["spearman_raw_b0_all"] = rg(gb0, "spearman_raw")
    gsum["top20_bug_share_b0_all"] = rg(gb0, "top20_bug_share_pct")
    for bb in ("0.02", "0.05"):
        g4 = grid[(grid.measure == "m4_move_as_full") & (grid.b1_true == float(bb))]
        gsum[f"m4_clear_b{bb}_by_move"] = {str(mp): rg(g4[g4.move_prob == mp], "clear_effect_pct") for mp in GRID_MOVE}
    g1 = grid[(grid.measure == "m1_count_recorded") & (grid.b1_true == 0)]
    gsum["m1_clear_b0_by_alpha"] = {str(a): rg(g1[g1.alpha == a], "clear_effect_pct") for a in GRID_ALPHA}
    piv = grid.pivot_table(index=["b1_true", "alpha", "move_prob"], columns="measure", values="clear_effect_pct")
    gsum["m1_ge_others_b0_count"] = int((piv.loc[0.0].m1_count_recorded >= piv.loc[0.0].drop(columns="m1_count_recorded").max(1)).sum())

    out = {"base_setting": BASE, "reps": REPS, "grid_reps": GRID_REPS,
           "base": {k: {MLAB[i]: {c: r(v, 2 if c.endswith("pct") else 4) for c, v in row.items()} for i, row in tab.iterrows()} for k, tab in tabs.items()},
           "base_extra_b1_0": extra_out,
           "one_run_b1_0": {"spearman_m2_bugs": r(spearman(one.added_lines + one.deleted_lines, one.bugs), 4),
                            "spearman_lines_bugs": r(spearman(one.lines, one.bugs), 4),
                            "files": N_FILES, "bugs_total": int(one.bugs.sum())}, "grid_summary": gsum,
           "note": "b1_true は置いた「機能の変更1回あたりのバグ」。clear_effect_pct は、行数もいっしょに入れて当てはめたとき、変更の量の係数が"
                   "標準誤差の2倍を超えた回の割合。std_coef は係数×変更の量の標準偏差÷バグの数の標準偏差。top20 は変更の量の上位20%のファイル"}
    with open(RES / "a1511_main.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)

    # ---- 図 ----
    t0_, t5 = tabs["0.0"], tabs["0.02"]
    xx = np.arange(len(MEAS))
    # 図1 そのままの見え方（b1=0）
    fig, ax = plt.subplots(figsize=(8.2, 4.3))
    ax.bar(xx - 0.2, t0_.top20_bug_share_pct, 0.4, color=BLUE, label="上位20%のファイルが持つバグの割合（%）")
    ax.bar(xx + 0.2, t0_.top20_line_share_pct, 0.4, color=LIGHT, label="同じファイルが持つ行数の割合（%）")
    for i, key in enumerate(MEAS):
        ax.text(i - 0.2, t0_.top20_bug_share_pct[key] + 0.8, f"{t0_.top20_bug_share_pct[key]:.1f}", ha="center", fontsize=8)
        ax.text(i + 0.2, t0_.top20_line_share_pct[key] + 0.8, f"{t0_.top20_line_share_pct[key]:.1f}", ha="center", fontsize=8)
    ax.axhline(20, color=GRAY, lw=0.8, ls="--", label="関係がなければ20%")
    ax.set_xticks(xx); ax.set_xticklabels([MSHORT[k] for k in MEAS], fontsize=8.5)
    ax.set_ylim(0, max(t0_.top20_bug_share_pct.max(), t0_.top20_line_share_pct.max()) * 1.3)
    ax.set_ylabel("割合（%）")
    ax.set_xlabel("変更の量の数え方（上位20%を選ぶ物差し）")
    ax.legend(frameon=False, fontsize=8.5, loc="upper left", ncol=2)
    ax.set_title("変更ではバグが増えないと置いても、変更の多いファイルにバグが集まる（行数の割合とほぼ同じ）", fontsize=10.5)
    save(fig, "a1511_raw_top20.png", SRC + f"。変更1回あたりのバグ0と置いて{REPS}回の平均")

    # 図2 行数も入れたときの「はっきりした効き目」
    fig, ax = plt.subplots(figsize=(8.2, 4.3))
    ax.bar(xx - 0.2, t0_.clear_effect_pct, 0.4, color=ORANGE, label="置いた値0（変更ではバグが増えない）")
    ax.bar(xx + 0.2, t5.clear_effect_pct, 0.4, color=BLUE, label="置いた値0.02")
    for i, key in enumerate(MEAS):
        ax.text(i - 0.2, t0_.clear_effect_pct[key] + 1.2, f"{t0_.clear_effect_pct[key]:.1f}", ha="center", fontsize=8)
        ax.text(i + 0.2, t5.clear_effect_pct[key] + 1.2, f"{t5.clear_effect_pct[key]:.1f}", ha="center", fontsize=8)
    ax.set_xticks(xx); ax.set_xticklabels([MSHORT[k] for k in MEAS], fontsize=8.5)
    ax.set_ylim(0, 125)
    ax.set_yticks([0, 20, 40, 60, 80, 100])
    ax.set_ylabel("「はっきりした効き目」が出た回（%）")
    ax.set_xlabel("変更の量の数え方")
    ax.legend(frameon=False, fontsize=8.5, loc="upper center", ncol=2)
    ax.set_title("行数もいっしょに入れたとき、変更の量に効き目が出た回（各300回）", fontsize=11.5)
    save(fig, "a1511_with_lines.png", SRC + "。「はっきり」＝係数が標準誤差の2倍を超えた")

    # 図3 1回分の散らばり：②足す＋消すとバグ、行数で色
    fig, ax = plt.subplots(figsize=(7.4, 4.3))
    sc = ax.scatter(one.added_lines + one.deleted_lines + 1, one.bugs + np.random.default_rng(1).uniform(-0.2, 0.2, N_FILES),
                    c=np.log10(one.lines), cmap="Blues", s=14, edgecolor="none", vmin=0.3, vmax=4.5)
    ax.set_xscale("log")
    from matplotlib.ticker import FuncFormatter
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:,.0f}"))
    ax.set_xlabel("② 足した行＋消した行（＋1、対数の目盛り）")
    ax.set_ylabel("1年に見つかったバグ（件）")
    ax.set_ylim(-0.5, one.bugs.max() + 1)
    cb = fig.colorbar(sc, ax=ax)
    cb.set_ticks([1, 2, 3, 4]); cb.set_ticklabels(["10行", "100行", "1,000行", "10,000行"])
    cb.set_label("ファイルの行数（色）")
    ax.set_title(f"変更ではバグが増えないと置いた1回分（500本）：順位の相関 {spearman(one.added_lines + one.deleted_lines, one.bugs):.2f}", fontsize=10.5)
    save(fig, "a1511_one_run.png", SRC + "。点の上下は重なりを避けるためにずらした")

    print(est.to_string())
    print(json.dumps(extra_out, ensure_ascii=False))
    print(json.dumps(gsum, ensure_ascii=False))
    print("one spearman m2", spearman(one.added_lines + one.deleted_lines, one.bugs))
    print("sec", round(time.time() - t0, 1))


if __name__ == "__main__":
    main()
