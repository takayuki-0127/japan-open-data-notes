"""1494 1%の段に入れる人を、その日に開いた人の中からでたらめに選ぶと、よく使う人がどれだけ多く入り、利用者あたりの落ちる率はどれだけ高く出るのか？（架空のデータ）

作成者が置いた架空の写真整理のアプリ。利用者20万人。
・利用者ごとの1日に開く回数の平均 λ は、作成者が置いた右に長い形から引く（基本：平均1.5回、ばらつきの大きさ〔標準偏差÷平均〕1.0）
・ある日に1回でも開く確からしさは 1−e^(−λ)（その日に開く回数は λ を平均とする数の乱数）
・新しい版の、起動1回あたりの落ちる確からしさ p。基本は全員同じ20件/1万起動（落ち方A）
  確かめ：よく使う人ほど落ちやすい（写真が多くたまる。p∝λ^0.5、落ち方B）、よく使う人ほど落ちにくい（p∝λ^−0.5、落ち方C）。
  B・C は、全員に配ったときの起動1万回あたりの件数が20件になるようにそろえた
・0日目に新しい版を1%（2,000人）に配る。選び方は
  ①登録している利用者全員からでたらめに選ぶ
  ②0日目に開いた人の中からでたらめに選ぶ
  ③②の人に、前の28日に開いた日数で重みを付ける（重み＝28÷開いた日数。0日なら28）
・配った人の1〜7日目の起動と落ちた件数を数える。比べる相手は、全員に配ったときの1〜7日目の見込み
  （乱数の振れを除くため、1人ずつの「開く見込み」「1回以上落ちる見込み」を全員で足して割った値。起動1万回あたりは置いた20件そのもの）
数える値：選んだ人に入った「よく使う人」（λ が上位2割の人）の割合、1人あたりの起動の回数、
         利用者あたりの落ちる率（7日のうちに開いた人のうち、1回以上落ちた人の割合）、起動1万回あたりの落ちる件数
選び直しは2,000回（確かめは1,000回）。利用者と0日目に開いた人は、置き方ごとに1回作って固定した
確かめ：ばらつきの大きさ 0.5・1.0・1.5・2.0 × 落ち方A・B・C、数える日数 1・7・28日
seed 1494
"""
import json
import time
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from common import RES, DATA, save, BLUE, ORANGE, GRAY, INK, LIGHT, GREEN

SEED = 1494
SRC = "架空の写真整理のアプリの利用者（作成者が置いた開く回数・落ちる確からしさからの乱数、seed 1494）"
N = 200_000
NS = 2_000          # 1%
MEAN = 1.5
P0 = 20 / 10_000
PAST = 28
CVS = [0.5, 1.0, 1.5, 2.0]
KINDS = {"A": 0.0, "B": 0.5, "C": -0.5}
KIND_LABEL = {"A": "落ち方A：全員同じ", "B": "落ち方B：よく使う人ほど落ちやすい", "C": "落ち方C：よく使う人ほど落ちにくい"}
METHODS = {"all": "①登録者全員から選ぶ", "openers": "②その日に開いた人から選ぶ", "weighted": "③②に開いた日数で重み"}
DAYS_LIST = [1, 7, 28]


def r(x, d=3):
    return round(float(x), d) + 0.0


def make_population(rng, cv, kind):
    k = 1 / cv ** 2
    lam = rng.gamma(k, MEAN / k, N)
    m = lam ** KINDS[kind]
    m = m / ((lam * m).sum() / lam.sum())        # 全員に配ったときの起動あたりの率をそろえる
    p = np.minimum(P0 * m, 1.0)
    open_day = 1 - np.exp(-lam)
    past_days = rng.binomial(PAST, open_day)
    opened0 = rng.random(N) < open_day
    heavy = lam >= np.quantile(lam, 0.8)
    return lam, p, past_days, opened0, heavy


def observe(rng, lam, p, days):
    launches = rng.poisson(lam * days)
    crashes = rng.binomial(launches, p)
    return launches, crashes


def run(rng, cv, kind, days, reps):
    lam, p, past_days, opened0, heavy = make_population(rng, cv, kind)
    # 全員に配ったとき（乱数の振れを除いた見込み：開いた人の見込み・落ちた人の見込みを全員で足す）
    p_act = 1 - np.exp(-lam * days)
    p_hit = 1 - np.exp(-lam * days * p)
    target = {"heavy_pct": r(heavy.mean() * 100, 2),
              "launch_per_user": r(lam.mean() * days, 3),
              "user_rate_pct": r(p_hit.sum() / p_act.sum() * 100, 3),
              "per10k": r((lam * p).sum() / lam.sum() * 10_000, 3)}
    pool = {"all": np.arange(N), "openers": np.flatnonzero(opened0)}
    out = {m: {"heavy": [], "lpu": [], "urate": [], "per10k": []} for m in METHODS}
    for _ in range(reps):
        for m, pidx in pool.items():
            idx = rng.choice(pidx, NS, replace=False)
            l, c = observe(rng, lam[idx], p[idx], days)
            a = l > 0
            hit = (c > 0) & a
            out[m]["heavy"].append(heavy[idx].mean() * 100)
            out[m]["lpu"].append(l.mean())
            out[m]["urate"].append(hit.sum() / a.sum() * 100)
            out[m]["per10k"].append(c.sum() / l.sum() * 10_000)
            if m == "openers":
                w = PAST / np.maximum(past_days[idx], 1)
                out["weighted"]["heavy"].append((w * heavy[idx]).sum() / w.sum() * 100)
                out["weighted"]["lpu"].append((w * l).sum() / w.sum())
                out["weighted"]["urate"].append((w * hit).sum() / (w * a).sum() * 100)
                out["weighted"]["per10k"].append((w * c).sum() / (w * l).sum() * 10_000)
    rows = []
    for m in METHODS:
        o = {kk: np.array(v) for kk, v in out[m].items()}
        rows.append({"cv": cv, "kind": kind, "days": days, "method": m, "method_label": METHODS[m],
                     "heavy_pct_mean": r(o["heavy"].mean(), 2),
                     "launch_per_user_mean": r(o["lpu"].mean(), 3),
                     "user_rate_pct_mean": r(o["urate"].mean(), 3),
                     "user_rate_pct_p10": r(np.percentile(o["urate"], 10), 3),
                     "user_rate_pct_p90": r(np.percentile(o["urate"], 90), 3),
                     "user_rate_over_target": r(o["urate"].mean() / target["user_rate_pct"], 3),
                     "per10k_mean": r(o["per10k"].mean(), 3),
                     "per10k_p10": r(np.percentile(o["per10k"], 10), 3),
                     "per10k_p90": r(np.percentile(o["per10k"], 90), 3),
                     "per10k_over_target": r(o["per10k"].mean() / target["per10k"], 3),
                     "target_heavy_pct": target["heavy_pct"],
                     "target_launch_per_user": target["launch_per_user"],
                     "target_user_rate_pct": target["user_rate_pct"],
                     "target_per10k": target["per10k"],
                     "openers_share_pct": r(opened0.mean() * 100, 2), "reps": reps})
    return rows, (lam, p, past_days, opened0, heavy)


def main():
    t0 = time.time()
    rng = np.random.default_rng(SEED)
    base_rows, popu = run(rng, 1.0, "A", 7, 2000)
    base = pd.DataFrame(base_rows)
    base.to_csv(RES / "base_methods.csv", index=False)
    lam, p, past_days, opened0, heavy = popu
    pd.DataFrame({"user": np.arange(3000), "opens_per_day_mean": np.round(lam[:3000], 4),
                  "crash_per_launch": np.round(p[:3000], 6), "past28_open_days": past_days[:3000],
                  "opened_day0": opened0[:3000].astype(int), "heavy_top20": heavy[:3000].astype(int)}
                 ).to_csv(DATA / "users_first3000.csv", index=False)

    grid = []
    for cv in CVS:
        for kind in KINDS:
            rows, _ = run(rng, cv, kind, 7, 1000)
            grid += rows
    gd = pd.DataFrame(grid)
    gd.to_csv(RES / "grid_cv_kind.csv", index=False)

    drows = []
    for d in DAYS_LIST:
        rows, _ = run(rng, 1.0, "A", d, 1000)
        drows += rows
    dd = pd.DataFrame(drows)
    dd.to_csv(RES / "by_days.csv", index=False)

    def pick(df, m):
        return df[df["method"] == m].iloc[0]
    op = gd[gd["method"] == "openers"]
    wt = gd[gd["method"] == "weighted"]
    main_json = {
        "setting": {"users": N, "chosen": NS, "opens_per_day_mean": MEAN, "crash_per10k": 20, "days": 7,
                    "past_days_for_weight": PAST, "reps_base": 2000, "reps_check": 1000},
        "base": {m: {kk: pick(base, m)[kk] for kk in ("heavy_pct_mean", "launch_per_user_mean", "user_rate_pct_mean",
                                                      "user_rate_pct_p10", "user_rate_pct_p90", "user_rate_over_target",
                                                      "per10k_mean", "per10k_over_target")} for m in METHODS},
        "target": {kk: base.iloc[0][kk] for kk in ("target_heavy_pct", "target_launch_per_user",
                                                   "target_user_rate_pct", "target_per10k")},
        "openers_share_pct": base.iloc[0]["openers_share_pct"],
        "grid_openers_user_rate_over_target_range": [r(op["user_rate_over_target"].min()), r(op["user_rate_over_target"].max())],
        "grid_openers_per10k_over_target_range_kindA": [r(op[op.kind == "A"]["per10k_over_target"].min()), r(op[op.kind == "A"]["per10k_over_target"].max())],
        "grid_weighted_user_rate_over_target_range": [r(wt["user_rate_over_target"].min()), r(wt["user_rate_over_target"].max())],
        "grid_openers_per10k_over_target_range_kindB": [r(op[op.kind == "B"]["per10k_over_target"].min()), r(op[op.kind == "B"]["per10k_over_target"].max())],
        "grid_openers_per10k_over_target_range_kindC": [r(op[op.kind == "C"]["per10k_over_target"].min()), r(op[op.kind == "C"]["per10k_over_target"].max())],
        "grid_openers_heavy_pct_range": [r(op["heavy_pct_mean"].min(), 2), r(op["heavy_pct_mean"].max(), 2)],
    }
    (RES / "a1494_main.json").write_text(json.dumps(main_json, ensure_ascii=False, indent=1), encoding="utf-8")

    # 図1：選び方ごとの、よく使う人の割合と1人あたりの起動
    fig, axes = plt.subplots(1, 2, figsize=(9.6, 4.0))
    labels = ["全員に配る", "①全員から", "②開いた人から", "③②に重み"]
    hv = [base.iloc[0]["target_heavy_pct"]] + [pick(base, m)["heavy_pct_mean"] for m in METHODS]
    lp = [base.iloc[0]["target_launch_per_user"]] + [pick(base, m)["launch_per_user_mean"] for m in METHODS]
    cols = [GRAY, BLUE, ORANGE, GREEN]
    for ax, vals, yl, fmt in ((axes[0], hv, "選んだ人のうち、よく使う人（上位2割）の割合（%）", "{:.2f}%"),
                              (axes[1], lp, "1人あたりの7日の起動の回数", "{:.3f}回")):
        x = np.arange(4)
        ax.bar(x, vals, color=cols, width=0.6)
        for i, v in enumerate(vals):
            ax.text(i, v, fmt.format(v), ha="center", va="bottom", fontsize=9)
        ax.set_xticks(x); ax.set_xticklabels(labels, fontsize=9)
        ax.set_ylim(0, max(vals) * 1.18); ax.set_ylabel(yl, fontsize=10)
    fig.suptitle("その日に開いた人から選ぶと、よく使う人が多く入る（2,000回の平均）", fontsize=13)
    save(fig, "a1494_heavy_share.png", SRC + "\n基本の置き方（平均1.5回・ばらつきの大きさ1.0・落ち方A）。「全員に配る」は全員に配ったときの見込み")

    # 図2：利用者あたりの落ちる率と起動1万回あたり
    fig, axes = plt.subplots(1, 2, figsize=(9.6, 4.0))
    for ax, key, tkey, yl, fmt in ((axes[0], "user_rate_pct", "target_user_rate_pct", "利用者あたりの落ちる率（%）", "{:.3f}%"),
                                   (axes[1], "per10k", "target_per10k", "起動1万回あたりの落ちる件数", "{:.3f}件")):
        vals = [base.iloc[0][tkey]] + [pick(base, m)[key + "_mean"] for m in METHODS]
        lo = [0] + [pick(base, m)[key + "_mean"] - pick(base, m)[key + "_p10"] for m in METHODS]
        hi = [0] + [pick(base, m)[key + "_p90"] - pick(base, m)[key + "_mean"] for m in METHODS]
        x = np.arange(4)
        ax.bar(x, vals, color=cols, width=0.6)
        ax.errorbar(x[1:], vals[1:], yerr=[lo[1:], hi[1:]], fmt="none", ecolor=INK, capsize=4, lw=1)
        for i, v in enumerate(vals):
            ax.text(i, v * 0.5, fmt.format(v), ha="center", va="center", fontsize=8.5, color="white")
        ax.set_xticks(x); ax.set_xticklabels(labels, fontsize=9)
        ax.set_ylim(0, max(np.array(vals) + np.array(hi)) * 1.15); ax.set_ylabel(yl, fontsize=10)
    fig.suptitle("利用者あたりの率は②で高く出て、起動あたりの件数はほぼ変わらない（落ち方A）", fontsize=12.5)
    save(fig, "a1494_rates.png", SRC + "\n棒は2,000回の平均、線は10〜90%の範囲。落ち方Aでは起動あたりの確からしさが全員同じ（作りどおり）")

    # 図3：ばらつきの大きさごとの、②の利用者あたりの率÷全員に配ったときの率
    fig, ax = plt.subplots(figsize=(7.4, 4.0))
    w = 0.26
    x = np.arange(len(CVS))
    for j, (kind, col) in enumerate(zip(KINDS, (BLUE, ORANGE, GREEN))):
        v = [op[(op.cv == cv) & (op.kind == kind)]["user_rate_over_target"].iloc[0] for cv in CVS]
        ax.bar(x + (j - 1) * w, v, w, color=col, label=KIND_LABEL[kind])
        for i, vv in enumerate(v):
            ax.text(i + (j - 1) * w, vv + 0.02, f"{vv:.3f}", ha="center", fontsize=7.5)
    ax.axhline(1, color=INK, lw=0.8, ls="--")
    ax.set_xticks(x); ax.set_xticklabels([f"{c:g}" for c in CVS])
    ax.set_ylim(0, 2.6)
    ax.set_xlabel("利用者ごとの開く回数のばらつきの大きさ（標準偏差÷平均）")
    ax.set_ylabel("全員に配ったときの何倍か")
    ax.set_title("②の利用者あたりの率が何倍に出るか（1,000回の平均）")
    ax.legend(frameon=False, fontsize=8.5, loc="upper left")
    save(fig, "a1494_grid.png", SRC + "　数える日数は7日")
    print("sec", round(time.time() - t0, 1))


if __name__ == "__main__":
    main()
