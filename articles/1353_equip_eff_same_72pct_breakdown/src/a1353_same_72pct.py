"""1353 設備の総合効率が同じ72%の2台は、止まった時間・遅く動いた分・不良の個数がそれぞれどれだけ違うのか？（架空のデータ）

作成者が置いた架空の工場の包装機（1日の計画の時間480分、本来の速さ1分100個、1か月20日、12か月分）。
台ごとの置き方：
  止まるまでに動く時間の平均 u（20〜2,000分、対数で一様）、1回の停止の長さの平均 L（1〜90分、対数で一様）。
  動く時間・停止の長さはどちらも平均がその値の指数分布の乱数。停止はシフトの終わりをまたぐと次の日の計画の時間に続く。
  速さの率 p（0.70〜1.00 の一様乱数）に日ごとの振れ（対数で標準偏差0.02、1.0で止める）。
  不良の率 q は、見込みの効率 u/(u+L)×p×(1−q) が 72% になるように決める（良品の率が0.75〜1.0に入らない台は作り直す）。
    日ごとの不良の率は q×（対数で標準偏差0.15の振れ）。作った数のうち不良の個数は日ごとに二項の乱数。
3つの率：稼働＝動いた時間÷480分、速さ＝作った数÷（100個×動いた時間）、良品＝良品÷作った数。効率＝3つの掛け算＝良品÷（100個×480分）。
1か月目の効率が 71.5〜72.5% に入った台を「効率72%の台」として取り出し、内訳・停止の回数・不良の個数・日ごとの効率・2か月目以降の効率を比べる。
確かめ：効率の目安 60・72・85% × 1回の停止の長さの上限 30・90・240分 の9通り（各1,500台）。seed 1353
"""
import json
import time
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from common import RES, DATA, save, BLUE, ORANGE, GRAY, INK, LIGHT, GREEN

SEED = 1353
SRC = "架空の工場の包装機（作成者が置いた停止・速さ・不良の率からの乱数、seed 1353）"
T_DAY, RATE, DAYS, MONTHS = 480.0, 100.0, 20, 12
N_BASE, N_GRID = 4000, 1500
BAND = 0.005


def r(x, d=4):
    return round(float(x), d)


def draw_machine(rng, target, lmax):
    while True:
        u = float(np.exp(rng.uniform(np.log(20), np.log(2000))))
        L = float(np.exp(rng.uniform(np.log(1), np.log(lmax))))
        p = float(rng.uniform(0.70, 1.00))
        Q = target / (u / (u + L) * p)
        if 0.75 <= Q <= 1.0:
            return u, L, p, 1.0 - Q


def sim_machine(rng, u, L, p, q):
    total = T_DAY * DAYS * MONTHS
    k = int(total / (u + L) * 1.5) + 50
    while True:
        run = rng.exponential(u, k)
        stp = rng.exponential(L, k)
        S = np.concatenate([[0.0], np.cumsum(run + stp)[:-1]])
        if S[-1] > total:
            break
        k *= 2
    C = np.concatenate([[0.0], np.cumsum(run)[:-1]])
    E = S + run
    nd = DAYS * MONTHS
    edges = np.arange(nd + 1) * T_DAY
    i = np.searchsorted(S, edges, side="right") - 1
    Rt = C[i] + np.minimum(edges - S[i], run[i])
    run_d = np.diff(Rt)
    nstop = np.histogram(E[E < total], bins=edges)[0]
    pd_ = np.minimum(1.0, p * np.exp(rng.normal(0, 0.02, nd)))
    made = np.round(RATE * run_d * pd_).astype(np.int64)
    qd = np.clip(q * np.exp(rng.normal(0, 0.15, nd)), 0, 1)
    bad = rng.binomial(made, qd)
    return run_d, nstop, made, bad


def month_stats(run_d, nstop, made, bad, m):
    s = slice(m * DAYS, (m + 1) * DAYS)
    run, mk, bd = run_d[s].sum(), made[s].sum(), bad[s].sum()
    good = mk - bd
    return dict(run=run, stop_min=T_DAY * DAYS - run, nstop=int(nstop[s].sum()), made=int(mk), bad=int(bd), good=int(good),
                A=run / (T_DAY * DAYS), P=mk / (RATE * run) if run > 0 else 0.0, Q=good / mk if mk > 0 else 0.0,
                eff=good / (RATE * T_DAY * DAYS))


def run_set(rng, n, target, lmax, keep_days=False):
    rows, days = [], {}
    for j in range(n):
        u, L, p, q = draw_machine(rng, target, lmax)
        run_d, nstop, made, bad = sim_machine(rng, u, L, p, q)
        ms = [month_stats(run_d, nstop, made, bad, m) for m in range(MONTHS)]
        m1 = ms[0]
        if abs(m1["eff"] - target) > BAND:
            continue
        eff_d = (made[:DAYS] - bad[:DAYS]) / (RATE * T_DAY)
        later = np.array([x["eff"] for x in ms[1:]])
        rows.append(dict(machine=j, u=u, L=L, p=p, q=q, **{k: m1[k] for k in m1},
                         slow_min=m1["run"] * (1 - m1["P"]),
                         bad_min=m1["bad"] / RATE,
                         day_eff_sd=float(eff_d.std()), low_days=int((eff_d < target - 0.12).sum()),
                         day_eff_min=float(eff_d.min()),
                         later_min=float(later.min()), later_max=float(later.max()), later_mean=float(later.mean())))
        if keep_days:
            days[j] = dict(run=run_d[:DAYS], nstop=nstop[:DAYS], made=made[:DAYS], bad=bad[:DAYS])
    return pd.DataFrame(rows), days


def pct(a, q):
    return float(np.percentile(a, q))


def summarize(df):
    out = {"n": int(len(df))}
    for k in ["A", "P", "Q"]:
        out[k] = {"min": r(df[k].min() * 100, 2), "p10": r(pct(df[k], 10) * 100, 2), "p90": r(pct(df[k], 90) * 100, 2), "max": r(df[k].max() * 100, 2)}
    for k in ["stop_min", "slow_min", "bad_min", "nstop", "bad", "made", "good"]:
        out[k] = {"min": r(df[k].min(), 1), "p10": r(pct(df[k], 10), 1), "p50": r(pct(df[k], 50), 1), "p90": r(pct(df[k], 90), 1), "max": r(df[k].max(), 1)}
    out["low_days"] = {"p10": r(pct(df.low_days, 10), 1), "p50": r(pct(df.low_days, 50), 1), "p90": r(pct(df.low_days, 90), 1), "max": int(df.low_days.max()),
                       "share_zero_pct": r((df.low_days == 0).mean() * 100, 2),
                       "share_any_low_pct": r((df.low_days > 0).mean() * 100, 2)}
    sp = df.later_max - df.later_min
    out["later_range_pt"] = {"p10": r(pct(sp, 10) * 100, 2), "p50": r(pct(sp, 50) * 100, 2), "p90": r(pct(sp, 90) * 100, 2), "max": r(sp.max() * 100, 2)}
    return out


def main():
    t0 = time.time()
    rng = np.random.default_rng(SEED)
    df, days = run_set(rng, N_BASE, 0.72, 90, keep_days=True)
    base = summarize(df)
    # 1回の停止の長さで分けた悪い日の数・月ごとの振れ
    bins = [(1, 5), (5, 20), (20, 90)]
    by_L = []
    for lo, hi in bins:
        s = df[(df.L >= lo) & (df.L < hi)]
        sp = (s.later_max - s.later_min) * 100
        by_L.append(dict(L_from=lo, L_to=hi, n=int(len(s)), low_days_mean=r(s.low_days.mean(), 3),
                         share_any_low_pct=r((s.low_days > 0).mean() * 100, 2), day_eff_sd_pt=r(s.day_eff_sd.mean() * 100, 3),
                         later_range_pt_median=r(np.median(sp), 2),
                         nstop_median=r(s.nstop.median(), 1)))
    # 2台の例：稼働の損失がいちばん多い台と、良品の損失がいちばん多い台
    a = df.loc[df.A.idxmin()]
    b = df.loc[df.Q.idxmin()]
    ex = {}
    for name, row in [("stop_heavy", a), ("bad_heavy", b)]:
        ex[name] = {k: (r(row[k] * 100, 2) if k in ("A", "P", "Q", "eff") else r(row[k], 2)) for k in
                    ["A", "P", "Q", "eff", "stop_min", "slow_min", "bad_min", "nstop", "made", "bad", "good", "u", "L", "low_days",
                     "later_min", "later_max"]}
        ex[name]["later_min"] = r(row.later_min * 100, 2)
        ex[name]["later_max"] = r(row.later_max * 100, 2)
        ex[name]["good_min"] = r(row.good / RATE, 2)
        ex[name]["day_eff_min"] = r(row.day_eff_min * 100, 2)
        ex[name]["machine"] = int(row.machine)
    # 確かめ
    grid = []
    for target in (0.60, 0.72, 0.85):
        for lmax in (30, 90, 240):
            g, _ = run_set(rng, N_GRID, target, lmax)
            sp = (g.later_max - g.later_min) * 100
            grid.append(dict(target_pct=int(target * 100), L_max=lmax, n=int(len(g)),
                             A_min=r(g.A.min() * 100, 2), A_max=r(g.A.max() * 100, 2), Q_min=r(g.Q.min() * 100, 2), Q_max=r(g.Q.max() * 100, 2),
                             nstop_min=int(g.nstop.min()), nstop_max=int(g.nstop.max()),
                             bad_min=int(g.bad.min()), bad_max=int(g.bad.max()),
                             made_ratio=r(g.made.max() / g.made.min(), 4), good_ratio=r(g.good.max() / g.good.min(), 4),
                             low_days_max=int(g.low_days.max()), share_any_low_pct=r((g.low_days > 0).mean() * 100, 2),
                             later_range_pt_p90=r(np.percentile(sp, 90), 2)))
    gdf = pd.DataFrame(grid)
    gdf.to_csv(RES / "grid.csv", index=False)
    out_cols = ["machine", "u", "L", "p", "q", "A", "P", "Q", "eff", "stop_min", "slow_min", "bad_min", "nstop", "made", "bad", "good",
                "low_days", "day_eff_sd", "later_min", "later_max"]
    df[out_cols].round(6).to_csv(DATA / "machines_72pct.csv", index=False)
    exd = []
    for name, row in [("停止の多い台", a), ("不良の多い台", b)]:
        d = days[int(row.machine)]
        for i in range(DAYS):
            exd.append(dict(machine=name, day=i + 1, run_min=r(d["run"][i], 3), stops=int(d["nstop"][i]), made=int(d["made"][i]), bad=int(d["bad"][i]),
                            eff_pct=r((d["made"][i] - d["bad"][i]) / (RATE * T_DAY) * 100, 3)))
    exdf = pd.DataFrame(exd)
    exdf.to_csv(DATA / "example_two_machines_days.csv", index=False)

    res = {"base": base, "by_stop_length": by_L, "examples": ex,
           "grid_summary": {"nstop_ratio_note": "停止の回数・不良の個数の最小と最大", "made_ratio_min": r(gdf.made_ratio.min(), 4), "made_ratio_max": r(gdf.made_ratio.max(), 4),
                            "good_ratio_max": r(gdf.good_ratio.max(), 4), "share_any_low_min": r(gdf.share_any_low_pct.min(), 2), "share_any_low_max": r(gdf.share_any_low_pct.max(), 2),
                            "later_range_p90_min": r(gdf.later_range_pt_p90.min(), 2), "later_range_p90_max": r(gdf.later_range_pt_p90.max(), 2)}}
    res["examples_compare"] = {"good_gap_pct": r((a.good / b.good - 1) * 100, 2), "bad_ratio": r(b.bad / a.bad, 2),
                               "bad_share_of_made_pct_bad_heavy": r(b.bad / b.made * 100, 2)}
    res["base"]["band_ratio_formula"] = r((0.72 + BAND) / (0.72 - BAND), 4)
    res["base"]["good_ratio_max_min"] = r(df.good.max() / df.good.min(), 4)
    res["base"]["made_ratio_max_min"] = r(df.made.max() / df.made.min(), 4)
    res["base"]["nstop_ratio_max_min"] = r(df.nstop.max() / max(df.nstop.min(), 1), 2)

    # 図1：2台の内訳（1か月の計画の時間9,600分）
    fig, ax = plt.subplots(figsize=(8, 3.6))
    labels = ["停止の多い台", "不良の多い台"]
    parts = [("止まった時間", "stop_min", ORANGE), ("遅く動いた分", "slow_min", LIGHT), ("不良に使った時間", "bad_min", GRAY), ("良品を作った時間", "good_min", BLUE)]
    for i, key in enumerate(["stop_heavy", "bad_heavy"]):
        left = 0
        for lab, k, c in parts:
            v = ex[key][k]
            ax.barh(i, v, left=left, color=c, label=lab if i == 0 else None)
            if v > 400:
                ax.text(left + v / 2, i, f"{v:,.0f}分", ha="center", va="center", fontsize=9, color="white" if c in (BLUE, ORANGE) else INK)
            left += v
    ax.set_yticks([0, 1])
    ax.set_yticklabels([f"{labels[0]}\n(停止{ex['stop_heavy']['nstop']:.0f}回・不良{ex['stop_heavy']['bad']:,.0f}個)",
                        f"{labels[1]}\n(停止{ex['bad_heavy']['nstop']:.0f}回・不良{ex['bad_heavy']['bad']:,.0f}個)"])
    ax.invert_yaxis()
    ax.set_xlim(0, T_DAY * DAYS)
    ax.set_xlabel("1か月の計画の時間（分、合計9,600分）")
    ax.set_title(f"1か月の効率は{ex['stop_heavy']['eff']}%と{ex['bad_heavy']['eff']}%：失った時間の中身が違う")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.22), ncol=4, frameon=False, fontsize=9)
    save(fig, "a1353_two_machines.png", "出典：" + SRC, y=-0.2)

    # 図2：2台の日ごとの効率
    fig, ax = plt.subplots(figsize=(8, 3.8))
    for name, c in [("停止の多い台", ORANGE), ("不良の多い台", BLUE)]:
        s = exdf[exdf.machine == name]
        ax.plot(s.day, s.eff_pct, "o-", color=c, label=name)
    ax.axhline(60, color=GRAY, ls="--", lw=1)
    ax.text(0.6, 61, "60%", color=GRAY, va="bottom", fontsize=9)
    ax.set_ylim(0, 100)
    ax.set_xticks(range(1, 21))
    ax.set_xlabel("1か月目の日")
    ax.set_ylabel("その日の効率（%）")
    ax.set_title("1か月で見ると同じ72%でも、日ごとの効率の振れ方は違う")
    ax.legend(frameon=False)
    save(fig, "a1353_daily.png", "出典：" + SRC)

    # 図3：1回の停止の長さで分けた、悪い日のある台の割合と、2〜12か月目の効率の幅
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.8))
    labs = [f"{b['L_from']}〜{b['L_to']}分\n({b['n']:,}台)" for b in by_L]
    v1 = [b["share_any_low_pct"] for b in by_L]
    v2 = [b["later_range_pt_median"] for b in by_L]
    axes[0].bar(labs, v1, color=BLUE)
    for i, v in enumerate(v1):
        axes[0].text(i, v + 1, f"{v}%", ha="center", fontsize=9)
    axes[0].set_ylim(0, 100)
    axes[0].set_ylabel("台の割合（%）")
    axes[0].set_title("1か月目に効率60%未満の日が\n1日でもあった台", fontsize=11)
    axes[1].bar(labs, v2, color=ORANGE)
    for i, v in enumerate(v2):
        axes[1].text(i, v + 0.1, f"{v}", ha="center", fontsize=9)
    axes[1].set_ylim(0, max(v2) * 1.3)
    axes[1].set_ylabel("ポイント（台ごとの中央値）")
    axes[1].set_title("2〜12か月目の月の効率の\nいちばん高い月と低い月の差", fontsize=11)
    for ax in axes:
        ax.set_xlabel("1回の停止の長さの平均")
    fig.suptitle(f"1か月目が効率72%だった{len(df):,}台を、1回の停止の長さで分けると", fontsize=12, y=1.03)
    save(fig, "a1353_by_stop_length.png", "出典：" + SRC, y=-0.1)

    res["run_sec"] = r(time.time() - t0, 1)
    run_sec = res.pop("run_sec")
    with open(RES / "a1353_main.json", "w", encoding="utf-8") as f:
        json.dump(res, f, ensure_ascii=False, indent=1)
    print(json.dumps(res, ensure_ascii=False, indent=1))
    print("sec", run_sec)


if __name__ == "__main__":
    main()
