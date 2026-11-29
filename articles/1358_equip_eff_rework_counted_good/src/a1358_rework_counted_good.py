"""1358 手直しして通した品を良品に数えると、良品の率と設備の総合効率はどれだけ高く出て、台どうしの差はどれだけ隠れるのか？（架空のデータ）

作成者が置いた架空の工場の成形機4台（台A〜台D）。1日の計画の時間は480分、仕様の速さは1分あたり4個、動いているあいだの速さは仕様の95%（1日ごとに1%ほど上下）。
停止：1日平均 台A 2.6回・台B 2.2回・台C 1.8回・台D 1.4回、1回の長さは中央値22分の右に長い乱数。
1回目で不良になる割合：台A 1%・台B 3%・台C 6%・台D 10%。
不良は台の外の手直しの場に回し、80%（基本）が直って通る。残りは捨てる。手直しは1個3分（作成者が置いた値）で、台の時間は使わない。
数え方①（1回目の良品だけ）：良品の率＝1回目で良品だった数÷作った数。
数え方②（手直しして通した品も良品）：良品の率＝（1回目の良品＋手直しで通った品）÷作った数。
設備の総合効率＝稼働率×速さの率×良品の率。250日を1日ずつ動かす。
良品の率の台どうしの差は、②では①の（1−手直しで直る割合）倍になる（式どおり）。
確かめ：手直しで直る割合（50・80・95%）×台Dの1回目の不良（6・10・15%）×台Dの停止の回数（1.4・2.0・2.6回）の27通り（各250日）。
"""
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from common import RES, DATA, save, BLUE, ORANGE, GRAY, INK, LIGHT, GREEN

SEED = 1358
SRC = "架空の工場の成形機4台（作成者が置いた停止・不良・手直しで直る割合からの乱数、seed 1358）"
P = 480.0
SPEC = 4.0
DAYS = 250
REWORK_MIN = 3.0
BASE = {"A": dict(n_stop=2.6, defect=0.01), "B": dict(n_stop=2.2, defect=0.03),
        "C": dict(n_stop=1.8, defect=0.06), "D": dict(n_stop=1.4, defect=0.10)}


def r(x, d=2):
    return round(float(x), d)


def sim(rng, n_stop, defect, fix, days=DAYS):
    k = rng.poisson(n_stop, days)
    stop = np.array([(22.0 * np.exp(0.5 * rng.standard_normal(kk))).sum() for kk in k])
    stop = np.minimum(stop, P * 0.8)
    run = P - stop
    v = SPEC * 0.95 * (1 + 0.01 * rng.standard_normal(days))
    made = np.floor(v * run).astype(int)
    bad = rng.binomial(made, defect)
    fixed = rng.binomial(bad, fix)
    return pd.DataFrame({"run_min": run, "made": made, "defects_first": bad, "reworked_ok": fixed})


def rates(df):
    avail = df.run_min / P
    perf = df.made / (df.run_min * SPEC)
    q1 = (df.made - df.defects_first) / df.made
    q2 = (df.made - df.defects_first + df.reworked_ok) / df.made
    return avail, perf, q1, q2


def summarize(df):
    avail, perf, q1, q2 = rates(df)
    return {"avail_pct": r(100 * avail.mean()), "perf_pct": r(100 * perf.mean()),
            "qual_first_pct": r(100 * q1.mean()), "qual_counted_pct": r(100 * q2.mean()),
            "eff_first_pct": r(100 * (avail * perf * q1).mean()), "eff_counted_pct": r(100 * (avail * perf * q2).mean()),
            "reworked_per_day": r(df.defects_first.mean(), 1), "rework_hours_per_day": r(df.defects_first.mean() * REWORK_MIN / 60, 2),
            "scrapped_per_day": r((df.defects_first - df.reworked_ok).mean(), 1)}, avail * perf * q1, avail * perf * q2


def main():
    rng = np.random.default_rng(SEED)
    res = {"seed": SEED, "planned_min": P, "spec_per_min": SPEC, "days": DAYS, "fix_rate_base": 0.8,
           "rework_min_per_item": REWORK_MIN, "machines": BASE, "stop_median_min": 22.0, "stop_len_log_sd": 0.5,
           "speed_vs_spec": 0.95, "speed_day_sd": 0.01}
    per, eff1, eff2, frames = {}, {}, {}, []
    for name, m in BASE.items():
        df = sim(rng, m["n_stop"], m["defect"], 0.8)
        s, o1, o2 = summarize(df)
        per[name], eff1[name], eff2[name] = s, o1.values, o2.values
        d = df.copy()
        d.insert(0, "day", np.arange(1, DAYS + 1))
        d.insert(0, "machine", name)
        frames.append(d.round(3))
    pd.concat(frames).to_csv(DATA / "machines_days.csv", index=False)
    pd.DataFrame([{"machine": k, **v} for k, v in per.items()]).to_csv(RES / "per_machine.csv", index=False)
    res["per_machine"] = per
    res["rank_eff_first"] = "＞".join(sorted(per, key=lambda k: -per[k]["eff_first_pct"]))
    res["rank_eff_counted"] = "＞".join(sorted(per, key=lambda k: -per[k]["eff_counted_pct"]))
    gq1 = per["A"]["qual_first_pct"] - per["D"]["qual_first_pct"]
    gq2 = per["A"]["qual_counted_pct"] - per["D"]["qual_counted_pct"]
    res["gap_A_D"] = {"qual_first_pt": r(gq1), "qual_counted_pt": r(gq2), "hidden_share_pct": r(100 * (1 - gq2 / gq1), 1),
                      "eff_first_pt": r(per["A"]["eff_first_pct"] - per["D"]["eff_first_pct"]),
                      "eff_counted_pt": r(per["A"]["eff_counted_pct"] - per["D"]["eff_counted_pct"]),
                      "qual_range_first_pt": r(max(v["qual_first_pct"] for v in per.values()) - min(v["qual_first_pct"] for v in per.values())),
                      "qual_range_counted_pt": r(max(v["qual_counted_pct"] for v in per.values()) - min(v["qual_counted_pct"] for v in per.values()))}
    res["days_D_ge_A"] = {"first_pct": r(100 * (eff1["D"] >= eff1["A"]).mean(), 1),
                          "counted_pct": r(100 * (eff2["D"] >= eff2["A"]).mean(), 1)}
    res["days_top"] = {}
    for tag, o in (("first", eff1), ("counted", eff2)):
        M = np.vstack([o[k] for k in BASE])
        top = np.array(list(BASE))[M.argmax(0)]
        res["days_top"][tag] = {k: r(100 * (top == k).mean(), 1) for k in BASE}

    # 確かめ：27通り（台Aは基本のまま、台Dを動かす）
    grid = []
    for fix in (0.5, 0.8, 0.95):
        for dD in (0.06, 0.10, 0.15):
            for sD in (1.4, 2.0, 2.6):
                a = sim(rng, 2.6, 0.01, fix)
                d = sim(rng, sD, dD, fix)
                sa, a1, a2 = summarize(a)
                sd, d1, d2 = summarize(d)
                g1 = sa["qual_first_pct"] - sd["qual_first_pct"]
                g2 = sa["qual_counted_pct"] - sd["qual_counted_pct"]
                grid.append({"fix_pct": fix * 100, "D_defect_pct": dD * 100, "D_stops_per_day": sD,
                             "A_eff_first_pct": sa["eff_first_pct"], "D_eff_first_pct": sd["eff_first_pct"],
                             "A_eff_counted_pct": sa["eff_counted_pct"], "D_eff_counted_pct": sd["eff_counted_pct"],
                             "qual_gap_first_pt": r(g1), "qual_gap_counted_pt": r(g2), "hidden_share_pct": r(100 * (1 - g2 / g1), 1),
                             "days_D_ge_A_first_pct": r(100 * (d1.values >= a1.values).mean(), 1),
                             "days_D_ge_A_counted_pct": r(100 * (d2.values >= a2.values).mean(), 1),
                             "D_rework_hours_per_day": sd["rework_hours_per_day"]})
    g = pd.DataFrame(grid)
    g.to_csv(RES / "grid.csv", index=False)
    flip = (g.A_eff_first_pct > g.D_eff_first_pct) & (g.D_eff_counted_pct > g.A_eff_counted_pct)
    res["grid_summary"] = {"n": len(g), "n_A_top_first": int((g.A_eff_first_pct > g.D_eff_first_pct).sum()),
                           "n_D_top_counted": int((g.D_eff_counted_pct > g.A_eff_counted_pct).sum()),
                           "n_flip_A_to_D": int(flip.sum()),
                           "n_flip_by_fix": {str(f): int((flip & (g.fix_pct == f * 100)).sum()) for f in (0.5, 0.8, 0.95)},
                           "n_flip_by_D_stops": {str(x): int((flip & (g.D_stops_per_day == x)).sum()) for x in (1.4, 2.0, 2.6)},
                           "hidden_share_by_fix": {str(f): [r(g[g.fix_pct == f * 100].hidden_share_pct.min(), 1),
                                                            r(g[g.fix_pct == f * 100].hidden_share_pct.max(), 1)] for f in (0.5, 0.8, 0.95)},
                           "days_D_ge_A_first_min": r(g.days_D_ge_A_first_pct.min(), 1), "days_D_ge_A_first_max": r(g.days_D_ge_A_first_pct.max(), 1),
                           "days_D_ge_A_counted_min": r(g.days_D_ge_A_counted_pct.min(), 1), "days_D_ge_A_counted_max": r(g.days_D_ge_A_counted_pct.max(), 1)}
    (RES / "a1358_main.json").write_text(json.dumps(res, ensure_ascii=False, indent=1))

    names = list(BASE)
    labels = [f"台{k}\n（1回目の不良{int(BASE[k]['defect'] * 100)}%）" for k in names]
    # 図1：良品の率（点）
    fig, ax = plt.subplots(figsize=(7.4, 4.3))
    x = np.arange(4)
    q1 = [per[k]["qual_first_pct"] for k in names]
    q2 = [per[k]["qual_counted_pct"] for k in names]
    for i in range(4):
        ax.plot([x[i], x[i]], [q1[i], q2[i]], color=GRAY, lw=1)
    ax.scatter(x, q1, color=BLUE, s=50, zorder=3, label="①1回目の良品だけ")
    ax.scatter(x, q2, color=ORANGE, s=50, zorder=3, label="②手直しして通した品も良品")
    for i in range(4):
        ax.text(x[i] + 0.08, q1[i], f"{q1[i]}%", va="center", fontsize=8.5, color=BLUE)
        ax.text(x[i] + 0.08, q2[i] + 0.35, f"{q2[i]}%", va="center", fontsize=8.5, color=ORANGE)
    ax.set_xticks(x, labels, fontsize=9)
    ax.set_xlim(-0.4, 3.7)
    ax.set_ylim(88, 101)
    ax.set_ylabel("良品の率（%、250日の平均）")
    ax.set_title(f"台どうしの差は①で{res['gap_A_D']['qual_range_first_pt']}ポイント、②で{res['gap_A_D']['qual_range_counted_pt']}ポイント")
    ax.legend(frameon=False, fontsize=9, loc="lower left")
    save(fig, "a1358_quality.png", SRC + "　※縦軸は88%から")

    # 図2：効率（棒、0から）
    fig, ax = plt.subplots(figsize=(7.4, 4.3))
    o1 = [per[k]["eff_first_pct"] for k in names]
    o2 = [per[k]["eff_counted_pct"] for k in names]
    ax.bar(x - 0.2, o1, 0.4, color=BLUE, label="①1回目の良品だけ")
    ax.bar(x + 0.2, o2, 0.4, color=ORANGE, label="②手直しして通した品も良品")
    for i in range(4):
        ax.text(x[i] - 0.2, o1[i] + 1.2, f"{o1[i]}", ha="center", fontsize=8)
        ax.text(x[i] + 0.2, o2[i] + 1.2, f"{o2[i]}", ha="center", fontsize=8)
    ax.set_xticks(x, labels, fontsize=9)
    ax.set_ylim(0, 112)
    ax.set_ylabel("設備の総合効率（%、250日の平均）")
    ax.set_title(f"いちばん高い台は①で台{res['rank_eff_first'][0]}、②で台{res['rank_eff_counted'][0]}")
    ax.legend(frameon=False, fontsize=9, loc="upper center", ncol=2)
    save(fig, "a1358_eff.png", SRC)

    # 図3：27通り
    fig, ax = plt.subplots(figsize=(8.2, 4.4))
    gg = g.reset_index(drop=True)
    xs = np.arange(len(gg))
    ax.bar(xs - 0.2, gg.days_D_ge_A_first_pct, 0.4, color=BLUE, label="①1回目の良品だけ")
    ax.bar(xs + 0.2, gg.days_D_ge_A_counted_pct, 0.4, color=ORANGE, label="②手直しして通した品も良品")
    ax.set_xticks(xs, [f"{int(a)}%\n{int(b)}%\n{c}" for a, b, c in zip(gg.fix_pct, gg.D_defect_pct, gg.D_stops_per_day)], fontsize=6.5)
    ax.set_ylim(0, 100)
    ax.set_ylabel("台Dの効率が台A以上だった日（%）")
    ax.set_xlabel("手直しで直る割合（上）・台Dの1回目の不良（中）・台Dの1日の停止の回数（下）")
    ax.set_title("台Dが台A以上に見える日の割合（27通り、各250日）")
    ax.legend(frameon=False, fontsize=9, loc="upper left")
    save(fig, "a1358_grid.png", SRC, y=-0.08)
    print(json.dumps(res, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
