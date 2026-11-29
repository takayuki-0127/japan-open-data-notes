"""1357 速さの率の基準を、仕様の速さ・過去にいちばん速かった速さ・ふだんの速さのどれにするかで、速さの率はどれだけ違うのか？（架空のデータ）

作成者が置いた架空の工場の印刷機3台（台A・台B・台C）。どれも仕様の速さは1分あたり100枚、1日の計画の時間は480分。
動いているあいだの本当の速さ（1日の平均）：台A 平均90枚・1日ごとの上下1.5%、台B 平均102枚（仕様が控えめに書かれた台）・1.5%、台C 平均92枚・5%（日によって速さが大きく上下する台）。
停止：1日平均 台A 2回・台B 2.5回・台C 1.5回、1回の長さは中央値20分の右に長い乱数。不良：台A 1.5%・台B 2%・台C 1%。
去年250日・今年250日を1日ずつ動かす。速さの率の基準を3つ置く：
 ①仕様の速さ（100枚）、②過去にいちばん速かった速さ（去年250日の1日の速さの最大）、③ふだんの速さ（去年250日の1日の速さの中央値）。
今年250日の速さの率＝作った数÷（動いていた時間×基準の速さ）。設備の総合効率＝稼働率×速さの率×良品の率。
確かめ：1日ごとの上下（1・2・4・8%）×過去の最高を取る日数（20・60・250日）の12通り（各200回、速さだけを乱数で作る）。
同じ上下の日が続くなら、基準の日数 n のあとの1日が過去の最高を超える確率は 1/(n+1)（式どおり）。
"""
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from common import RES, DATA, save, BLUE, ORANGE, GRAY, INK, LIGHT, GREEN

SEED = 1357
SRC = "架空の工場の印刷機3台（作成者が置いた速さ・上下・停止・不良の割合からの乱数、seed 1357）"
P = 480.0
SPEC = 100.0
DAYS = 250
MACH = {"A": dict(mean=90.0, cv=0.015, n_stop=2.0, defect=0.015),
        "B": dict(mean=102.0, cv=0.015, n_stop=2.5, defect=0.02),
        "C": dict(mean=92.0, cv=0.05, n_stop=1.5, defect=0.01)}
BASES = [("spec", "仕様の速さ"), ("best", "過去にいちばん速かった速さ"), ("usual", "ふだんの速さ")]


def r(x, d=2):
    return round(float(x), d)


def sim(rng, m, days):
    rows = []
    for _ in range(days):
        k = rng.poisson(m["n_stop"])
        stop = float((20.0 * np.exp(0.6 * rng.standard_normal(k))).sum())
        stop = min(stop, P * 0.8)
        run = P - stop
        v = m["mean"] * (1 + m["cv"] * rng.standard_normal())
        made = int(np.floor(v * run))
        bad = int(rng.binomial(made, m["defect"]))
        rows.append({"run_min": run, "speed": made / run, "made": made, "defects": bad})
    return pd.DataFrame(rows)


def main():
    rng = np.random.default_rng(SEED)
    res = {"seed": SEED, "planned_min": P, "spec_per_min": SPEC, "days_last_year": DAYS, "days_this_year": DAYS,
           "machines": MACH, "stop_median_min": 20.0, "stop_len_log_sd": 0.6, "speed_and_stops_same_both_years": True}
    per, daily, datarows = {}, [], []
    for name, m in MACH.items():
        last, this = sim(rng, m, DAYS), sim(rng, m, DAYS)
        base = {"spec": SPEC, "best": float(last.speed.max()), "usual": float(last.speed.median())}
        avail = this.run_min / P
        qual = (this.made - this.defects) / this.made
        out = {"base_spec": r(base["spec"], 2), "base_best": r(base["best"], 2), "base_usual": r(base["usual"], 2),
               "true_mean_speed": r(this.speed.mean(), 2),
               "avail_pct": r(100 * avail.mean()), "qual_pct": r(100 * qual.mean())}
        for key, _ in BASES:
            perf = this.made / (this.run_min * base[key])
            eff = avail * perf * qual
            out[f"perf_{key}_pct"] = r(100 * perf.mean())
            out[f"perf_{key}_min_pct"] = r(100 * perf.min())
            out[f"perf_{key}_max_pct"] = r(100 * perf.max())
            out[f"days_over100_{key}"] = int((perf > 1).sum())
            out[f"eff_{key}_pct"] = r(100 * eff.mean())
            out[f"days_eff_over100_{key}"] = int((eff > 1).sum())
        per[name] = out
        for yr, df in (("last", last), ("this", this)):
            for i, row in enumerate(df.itertuples(), 1):
                datarows.append({"machine": name, "year": yr, "day": i, "run_min": round(row.run_min, 3),
                                 "made": row.made, "defects": row.defects})
        d = this.copy()
        d.insert(0, "day", np.arange(1, DAYS + 1))
        d.insert(0, "machine", name)
        for key, _ in BASES:
            d[f"perf_{key}"] = (this.made / (this.run_min * base[key])).round(5)
        daily.append(d.round(5))
    res["per_machine"] = per
    pd.DataFrame(datarows).to_csv(DATA / "machines_days.csv", index=False)
    pd.concat(daily).to_csv(RES / "this_year_days.csv", index=False)
    pd.DataFrame([{"machine": k, **v} for k, v in per.items()]).to_csv(RES / "per_machine.csv", index=False)

    # 台の順位（効率の高い順）
    ranks = {}
    for key, _ in BASES:
        order = sorted(per, key=lambda k: -per[k][f"eff_{key}_pct"])
        ranks[key] = "＞".join(order)
    for key, _ in BASES:
        order = sorted(per, key=lambda k: -per[k][f"perf_{key}_pct"])
        ranks[f"perf_{key}"] = "＞".join(order)
    res["rank_by_eff"] = {k: ranks[k] for k, _ in BASES}
    res["rank_by_perf"] = {k: ranks[f"perf_{k}"] for k, _ in BASES}
    # 同じ台で、基準による速さの率の幅
    res["perf_spread_pt"] = {k: r(max(v[f"perf_{b}_pct"] for b, _ in BASES) - min(v[f"perf_{b}_pct"] for b, _ in BASES))
                             for k, v in per.items()}

    # 確かめ：上下の大きさ×過去の最高を取る日数（速さだけ）
    REPS = 200
    grid = []
    for cv in (0.01, 0.02, 0.04, 0.08):
        for n in (20, 60, 250):
            v = 100.0 * (1 + cv * rng.standard_normal((REPS, n + DAYS)))
            hist, now = v[:, :n], v[:, n:]
            best = hist.max(1, keepdims=True)
            usual = np.median(hist, 1, keepdims=True)
            pb, pu = now / best, now / usual
            grid.append({"cv_pct": cv * 100, "history_days": n,
                         "perf_best_pct": r(100 * pb.mean()), "perf_usual_pct": r(100 * pu.mean()),
                         "days_over100_best": r((pb > 1).sum(1).mean(), 2),
                         "days_over100_best_formula": r(DAYS / (n + 1), 2),
                         "days_over100_usual": r((pu > 1).sum(1).mean(), 2),
                         "days_over100_best_p10": r(np.percentile((pb > 1).sum(1), 10), 1),
                         "days_over100_best_p90": r(np.percentile((pb > 1).sum(1), 90), 1)})
    g = pd.DataFrame(grid)
    g.to_csv(RES / "grid.csv", index=False)
    res["grid_summary"] = {"perf_best_min_pct": r(g.perf_best_pct.min()), "perf_best_max_pct": r(g.perf_best_pct.max()),
                           "perf_usual_min_pct": r(g.perf_usual_pct.min()), "perf_usual_max_pct": r(g.perf_usual_pct.max()),
                           "days_over100_usual_min": r(g.days_over100_usual.min()), "days_over100_usual_max": r(g.days_over100_usual.max())}
    (RES / "a1357_main.json").write_text(json.dumps(res, ensure_ascii=False, indent=1))

    # 図1：台ごと・基準ごとの速さの率
    cols = [GRAY, ORANGE, BLUE]
    fig, ax = plt.subplots(figsize=(7.6, 4.4))
    x = np.arange(3)
    for j, (key, lab) in enumerate(BASES):
        vals = [per[k][f"perf_{key}_pct"] for k in MACH]
        ax.bar(x + (j - 1) * 0.27, vals, 0.27, color=cols[j], label=lab)
        for i, v in enumerate(vals):
            ax.text(x[i] + (j - 1) * 0.27, v + 1.5, f"{v}", ha="center", fontsize=8)
    ax.axhline(100, color=INK, lw=0.8, ls=":")
    ax.set_xticks(x, ["台A", "台B（仕様より速い）", "台C（日ごとの上下が大きい）"])
    ax.set_ylim(0, 132)
    ax.set_ylabel("今年250日の速さの率の平均（%）")
    ax.set_title("同じ台・同じ250日でも、基準で速さの率が変わる")
    ax.legend(frameon=False, fontsize=9, loc="upper center", ncol=3)
    save(fig, "a1357_rates.png", SRC)

    # 図2：100%を超えた日数
    fig, ax = plt.subplots(figsize=(7.6, 4.4))
    for j, (key, lab) in enumerate(BASES):
        vals = [per[k][f"days_over100_{key}"] for k in MACH]
        ax.bar(x + (j - 1) * 0.27, vals, 0.27, color=cols[j], label=lab)
        for i, v in enumerate(vals):
            ax.text(x[i] + (j - 1) * 0.27, v + 3, f"{v}", ha="center", fontsize=8.5)
    ax.set_xticks(x, ["台A", "台B（仕様より速い）", "台C（日ごとの上下が大きい）"])
    ax.set_ylim(0, 280)
    ax.set_ylabel("速さの率が100%を超えた日数（250日のうち）")
    top = max(per[k][f"days_over100_{b}"] for k in MACH for b, _ in BASES)
    ax.set_title(f"100%を超えた日の数も、基準で0日から{top}日まで分かれた")
    ax.legend(frameon=False, fontsize=9, loc="upper left")
    save(fig, "a1357_days_over.png", SRC)

    # 図3：確かめ
    fig, axs = plt.subplots(1, 2, figsize=(9.6, 4.2))
    mk = {20: "o", 60: "s", 250: "^"}
    for n in (20, 60, 250):
        sub = g[g.history_days == n]
        axs[0].plot(sub.cv_pct, sub.perf_best_pct, marker=mk[n], color=ORANGE, alpha=0.45 + 0.2 * [20, 60, 250].index(n),
                    label=f"過去{n}日の最高")
    sub = g[g.history_days == 250]
    axs[0].plot(sub.cv_pct, sub.perf_usual_pct, marker="o", color=BLUE, label="ふだん（過去250日の中央値）")
    axs[0].set_xlabel("1日ごとの速さの上下（%）")
    axs[0].set_ylabel("速さの率の平均（%）")
    axs[0].set_ylim(70, 105)
    axs[0].set_title("過去の最高を基準にすると、上下が大きいほど低い", fontsize=10.5)
    axs[0].legend(frameon=False, fontsize=8.5)
    sub = g[g.cv_pct == 2.0]
    xs = np.arange(3)
    axs[1].bar(xs - 0.2, sub.days_over100_best, 0.4, color=ORANGE, label="乱数（上下2%、200回の平均）")
    axs[1].bar(xs + 0.2, sub.days_over100_best_formula, 0.4, color=LIGHT, label="式 250÷(日数＋1)")
    for i, (a, b) in enumerate(zip(sub.days_over100_best, sub.days_over100_best_formula)):
        axs[1].text(i - 0.2, a + 0.3, f"{a}", ha="center", fontsize=8)
        axs[1].text(i + 0.2, b + 0.3, f"{b}", ha="center", fontsize=8)
    axs[1].set_xticks(xs, [f"過去{n}日" for n in sub.history_days])
    axs[1].set_ylim(0, 15)
    axs[1].set_ylabel("過去の最高を超えた日数（250日のうち）")
    axs[1].set_title("超える日の数は、最高を取った日数で決まる", fontsize=10.5)
    axs[1].legend(frameon=False, fontsize=8.5)
    fig.tight_layout()
    save(fig, "a1357_grid.png", "架空の速さの記録（作成者が置いた1日ごとの上下からの乱数、seed 1357）")
    print(json.dumps(res, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
