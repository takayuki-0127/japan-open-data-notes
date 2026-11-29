"""1386 並べ方どうしの差は、空いた日と混んだ日とでどれだけ違い、空いた日だけで比べると何を見落とすのか？（架空のデータ）

作成者が置いた架空のA工房の受付。1か所で1件ずつ、途中で止めずにこなす。
1日の受付は480分（8時間）。その間に札がでたらめな時刻に来る（1分あたりの来る見込みは一定）。
朝の時点でたまっている札（前の日の残り）の件数も置く。受付が閉まったあとも、残りを全部終えるまで続ける。
作業の時間：中央値30分・対数をとると標準偏差0.8の正規分布から引き、1分単位に丸める（札の見込みは本当の時間と同じ）。
締め切り：来た時刻から、30〜480分のでたらめな長さ（1分単位、一様）。朝の札は来た時刻を0分とする。
混み具合：受付の間に来る仕事の量÷480分（来る見込み×作業の時間の平均）。
並べ方：1件終えるたび、今来ている札の中から ①来た順 ②短い順 ③締め切りの近い順 で次を選ぶ（同じなら来た順）。
3つの並べ方には、同じ日の同じ札を使う。
物差し：来てから終わるまでの時間の平均、締め切りに遅れた件の割合、来てから終わるまでの時間の最長。
"""
import heapq
import json
import time
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from common import RES, DATA, save, BLUE, ORANGE, GRAY, INK, LIGHT, GREEN

SEED = 1386
SRC = "架空のA工房の仕事の札（作成者が置いた分布からの乱数、seed 1386）"
OPEN = 480
MED, SIG = 30.0, 0.8
ALLOW = (30, 480)
DAYS = 3000
RULES = ["arrival", "shortest", "deadline"]
RULE_JA = {"arrival": "来た順", "shortest": "短い順", "deadline": "締め切りの近い順"}
LOADS = [0.3, 0.5, 0.7, 0.85, 1.0, 1.15]
BACKLOGS = [0, 5, 10]
QUIET = (0.5, 0)
BUSY = (1.0, 10)


def mean_time(sig):
    # 丸めたあとの平均（大きな見本で求める）
    r = np.random.default_rng(0)
    return float(np.maximum(1, np.round(MED * np.exp(sig * r.standard_normal(2_000_000)))).mean())


def make_day(rng, load, backlog, sig, allow, mt):
    n_arr = rng.poisson(load * OPEN / mt)
    arr = np.concatenate([np.zeros(backlog), np.sort(rng.integers(0, OPEN, n_arr))]).astype(float)
    n = len(arr)
    p = np.maximum(1, np.round(MED * np.exp(sig * rng.standard_normal(n))))
    due = arr + rng.integers(allow[0], allow[1] + 1, n)
    return arr, p, due


def run(arr, p, due, rule):
    n = len(arr)
    fin = [0.0] * n
    a, pp, dd = arr.tolist(), p.tolist(), due.tolist()
    heap, i, t, done = [], 0, 0.0, 0
    while done < n:
        while i < n and a[i] <= t:
            key = i if rule == "arrival" else (pp[i] if rule == "shortest" else dd[i])
            heapq.heappush(heap, (key, i))
            i += 1
        if not heap:
            t = a[i]
            continue
        _, j = heapq.heappop(heap)
        t += pp[j]
        fin[j] = t
        done += 1
    return np.array(fin)


def simulate(rng, load, backlog, sig=SIG, allow=ALLOW, days=DAYS, mt=None, keep=False):
    mt = mt or mean_time(sig)
    tot = {r: dict(flow=0.0, late=0, maxflow=[], dayflow=[]) for r in RULES}
    njobs, kept = 0, []
    for d in range(days):
        arr, p, due = make_day(rng, load, backlog, sig, allow, mt)
        if len(arr) == 0:
            for r in RULES:
                tot[r]["maxflow"].append(0.0); tot[r]["dayflow"].append(0.0)
            continue
        njobs += len(arr)
        for r in RULES:
            fin = run(arr, p, due, r)
            flow = fin - arr
            tot[r]["flow"] += flow.sum()
            tot[r]["late"] += int((fin > due).sum())
            tot[r]["maxflow"].append(flow.max())
            tot[r]["dayflow"].append(flow.sum())
            if keep and d < 30:
                kept.append(pd.DataFrame(dict(day=d + 1, rule=RULE_JA[r], job=np.arange(1, len(arr) + 1),
                                              arrive_min=arr, work_min=p, due_min=due, finish_min=fin)))
    row = dict(load=load, backlog=backlog, log_sd=sig, allow_min=f"{allow[0]}-{allow[1]}",
               jobs_per_day=round(njobs / days, 2))
    for r in RULES:
        row[f"mean_flow_{r}_min"] = round(tot[r]["flow"] / njobs, 1)
        row[f"late_pct_{r}"] = round(100 * tot[r]["late"] / njobs, 2)
        row[f"max_flow_{r}_min_mean"] = round(float(np.mean(tot[r]["maxflow"])), 1)
    fa, fs = row["mean_flow_arrival_min"], row["mean_flow_shortest_min"]
    row["shortest_cut_vs_arrival_pct"] = round(100 * (fa - fs) / fa, 2)
    row["shortest_cut_min_per_day"] = round((tot["arrival"]["flow"] - tot["shortest"]["flow"]) / days, 1)
    la, ls, ld = row["late_pct_arrival"], row["late_pct_shortest"], row["late_pct_deadline"]
    row["deadline_minus_arrival_late_pt"] = round(ld - la, 2)
    row["shortest_minus_arrival_max_flow_min"] = round(row["max_flow_shortest_min_mean"] - row["max_flow_arrival_min_mean"], 1)
    row["fewest_late_rule"] = RULE_JA[RULES[int(np.argmin([la, ls, ld]))]]
    dd = np.array(tot["arrival"]["dayflow"]) - np.array(tot["shortest"]["dayflow"])
    row["days_with_no_diff_pct"] = round(100 * float((np.abs(dd) < 1e-9).mean()), 2)
    return row, kept


def main():
    t0 = time.time()
    rng = np.random.default_rng(SEED)
    mt = mean_time(SIG)
    out = {"setting": dict(open_min=OPEN, median_min=MED, log_sd=SIG, work_mean_min=round(mt, 2),
                           allow_min=list(ALLOW), days_per_case=DAYS, quiet=dict(load=QUIET[0], backlog=QUIET[1]),
                           busy=dict(load=BUSY[0], backlog=BUSY[1]))}

    # 混み具合 × 朝の札
    rows, kept = [], []
    for b in BACKLOGS:
        for ld in LOADS:
            row, k = simulate(rng, ld, b, mt=mt, keep=(ld, b) in (QUIET, BUSY))
            rows.append(row)
            if k:
                for df in k:
                    df.insert(0, "day_type", "空いた日" if (ld, b) == QUIET else "混んだ日")
                kept += k
    grid = pd.DataFrame(rows)
    grid.to_csv(RES / "by_load_backlog.csv", index=False)
    pd.concat(kept).to_csv(DATA / "sample_days_30.csv", index=False)
    q = grid[(grid.load == QUIET[0]) & (grid.backlog == QUIET[1])].iloc[0].to_dict()
    bz = grid[(grid.load == BUSY[0]) & (grid.backlog == BUSY[1])].iloc[0].to_dict()
    out["quiet"], out["busy"] = q, bz

    # 1か月（空いた日15日・混んだ日5日）で、短い順で縮んだ時間のうち混んだ日の分
    sq, sb = q["shortest_cut_min_per_day"], bz["shortest_cut_min_per_day"]
    out["month_15quiet_5busy"] = dict(cut_quiet_min=round(15 * sq, 1), cut_busy_min=round(5 * sb, 1),
                                      busy_share_pct=round(100 * 5 * sb / (15 * sq + 5 * sb), 2))

    # 確かめ：作業の時間のばらつき × 締め切りまでの長さ（空いた日・混んだ日）
    rob = []
    for sig in [0.4, 0.8, 1.2]:
        m2 = mean_time(sig)
        for allow in [(15, 240), (30, 480), (60, 960)]:
            for name, (ld, b) in [("空いた日", QUIET), ("混んだ日", BUSY)]:
                row, _ = simulate(rng, ld, b, sig=sig, allow=allow, days=1500, mt=m2)
                row["day_type"] = name
                rob.append(row)
    rob = pd.DataFrame(rob)
    rob.to_csv(RES / "robustness.csv", index=False)
    rq, rb = rob[rob.day_type == "空いた日"], rob[rob.day_type == "混んだ日"]
    out["robustness"] = dict(
        cases=len(rob),
        quiet_cut_pct_range=[float(rq.shortest_cut_vs_arrival_pct.min()), float(rq.shortest_cut_vs_arrival_pct.max())],
        busy_cut_pct_range=[float(rb.shortest_cut_vs_arrival_pct.min()), float(rb.shortest_cut_vs_arrival_pct.max())],
        quiet_fewest_late=rq.fewest_late_rule.value_counts().to_dict(),
        busy_fewest_late=rb.fewest_late_rule.value_counts().to_dict(),
        quiet_deadline_better_than_arrival_cases=int((rq.deadline_minus_arrival_late_pt < 0).sum()),
        busy_deadline_better_than_arrival_cases=int((rb.deadline_minus_arrival_late_pt < 0).sum()),
        quiet_max_flow_up_range=[float(rq.shortest_minus_arrival_max_flow_min.min()), float(rq.shortest_minus_arrival_max_flow_min.max())],
        busy_max_flow_up_range=[float(rb.shortest_minus_arrival_max_flow_min.min()), float(rb.shortest_minus_arrival_max_flow_min.max())])
    g = grid
    out["grid_summary"] = dict(
        cut_pct_range=[float(g.shortest_cut_vs_arrival_pct.min()), float(g.shortest_cut_vs_arrival_pct.max())],
        fewest_late_counts=g.fewest_late_rule.value_counts().to_dict(),
        deadline_better_than_arrival_cases=int((g.deadline_minus_arrival_late_pt < 0).sum()),
        deadline_worse_than_arrival=g.loc[g.deadline_minus_arrival_late_pt > 0, ["load", "backlog"]].to_dict("records"))
    out["run_sec"] = round(time.time() - t0, 1)
    out.pop("run_sec")  # 所要時間は結果に入れない（流し直しで一致させるため）
    (RES / "a1386_main.json").write_text(json.dumps(out, ensure_ascii=False, indent=1, default=float), encoding="utf-8")

    # 図1：混み具合ごとの平均（朝の札0件と10件）
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    cols = {"arrival": GRAY, "shortest": BLUE, "deadline": ORANGE}
    for ax, b in zip(axes, [0, 10]):
        s = g[g.backlog == b]
        for r in RULES:
            ax.plot(s.load, s[f"mean_flow_{r}_min"], "o-", color=cols[r], label=RULE_JA[r])
        ax.set_title(f"朝にたまった札 {b}件")
        ax.set_xlabel("混み具合（来る仕事の量÷480分）")
        ax.set_ylim(0, s[[f"mean_flow_{r}_min" for r in RULES]].values.max() * 1.1)
        ax.set_ylabel("来てから終わるまでの平均（分）")
    axes[0].legend(frameon=False)
    fig.suptitle("混むほど、短い順とほかの2つの差が開いた（来た順と締め切りの近い順はほぼ重なる）", fontsize=12, y=1.04)
    save(fig, "a1386_mean_flow_by_load.png", "出典：" + SRC)

    # 図2：遅れた件の割合（空いた日・混んだ日）
    fig, axes = plt.subplots(1, 2, figsize=(9, 4))
    for ax, (name, row) in zip(axes, [("空いた日（混み具合0.5・朝の札0件）", q), ("混んだ日（混み具合1.0・朝の札10件）", bz)]):
        vals = [row[f"late_pct_{r}"] for r in RULES]
        bars = ax.bar([RULE_JA[r] for r in RULES], vals, color=[cols[r] for r in RULES])
        for bb, v in zip(bars, vals):
            ax.text(bb.get_x() + bb.get_width() / 2, v, f"{v}%", ha="center", va="bottom", fontsize=10)
        ax.set_ylim(0, max(vals) * 1.25 + 0.1)
        ax.set_title(name, fontsize=11)
    axes[0].set_ylabel("締め切りに遅れた件の割合（%）")
    fig.suptitle("締め切りの近い順は、空いた日は来た順より遅れが少なく、混んだ日は多かった", fontsize=12, y=1.03)
    save(fig, "a1386_late_quiet_busy.png", "出典：" + SRC)

    # 図3：短い順で縮んだ割合の格子
    fig, ax = plt.subplots(figsize=(7, 3.6))
    piv = g.pivot(index="backlog", columns="load", values="shortest_cut_vs_arrival_pct")
    im = ax.imshow(piv.values, cmap="Blues", aspect="auto", vmin=0)
    for i in range(piv.shape[0]):
        for j in range(piv.shape[1]):
            v = piv.values[i, j]
            ax.text(j, i, f"{v}%", ha="center", va="center", color="white" if v > piv.values.max() * 0.6 else INK, fontsize=9)
    ax.set_xticks(range(len(piv.columns)), [str(c) for c in piv.columns])
    ax.set_yticks(range(len(piv.index)), [f"{b}件" for b in piv.index])
    ax.set_xlabel("混み具合")
    ax.set_ylabel("朝にたまった札")
    ax.set_title("短い順で、来てから終わるまでの平均が来た順より縮んだ割合")
    save(fig, "a1386_cut_grid.png", "出典：" + SRC)
    print("done", round(time.time() - t0, 1), "sec")


if __name__ == "__main__":
    main()
