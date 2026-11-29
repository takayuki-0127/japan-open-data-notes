"""1377 たまった仕事を来た順と短い順で片づけると、1件あたりの平均の終わる時刻と全部が終わる時刻はどう違うのか？（架空のデータ）

作成者が置いた架空の印刷所の受付に、朝の時点で仕事の札が20件たまっている。1か所で1件ずつ、
途中で止めずにこなす。札の作業の時間は本当の時間と同じ（見込みの外れはない）と置く。
作業の時間は、中央値30分で右に長い分布（対数をとると標準偏差0.8の正規分布）から引き、1分単位に丸める。
来た順は作業の時間と関係がないので、でたらめな並びとして作る。
並べ方：来た順・短い順・長い順（最悪の比べ）。
式：来た順の平均の終わる時刻の見込みは（件数＋1）÷2×作業の時間の平均、
短い順と長い順の合計は（件数＋1）×作業の時間の合計なので、来た順の見込みはちょうど2つの真ん中。
全部が終わる時刻は、どの並べ方でも作業の時間の合計（作りどおり）。
確かめ：ばらつき4通り×件数4通り、来る時刻がばらばらな日（3通りの混み具合）。
"""
import json
import time
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from common import RES, DATA, save, BLUE, ORANGE, GRAY, INK, LIGHT, GREEN

SEED = 1377
SRC = "架空の印刷所の仕事の札（作成者が置いた分布からの乱数、seed 1377）"
N, DAYS = 20, 20_000
MED, SIG = 30.0, 0.8


def draw_times(rng, days, n, sig):
    if sig == 0:
        return np.full((days, n), MED)
    return np.maximum(1.0, np.round(MED * np.exp(sig * rng.standard_normal((days, n)))))


def finish_times(p):
    """p: (days, n) の並べた順の作業の時間 → 各件の終わる時刻"""
    return np.cumsum(p, axis=1)


def static_compare(rng, days, n, sig):
    p = draw_times(rng, days, n, sig)  # 来た順（でたらめな並び）
    arrival = finish_times(p)
    order = np.argsort(p, axis=1, kind="stable")
    sp = np.take_along_axis(p, order, 1)
    shortest = finish_times(sp)
    longest_first = finish_times(sp[:, ::-1])
    # 来た順での各件の終わる時刻を、短い順に並べたときの各件と対応させる
    shortest_by_job = np.empty_like(shortest)
    np.put_along_axis(shortest_by_job, order, shortest, 1)
    return p, arrival, shortest, longest_first, shortest_by_job


def dynamic_day(rng, n, sig, load):
    """1日に n 件が、作業の時間の合計÷混み具合 の長さの間にでたらめな時刻で来る。止めずに1件ずつ"""
    p = draw_times(rng, 1, n, sig)[0]
    span = p.sum() / load
    arr = np.sort(rng.random(n) * span)
    res = {}
    for rule in ["arrival", "shortest"]:
        t, done, fin = 0.0, np.zeros(n, bool), np.zeros(n)
        for _ in range(n):
            avail = np.where((~done) & (arr <= t))[0]
            if len(avail) == 0:
                t = arr[~done].min()
                avail = np.where((~done) & (arr <= t))[0]
            j = avail[0] if rule == "arrival" else avail[np.argmin(p[avail])]
            t += p[j]
            fin[j] = t
            done[j] = True
        res[rule] = fin
    return arr, res


def main():
    t0 = time.time()
    rng = np.random.default_rng(SEED)
    out = {}

    # 基本
    p, arrival, shortest, longest_first, shortest_by_job = static_compare(rng, DAYS, N, SIG)
    m_f, m_s, m_l = arrival.mean(1), shortest.mean(1), longest_first.mean(1)
    form_f = (N + 1) / 2 * p.mean(1)
    mk_diff = np.abs(arrival[:, -1] - shortest[:, -1]).max()
    earlier = (shortest_by_job < arrival).mean()
    later = (shortest_by_job > arrival).mean()
    ratio = m_s / m_f
    out["base"] = {
        "jobs": N, "days": DAYS, "median_min": MED, "log_sd": SIG,
        "job_time_mean_min": round(float(p.mean()), 2),
        "job_time_p90_min": round(float(np.percentile(p, 90)), 1),
        "day_total_mean_min": round(float(p.sum(1).mean()), 1),
        "mean_finish_arrival_min": round(float(m_f.mean()), 1),
        "mean_finish_arrival_formula_min": round(float(form_f.mean()), 1),
        "mean_finish_shortest_min": round(float(m_s.mean()), 1),
        "mean_finish_longest_first_min": round(float(m_l.mean()), 1),
        "midpoint_shortest_longest_first_min": round(float(((m_s + m_l) / 2).mean()), 1),
        "shortest_over_arrival_mean": round(float(ratio.mean()), 4),
        "shortest_over_arrival_p10": round(float(np.percentile(ratio, 10)), 4),
        "shortest_over_arrival_p90": round(float(np.percentile(ratio, 90)), 4),
        "shortest_saving_min_mean": round(float((m_f - m_s).mean()), 1),
        "shortest_worse_than_arrival_days_pct": round(float((m_s > m_f + 1e-9).mean() * 100), 3),
        "all_done_mean_min": round(float(arrival[:, -1].mean()), 1),
        "all_done_max_abs_diff_min": float(mk_diff),
        "jobs_earlier_under_shortest_pct": round(float(earlier * 100), 2),
        "jobs_later_under_shortest_pct": round(float(later * 100), 2),
        "jobs_same_pct": round(float((1 - earlier - later) * 100), 2),
        "median_finish_arrival_min": round(float(np.median(arrival, 1).mean()), 1),
        "median_finish_shortest_min": round(float(np.median(shortest, 1).mean()), 1),
    }
    # 長さの5段階ごとに、短い順で何分早く／遅く終わるか
    q = np.argsort(np.argsort(p, axis=1, kind="stable"), axis=1)  # 0=いちばん短い
    rows = []
    for lo, hi, name in [(0, 4, "短いほうから1〜4件目"), (4, 8, "5〜8件目"), (8, 12, "9〜12件目"),
                         (12, 16, "13〜16件目"), (16, 20, "17〜20件目（長いほう）")]:
        msk = (q >= lo) & (q < hi)
        d = (shortest_by_job - arrival)[msk]
        rows.append({"rank_group": name, "job_time_mean_min": round(float(p[msk].mean()), 1),
                     "finish_arrival_mean_min": round(float(arrival[msk].mean()), 1),
                     "finish_shortest_mean_min": round(float(shortest_by_job[msk].mean()), 1),
                     "shortest_minus_arrival_mean_min": round(float(d.mean()), 1),
                     "earlier_pct": round(float((d < 0).mean() * 100), 2)})
    rk = pd.DataFrame(rows)
    rk.to_csv(RES / "by_length_group.csv", index=False)

    # 確かめ1：ばらつき×件数
    rows = []
    for sig in [0.0, 0.4, 0.8, 1.2]:
        for n in [5, 10, 20, 40]:
            pp, ff, ss, ll, _ = static_compare(rng, 5_000, n, sig)
            r = ss.mean(1) / ff.mean(1)
            rows.append({"log_sd": sig, "jobs": n,
                         "mean_finish_arrival_min": round(float(ff.mean()), 1),
                         "mean_finish_arrival_formula_min": round(float(((n + 1) / 2 * pp.mean(1)).mean()), 1),
                         "arrival_minus_formula_min": round(float(ff.mean() - ((n + 1) / 2 * pp.mean(1)).mean()), 1),
                         "mean_finish_shortest_min": round(float(ss.mean()), 1),
                         "shortest_over_arrival_mean": round(float(r.mean()), 4),
                         "all_done_max_abs_diff_min": float(np.abs(ff[:, -1] - ss[:, -1]).max())})
    grid = pd.DataFrame(rows)
    grid.to_csv(RES / "spread_jobs_grid.csv", index=False)

    # 確かめ2：来る時刻がばらばらな日
    rows = []
    for load in [0.7, 0.9, 1.2]:
        fl_f, fl_s, mk_d, fin_f, fin_s = [], [], [], [], []
        for _ in range(3_000):
            arr, res = dynamic_day(rng, N, SIG, load)
            fl_f.append((res["arrival"] - arr).mean())
            fl_s.append((res["shortest"] - arr).mean())
            fin_f.append(res["arrival"].mean()); fin_s.append(res["shortest"].mean())
            mk_d.append(abs(res["arrival"].max() - res["shortest"].max()))
        fl_f, fl_s = np.array(fl_f), np.array(fl_s)
        rows.append({"load": load, "days": 3_000,
                     "flow_arrival_mean_min": round(float(fl_f.mean()), 1),
                     "flow_shortest_mean_min": round(float(fl_s.mean()), 1),
                     "shortest_over_arrival_flow": round(float((fl_s / fl_f).mean()), 4),
                     "mean_finish_arrival_min": round(float(np.mean(fin_f)), 1),
                     "mean_finish_shortest_min": round(float(np.mean(fin_s)), 1),
                     "all_done_max_abs_diff_min": round(float(max(mk_d)), 6)})
    dyn = pd.DataFrame(rows)
    dyn.to_csv(RES / "arrivals_spread.csv", index=False)

    # 例の1日
    erng = np.random.default_rng(SEED + 1)
    ep = draw_times(erng, 1, N, SIG)[0]
    ex = pd.DataFrame({"job": [f"札{i + 1:02d}" for i in range(N)], "arrival_order": np.arange(1, N + 1),
                       "job_time_min": ep.astype(int)})
    ex["finish_arrival_min"] = np.cumsum(ep).astype(int)
    o = np.argsort(ep, kind="stable")
    fs = np.empty(N); fs[o] = np.cumsum(ep[o])
    ex["shortest_order"] = np.argsort(o) + 1
    ex["finish_shortest_min"] = fs.astype(int)
    ex.to_csv(DATA / "example_day.csv", index=False)
    out["example"] = {"total_min": int(ep.sum()), "mean_finish_arrival_min": round(float(ex.finish_arrival_min.mean()), 1),
                      "mean_finish_shortest_min": round(float(ex.finish_shortest_min.mean()), 1)}
    pd.DataFrame(p[:500].astype(int), columns=[f"j{i + 1}" for i in range(N)]).to_csv(
        DATA / "job_times_500days.csv", index=False)

    out["by_length_group"] = rk.to_dict("records")
    out["spread_jobs_grid"] = grid.to_dict("records")
    out["arrivals_spread"] = dyn.to_dict("records")

    # 図1：平均の終わる時刻と全部が終わる時刻
    b = out["base"]
    fig, ax = plt.subplots(figsize=(7.4, 4.2))
    names = ["来た順", "短い順", "長い順"]
    vals = [b["mean_finish_arrival_min"], b["mean_finish_shortest_min"], b["mean_finish_longest_first_min"]]
    x = np.arange(3)
    ax.bar(x - 0.2, vals, 0.38, color=[BLUE, GREEN, GRAY], label="1件あたりの平均の終わる時刻")
    ax.bar(x + 0.2, [b["all_done_mean_min"]] * 3, 0.38, color=LIGHT, label="全部が終わる時刻")
    for i, v in enumerate(vals):
        ax.text(i - 0.2, v + 8, f"{v:.1f}", ha="center", fontsize=10)
        ax.text(i + 0.2, b["all_done_mean_min"] + 8, f"{b['all_done_mean_min']:.1f}", ha="center", fontsize=9, color=INK)
    ax.set_xticks(x); ax.set_xticklabels(names)
    ax.set_ylim(0, b["all_done_mean_min"] * 1.3)
    ax.set_ylabel("朝からの時間（分、2万日の平均）")
    ax.set_title("並べ方で平均の終わる時刻は変わり、全部が終わる時刻は変わらない")
    ax.legend(frameon=False, fontsize=9, loc="upper center", ncol=2)
    save(fig, "a1377_mean_vs_all_done.png", SRC)

    # 図2：例の1日の並び
    fig, axes = plt.subplots(2, 1, figsize=(8.2, 3.6), sharex=True)
    for ax, seq, title, col in [(axes[0], np.arange(N), "来た順", BLUE), (axes[1], o, "短い順", GREEN)]:
        s = 0.0
        for j in seq:
            ax.barh(0, ep[j], left=s, color=col if ep[j] < np.percentile(ep, 90) else ORANGE, edgecolor="white", height=0.6)
            s += ep[j]
        fin = np.cumsum(ep[seq])
        ax.set_yticks([]); ax.set_ylabel(title, rotation=0, ha="right", va="center")
        ax.set_title(f"{title}：1件あたりの平均の終わる時刻 {fin.mean():.1f}分", fontsize=10, loc="left")
    axes[1].set_xlabel("朝からの時間（分）。オレンジは長いほうの2件")
    axes[1].set_xlim(0, ep.sum() * 1.02)
    fig.suptitle(f"例の1日（20件、合計{int(ep.sum())}分）：どちらも同じ時刻に全部が終わる", fontsize=12, y=1.02)
    save(fig, "a1377_example_day.png", SRC, y=-0.06)

    # 図3：ばらつき×件数
    fig, ax = plt.subplots(figsize=(7.2, 4.2))
    cols = {5: GRAY, 10: LIGHT, 20: BLUE, 40: INK}
    for n in [5, 10, 20, 40]:
        g = grid[grid.jobs == n]
        ax.plot(g.log_sd, g.shortest_over_arrival_mean, marker="o", color=cols[n], label=f"{n}件")
    ax.set_ylim(0, 1.05)
    ax.set_xticks([0, 0.4, 0.8, 1.2])
    ax.set_xlabel("作業の時間のばらつき（対数の標準偏差。0は全部同じ長さ）")
    ax.set_ylabel("短い順÷来た順（平均の終わる時刻）")
    ax.set_title("作業の時間がばらつくほど、短い順の平均は来た順より小さくなる")
    ax.legend(frameon=False, title="たまった件数", fontsize=9)
    save(fig, "a1377_spread_grid.png", SRC)

    out["run_sec"] = round(time.time() - t0, 1)
    with open(RES / "a1377_main.json", "w", encoding="utf-8") as f:
        json.dump({k: v for k, v in out.items() if k != "run_sec"}, f, ensure_ascii=False, indent=1)
    print(json.dumps(out, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
