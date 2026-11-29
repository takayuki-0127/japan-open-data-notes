"""1378 短い順に片づけると、いちばん長い仕事はどれだけ後回しになり、新しい短い仕事が来続けると何日待つのか？（架空のデータ）

作成者が置いた架空の印刷所の受付。1か所で1件ずつ、途中で止めずにこなす。札の作業の時間は本当の時間と同じと置く。
作業の時間は中央値30分で右に長い分布（対数をとると標準偏差0.8の正規分布）、1分単位に丸める（平均41.25分ほど）。
A：朝に20件たまった日。いちばん長い仕事が終わる時刻を、来た順（でたらめな並び）と短い順で比べる。
B：仕事が1日じゅう来続ける。1日は作業の8時間（480分）とし、夜は時計を止めて作業の時間だけで数える。
   仕事はでたらめな時刻に来て、来る量は混み具合（作業の時間の合計÷使える時間）で置く。
   20日動かしたところへ、4時間（240分）の仕事を1件入れ、始まるまでに何日待つかを数える。
C：100日動かし（はじめの20日は数えない）、全部の仕事の待ちの平均・99%点・最長と、長いほう5%の仕事の待ちを数える。
確かめ：長い仕事の長さ（2・4・8時間）、作業の時間のばらつき（0.4・0.8・1.2）。
"""
import heapq
import json
import time
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from common import RES, DATA, save, BLUE, ORANGE, GRAY, INK, LIGHT, GREEN

SEED = 1378
SRC = "架空の印刷所の仕事の札（作成者が置いた分布からの乱数、seed 1378）"
MED, SIG = 30.0, 0.8
DAY = 480.0
WARM = 20 * DAY
CAP_DAYS = 300
LOADS = [0.5, 0.7, 0.8, 0.9, 0.95]


def draw(rng, size, sig=SIG):
    return np.maximum(1.0, np.round(MED * np.exp(sig * rng.standard_normal(size))))


def mean_time(sig):
    return float(np.mean(draw(np.random.default_rng(0), 2_000_000, sig)))


def simulate(arr, p, rule, stop=None):
    """来た時刻 arr（昇順）・作業の時間 p。止めずに1件ずつ。始まる時刻を返す（stop の件が始まったら打ち切り）"""
    n = len(arr)
    start = np.full(n, np.nan)
    if rule == "arrival":
        t = 0.0
        for j in range(n):
            t = max(t, arr[j])
            start[j] = t
            if j == stop:
                return start
            t += p[j]
        return start
    h, i, t, served = [], 0, 0.0, 0
    while served < n:
        if not h:
            t = max(t, arr[i])
        while i < n and arr[i] <= t:
            heapq.heappush(h, (p[i], i)); i += 1
        _, j = heapq.heappop(h)
        start[j] = t
        served += 1
        if j == stop:
            return start
        t += p[j]
    return start


def stream(rng, load, horizon, sig=SIG, mu=None):
    mu = mu or mean_time(sig)
    lam = load / mu
    k = int(lam * horizon * 1.3) + 50
    arr = np.cumsum(rng.exponential(1 / lam, k))
    arr = arr[arr < horizon]
    return arr, draw(rng, len(arr), sig)


def long_job_wait(rng, load, long_len, sig, mu, runs):
    res = {"arrival": [], "shortest": []}
    for _ in range(runs):
        arr, p = stream(rng, load, WARM + CAP_DAYS * DAY, sig, mu)
        pos = np.searchsorted(arr, WARM)
        arr2 = np.insert(arr, pos, WARM)
        p2 = np.insert(p, pos, long_len)
        for rule in ["arrival", "shortest"]:
            s = simulate(arr2, p2, rule, stop=pos)
            w = s[pos] - WARM if not np.isnan(s[pos]) else np.inf
            res[rule].append(w / DAY)
    return {k: np.array(v) for k, v in res.items()}


def summarize_wait(w):
    fin = np.isfinite(w)
    return {"mean_days": round(float(np.mean(np.where(fin, w, CAP_DAYS))), 3),
            "median_days": round(float(np.median(np.where(fin, w, CAP_DAYS))), 3),
            "p90_days": round(float(np.percentile(np.where(fin, w, CAP_DAYS), 90)), 3),
            "over_1day_pct": round(float((w > 1).mean() * 100), 2),
            "over_5days_pct": round(float((w > 5).mean() * 100), 2),
            "over_20days_pct": round(float((w > 20).mean() * 100), 2),
            "not_started_in_300days_pct": round(float((~fin).mean() * 100), 2)}


def main():
    t0 = time.time()
    rng = np.random.default_rng(SEED)
    out = {}
    mu = mean_time(SIG)
    out["job_time_mean_min"] = round(mu, 2)

    # A：朝に20件たまった日
    N, D = 20, 20_000
    p = draw(rng, (D, N))
    arrival_fin = np.cumsum(p, 1)
    jl = np.argmax(p, 1)  # いちばん長い仕事（同じ長さなら先に来たほう）
    fl = arrival_fin[np.arange(D), jl]
    total = p.sum(1)
    out["A_morning20"] = {
        "jobs": N, "days": D,
        "longest_job_mean_min": round(float(p.max(1).mean()), 1),
        "longest_finish_arrival_mean_min": round(float(fl.mean()), 1),
        "longest_finish_shortest_mean_min": round(float(total.mean()), 1),
        "longest_delay_shortest_minus_arrival_mean_min": round(float((total - fl).mean()), 1),
        "shortest_over_arrival_longest_finish": round(float((total / fl).mean()), 4),
        "longest_is_last_under_arrival_pct": round(float((jl == N - 1).mean() * 100), 2),
        "jobs_before_longest_arrival_mean": round(float(jl.mean()), 3),
    }

    # B：4時間の仕事を入れて、始まるまで何日待つか
    rows = []
    store = {}
    for load in LOADS:
        w = long_job_wait(rng, load, 240.0, SIG, mu, 1_000)
        store[load] = w
        for rule in ["arrival", "shortest"]:
            rows.append({"load": load, "long_min": 240, "log_sd": SIG, "rule": rule, "runs": 1_000,
                         **summarize_wait(w[rule])})
    bw = pd.DataFrame(rows)
    bw.to_csv(RES / "long_job_wait_by_load.csv", index=False)

    # 確かめ：長い仕事の長さ、ばらつき（混み具合0.9）
    rows = []
    for long_len in [120.0, 240.0, 480.0]:
        w = long_job_wait(rng, 0.9, long_len, SIG, mu, 600)
        for rule in ["arrival", "shortest"]:
            rows.append({"check": "長い仕事の長さ", "long_min": int(long_len), "log_sd": SIG, "rule": rule, "runs": 600,
                         **summarize_wait(w[rule])})
    for sig in [0.4, 1.2]:
        m2 = mean_time(sig)
        w = long_job_wait(rng, 0.9, 240.0, sig, m2, 600)
        for rule in ["arrival", "shortest"]:
            rows.append({"check": "作業の時間のばらつき", "long_min": 240, "log_sd": sig, "rule": rule, "runs": 600,
                         **summarize_wait(w[rule])})
    ck = pd.DataFrame(rows)
    ck.to_csv(RES / "checks_long_len_spread.csv", index=False)

    # C：100日の流れ全体
    rows = []
    for load in LOADS:
        agg = {r: {"mean": [], "p99": [], "max": [], "long5": [], "short50": []} for r in ["arrival", "shortest"]}
        for _ in range(200):
            arr, pp = stream(rng, load, 100 * DAY, SIG, mu)
            keep = arr >= WARM
            thr95 = np.percentile(pp[keep], 95)
            med = np.median(pp[keep])
            for rule in ["arrival", "shortest"]:
                s = simulate(arr, pp, rule)
                w = (s - arr)[keep] / DAY
                agg[rule]["mean"].append(w.mean())
                agg[rule]["p99"].append(np.percentile(w, 99))
                agg[rule]["max"].append(w.max())
                agg[rule]["long5"].append(w[pp[keep] >= thr95].mean())
                agg[rule]["short50"].append(w[pp[keep] <= med].mean())
        for rule in ["arrival", "shortest"]:
            a = agg[rule]
            rows.append({"load": load, "rule": rule, "runs": 200,
                         "wait_mean_days": round(float(np.mean(a["mean"])), 4),
                         "wait_p99_days": round(float(np.mean(a["p99"])), 4),
                         "wait_max_days_mean": round(float(np.mean(a["max"])), 3),
                         "wait_max_days_p90": round(float(np.percentile(a["max"], 90)), 3),
                         "wait_longest5pct_jobs_days": round(float(np.mean(a["long5"])), 4),
                         "wait_shorter_half_jobs_days": round(float(np.mean(a["short50"])), 4)})
    sw = pd.DataFrame(rows)
    sw.to_csv(RES / "stream_100days.csv", index=False)

    out["B_long_job_wait"] = bw.to_dict("records")
    out["checks"] = ck.to_dict("records")
    out["C_stream"] = sw.to_dict("records")

    # 例の1回（混み具合0.9）：4時間の仕事が入ってから、待っている件数の動き
    # 短い順で3日以上待った回のうち、はじめに見つかった回を例にする（seed 1379 から1つずつ試す）
    es = SEED
    while True:
        es += 1
        erng = np.random.default_rng(es)
        arr, pp = stream(erng, 0.9, WARM + 40 * DAY, SIG, mu)
        pos = np.searchsorted(arr, WARM)
        arr2, p2 = np.insert(arr, pos, WARM), np.insert(pp, pos, 240.0)
        ex = {rule: simulate(arr2, p2, rule) for rule in ["arrival", "shortest"]}
        if (ex["shortest"][pos] - WARM) / DAY >= 3:
            break
    grid_t = np.arange(WARM, WARM + 40 * DAY + 1, 30.0)
    qlen = {r: [int(((arr2 <= t) & (ex[r] > t)).sum()) for t in grid_t] for r in ex}
    pd.DataFrame({"day_after_insert": np.round((grid_t - WARM) / DAY, 4),
                  "waiting_arrival": qlen["arrival"], "waiting_shortest": qlen["shortest"]}).to_csv(DATA / "example_queue.csv", index=False)
    out["example_load09"] = {"seed": es, **{r: round(float((ex[r][pos] - WARM) / DAY), 3) for r in ex}}
    pd.DataFrame({"arrival_min": np.round(arr2, 2), "job_time_min": p2.astype(int),
                  "start_arrival_min": np.round(ex["arrival"], 2), "start_shortest_min": np.round(ex["shortest"], 2),
                  "is_long_job": (np.arange(len(arr2)) == pos).astype(int)}).to_csv(DATA / "example_stream.csv", index=False)

    # 図1：A
    a = out["A_morning20"]
    fig, ax = plt.subplots(figsize=(6.6, 4.2))
    v = [a["longest_finish_arrival_mean_min"], a["longest_finish_shortest_mean_min"]]
    ax.bar([0, 1], v, 0.55, color=[BLUE, GREEN])
    for i, x in enumerate(v):
        ax.text(i, x + 10, f"{x:.1f}分", ha="center")
    ax.set_xticks([0, 1]); ax.set_xticklabels(["来た順", "短い順（いつも最後）"])
    ax.set_ylim(0, max(v) * 1.2)
    ax.set_ylabel("いちばん長い仕事の終わる時刻（分、2万日の平均）")
    ax.set_title("朝に20件たまった日：いちばん長い仕事の終わる時刻")
    save(fig, "a1378_morning_longest.png", SRC)

    # 図2：B 混み具合ごとの待ち（平均と90%点）
    fig, axes = plt.subplots(1, 2, figsize=(10.2, 4.3), sharey=True)
    x = np.arange(len(LOADS))
    for ax, col_name, ttl in [(axes[0], "mean_days", "平均"), (axes[1], "p90_days", "90%点（長いほうから1割の境目）")]:
        for k, (rule, col, name) in enumerate([("arrival", BLUE, "来た順"), ("shortest", GREEN, "短い順")]):
            g = bw[bw.rule == rule]
            ax.bar(x + (k - 0.5) * 0.38, g[col_name], 0.36, color=col, label=name)
            for xi, v in enumerate(g[col_name]):
                ax.text(xi + (k - 0.5) * 0.38, v + 0.3, f"{v:.2f}", ha="center", fontsize=7.5, rotation=90, va="bottom")
        ax.set_xticks(x); ax.set_xticklabels([f"{l:.2f}".rstrip("0").rstrip(".") for l in LOADS])
        ax.set_xlabel("混み具合（作業の時間の合計÷使える時間）")
        ax.set_title(ttl, fontsize=11)
    axes[0].set_ylabel("4時間の仕事が始まるまでの待ち（日）")
    axes[0].set_ylim(0, float(bw.p90_days.max()) * 1.25)
    axes[0].legend(frameon=False, fontsize=9, loc="upper left")
    fig.suptitle("短い仕事が来続けると、短い順では長い仕事が混むほど待たされる（各1,000回）", fontsize=12, y=1.02)
    save(fig, "a1378_long_wait_by_load.png", SRC, y=-0.03)

    # 図3：例の待っている件数
    fig, ax = plt.subplots(figsize=(7.8, 3.8))
    dd = (grid_t - WARM) / DAY
    ax.plot(dd, qlen["arrival"], color=BLUE, lw=1, label="来た順で待っている件数")
    ax.plot(dd, qlen["shortest"], color=GREEN, lw=1, label="短い順で待っている件数")
    top = max(max(qlen["arrival"]), max(qlen["shortest"]))
    for r, col, name in [("arrival", BLUE, "来た順"), ("shortest", GREEN, "短い順")]:
        d0 = (ex[r][pos] - WARM) / DAY
        ax.axvline(d0, color=col, ls="--", lw=1.5)
        ax.text(d0 + 0.3, top * (1.36 if r == "arrival" else 1.24),
                f"{name}：{d0:.2f}日後に始まる", color=col, fontsize=9)
    ax.set_ylim(0, top * 1.45)
    ax.set_xlim(0, 40)
    ax.set_xlabel("4時間の仕事が来てからの日数（作業の8時間を1日）")
    ax.set_ylabel("待っている件数")
    ax.set_title("例の1回（混み具合0.9、短い順で3日以上待った回から選んだ）")
    ax.legend(frameon=False, fontsize=9, loc="upper right", ncol=2, bbox_to_anchor=(1.0, 0.86))
    save(fig, "a1378_example_queue.png", SRC)

    out["run_sec"] = round(time.time() - t0, 1)
    with open(RES / "a1378_main.json", "w", encoding="utf-8") as f:
        json.dump({k: v for k, v in out.items() if k != "run_sec"}, f, ensure_ascii=False, indent=1)
    print(json.dumps(out, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
