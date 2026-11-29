"""A1507 遊び方の種類を2つから4つに増やすと、1つあたりの人が減った分だけで、平均の待ちと力の差はどれだけ伸びるか"""
import heapq, json, math, time
from collections import defaultdict
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from common import DATA, RES, BLUE, ORANGE, GRAY, INK, LIGHT, GREEN, save

SEED = 1507
SRC = "出典：架空の1対1の対戦ゲームの相手探し（作成者が置いた力・来る人の数からの乱数、seed 1507）"

# ---- 相手探しの動かし方（1秒ずつ。何も起きない秒は飛ばすが、結果は1秒ずつ動かしたときと同じ） ----

MU, SD, ERR = 1500.0, 200.0, 50.0
GMAX = 40
HOUR_SHAPE = [0.6, 0.35, 0.2, 0.12, 0.08, 0.06, 0.08, 0.12, 0.15, 0.18, 0.2, 0.25,
              0.35, 0.3, 0.3, 0.35, 0.45, 0.55, 0.65, 0.8, 0.95, 1.0, 0.9, 0.75]
COLS = ["t", "a", "b", "wait_a", "wait_b", "true_diff", "rating_diff", "rematch_a", "rematch_b",
        "prev_a", "prev_b", "streak", "true_a", "true_b", "opp_cont_a", "opp_cont_b"]


def day_rates(peak, days):
    return np.repeat(np.tile(np.array(HOUR_SHAPE) * peak, days), 3600)


def make_world(rng, rates, games_mean=4.0, delay=(3, 30), game_len=(480, 720), err=ERR):
    k = rng.poisson(rates)
    arr = np.repeat(np.arange(len(rates)), k)
    n = len(arr)
    true = rng.normal(MU, SD, n)
    return {"T": len(rates), "arr": arr, "true": true, "rating": true + rng.normal(0, err, n),
            "ngames": np.minimum(rng.geometric(1.0 / games_mean, n), GMAX),
            "glen": rng.integers(game_len[0], game_len[1] + 1, (n, GMAX)),
            "dly": rng.integers(delay[0], delay[1] + 1, (n, GMAX))}


def sub_world(w, mask):
    idx = np.nonzero(mask)[0]
    return {"T": w["T"], **{k: w[k][idx] for k in ("arr", "true", "rating", "ngames", "glen", "dly")}}


def simulate(w, W0=100.0, widen=2.0, hold=0, pick="closest", avoid_last=False, burn=0):
    """1秒ずつ動かす組み合わせ。何も起きない秒は飛ばす（結果は1秒ずつと同じ）"""
    T = w["T"]
    arr = w["arr"].tolist(); true = w["true"].tolist(); rate = w["rating"].tolist()
    ngames = w["ngames"].tolist(); glen = w["glen"]; dly = w["dly"]
    n_all = len(arr)
    last = [-1] * n_all; played = [0] * n_all
    back = defaultdict(list); heap = []
    leave_t = []
    qid, qent = [], []
    rec = []
    streak = {}
    ptr = 0
    t_check = T
    while True:
        cands = [t_check]
        if ptr < n_all:
            cands.append(arr[ptr])
        if heap:
            cands.append(heap[0])
        t = min(cands)
        if t >= T:
            break
        while ptr < n_all and arr[ptr] == t:
            qid.append(ptr); qent.append(t); ptr += 1
        while heap and heap[0] == t:
            heapq.heappop(heap)
            for pid in back.pop(t):
                qid.append(pid); qent.append(t)
        n = len(qid)
        used = [False] * n
        any_used = False
        for a in range(n):
            if used[a]:
                continue
            pa = qid[a]; ra = rate[pa]
            W = W0 + widen * max(0, t - qent[a] - hold)
            la = last[pa] if avoid_last else -2
            best, bd = -1, math.inf
            for b in range(n):
                if b == a or used[b] or qid[b] == la:
                    continue
                d = abs(rate[qid[b]] - ra)
                if d <= W:
                    if pick == "oldest":
                        best, bd = b, d
                        break
                    if d < bd:
                        best, bd = b, d
            if best < 0:
                continue
            b = best
            used[a] = used[b] = True; any_used = True
            pb = qid[b]
            re_a = last[pa] == pb; re_b = last[pb] == pa
            key = (min(pa, pb), max(pa, pb))
            streak[key] = streak.get(key, 1) + 1 if (re_a and re_b) else 1
            if t >= burn:
                rec.append((t, pa, pb, t - qent[a], t - qent[b], abs(true[pa] - true[pb]), abs(rate[pa] - rate[pb]),
                            re_a, re_b, last[pa] >= 0, last[pb] >= 0, streak[key], true[pa], true[pb],
                            last[pa] >= 0 and played[last[pa]] < ngames[last[pa]],
                            last[pb] >= 0 and played[last[pb]] < ngames[last[pb]]))
            last[pa] = pb; last[pb] = pa
            g = int(glen[pa, played[pa]])
            for p in (pa, pb):
                played[p] += 1
                if played[p] >= ngames[p]:
                    leave_t.append(t + g)
                else:
                    tb = t + g + int(dly[p, played[p] - 1])
                    if tb not in back:
                        heapq.heappush(heap, tb)
                    back[tb].append(p)
        if any_used:
            qid = [qid[i] for i in range(n) if not used[i]]
            qent = [qent[i] for i in range(n) if not used[i]]
        # 次に組めるようになる秒
        t_check = T
        n = len(qid)
        for a in range(n):
            pa = qid[a]; ra = rate[pa]
            la = last[pa] if avoid_last else -2
            dm = min((abs(rate[qid[b]] - ra) for b in range(n) if b != a and qid[b] != la), default=math.inf)
            if dm == math.inf:
                continue
            if widen > 0:
                ts = qent[a] + hold + max(0, math.ceil((dm - W0) / widen))
            else:
                ts = t + 1 if dm <= W0 else T
            t_check = min(t_check, max(t + 1, ts))
    on = np.zeros(T + 1, dtype=np.int64)
    np.add.at(on, np.array(arr, dtype=np.int64), 1)
    lt = np.array([x for x in leave_t if x < T], dtype=np.int64)
    np.add.at(on, lt + 1, -1) if len(lt) else None
    online = np.cumsum(on)[:T]
    return rec, len(qid), online


# ---- 遊び方に分ける ----
SPLITS = {"1": [1.0], "2": [0.5, 0.5], "4": [0.25] * 4, "4skew": [0.4, 0.3, 0.2, 0.1]}
NAMES = {"1": "1つ（参考）", "2": "2つ（半々）", "4": "4つ（等分）", "4skew": "4つ（40・30・20・10%）"}


def run_split(w, shares, seed, burn=3600, **kw):
    """来た人は1回の遊びの初めに遊び方を1つ選び、その回はずっと同じ遊び方の中で組む"""
    m = np.random.default_rng(seed).choice(len(shares), size=len(w["arr"]), p=shares)
    out, ons = [], []
    for k in range(len(shares)):
        rec, left, on = simulate(sub_world(w, m == k), burn=burn, **kw)
        d = pd.DataFrame(rec, columns=COLS); d["mode"] = k; out.append(d); ons.append(on)
    return pd.concat(out, ignore_index=True), ons


def summ(d):
    wt = np.r_[d.wait_a.to_numpy(), d.wait_b.to_numpy()]
    return {"matches": int(len(d)), "wait_mean_sec": round(float(wt.mean()), 2), "wait_p90_sec": round(float(np.percentile(wt, 90)), 2),
            "wait_over60_pct": round(float((wt > 60).mean() * 100), 2),
            "true_gap_mean": round(float(d.true_diff.mean()), 2), "true_gap_over200_pct": round(float((d.true_diff > 200).mean() * 100), 2)}


def main():
    t0 = time.time()
    PEAK, DAYS = 0.1, 7
    rates = day_rates(PEAK, DAYS)
    w = make_world(np.random.default_rng(SEED), rates)
    hours = np.arange(24)
    base, by_hour, per_mode = {}, [], []
    QUIET, BUSY = (5, 6, 7), (20, 21, 22)
    for key, sh in SPLITS.items():
        d, ons = run_split(w, sh, SEED + 1, W0=100, widen=2)
        d["hour"] = (d.t // 3600) % 24
        s = summ(d); s["quiet3"] = summ(d[d.hour.isin(QUIET)]); s["busy3"] = summ(d[d.hour.isin(BUSY)])
        s["online_mean_total"] = round(float(np.sum([o[3600:].mean() for o in ons])), 2)
        base[key] = s
        for h in hours:
            r = summ(d[d.hour == h]); r.update(split=key, hour=int(h)); by_hour.append(r)
        for k, g in d.groupby("mode"):
            r = summ(g); r.update(split=key, mode=int(k), share=sh[k], online_mean=round(float(ons[k][3600:].mean()), 2)); per_mode.append(r)
    # 確かめ：2つのまま来る人の数を半分にしたもの（4つ等分の1つと同じ人の数）
    w_half = make_world(np.random.default_rng(SEED + 2), day_rates(PEAK / 2, DAYS))
    dh, _ = run_split(w_half, [0.5, 0.5], SEED + 3, W0=100, widen=2)
    base["2_half_people"] = summ(dh)
    for a, b in (("4", "2"), ("4skew", "2"), ("2", "1")):
        base[f"ratio_{a}_over_{b}"] = {"wait_mean": round(base[a]["wait_mean_sec"] / base[b]["wait_mean_sec"], 3),
                                       "true_gap_mean": round(base[a]["true_gap_mean"] / base[b]["true_gap_mean"], 3),
                                       "quiet3_wait": round(base[a]["quiet3"]["wait_mean_sec"] / base[b]["quiet3"]["wait_mean_sec"], 3),
                                       "busy3_wait": round(base[a]["busy3"]["wait_mean_sec"] / base[b]["busy3"]["wait_mean_sec"], 3),
                                       "quiet3_gap": round(base[a]["quiet3"]["true_gap_mean"] / base[b]["quiet3"]["true_gap_mean"], 3),
                                       "busy3_gap": round(base[a]["busy3"]["true_gap_mean"] / base[b]["busy3"]["true_gap_mean"], 3)}
    by_hour = pd.DataFrame(by_hour); by_hour = by_hour[["split", "hour"] + [c for c in by_hour.columns if c not in ("split", "hour")]]
    by_hour.to_csv(RES / "by_hour.csv", index=False)
    per_mode = pd.DataFrame(per_mode); per_mode = per_mode[["split", "mode", "share", "online_mean"] + [c for c in per_mode.columns if c not in ("split", "mode", "share", "online_mean")]]
    per_mode.to_csv(RES / "per_mode.csv", index=False)

    # 確かめ：来る人の数×幅を広げる速さ（2日ずつ、最初の1時間を除く）
    grid = []
    for i, pk in enumerate((0.03, 0.1, 0.3)):
        wg = make_world(np.random.default_rng(SEED + 10 + i), day_rates(pk, 2))
        for wd in (1, 2, 5):
            row = {"peak_per_sec": pk, "widen": wd}
            for key in ("2", "4", "4skew"):
                s = summ(run_split(wg, SPLITS[key], SEED + 20 + i, W0=100, widen=wd)[0])
                row.update({f"{k}_{key}": v for k, v in s.items() if k != "matches"})
            row["wait_ratio_4_over_2"] = round(row["wait_mean_sec_4"] / row["wait_mean_sec_2"], 3)
            row["gap_ratio_4_over_2"] = round(row["true_gap_mean_4"] / row["true_gap_mean_2"], 3)
            row["over200_pt_4_minus_2"] = round(row["true_gap_over200_pct_4"] - row["true_gap_over200_pct_2"], 2)
            grid.append(row)
    grid = pd.DataFrame(grid); grid.to_csv(RES / "grid.csv", index=False)
    gsum = {"wait_ratio_range": [float(grid.wait_ratio_4_over_2.min()), float(grid.wait_ratio_4_over_2.max())],
            "gap_ratio_range": [float(grid.gap_ratio_4_over_2.min()), float(grid.gap_ratio_4_over_2.max())],
            "over200_pt_range": [float(grid.over200_pt_4_minus_2.min()), float(grid.over200_pt_4_minus_2.max())],
            "both_worse_rows": int(((grid.wait_ratio_4_over_2 > 1) & (grid.gap_ratio_4_over_2 > 1)).sum()), "rows": int(len(grid))}

    main_res = {"settings": {"skill_mean": MU, "skill_sd": SD, "rating_error_sd": ERR, "games_per_session_mean": 4,
                             "game_len_sec": [480, 720], "requeue_delay_sec": [3, 30], "W0": 100, "widen_per_sec": 2,
                             "day_peak_sessions_per_sec_total": PEAK, "days": DAYS, "hour_shape": HOUR_SHAPE,
                             "quiet3_hours": list(QUIET), "busy3_hours": list(BUSY), "splits": SPLITS},
                "base": base, "grid_summary": gsum}
    with open(RES / "a1507_main.json", "w", encoding="utf-8") as fo:
        json.dump(main_res, fo, ensure_ascii=False, indent=1)
    m = np.random.default_rng(SEED + 1).choice(4, size=len(w["arr"]), p=SPLITS["4"])
    pd.DataFrame({"player_id": np.arange(3000), "arrive_sec": w["arr"][:3000], "true_skill": np.round(w["true"][:3000], 2),
                  "rating": np.round(w["rating"][:3000], 2), "games_in_session": w["ngames"][:3000],
                  "mode_if_4_equal": m[:3000]}).to_csv(DATA / "players_head.csv", index=False)

    # 図1：分け方ごとの平均の待ちと力の差
    keys = ["1", "2", "4", "4skew"]; lab = ["1つ\n（参考）", "2つ\n（半々）", "4つ\n（等分）", "4つ\n（40・30・\n20・10%）"]
    fig, axs = plt.subplots(1, 2, figsize=(10, 4.2))
    for a, k, tt, fmt in ((axs[0], "wait_mean_sec", "平均の待ち（秒）", "{:.2f}"), (axs[1], "true_gap_mean", "組んだ2人の本当の力の差の平均（点）", "{:.2f}")):
        v = [base[x][k] for x in keys]
        a.bar(lab, v, color=[GRAY, BLUE, ORANGE, ORANGE])
        for i, x in enumerate(v): a.text(i, x, fmt.format(x), ha="center", va="bottom", fontsize=9.5)
        a.set_ylim(0, max(v) * 1.2); a.set_title(tt, fontsize=11); a.tick_params(axis="x", labelsize=9)
    fig.suptitle("遊び方を2つから4つに分けると、待ちも力の差も伸びた（来る人の合計は同じ、7日）", fontsize=12, y=1.04)
    save(fig, "a1507_by_split.png", SRC)

    # 図2：時間帯ごとの待ち
    fig, axs = plt.subplots(1, 2, figsize=(10.4, 4.0))
    for key, c in (("2", BLUE), ("4", ORANGE)):
        v = by_hour[by_hour.split == key]
        axs[0].plot(v.hour, v.wait_mean_sec, "-o", ms=3.5, color=c, label=NAMES[key])
        axs[1].plot(v.hour, v.true_gap_mean, "-o", ms=3.5, color=c, label=NAMES[key])
    sub = by_hour[by_hour.split.isin(["2", "4"])]
    axs[0].set_ylim(0, sub.wait_mean_sec.max() * 1.1); axs[0].set_title("平均の待ち（秒）", fontsize=11)
    axs[1].set_ylim(0, sub.true_gap_mean.max() * 1.1); axs[1].set_title("本当の力の差の平均（点）", fontsize=11)
    for a in axs: a.set_xlabel("時刻（時）"); a.set_xticks(range(0, 24, 3)); a.legend(frameon=False, fontsize=9)
    fig.suptitle("伸びる秒数は、人の少ない時間帯ほど大きかった", fontsize=12, y=1.04)
    save(fig, "a1507_by_hour.png", SRC)

    # 図3：確かめ（4つ÷2つ）
    fig, axs = plt.subplots(1, 2, figsize=(10.4, 4.0))
    x = np.arange(3); wds = (1, 2, 5); cols = {1: LIGHT, 2: BLUE, 5: INK}
    for j, wd in enumerate(wds):
        v = grid[grid.widen == wd].sort_values("peak_per_sec")
        axs[0].bar(x + (j - 1) * 0.26, v.wait_ratio_4_over_2, 0.26, color=cols[wd], label=f"1秒に{wd}点広げる")
        axs[1].bar(x + (j - 1) * 0.26, v.gap_ratio_4_over_2, 0.26, color=cols[wd], label=f"1秒に{wd}点広げる")
    for a, k, tt in ((axs[0], "wait_ratio_4_over_2", "平均の待ち：4つ（等分）÷2つ（倍）"), (axs[1], "gap_ratio_4_over_2", "力の差の平均：4つ（等分）÷2つ（倍）")):
        a.axhline(1, color=GRAY, lw=0.8)
        a.set_xticks(x); a.set_xticklabels([f"いちばん混む時刻に\n1秒{p}人" for p in (0.03, 0.1, 0.3)], fontsize=8.5)
        a.set_ylim(0, grid[k].max() * 1.2); a.set_title(tt, fontsize=11); a.legend(frameon=False, fontsize=8.5)
    fig.suptitle("来る人の数と幅を広げる速さを変えた9通りでも、4つに分けると待ちと力の差がともに伸びた", fontsize=12, y=1.04)
    save(fig, "a1507_grid.png", SRC)
    print("done", round(time.time() - t0, 1))


if __name__ == "__main__":
    main()
