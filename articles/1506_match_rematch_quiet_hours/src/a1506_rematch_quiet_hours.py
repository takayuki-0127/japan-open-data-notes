"""A1506 人の少ない時間帯に同じ相手と続けて当たる割合は、遊ぶ人の数と力の幅でどれだけ変わるか"""
import heapq, json, math, time
from collections import defaultdict
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from common import DATA, RES, BLUE, ORANGE, GRAY, INK, LIGHT, GREEN, save

SEED = 1506
SRC = "出典：架空の1対1の対戦ゲームの相手探し（作成者が置いた力・来る人の数からの乱数、seed 1506）"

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


# ---- 数え方 ----
def to_df(rec):
    return pd.DataFrame(rec, columns=COLS)


def rematch_pct(d):
    """2戦目からの1人1試合のうち、直前と同じ相手だった割合（%）"""
    den = int(d.prev_a.sum() + d.prev_b.sum())
    return float((d.rematch_a.sum() + d.rematch_b.sum()) / den * 100) if den else float("nan")


def rematch_cond_pct(d):
    """直前の相手も続けて遊んだときに限った、同じ相手だった割合（%）"""
    den = int(d.opp_cont_a.sum() + d.opp_cont_b.sum())
    return float((d.rematch_a.sum() + d.rematch_b.sum()) / den * 100) if den else float("nan")


def waits(d):
    return np.r_[d.wait_a.to_numpy(), d.wait_b.to_numpy()]


def summary(d, online):
    wt = waits(d)
    return {"online_mean": round(float(online), 2), "matches": int(len(d)),
            "rematch_pct": round(rematch_pct(d), 2), "rematch_if_opp_continued_pct": round(rematch_cond_pct(d), 2),
            "streak3_pct_of_matches": round(float((d.streak >= 3).mean() * 100), 2),
            "wait_mean_sec": round(float(wt.mean()), 2), "true_gap_mean": round(float(d.true_diff.mean()), 2)}


RATES = (0.005, 0.01, 0.02, 0.05, 0.1, 0.3, 1.0)
W0S = (25, 50, 100, 200, 400)


def steady(rate, k, **wkw):
    T = int(max(6 * 3600, math.ceil(2500 / rate)))
    return make_world(np.random.default_rng(SEED + 100 + k), np.full(T, rate), **wkw)


def run_steady(w, **kw):
    rec, left, on = simulate(w, burn=3600, **kw)
    return summary(to_df(rec), on[3600:].mean())


def main():
    t0 = time.time()
    # 基本：1日の来る人の数の山を置いた7日
    PEAK, DAYS = 0.1, 7
    w = make_world(np.random.default_rng(SEED), day_rates(PEAK, DAYS))
    rec, left, on = simulate(w, W0=100, widen=2, burn=3600)
    d = to_df(rec); d["hour"] = (d.t // 3600) % 24
    by_hour = []
    for h, g in d.groupby("hour"):
        secs = np.concatenate([np.arange(dd * 86400 + h * 3600, dd * 86400 + (h + 1) * 3600) for dd in range(DAYS)])
        secs = secs[secs >= 3600]
        s = summary(g, on[secs].mean()); s["hour"] = int(h)
        s["random_pick_rematch_pct"] = round(100.0 / (s["online_mean"] - 1), 2)
        by_hour.append(s)
    by_hour = pd.DataFrame(by_hour)[["hour", "online_mean", "matches", "rematch_pct", "rematch_if_opp_continued_pct",
                                     "streak3_pct_of_matches", "random_pick_rematch_pct", "wait_mean_sec", "true_gap_mean"]]
    by_hour.to_csv(RES / "by_hour.csv", index=False)
    quiet = by_hour.nsmallest(3, "online_mean"); busy = by_hour.nlargest(3, "online_mean")
    qd = d[d.hour.isin(quiet.hour)]; bd = d[d.hour.isin(busy.hour)]
    base = {"all": summary(d, on[3600:].mean()),
            "quiet3_hours": sorted(int(x) for x in quiet.hour), "busy3_hours": sorted(int(x) for x in busy.hour),
            "quiet3": summary(qd, quiet.online_mean.mean()), "busy3": summary(bd, busy.online_mean.mean()),
            "queue_left_at_end": int(left)}
    base["quiet_over_busy_rematch"] = round(base["quiet3"]["rematch_pct"] / base["busy3"]["rematch_pct"], 3)

    # 確かめ1：遊ぶ人の数×初めの力の幅（来る人の数を一定にして長く動かす）
    grid = []
    for k, rate in enumerate(RATES):
        wk = steady(rate, k)
        for W0 in W0S:
            s = run_steady(wk, W0=W0, widen=2); s.update(rate_per_sec=rate, W0=W0, widen=2, pick="closest", delay="3-30", games_mean=4, avoid_last=0)
            grid.append(s)
        for wd in (1, 5):
            s = run_steady(wk, W0=100, widen=wd); s.update(rate_per_sec=rate, W0=100, widen=wd, pick="closest", delay="3-30", games_mean=4, avoid_last=0)
            grid.append(s)
        s = run_steady(wk, W0=100, widen=2, pick="oldest"); s.update(rate_per_sec=rate, W0=100, widen=2, pick="oldest", delay="3-30", games_mean=4, avoid_last=0)
        grid.append(s)
        s = run_steady(wk, W0=100, widen=2, avoid_last=True); s.update(rate_per_sec=rate, W0=100, widen=2, pick="closest", delay="3-30", games_mean=4, avoid_last=1)
        grid.append(s)
        for dl in ((0, 5), (10, 120), (30, 300)):
            s = run_steady(steady(rate, k, delay=dl), W0=100, widen=2)
            s.update(rate_per_sec=rate, W0=100, widen=2, pick="closest", delay=f"{dl[0]}-{dl[1]}", games_mean=4, avoid_last=0)
            grid.append(s)
        for gm in (2, 8):
            s = run_steady(steady(rate, k, games_mean=gm), W0=100, widen=2)
            s.update(rate_per_sec=rate, W0=100, widen=2, pick="closest", delay="3-30", games_mean=gm, avoid_last=0)
            grid.append(s)
    grid = pd.DataFrame(grid)
    lead = ["rate_per_sec", "W0", "widen", "pick", "delay", "games_mean", "avoid_last"]
    grid = grid[lead + [c for c in grid.columns if c not in lead]]
    grid.to_csv(RES / "grid.csv", index=False)

    std = grid[(grid.widen == 2) & (grid.pick == "closest") & (grid.delay == "3-30") & (grid.games_mean == 4) & (grid.avoid_last == 0)]
    w_tab = std.pivot(index="rate_per_sec", columns="W0", values="rematch_pct")
    on_tab = std[std.W0 == 100].set_index("rate_per_sec").online_mean
    w_summary = {"online_by_rate": {str(r): float(on_tab[r]) for r in RATES},
                 "rematch_by_rate_W0": {str(r): {str(W0): float(w_tab.loc[r, W0]) for W0 in W0S} for r in RATES},
                 "W25_over_W400_by_rate": {str(r): round(float(w_tab.loc[r, 25] / w_tab.loc[r, 400]), 3) for r in RATES}}
    rb = grid[(grid.W0 == 100) & (grid.avoid_last == 0)]
    variants = {}
    for name, sel in (("base", (rb.widen == 2) & (rb.pick == "closest") & (rb.delay == "3-30") & (rb.games_mean == 4)),
                      ("widen1", rb.widen == 1), ("widen5", rb.widen == 5), ("pick_oldest", rb.pick == "oldest"),
                      ("delay0-5", rb.delay == "0-5"), ("delay10-120", rb.delay == "10-120"), ("delay30-300", rb.delay == "30-300"),
                      ("games2", rb.games_mean == 2), ("games8", rb.games_mean == 8)):
        v = rb[sel].sort_values("rate_per_sec")
        variants[name] = {"rematch_pct": dict(zip(map(str, v.rate_per_sec), v.rematch_pct)),
                          "online_mean": dict(zip(map(str, v.rate_per_sec), v.online_mean))}
    vr = pd.DataFrame({k: pd.Series(v["rematch_pct"]) for k, v in variants.items()})
    robust = {"rematch_range_at_lowest_rate": [float(vr.loc[str(RATES[0])].min()), float(vr.loc[str(RATES[0])].max())],
              "rematch_range_at_highest_rate": [float(vr.loc[str(RATES[-1])].min()), float(vr.loc[str(RATES[-1])].max())],
              "variants_where_lowest_rate_higher_than_highest": int((vr.loc[str(RATES[0])] > vr.loc[str(RATES[-1])]).sum()),
              "variants": len(vr.columns)}
    av = grid[(grid.W0 == 100) & (grid.widen == 2) & (grid.pick == "closest") & (grid.delay == "3-30") & (grid.games_mean == 4)]
    avoid = []
    for r in RATES:
        a0 = av[(av.rate_per_sec == r) & (av.avoid_last == 0)].iloc[0]; a1 = av[(av.rate_per_sec == r) & (av.avoid_last == 1)].iloc[0]
        avoid.append({"rate_per_sec": r, "online_mean": float(a0.online_mean), "rematch_pct_normal": float(a0.rematch_pct),
                      "rematch_pct_avoid": float(a1.rematch_pct), "wait_mean_normal": float(a0.wait_mean_sec), "wait_mean_avoid": float(a1.wait_mean_sec),
                      "wait_ratio": round(float(a1.wait_mean_sec / a0.wait_mean_sec), 3),
                      "gap_mean_normal": float(a0.true_gap_mean), "gap_mean_avoid": float(a1.true_gap_mean),
                      "gap_change": round(float(a1.true_gap_mean - a0.true_gap_mean), 2)})
    pd.DataFrame(avoid).to_csv(RES / "avoid_last.csv", index=False)

    main_res = {"settings": {"skill_mean": MU, "skill_sd": SD, "rating_error_sd": ERR, "games_per_session_mean": 4,
                             "game_len_sec": [480, 720], "requeue_delay_sec": [3, 30], "W0_base": 100, "widen_per_sec": 2,
                             "pick": "closest", "day_peak_sessions_per_sec": PEAK, "days": DAYS, "hour_shape": HOUR_SHAPE},
                "base": base, "width_by_people": w_summary, "robust": robust, "variants": variants, "avoid_last": avoid}
    with open(RES / "a1506_main.json", "w", encoding="utf-8") as fo:
        json.dump(main_res, fo, ensure_ascii=False, indent=1)
    d.head(3000)[["t", "a", "b", "wait_a", "wait_b", "true_diff", "rating_diff", "rematch_a", "rematch_b", "streak"]].round(2).to_csv(
        DATA / "matches_head.csv", index=False)
    pd.DataFrame({"player_id": np.arange(3000), "arrive_sec": w["arr"][:3000], "true_skill": np.round(w["true"][:3000], 2),
                  "rating": np.round(w["rating"][:3000], 2), "games_in_session": w["ngames"][:3000]}).to_csv(DATA / "players_head.csv", index=False)

    # 図1：時間帯ごとの人数と、同じ相手が続いた割合
    fig, axs = plt.subplots(1, 2, figsize=(10, 4.0))
    axs[0].bar(by_hour.hour, by_hour.online_mean, color=LIGHT)
    axs[0].set_ylim(0, by_hour.online_mean.max() * 1.15); axs[0].set_title("同時に遊んでいる人数（平均）", fontsize=11)
    axs[1].bar(by_hour.hour, by_hour.rematch_pct, color=ORANGE, label="直前と同じ相手だった割合")
    axs[1].plot(by_hour.hour, by_hour.random_pick_rematch_pct, "-", color=INK, lw=1.2, label="遊んでいる人からでたらめに選んだ目安")
    axs[1].set_ylim(0, by_hour.rematch_pct.max() * 1.3); axs[1].set_title("2戦目からの試合で、直前と同じ相手だった割合（%）", fontsize=11)
    axs[1].legend(frameon=False, fontsize=8.5, loc="upper right")
    for a in axs: a.set_xlabel("時刻（時）"); a.set_xticks(range(0, 24, 3))
    fig.suptitle("人の少ない時間帯ほど、直前と同じ相手に当たる試合が多かった（基本の置き方の7日）", fontsize=12, y=1.04)
    save(fig, "a1506_by_hour.png", SRC)

    # 図2：遊ぶ人の数×初めの力の幅
    fig, ax = plt.subplots(figsize=(7.6, 4.4))
    cols = {25: INK, 50: BLUE, 100: GREEN, 200: ORANGE, 400: GRAY}
    for W0 in W0S:
        v = std[std.W0 == W0].sort_values("rate_per_sec")
        ax.plot(v.online_mean, v.rematch_pct, "-o", color=cols[W0], label=f"初めの幅 ±{W0}点")
    ax.set_xscale("log"); ax.set_ylim(0, std.rematch_pct.max() * 1.15)
    ax.set_xticks([10, 30, 100, 300, 1000, 3000]); ax.set_xticklabels(["10", "30", "100", "300", "1,000", "3,000"]); ax.minorticks_off()
    ax.set_xlabel("同時に遊んでいる人数（平均、対数の目盛り）"); ax.set_ylabel("直前と同じ相手だった割合（%）")
    ax.legend(frameon=False, fontsize=9)
    ax.set_title("人が多いと幅の狭い決まりほど同じ相手が続き、人が少ないと幅によらず多い", fontsize=11.5)
    save(fig, "a1506_grid.png", SRC)

    # 図3：直前の相手を避ける決まりの待ちと力の差
    A = pd.DataFrame(avoid)
    x = np.arange(len(A)); lab = [f"{v:.0f}人" for v in A.online_mean]
    fig, axs = plt.subplots(1, 2, figsize=(10.4, 4.0))
    for a, k0, k1, tt in ((axs[0], "wait_mean_normal", "wait_mean_avoid", "平均の待ち（秒）"),
                          (axs[1], "gap_mean_normal", "gap_mean_avoid", "組んだ2人の本当の力の差の平均（点）")):
        a.bar(x - 0.2, A[k0], 0.4, color=LIGHT, label="ふつうに組む")
        a.bar(x + 0.2, A[k1], 0.4, color=BLUE, label="直前の相手は避ける")
        a.set_xticks(x); a.set_xticklabels(lab, fontsize=8.5); a.set_xlabel("同時に遊んでいる人数（平均）")
        a.set_ylim(0, max(A[k0].max(), A[k1].max()) * 1.15); a.set_title(tt, fontsize=11); a.legend(frameon=False, fontsize=8.5)
    fig.suptitle("直前の相手を避けると同じ相手は0%（作りどおり）。その分の待ちと力の差", fontsize=12, y=1.04)
    save(fig, "a1506_avoid.png", SRC)
    print("done", round(time.time() - t0, 1))


if __name__ == "__main__":
    main()
