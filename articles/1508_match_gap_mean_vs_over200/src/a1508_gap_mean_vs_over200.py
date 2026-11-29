"""A1508 組み合わせの良さを、組んだ2人の力の差の平均で見るか、差が200点を超えた組の割合で見るかで、2つの組み方のどちらが良いかは入れかわるか"""
import heapq, itertools, json, math, time
from collections import defaultdict
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from common import DATA, RES, BLUE, ORANGE, GRAY, INK, LIGHT, GREEN, save

SEED = 1508
SRC = "出典：架空の1対1の対戦ゲームの相手探し（作成者が置いた力・来る人の数からの乱数、seed 1508）"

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


# ---- 組み方の決まり（初めの幅 W0、広げ始めるまでの秒 hold、1秒に広げる点 widen） ----
RULE_A = {"W0": 150, "widen": 1, "hold": 0}    # A：初めから±150点、1秒に1点ずつ広げる
RULE_B = {"W0": 25, "widen": 30, "hold": 40}   # B：40秒までは±25点で待ち、そのあと1秒に30点ずつ広げる
RULES = [{"W0": W0, "widen": wd, "hold": 0} for W0 in (100, 150, 200) for wd in (0.5, 1, 2)] + \
        [{"W0": W0, "widen": wd, "hold": h} for W0 in (25, 50) for h in (20, 40) for wd in (10, 30)]
THRESH = (150, 200, 250, 300)


def rule_name(r):
    if r["hold"] == 0:
        return f"±{r['W0']}点から1秒{r['widen']:g}点"
    return f"{r['hold']}秒まで±{r['W0']}点、そのあと1秒{r['widen']:g}点"


def measure(w, r, burn=3600):
    rec, left, on = simulate(w, burn=burn, **r)
    d = pd.DataFrame(rec, columns=COLS)
    wt = np.r_[d.wait_a.to_numpy(), d.wait_b.to_numpy()]
    s = {"matches": int(len(d)), "gap_mean": round(float(d.true_diff.mean()), 2), "gap_median": round(float(d.true_diff.median()), 2),
         "gap_p90": round(float(np.percentile(d.true_diff, 90)), 2),
         "wait_mean_sec": round(float(wt.mean()), 2), "wait_p90_sec": round(float(np.percentile(wt, 90)), 2), "queue_left_at_end": int(left)}
    for th in THRESH:
        s[f"over{th}_pct"] = round(float((d.true_diff > th).mean() * 100), 2)
    return s, d


def main():
    t0 = time.time()
    PEAK, DAYS = 0.1, 3
    w = make_world(np.random.default_rng(SEED), day_rates(PEAK, DAYS))
    sa, da = measure(w, RULE_A)
    sb, db = measure(w, RULE_B)
    # 本当の力の高さ（全体の中の位置）ごとの力の差：組んだ2人それぞれを1人として数える
    edges = np.quantile(w["true"], np.linspace(0, 1, 11))
    band = []
    for nm, d in (("A", da), ("B", db)):
        t = np.r_[d.true_a.to_numpy(), d.true_b.to_numpy()]; g = np.r_[d.true_diff.to_numpy(), d.true_diff.to_numpy()]
        q = np.clip(np.searchsorted(edges, t, side="right") - 1, 0, 9)
        for k in range(10):
            band.append({"rule": nm, "skill_decile": k + 1, "gap_mean": round(float(g[q == k].mean()), 2),
                         "over200_pct": round(float((g[q == k] > 200).mean() * 100), 2)})
    band = pd.DataFrame(band); band.to_csv(RES / "by_skill_decile.csv", index=False)
    bA, bB = band[band.rule == "A"].set_index("skill_decile"), band[band.rule == "B"].set_index("skill_decile")
    base = {"A": {"rule": rule_name(RULE_A), **RULE_A, **sa}, "B": {"rule": rule_name(RULE_B), **RULE_B, **sb},
            "better_by_mean": "A" if sa["gap_mean"] < sb["gap_mean"] else "B",
            "better_by_over200": "A" if sa["over200_pct"] < sb["over200_pct"] else "B",
            "better_by_threshold": {str(th): ("A" if sa[f"over{th}_pct"] < sb[f"over{th}_pct"] else "B") for th in THRESH},
            "B_minus_A": {k: round(sb[k] - sa[k], 2) for k in ("gap_mean", "gap_median", "gap_p90", "wait_mean_sec", "over150_pct", "over200_pct", "over250_pct", "over300_pct")},
            "deciles_B_smaller_gap_mean": int((bB.gap_mean < bA.gap_mean).sum()),
            "edge_deciles": {"A_gap_mean_d1": float(bA.gap_mean[1]), "B_gap_mean_d1": float(bB.gap_mean[1]),
                             "A_gap_mean_d10": float(bA.gap_mean[10]), "B_gap_mean_d10": float(bB.gap_mean[10]),
                             "A_gap_mean_d5": float(bA.gap_mean[5]), "B_gap_mean_d5": float(bB.gap_mean[5])}}

    # 17の決まりのすべての組（136組）で、平均と割合の判定が食い違う組を数える
    rows = []
    for r in RULES:
        s, _ = measure(w, r); rows.append({"rule": rule_name(r), **r, **s})
    R = pd.DataFrame(rows); R.to_csv(RES / "rules.csv", index=False)
    pairs = list(itertools.combinations(range(len(R)), 2))
    flips = {}
    flip_rows = []
    for th in THRESH:
        n = 0
        for i, j in pairs:
            a, b = R.iloc[i], R.iloc[j]
            if (a.gap_mean - b.gap_mean) * (a[f"over{th}_pct"] - b[f"over{th}_pct"]) < 0:
                n += 1
                if th == 200:
                    flip_rows.append({"rule_1": a.rule, "rule_2": b.rule, "gap_mean_1": a.gap_mean, "gap_mean_2": b.gap_mean,
                                      "over200_pct_1": a.over200_pct, "over200_pct_2": b.over200_pct,
                                      "same_family": bool((a.hold == 0) == (b.hold == 0))})
        flips[str(th)] = n
    fr = pd.DataFrame(flip_rows); fr.to_csv(RES / "flipped_pairs_200.csv", index=False)
    gap_diff = [abs(R.iloc[i].gap_mean - R.iloc[j].gap_mean) for i, j in pairs]
    rules_sum = {"rules": len(R), "pairs": len(pairs), "flipped_pairs_by_threshold": flips,
                 "flipped_200_mixed_family": int((~fr.same_family).sum()) if len(fr) else 0,
                 "flipped_200_gap_mean_diff_max": round(float((fr.gap_mean_1 - fr.gap_mean_2).abs().max()), 2) if len(fr) else None,
                 "all_pairs_gap_mean_diff_median": round(float(np.median(gap_diff)), 2)}

    # 確かめ：来る人の数×力の点数の見込みの誤差で、A と B の判定
    robust = []
    for i, pk in enumerate((0.03, 0.1, 0.3)):
        for j, err in enumerate((0, 50, 100)):
            wg = make_world(np.random.default_rng(SEED + 10 + 3 * i + j), day_rates(pk, 2), err=err)
            ga, _ = measure(wg, RULE_A); gb, _ = measure(wg, RULE_B)
            row = {"peak_per_sec": pk, "rating_error_sd": err}
            for k in ("gap_mean", "over200_pct", "over300_pct", "wait_mean_sec"):
                row[f"A_{k}"] = ga[k]; row[f"B_{k}"] = gb[k]
            row["better_by_mean"] = "A" if ga["gap_mean"] < gb["gap_mean"] else "B"
            row["better_by_over200"] = "A" if ga["over200_pct"] < gb["over200_pct"] else "B"
            row["better_by_over300"] = "A" if ga["over300_pct"] < gb["over300_pct"] else "B"
            robust.append(row)
    robust = pd.DataFrame(robust); robust.to_csv(RES / "robust.csv", index=False)
    rob_sum = {"rows": int(len(robust)), "mean_says_B": int((robust.better_by_mean == "B").sum()),
               "over200_says_A": int((robust.better_by_over200 == "A").sum()),
               "over300_says_A": int((robust.better_by_over300 == "A").sum()),
               "flip_rows_200": int((robust.better_by_mean != robust.better_by_over200).sum()),
               "flip_rows_300": int((robust.better_by_mean != robust.better_by_over300).sum())}

    main_res = {"settings": {"skill_mean": MU, "skill_sd": SD, "rating_error_sd": ERR, "games_per_session_mean": 4,
                             "game_len_sec": [480, 720], "requeue_delay_sec": [3, 30], "day_peak_sessions_per_sec": PEAK, "days": DAYS,
                             "hour_shape": HOUR_SHAPE, "rule_A": RULE_A, "rule_B": RULE_B},
                "base": base, "rules_summary": rules_sum, "robust_summary": rob_sum}
    with open(RES / "a1508_main.json", "w", encoding="utf-8") as fo:
        json.dump(main_res, fo, ensure_ascii=False, indent=1)
    out = pd.concat([da.head(1500).assign(rule="A"), db.head(1500).assign(rule="B")])
    out[["rule", "t", "a", "b", "wait_a", "wait_b", "true_a", "true_b", "true_diff", "rating_diff"]].round(2).to_csv(DATA / "matches_head.csv", index=False)

    # 図1：力の差の分かれ方
    fig, ax = plt.subplots(figsize=(8, 4.4))
    bins = np.arange(0, 610, 20)
    for d, c, nm in ((da, BLUE, f"A：{rule_name(RULE_A)}"), (db, ORANGE, f"B：{rule_name(RULE_B)}")):
        h, _ = np.histogram(np.clip(d.true_diff, 0, 599.9), bins=bins)
        ax.step(bins[:-1], np.r_[h / len(d) * 100], where="post", color=c, lw=1.8, label=nm)
    ax.axvline(200, color=GRAY, lw=1, ls="--"); ax.text(203, ax.get_ylim()[1] * 0.92, "200点", color=GRAY, fontsize=9)
    ax.set_ylim(0, None); ax.set_xlim(0, 600)
    ax.set_xlabel("組んだ2人の本当の力の差（点、20点ごと。600点以上は右端に入れた）"); ax.set_ylabel("組の割合（%）")
    ax.legend(frameon=False, fontsize=9)
    ax.set_title(f"平均は B が小さい（{sb['gap_mean']}点と{sa['gap_mean']}点）が、200点を超える組は B が多い（{sb['over200_pct']}%と{sa['over200_pct']}%）", fontsize=10.5)
    save(fig, "a1508_gap_hist.png", SRC)

    # 図2：17の決まりの平均と割合
    fig, ax = plt.subplots(figsize=(7.6, 4.8))
    lin, stp = R[R.hold == 0], R[R.hold > 0]
    ax.scatter(lin.gap_mean, lin.over200_pct, color=BLUE, s=36, label="初めから広げる決まり（9つ）")
    ax.scatter(stp.gap_mean, stp.over200_pct, color=ORANGE, s=36, marker="s", label="しばらく狭く待ってから広げる決まり（8つ）")
    for nm, s in (("A", sa), ("B", sb)):
        ax.annotate(nm, (s["gap_mean"], s["over200_pct"]), xytext=(6, -12), textcoords="offset points", fontsize=11, color=INK)
    ax.set_xlim(0, R.gap_mean.max() * 1.1); ax.set_ylim(0, R.over200_pct.max() * 1.15)
    ax.set_xlabel("組んだ2人の本当の力の差の平均（点）"); ax.set_ylabel("差が200点を超えた組の割合（%）")
    ax.legend(frameon=False, fontsize=9, loc="upper left")
    ax.set_title("同じ平均でも、しばらく狭く待つ決まりは200点を超える組が多い", fontsize=11.5)
    save(fig, "a1508_rules_scatter.png", SRC)

    # 図3：線の高さごとの、判定が食い違った組の数
    fig, ax = plt.subplots(figsize=(7.2, 4.0))
    v = [flips[str(th)] for th in THRESH]
    ax.bar([f"{th}点" for th in THRESH], v, color=GREEN)
    for i, x in enumerate(v): ax.text(i, x, f"{x}組", ha="center", va="bottom", fontsize=10)
    ax.set_ylim(0, max(v) * 1.25 + 1); ax.set_ylabel(f"{len(pairs)}組のうち、食い違った組の数")
    ax.set_xlabel("「差が何点を超えた組の割合」で見るときの線")
    ax.set_title("平均で見たときと割合で見たときで、良い側が入れかわった決まりの組", fontsize=11)
    save(fig, "a1508_flips.png", SRC)
    print("done", round(time.time() - t0, 1))


if __name__ == "__main__":
    main()
