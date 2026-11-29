"""A1505 待っている人を来た瞬間に組むのと、何秒かごとにためてまとめて組むのとで、待ちと力の差はどれだけ違い、ためる間隔をどこまで延ばすと得が消えるか"""
import json, math, time
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from common import DATA, RES, BLUE, ORANGE, GRAY, INK, LIGHT, GREEN, save

# 1時間ごとの1秒あたりに来る人の数（0時〜23時）。作成者が置いた値
PROFILE = np.array([0.30, 0.18, 0.10, 0.05, 0.03, 0.03, 0.04, 0.07, 0.10, 0.12, 0.14, 0.16,
                    0.20, 0.18, 0.16, 0.18, 0.22, 0.30, 0.42, 0.55, 0.65, 0.70, 0.60, 0.45])
START_HOUR, MEASURE_SEC, TAIL_SEC = 5, 24 * 3600, 2 * 3600
SKILL_MEAN, SKILL_SD = 1500.0, 200.0


def make_players(rng, scale=1.0, err_sd=40.0, big_share=0.0, big_sd=150.0):
    T = MEASURE_SEC + TAIL_SEC
    hours = (START_HOUR + np.arange(T) // 3600) % 24
    counts = rng.poisson(PROFILE[hours] * scale)
    times = np.repeat(np.arange(T), counts)
    n = len(times)
    true = rng.normal(SKILL_MEAN, SKILL_SD, n)
    big = rng.random(n) < big_share
    sd = np.where(big, big_sd, err_sd)
    rating = true + rng.normal(0.0, 1.0, n) * sd
    return {"t": times, "true": true, "rating": rating, "big": big, "hour": (START_HOUR + times // 3600) % 24}


def simulate(P, w0=150.0, slope=0.0, wmax=None, batch=0, cond="max"):
    """w0：初めの幅、slope：1秒あたりに広げる点、wmax：幅の上限、batch>0：その秒数ごとにまとめて組む。
    cond：待っている2人の幅のうち広い方（max）か狭い方（min）に入れば組む。返り値：組んだ時刻（組めなければ -1）と組の一覧"""
    at, r = P["t"], P["rating"]
    n = len(at)
    wmax = w0 if wmax is None else wmax
    END = MEASURE_SEC + TAIL_SEC
    match_t = np.full(n, -1, dtype=np.int64)
    pairs = []
    q = []  # 待っている人の番号（来た順）
    i = 0

    def width(k, t):
        return min(w0 + slope * (t - at[k]), wmax)

    def allowed(D, wa, wb):
        return D <= (max(wa, wb) if cond == "max" else min(wa, wb)) + 1e-9

    def ready_time(a_k, D):
        if D <= w0 + 1e-9:
            return a_k
        if slope <= 0 or D > wmax + 1e-9:
            return math.inf
        return a_k + math.ceil((D - w0) / slope - 1e-9)

    def next_pair_time():
        if slope <= 0 or len(q) < 2:
            return math.inf
        qa = np.array(q)
        rr = r[qa]; aa = at[qa].astype(float)
        D = np.abs(rr[:, None] - rr[None, :])
        need = np.where(D <= wmax + 1e-9, np.ceil(np.maximum(D - w0, 0) / slope - 1e-9), np.inf)
        ti = aa[:, None] + need; tj = aa[None, :] + need
        T2 = np.minimum(ti, tj) if cond == "max" else np.maximum(ti, tj)
        np.fill_diagonal(T2, np.inf)
        return float(T2.min())

    def match_queue(t):
        # 待っている人どうし：待ちの長い人から、組める中でいちばん点数の近い人と組む
        changed = True
        while changed and len(q) >= 2:
            changed = False
            for idx, k in enumerate(q):
                wk = width(k, t)
                best, bd = -1, math.inf
                for jdx, j in enumerate(q):
                    if j == k:
                        continue
                    D = abs(r[k] - r[j])
                    if D < bd and allowed(D, wk, width(j, t)):
                        best, bd = jdx, D
                if best >= 0:
                    j = q[best]
                    match_t[k] = t; match_t[j] = t; pairs.append((k, j, t))
                    for x in sorted((idx, best), reverse=True):
                        q.pop(x)
                    changed = True
                    break

    def batch_match(t):
        if len(q) < 2:
            return
        order = sorted(q, key=lambda k: r[k])
        alive = list(order)
        while len(alive) >= 2:
            rr = r[np.array(alive)]
            d = np.diff(rr)
            m = int(np.argmin(d))
            if d[m] > w0 + 1e-9:
                break
            k, j = alive[m], alive[m + 1]
            match_t[k] = t; match_t[j] = t; pairs.append((k, j, t))
            del alive[m:m + 2]
        left = set(alive)
        q[:] = [k for k in q if k in left]

    if batch > 0:
        t = 0
        while i < n or q:
            nxt_b = ((t // batch) + 1) * batch
            # 来る人を次のまとめる時刻まで列に入れる
            while i < n and at[i] < nxt_b:
                q.append(i); i += 1
            t = nxt_b
            if t >= END:
                break
            batch_match(t)
            if i >= n and not q:
                break
        return match_t, pairs

    nxt_pair = math.inf
    while True:
        na = at[i] if i < n else math.inf
        t = min(na, nxt_pair)
        if t == math.inf or t >= END:
            break
        t = int(t)
        while i < n and at[i] == t:
            k = i; i += 1
            best, bd = -1, math.inf
            for jdx, j in enumerate(q):
                D = abs(r[k] - r[j])
                if D < bd and allowed(D, w0, width(j, t)):
                    best, bd = jdx, D
            if best >= 0:
                j = q.pop(best)
                match_t[k] = t; match_t[j] = t; pairs.append((j, k, t))
            else:
                q.append(k)
        if slope > 0:
            match_queue(t)
            nxt_pair = next_pair_time()
            if nxt_pair <= t:
                nxt_pair = t + 1
    return match_t, pairs


def summarize(P, match_t, pairs, d_big=150.0):
    at, tr, r = P["t"], P["true"], P["rating"]
    meas = at < MEASURE_SEC
    ok = meas & (match_t >= 0)
    wait = (match_t - at)[ok].astype(float)
    pa = np.array([(k, j) for k, j, _ in pairs], dtype=np.int64).reshape(-1, 2)
    first = np.minimum(pa[:, 0], pa[:, 1])
    pm = at[first] < MEASURE_SEC
    pa = pa[pm]
    dtrue = np.abs(tr[pa[:, 0]] - tr[pa[:, 1]])
    drat = np.abs(r[pa[:, 0]] - r[pa[:, 1]])
    pstrong = 1.0 / (1.0 + 10 ** (-dtrue / 400.0))
    return {"players": int(meas.sum()), "unmatched": int((meas & (match_t < 0)).sum()),
            "mean_wait_sec": float(wait.mean()), "median_wait_sec": float(np.median(wait)),
            "wait_ge_60s_pct": float((wait >= 60).mean() * 100), "wait_ge_120s_pct": float((wait >= 120).mean() * 100),
            "matches": int(len(pa)), "mean_true_gap": float(dtrue.mean()), "mean_rating_gap": float(drat.mean()),
            "true_gap_gt150_pct": float((dtrue > d_big).mean() * 100), "stronger_win_pct": float(pstrong.mean() * 100)}


# ---------------- ここから A1505 の数え方 ----------------
SEED = 1505
SRC = "出典：架空の1対1の対戦ゲームの相手探しの場（作成者が置いた来る人の数・力・点数の誤差からの乱数、seed 1505）"
FIXED = (25, 50, 75, 100, 150, 200, 300, 450)
INTERVALS = (1, 2, 5, 10, 20, 30, 45, 60, 90, 120)
BWIDTH = 150.0
BUSY, QUIET = (19, 20, 21, 22), (2, 3, 4, 5, 6)


def r3(x):
    return round(float(x), 3)


def line_gap_at(sweep, wait, key="mean_true_gap"):
    """来た瞬間に組む決まりで幅を変えた線の上で、同じ平均の待ちになる所の力の差（測った幅どうしを直線でつなぐ）"""
    w = np.array([s["mean_wait_sec"] for s in sweep]); g = np.array([s[key] for s in sweep])
    o = np.argsort(w)
    return float(np.interp(wait, w[o], g[o])), bool(w.min() <= wait <= w.max())


def band_stats(P, match_t, pairs, hours):
    at = P["t"]; hr = P["hour"]
    sel = (at < MEASURE_SEC) & np.isin(hr, hours) & (match_t >= 0)
    wait = (match_t - at)[sel]
    pa = np.array([(k, j) for k, j, _ in pairs]).reshape(-1, 2)
    first = np.minimum(pa[:, 0], pa[:, 1])
    pm = (at[first] < MEASURE_SEC) & np.isin(hr[first], hours)
    gap = np.abs(P["true"][pa[pm, 0]] - P["true"][pa[pm, 1]])
    rg = np.abs(P["rating"][pa[pm, 0]] - P["rating"][pa[pm, 1]])
    return {"mean_wait_sec": r3(wait.mean()), "mean_true_gap": r3(gap.mean()), "mean_rating_gap": r3(rg.mean())}


def run_set(P, width, intervals=INTERVALS):
    sweep = []
    for w in FIXED:
        m, p = simulate(P, w0=float(w)); s = summarize(P, m, p); s["width"] = w; sweep.append(s)
    rows = []
    for T in intervals:
        m, p = simulate(P, w0=width, batch=T); s = summarize(P, m, p)
        lg, inside = line_gap_at(sweep, s["mean_wait_sec"])
        lr, _ = line_gap_at(sweep, s["mean_wait_sec"], "mean_rating_gap")
        rows.append({"interval_sec": T, "mean_wait_sec": r3(s["mean_wait_sec"]), "median_wait_sec": r3(s["median_wait_sec"]),
                     "wait_ge_60s_pct": r3(s["wait_ge_60s_pct"]), "mean_true_gap": r3(s["mean_true_gap"]),
                     "mean_rating_gap": r3(s["mean_rating_gap"]), "true_gap_gt150_pct": r3(s["true_gap_gt150_pct"]),
                     "line_true_gap_same_wait": r3(lg), "gain_true": r3(lg - s["mean_true_gap"]),
                     "line_rating_gap_same_wait": r3(lr), "gain_rating": r3(lr - s["mean_rating_gap"]),
                     "inside_line": inside, "unmatched": s["unmatched"]})
    return sweep, rows


def gain_end(rows, key="gain_true"):
    """得（同じ待ちの線より差が小さい分）が出たあと、0以下に戻る最初の間隔。得が一度も出なければ None"""
    pos = [r for r in rows if r[key] > 0]
    if not pos:
        return None
    neg = [r for r in rows if r[key] <= 0 and r["interval_sec"] > pos[0]["interval_sec"]]
    return neg[0]["interval_sec"] if neg else None


def main():
    t0 = time.time()
    P = make_players(np.random.default_rng(SEED))
    res = {"setup": {"players_in_24h": int((P["t"] < MEASURE_SEC).sum()), "mean_arrivals_per_sec": r3(PROFILE.mean()), "arrivals_per_sec_by_hour": [float(x) for x in PROFILE],
                     "skill_mean": SKILL_MEAN, "skill_sd": SKILL_SD, "rating_error_sd": 40.0, "batch_width": BWIDTH,
                     "intervals": list(INTERVALS), "fixed_widths": list(FIXED)}}
    sweep, rows = run_set(P, BWIDTH)
    res["instant_sweep"] = [{k: (r3(v) if isinstance(v, float) else v) for k, v in s.items()} for s in sweep]
    res["batch"] = rows
    best = max(rows, key=lambda r: r["gain_true"])
    i150 = [x for x in sweep if x["width"] == 150][0]
    for r in rows:
        r["wait_add_vs_instant150"] = r3(r["mean_wait_sec"] - i150["mean_wait_sec"])
        r["true_gap_cut_vs_instant150"] = r3(i150["mean_true_gap"] - r["mean_true_gap"])
        r["rating_gap_cut_vs_instant150"] = r3(i150["mean_rating_gap"] - r["mean_rating_gap"])
    r1, rL = rows[0], rows[-1]
    res["error_floor"] = {"formula_mean_true_gap_same_rating": r3(math.sqrt(2 / math.pi) * math.sqrt(2) * 40.0),
                          "rating_gap_cut_pct_1_to_120": r3((1 - rL["mean_rating_gap"] / r1["mean_rating_gap"]) * 100),
                          "true_gap_cut_pct_1_to_120": r3((1 - rL["mean_true_gap"] / r1["mean_true_gap"]) * 100)}
    res["batch_summary"] = {"any_gain_true": bool(any(r["gain_true"] > 0 for r in rows)),
                            "any_gain_rating": bool(any(r["gain_rating"] > 0 for r in rows)),
                            "gain_true_min": r3(min(r["gain_true"] for r in rows)), "gain_true_max": r3(max(r["gain_true"] for r in rows)),"gain_end_interval_true": gain_end(rows), "gain_end_interval_rating": gain_end(rows, "gain_rating"),
                            "best_interval_true": best["interval_sec"], "best_gain_true": best["gain_true"]}
    # 線で読んだ値を、その幅で実際に来た瞬間に組んで確かめる（レビューで追加）
    sw = sorted(sweep, key=lambda x: x["mean_wait_sec"])
    sw_w, sw_d = np.array([x["mean_wait_sec"] for x in sw]), np.array([x["width"] for x in sw], dtype=float)
    direct = []
    for r in rows:
        if r["interval_sec"] not in (1, 10, 30, 60) or not r["inside_line"]:
            continue
        wd = float(np.interp(r["mean_wait_sec"], sw_w, sw_d))
        m, p_ = simulate(P, w0=wd); sd_ = summarize(P, m, p_)
        direct.append({"interval_sec": r["interval_sec"], "instant_width_same_wait_on_line": r3(wd), "direct_wait_sec": r3(sd_["mean_wait_sec"]),
                       "direct_true_gap": r3(sd_["mean_true_gap"]), "line_true_gap_same_wait": r["line_true_gap_same_wait"],
                       "gain_true_line": r["gain_true"], "gain_true_direct": r3(sd_["mean_true_gap"] - r["mean_true_gap"])})
    res["direct_line_check"] = direct
    pd.DataFrame(res["instant_sweep"]).to_csv(RES / "instant_sweep.csv", index=False)
    pd.DataFrame(rows).to_csv(RES / "batch_intervals.csv", index=False)
    # 来た瞬間（±150）と10秒ごと（±150）の時間帯ごと
    bands = []
    for name, kw in (("来た瞬間に組む±150", dict(w0=BWIDTH)), ("10秒ごとにまとめる±150", dict(w0=BWIDTH, batch=10)),
                     ("60秒ごとにまとめる±150", dict(w0=BWIDTH, batch=60))):
        m, p = simulate(P, **kw)
        for bn, hrs in (("混む時間帯", BUSY), ("人の少ない時間帯", QUIET)):
            b = band_stats(P, m, p, hrs); b.update(rule=name, band=bn); bands.append(b)
        if name.startswith("10秒"):
            m10 = m
    res["by_band"] = bands
    pd.DataFrame(bands).to_csv(RES / "by_band.csv", index=False)
    # 誤差0（点数が本当の力どおり）での同じ比べ（確かめ）
    P0 = make_players(np.random.default_rng(SEED), err_sd=0.0)
    sw0, rows0 = run_set(P0, BWIDTH)
    res["no_error_check"] = {"rows": rows0, "any_gain_true": bool(any(r["gain_true"] > 0 for r in rows0)),
                             "gain_true_min": r3(min(r["gain_true"] for r in rows0)), "gain_true_max": r3(max(r["gain_true"] for r in rows0))}
    # 確かめ：来る人の数×まとめるときの幅の9通り
    grid = []
    for sc in (0.5, 1.0, 2.0):
        Pg = make_players(np.random.default_rng(SEED * 10 + int(sc * 10)), scale=sc)
        swg = None
        for bw in (100.0, 150.0, 300.0):
            if swg is None:
                swg, rg = run_set(Pg, bw)
            else:
                rg = []
                for T in INTERVALS:
                    m, p = simulate(Pg, w0=bw, batch=T); s = summarize(Pg, m, p)
                    lg, inside = line_gap_at(swg, s["mean_wait_sec"])
                    rg.append({"interval_sec": T, "mean_wait_sec": r3(s["mean_wait_sec"]), "mean_true_gap": r3(s["mean_true_gap"]),
                               "line_true_gap_same_wait": r3(lg), "gain_true": r3(lg - s["mean_true_gap"]), "inside_line": inside})
            for r in rg:
                grid.append({"arrival_scale": sc, "batch_width": bw, **{k: r[k] for k in ("interval_sec", "mean_wait_sec", "mean_true_gap", "line_true_gap_same_wait", "gain_true", "inside_line")}})
    g = pd.DataFrame(grid); g.to_csv(RES / "grid.csv", index=False)
    summ = []
    for (sc, bw), d in g.groupby(["arrival_scale", "batch_width"]):
        rr = d.to_dict("records")
        b = max(rr, key=lambda r: r["gain_true"])
        summ.append({"arrival_scale": sc, "batch_width": bw, "gain_end_interval": gain_end(rr), "best_interval": int(b["interval_sec"]),
                     "best_gain": r3(b["gain_true"]), "any_gain": bool((d.gain_true > 0).any())})
    res["grid_summary"] = summ
    pos = g[g.gain_true > 0]
    allneg_from = None
    for T in INTERVALS:
        if (g[g.interval_sec >= T].gain_true <= 0).all():
            allneg_from = T; break
    same = g[(g.arrival_scale == 1.0) & (g.batch_width == BWIDTH)].set_index("interval_sec").gain_true
    diffs = [abs(same[r["interval_sec"]] - r["gain_true"]) for r in rows]
    res["grid_cells"] = {"cells": int(len(g)), "positive_cells": int(len(pos)),
                         "positive_list": [{"arrival_scale": float(r.arrival_scale), "batch_width": float(r.batch_width), "interval_sec": int(r.interval_sec), "gain_true": r3(r.gain_true)} for r in pos.itertuples()],
                         "all_negative_from_interval": allneg_from, "outside_line_cells": int((~g.inside_line).sum()),
                         "base_vs_grid_same_setting_gain_absdiff_max": r3(max(diffs)),
                         "base_vs_grid_same_setting_gain_absdiff_max_upto10s": r3(max(d for d, r in zip(diffs, rows) if r["interval_sec"] <= 10))}
    pd.DataFrame(summ).to_csv(RES / "grid_summary.csv", index=False)
    # データ
    hd = pd.DataFrame({"player_id": np.arange(3000), "arrive_sec": P["t"][:3000], "hour": P["hour"][:3000],
                       "true_skill": np.round(P["true"][:3000], 1), "rating": np.round(P["rating"][:3000], 1),
                       "wait_batch10_sec": np.where(m10[:3000] >= 0, m10[:3000] - P["t"][:3000], -1)})
    hd.to_csv(DATA / "players_head.csv", index=False)
    (RES / "a1505_main.json").write_text(json.dumps(res, ensure_ascii=False, indent=1))
    figs(res)
    print("done", round(time.time() - t0, 1), "sec")


def figs(res):
    sweep, rows = res["instant_sweep"], res["batch"]
    # 図1：線と、まとめる間隔ごとの点
    fig, ax = plt.subplots(figsize=(7.6, 4.7))
    ax.plot([s["mean_wait_sec"] for s in sweep], [s["mean_true_gap"] for s in sweep], "-o", color=BLUE, label="来た瞬間に組む（幅を変える）")
    for s in sweep:
        ax.annotate(f"±{s['width']}", (s["mean_wait_sec"], s["mean_true_gap"]), textcoords="offset points", xytext={150: (-34, -4), 100: (-30, -12)}.get(s["width"], (4, -12) if s["width"] < 100 else (5, 4)), fontsize=8, color=BLUE)
    ax.plot([r["mean_wait_sec"] for r in rows], [r["mean_true_gap"] for r in rows], "-D", color=ORANGE, ms=6, label="ためてまとめて組む（±150、間隔を変える）")
    for r in rows:
        if r["interval_sec"] in (1, 10, 30, 60, 120):
            ax.annotate(f"{r['interval_sec']}秒", (r["mean_wait_sec"], r["mean_true_gap"]), textcoords="offset points", xytext=(0, 9), ha="center", fontsize=8, color=ORANGE)
    ax.set_xlim(0, None); ax.set_ylim(0, None)
    ax.set_xlabel("平均の待ち（秒）"); ax.set_ylabel("組んだ2人の本当の力の差の平均（点）")
    ax.set_title("どの間隔でも、同じ平均の待ちなら来た瞬間に幅を狭めて組むほうが差が小さかった", fontsize=11)
    ax.legend(frameon=False, fontsize=8.5)
    save(fig, "a1505_line_vs_batch.png", SRC)
    # 図2：間隔ごとの点数の差と本当の差
    fig, ax = plt.subplots(figsize=(7.6, 4.4))
    x = np.arange(len(rows)); wd = 0.38
    gr = [r["mean_rating_gap"] for r in rows]; gt = [r["mean_true_gap"] for r in rows]
    ax.bar(x - wd / 2, gr, wd, color=LIGHT, label="力の点数の差の平均")
    ax.bar(x + wd / 2, gt, wd, color=BLUE, label="本当の力の差の平均")
    fl = res["error_floor"]["formula_mean_true_gap_same_rating"]
    ax.axhline(fl, color=ORANGE, lw=1.4, ls="--", label=f"点数がぴったり同じでも残る差（式、{fl:.1f}点）")
    ax.set_xticks(x); ax.set_xticklabels([f"{r['interval_sec']}秒" for r in rows])
    ax.set_ylim(0, None); ax.set_xlabel("ためる間隔（幅±150）"); ax.set_ylabel("組んだ2人の差の平均（点）")
    ax.set_title("間隔を延ばすと点数の差は大きく縮むが、本当の力の差は誤差の分で下げ止まる", fontsize=11)
    ax.legend(frameon=False, fontsize=8.5)
    save(fig, "a1505_gap_by_interval.png", SRC)
    # 図3：時間帯ごと
    df = pd.DataFrame(res["by_band"])
    rules = ["来た瞬間に組む±150", "10秒ごとにまとめる±150", "60秒ごとにまとめる±150"]
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.3))
    for ax, col, lab in ((axes[0], "mean_wait_sec", "平均の待ち（秒）"), (axes[1], "mean_true_gap", "本当の力の差の平均（点）")):
        x = np.arange(len(rules))
        for k, (bn, c) in enumerate((("混む時間帯", BLUE), ("人の少ない時間帯", ORANGE))):
            v = [float(df[(df.rule == r) & (df.band == bn)][col].iloc[0]) for r in rules]
            ax.bar(x + (k - 0.5) * 0.38, v, 0.38, color=c, label=bn)
            for xi, vi in zip(x, v):
                ax.text(xi + (k - 0.5) * 0.38, vi, f"{vi:.1f}", ha="center", va="bottom", fontsize=8)
        ax.set_xticks(x); ax.set_xticklabels(["来た瞬間", "10秒ごと", "60秒ごと"]); ax.set_ylim(0, None); ax.set_ylabel(lab)
    axes[0].legend(frameon=False, fontsize=9)
    fig.suptitle("幅±150：まとめて差が縮むのは主に混む時間帯で、人の少ない時間帯は縮み方が小さい", fontsize=12)
    save(fig, "a1505_by_band.png", SRC)


if __name__ == "__main__":
    main()
