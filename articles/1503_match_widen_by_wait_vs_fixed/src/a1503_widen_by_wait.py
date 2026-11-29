"""A1503 待った時間が長い人ほど力の幅を広げる決まりは、初めから幅を広げておく決まりと比べて、平均の待ちと力の差がどれだけ違うか"""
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


# ---------------- ここから A1503 の数え方 ----------------
SEED = 1503
SRC = "出典：架空の1対1の対戦ゲームの相手探しの場（作成者が置いた来る人の数・力・点数の誤差からの乱数、seed 1503）"
FIXED = (25, 50, 75, 100, 150, 200, 300, 450)
WIDEN = dict(w0=50.0, slope=5.0, wmax=300.0)
BUSY, QUIET = (19, 20, 21, 22), (2, 3, 4, 5, 6)


def r3(x):
    return round(float(x), 3)


def band_stats(P, match_t, pairs, hours):
    at = P["t"]; hr = P["hour"]
    sel = (at < MEASURE_SEC) & np.isin(hr, hours) & (match_t >= 0)
    wait = (match_t - at)[sel]
    pa = np.array([(k, j) for k, j, _ in pairs]).reshape(-1, 2)
    first = np.minimum(pa[:, 0], pa[:, 1])
    pm = (at[first] < MEASURE_SEC) & np.isin(hr[first], hours)
    gap = np.abs(P["true"][pa[pm, 0]] - P["true"][pa[pm, 1]])
    return {"players": int(sel.sum()), "mean_wait_sec": r3(wait.mean()), "wait_ge_60s_pct": r3((wait >= 60).mean() * 100),
            "mean_true_gap": r3(gap.mean()), "true_gap_gt150_pct": r3((gap > 150).mean() * 100)}


def rounded(s):
    return {k: (r3(v) if isinstance(v, float) else v) for k, v in s.items()}


def equal_wait_fixed(sweep, wait):
    """固定の幅を動かした線の上で、平均の待ちが同じになる所の幅と力の差（線の上でのつなぎ）"""
    w = np.array([s["mean_wait_sec"] for s in sweep]); g = np.array([s["mean_true_gap"] for s in sweep])
    wd = np.array([s["width"] for s in sweep], float)
    o = np.argsort(w)
    inside = bool(w.min() <= wait <= w.max())
    return r3(np.interp(wait, w[o], wd[o])), r3(np.interp(wait, w[o], g[o])), inside


def equal_gap_fixed(sweep, gap):
    w = np.array([s["mean_wait_sec"] for s in sweep]); g = np.array([s["mean_true_gap"] for s in sweep])
    wd = np.array([s["width"] for s in sweep], float)
    o = np.argsort(g)
    return r3(np.interp(gap, g[o], wd[o])), r3(np.interp(gap, g[o], w[o]))


def main():
    t0 = time.time()
    rng = np.random.default_rng(SEED)
    P = make_players(rng)
    res = {"setup": {"players_in_24h": int((P["t"] < MEASURE_SEC).sum()), "mean_arrivals_per_sec": r3(PROFILE.mean()), "arrivals_per_sec_by_hour": [float(x) for x in PROFILE],
                     "skill_mean": SKILL_MEAN, "skill_sd": SKILL_SD, "rating_error_sd": 40.0, "widen": WIDEN,
                     "busy_hours": list(BUSY), "quiet_hours": list(QUIET)}}
    # 固定の幅
    sweep, runs = [], {}
    for w in FIXED:
        m, p = simulate(P, w0=float(w))
        s = rounded(summarize(P, m, p)); s["width"] = w; sweep.append(s); runs[f"fixed{w}"] = (m, p)
    res["fixed_sweep"] = sweep
    pd.DataFrame(sweep).to_csv(RES / "fixed_sweep.csv", index=False)
    # 待ちで広げる決まり（広い方の幅に入れば組む）と、狭い方の幅に入れば組む決まり
    mW, pW = simulate(P, **WIDEN, cond="max"); runs["widen"] = (mW, pW)
    mN, pN = simulate(P, **WIDEN, cond="min"); runs["widen_min"] = (mN, pN)
    sW, sN = rounded(summarize(P, mW, pW)), rounded(summarize(P, mN, pN))
    ew_w, ew_g, ew_in = equal_wait_fixed(sweep, sW["mean_wait_sec"])
    eg_w, eg_wait = equal_gap_fixed(sweep, sW["mean_true_gap"])
    res["widen"] = sW; res["widen_min_rule"] = sN
    res["widen_vs_fixed"] = {"fixed_width_same_wait": ew_w, "fixed_gap_same_wait": ew_g, "inside_sweep": ew_in,
                             "gap_diff_widen_minus_fixed": r3(sW["mean_true_gap"] - ew_g),
                             "fixed_width_same_gap": eg_w, "fixed_wait_same_gap": eg_wait,
                             "wait_diff_widen_minus_fixed": r3(sW["mean_wait_sec"] - eg_wait)}
    # 線で読んだ幅を、実際にその固定の幅で流して確かめる（レビューで追加）
    mE, pE = simulate(P, w0=float(ew_w)); sE = rounded(summarize(P, mE, pE))
    mG, pG = simulate(P, w0=float(eg_w)); sG = rounded(summarize(P, mG, pG))
    res["widen_vs_fixed_direct"] = {"fixed_width_same_wait": ew_w, "direct_wait": sE["mean_wait_sec"], "direct_gap": sE["mean_true_gap"],
                                    "gap_diff_widen_minus_direct": r3(sW["mean_true_gap"] - sE["mean_true_gap"]),
                                    "fixed_width_same_gap": eg_w, "direct_wait_at_same_gap_width": sG["mean_wait_sec"], "direct_gap_at_same_gap_width": sG["mean_true_gap"],
                                    "wait_diff_widen_minus_direct": r3(sW["mean_wait_sec"] - sG["mean_wait_sec"])}
    # 時間帯ごと
    bands = []
    for name, key in (("固定±50", "fixed50"), ("固定±150", "fixed150"), ("固定±300", "fixed300"), ("待ちで広げる", "widen")):
        m, p = runs[key]
        for bn, hrs in (("混む時間帯", BUSY), ("人の少ない時間帯", QUIET)):
            b = band_stats(P, m, p, hrs); b.update(rule=name, band=bn); bands.append(b)
    res["by_band"] = bands
    def bget(rule, band, col):
        return [b[col] for b in bands if b["rule"] == rule and b["band"] == band][0]
    res["band_ratio_quiet_over_busy_gap"] = {r: r3(bget(r, "人の少ない時間帯", "mean_true_gap") / bget(r, "混む時間帯", "mean_true_gap"))
                                             for r in ("固定±50", "固定±150", "固定±300", "待ちで広げる")}
    nw_w, nw_g, nw_in = equal_wait_fixed(sweep, sN["mean_wait_sec"])
    res["widen_min_vs_fixed"] = {"fixed_width_same_wait": nw_w, "fixed_gap_same_wait": nw_g, "inside_sweep": nw_in,
                                 "gap_diff_min_rule_minus_fixed": r3(sN["mean_true_gap"] - nw_g),
                                 "wait_diff_min_minus_max": r3(sN["mean_wait_sec"] - sW["mean_wait_sec"]),
                                 "gap_diff_min_minus_max": r3(sN["mean_true_gap"] - sW["mean_true_gap"])}
    pd.DataFrame(bands).to_csv(RES / "by_band.csv", index=False)
    # 待ちで広げる決まりで、待った長さごとの力の差（組んだ2人のうち長く待った方の待ち）
    at = P["t"]
    pa = np.array([(k, j, t) for k, j, t in pW])
    first = np.minimum(pa[:, 0], pa[:, 1])
    keep = at[first] < MEASURE_SEC
    pa = pa[keep]
    longw = pa[:, 2] - np.minimum(at[pa[:, 0]], at[pa[:, 1]])
    gap = np.abs(P["true"][pa[:, 0]] - P["true"][pa[:, 1]])
    cuts = [(0, 10, "10秒未満"), (10, 30, "10〜30秒"), (30, 50, "30〜50秒"), (50, 10 ** 9, "50秒以上")]
    bylen = []
    for lo, hi, lab in cuts:
        s = (longw >= lo) & (longw < hi)
        bylen.append({"longer_wait": lab, "pairs_pct": r3(s.mean() * 100), "mean_true_gap": r3(gap[s].mean()),
                      "true_gap_gt150_pct": r3((gap[s] > 150).mean() * 100)})
    res["widen_gap_by_wait"] = bylen
    # 確かめ：広げる速さ×上限×来る人の数の27通り
    grid = []
    for sc in (0.5, 1.0, 2.0):
        Pg = make_players(np.random.default_rng(SEED * 10 + int(sc * 10)), scale=sc)
        sw = []
        for w in FIXED:
            m, p = simulate(Pg, w0=float(w)); s = summarize(Pg, m, p); s["width"] = w; sw.append(s)
        for sl in (2.0, 5.0, 10.0):
            for cap in (150.0, 300.0, 600.0):
                m, p = simulate(Pg, w0=50.0, slope=sl, wmax=cap)
                s = summarize(Pg, m, p)
                fw, fg, inside = equal_wait_fixed(sw, s["mean_wait_sec"])
                grid.append({"arrival_scale": sc, "slope_per_sec": sl, "cap": cap, "mean_wait_sec": r3(s["mean_wait_sec"]),
                             "mean_true_gap": r3(s["mean_true_gap"]), "fixed_width_same_wait": fw, "fixed_gap_same_wait": fg,
                             "inside_sweep": inside, "gap_diff": r3(s["mean_true_gap"] - fg),
                             "wait_ge_60s_pct": r3(s["wait_ge_60s_pct"]), "unmatched": s["unmatched"]})
    g = pd.DataFrame(grid); g.to_csv(RES / "grid.csv", index=False)
    res["grid_summary"] = {"n": len(g), "widen_smaller_gap_n": int((g.gap_diff < 0).sum()),
                           "gap_diff_min": r3(g.gap_diff.min()), "gap_diff_max": r3(g.gap_diff.max()),
                           "outside_sweep_n": int((~g.inside_sweep).sum())}
    # データ
    hd = pd.DataFrame({"player_id": np.arange(3000), "arrive_sec": P["t"][:3000], "hour": P["hour"][:3000],
                       "true_skill": np.round(P["true"][:3000], 1), "rating": np.round(P["rating"][:3000], 1),
                       "wait_widen_sec": np.where(mW[:3000] >= 0, mW[:3000] - P["t"][:3000], -1),
                       "wait_fixed150_sec": np.where(runs["fixed150"][0][:3000] >= 0, runs["fixed150"][0][:3000] - P["t"][:3000], -1)})
    hd.to_csv(DATA / "players_head.csv", index=False)
    figs(res, sweep, sW, bands, g)
    (RES / "a1503_main.json").write_text(json.dumps(res, ensure_ascii=False, indent=1))
    print("done", round(time.time() - t0, 1), "sec")


def figs(res, sweep, sW, bands, g):
    # 図1：固定の幅の線と、待ちで広げる決まりの点
    fig, ax = plt.subplots(figsize=(7.4, 4.6))
    xs = [s["mean_wait_sec"] for s in sweep]; ys = [s["mean_true_gap"] for s in sweep]
    ax.plot(xs, ys, "-o", color=BLUE, label="初めから同じ幅（固定）")
    for s in sweep:
        ax.annotate(f"±{s['width']}", (s["mean_wait_sec"], s["mean_true_gap"]), textcoords="offset points", xytext=(6, 4), fontsize=8.5, color=BLUE)
    ax.plot([sW["mean_wait_sec"]], [sW["mean_true_gap"]], "D", color=ORANGE, ms=9, label="±50から1秒に5点ずつ広げる（上限±300）")
    sN = res["widen_min_rule"]
    ax.plot([sN["mean_wait_sec"]], [sN["mean_true_gap"]], "s", color=GREEN, ms=8, label="同じ広げ方で、2人の幅の狭い方に入れば組む")
    ax.set_xlim(0, None); ax.set_ylim(0, None)
    ax.set_xlabel("平均の待ち（秒）"); ax.set_ylabel("組んだ2人の本当の力の差の平均（点）")
    ax.set_title("同じ平均の待ちで比べると、待ちで広げる決まりのほうが差が小さかった")
    ax.legend(fontsize=8.5, frameon=False)
    save(fig, "a1503_frontier.png", SRC)
    # 図2：時間帯ごと
    df = pd.DataFrame(bands)
    rules = ["固定±50", "固定±150", "固定±300", "待ちで広げる"]
    fig, axes = plt.subplots(1, 2, figsize=(9.6, 4.2))
    for ax, col, lab in ((axes[0], "mean_wait_sec", "平均の待ち（秒）"), (axes[1], "mean_true_gap", "本当の力の差の平均（点）")):
        x = np.arange(len(rules))
        for k, (bn, c) in enumerate((("混む時間帯", BLUE), ("人の少ない時間帯", ORANGE))):
            v = [float(df[(df.rule == r) & (df.band == bn)][col].iloc[0]) for r in rules]
            ax.bar(x + (k - 0.5) * 0.38, v, 0.38, color=c, label=bn)
            for xi, vi in zip(x, v):
                ax.text(xi + (k - 0.5) * 0.38, vi, f"{vi:.1f}", ha="center", va="bottom", fontsize=7.5)
        ax.set_xticks(x); ax.set_xticklabels(rules, fontsize=9); ax.set_ylim(0, None); ax.set_ylabel(lab)
    axes[0].legend(fontsize=8.5, frameon=False)
    fig.suptitle("待ちで広げる決まりは、混む時間帯は狭い幅に、人の少ない時間帯は広い幅に近い", fontsize=12)
    save(fig, "a1503_by_band.png", SRC)
    # 図3：27通りの差（来る人の数ごとに3つに分ける）
    fig, axes = plt.subplots(1, 3, figsize=(10.5, 4.2), sharey=True)
    for ax, sc in zip(axes, (0.5, 1.0, 2.0)):
        d = g[g.arrival_scale == sc]
        lab = [f"{r.slope_per_sec:g}点/±{r.cap:g}" for r in d.itertuples()]
        ax.bar(np.arange(len(d)), d.gap_diff, color=[ORANGE if v < 0 else GRAY for v in d.gap_diff])
        ax.axhline(0, color=INK, lw=0.8)
        ax.set_xticks(np.arange(len(d))); ax.set_xticklabels(lab, rotation=60, ha="right", fontsize=8)
        ax.set_title(f"来る人の数：基本の{sc:g}倍", fontsize=10.5)
    axes[0].set_ylabel("待ちで広げる − 同じ待ちの固定の幅（点）", fontsize=10)
    axes[1].set_xlabel("1秒に広げる点／幅の上限")
    fig.suptitle("力の差の平均の違い：27通りすべてで待ちで広げる決まりのほうが小さかった（下向き）", fontsize=12, y=1.03)
    save(fig, "a1503_grid.png", SRC, y=-0.13)

if __name__ == "__main__":
    main()
