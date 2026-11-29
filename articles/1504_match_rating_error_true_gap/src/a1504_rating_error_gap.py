"""A1504 力の点数の見込みに誤差があると、点数がほぼ同じ相手と組んでも本当の力の差はどれだけ開き、誤差の大きい人がまざる割合でどう変わるか"""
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


# ---------------- ここから A1504 の数え方 ----------------
SEED = 1504
SRC = "出典：架空の1対1の対戦ゲームの相手探しの場（作成者が置いた来る人の数・力・点数の誤差からの乱数、seed 1504）"
SMALL, BIG, WIDTH = 40.0, 150.0, 50.0
SHARES = (0.0, 0.10, 0.25, 0.50)
NEAR = 10.0  # 点数の差がこれ以下の組を「ほぼ同じ点数」とする
SQ = math.sqrt(2 / math.pi)  # 左右対称の山の形の乱数の、絶対値の平均÷標準偏差


def r3(x):
    return round(float(x), 3)


def pair_table(P, pairs):
    at = P["t"]
    pa = np.array([(k, j) for k, j, _ in pairs]).reshape(-1, 2)
    first = np.minimum(pa[:, 0], pa[:, 1])
    pa = pa[at[first] < MEASURE_SEC]
    a, b = pa[:, 0], pa[:, 1]
    return pd.DataFrame({"a": a, "b": b, "ra": P["rating"][a], "rb": P["rating"][b], "ta": P["true"][a], "tb": P["true"][b],
                         "biga": P["big"][a], "bigb": P["big"][b]})


def ptype(df):
    nb = df.biga.astype(int) + df.bigb.astype(int)
    return nb.map({0: "小×小", 1: "小×大", 2: "大×大"})


def p_win(d):
    return 1.0 / (1.0 + 10 ** (-d / 400.0))


def main():
    t0 = time.time()
    res = {"setup": {"skill_mean": SKILL_MEAN, "skill_sd": SKILL_SD, "small_error_sd": SMALL, "big_error_sd": BIG,
                     "width": WIDTH, "near_rating_gap": NEAR, "mean_arrivals_per_sec": r3(PROFILE.mean()), "arrivals_per_sec_by_hour": [float(x) for x in PROFILE]}}
    rows, near_rows, tabs = [], [], {}
    for sh in SHARES:
        P = make_players(np.random.default_rng(SEED), err_sd=SMALL, big_share=sh, big_sd=BIG)
        m, p = simulate(P, w0=WIDTH)
        s = summarize(P, m, p)
        df = pair_table(P, p); df["type"] = ptype(df); df["gap"] = (df.ta - df.tb).abs(); df["rgap"] = (df.ra - df.rb).abs()
        tabs[sh] = (P, m, df)
        anybig = (df.type != "小×小").mean() * 100
        rows.append({"big_share_pct": sh * 100, "players": s["players"], "unmatched": s["unmatched"], "mean_wait_sec": r3(s["mean_wait_sec"]),
                     "mean_rating_gap": r3(s["mean_rating_gap"]), "mean_true_gap": r3(s["mean_true_gap"]),
                     "true_gap_gt150_pct": r3(s["true_gap_gt150_pct"]), "stronger_win_pct": r3(s["stronger_win_pct"]),
                     "pairs_with_big_pct": r3(anybig), "pairs_with_big_expect_pct": r3((1 - (1 - sh) ** 2) * 100)})
        nr = df[df.rgap <= NEAR]
        for ty in ("小×小", "小×大", "大×大"):
            d = nr[nr.type == ty]
            if len(d) < 30:
                continue
            near_rows.append({"big_share_pct": sh * 100, "type": ty, "pairs": int(len(d)), "mean_rating_gap": r3(d.rgap.mean()),
                              "mean_true_gap": r3(d.gap.mean()), "true_gap_gt150_pct": r3((d.gap > 150).mean() * 100)})
    main_df = pd.DataFrame(rows); main_df.to_csv(RES / "by_share.csv", index=False)
    near_df = pd.DataFrame(near_rows); near_df.to_csv(RES / "near_same_rating.csv", index=False)
    res["by_share"] = rows
    base0 = rows[0]["mean_true_gap"]
    res["gap_ratio_vs_share0"] = {f"{int(r['big_share_pct'])}pct": r3(r["mean_true_gap"] / base0) for r in rows}
    # 式：点数がぴったり同じ2人の本当の差（絶対値の平均）
    def naive(sa, sb):
        return r3(SQ * math.sqrt(sa ** 2 + sb ** 2))
    def same_type(s):
        post = s ** 2 * SKILL_SD ** 2 / (SKILL_SD ** 2 + s ** 2)
        return r3(SQ * math.sqrt(2 * post))
    res["formula_exact_same_rating"] = {"小×小_誤差だけ": naive(SMALL, SMALL), "小×大_誤差だけ": naive(SMALL, BIG), "大×大_誤差だけ": naive(BIG, BIG),
                                        "小×小_力の分布も入れる": same_type(SMALL), "大×大_力の分布も入れる": same_type(BIG)}
    res["near_same_rating"] = near_rows
    # 小×大の組：点数の高さごとに、誤差の小さい人が勝つ見込み（25%の置き方）
    P, m, df = tabs[0.25]
    mix = df[df.type == "小×大"].copy()
    small_true = np.where(mix.biga, mix.tb, mix.ta); big_true = np.where(mix.biga, mix.ta, mix.tb)
    mix["small_win"] = p_win(small_true - big_true) * 100
    mix["rmean"] = (mix.ra + mix.rb) / 2
    edges = [-1e9, 1200, 1350, 1450, 1550, 1650, 1800, 1e9]
    labs = ["1200未満", "1200〜1350", "1350〜1450", "1450〜1550", "1550〜1650", "1650〜1800", "1800以上"]
    mix["band"] = pd.cut(mix.rmean, edges, labels=labs, right=False)
    byr = mix.groupby("band", observed=False).agg(pairs=("small_win", "size"), small_win_pct=("small_win", "mean")).reset_index()
    byr["small_win_pct"] = byr.small_win_pct.round(3)
    byr.to_csv(RES / "mixed_by_rating.csv", index=False)
    res["mixed_pairs_25pct"] = {"pairs": int(len(mix)), "small_win_pct_all": r3(mix.small_win.mean()),
                                "by_rating": [{"band": str(r.band), "pairs": int(r.pairs), "small_win_pct": r3(r.small_win_pct)} for r in byr.itertuples()]}
    # 大きい誤差の人の点数は端に出やすい（25%の置き方、点数1800以上の人の中の割合）
    hi = P["rating"] >= 1800; lo = P["rating"] < 1200
    res["big_share_in_extreme_25pct"] = {"all_pct": r3(P["big"].mean() * 100), "rating_ge1800_pct": r3(P["big"][hi].mean() * 100),
                                         "rating_lt1200_pct": r3(P["big"][lo].mean() * 100)}
    # 確かめ：大きい誤差×まざる割合×幅
    grid = []
    for w in (25.0, 50.0, 150.0):
        P0 = make_players(np.random.default_rng(SEED + 1), err_sd=SMALL)
        m0, p0 = simulate(P0, w0=w); s0 = summarize(P0, m0, p0)
        for bsd in (100.0, 150.0, 250.0):
            for sh in (0.10, 0.25, 0.50):
                Pg = make_players(np.random.default_rng(SEED + 1), err_sd=SMALL, big_share=sh, big_sd=bsd)
                mg, pg = simulate(Pg, w0=w); sg = summarize(Pg, mg, pg)
                grid.append({"width": w, "big_error_sd": bsd, "big_share_pct": sh * 100, "mean_true_gap": r3(sg["mean_true_gap"]),
                             "mean_true_gap_share0": r3(s0["mean_true_gap"]), "increase": r3(sg["mean_true_gap"] - s0["mean_true_gap"]),
                             "ratio": r3(sg["mean_true_gap"] / s0["mean_true_gap"]), "true_gap_gt150_pct": r3(sg["true_gap_gt150_pct"]),
                             "true_gap_gt150_pct_share0": r3(s0["true_gap_gt150_pct"]), "mean_rating_gap": r3(sg["mean_rating_gap"])})
    g = pd.DataFrame(grid); g.to_csv(RES / "grid.csv", index=False)
    res["grid_summary"] = {"n": len(g), "increase_min": r3(g.increase.min()), "increase_max": r3(g.increase.max()),
                           "ratio_min": r3(g.ratio.min()), "ratio_max": r3(g.ratio.max()),
                           "ratio_by_width": {f"{int(w)}": [r3(g[g.width == w].ratio.min()), r3(g[g.width == w].ratio.max())] for w in (25.0, 50.0, 150.0)}}
    # データ（25%の置き方の最初の3,000人）
    hd = pd.DataFrame({"player_id": np.arange(3000), "arrive_sec": P["t"][:3000], "true_skill": np.round(P["true"][:3000], 1),
                       "rating": np.round(P["rating"][:3000], 1), "big_error": P["big"][:3000].astype(int),
                       "wait_sec": np.where(m[:3000] >= 0, m[:3000] - P["t"][:3000], -1)})
    hd.to_csv(DATA / "players_head_share25.csv", index=False)
    (RES / "a1504_main.json").write_text(json.dumps(res, ensure_ascii=False, indent=1))
    figs(res, main_df, near_df, byr)
    print("done", round(time.time() - t0, 1), "sec")


def figs(res, main_df, near_df, byr):
    # 図1：まざる割合ごとの、点数の差と本当の差
    fig, ax = plt.subplots(figsize=(7.4, 4.4))
    x = np.arange(len(main_df)); wd = 0.38
    ax.bar(x - wd / 2, main_df.mean_rating_gap, wd, color=LIGHT, label="力の点数の差の平均")
    ax.bar(x + wd / 2, main_df.mean_true_gap, wd, color=BLUE, label="本当の力の差の平均")
    for xi, a, b in zip(x, main_df.mean_rating_gap, main_df.mean_true_gap):
        ax.text(xi - wd / 2, a, f"{a:.1f}", ha="center", va="bottom", fontsize=8.5)
        ax.text(xi + wd / 2, b, f"{b:.1f}", ha="center", va="bottom", fontsize=8.5)
    ax.set_xticks(x); ax.set_xticklabels([f"{v:g}%" for v in main_df.big_share_pct])
    ax.set_xlabel("点数の誤差の大きい人（誤差150点）がまざる割合"); ax.set_ylabel("組んだ2人の差の平均（点）")
    ax.set_ylim(0, None); ax.legend(frameon=False, fontsize=9)
    ax.set_title("点数の差は同じでも、本当の力の差はまざる割合とともに開いた")
    save(fig, "a1504_by_share.png", SRC)
    # 図2：ほぼ同じ点数の組の本当の差（組の種類ごと）と式
    fig, ax = plt.subplots(figsize=(7.4, 4.4))
    d = near_df[near_df.big_share_pct == 25.0]
    f = res["formula_exact_same_rating"]
    x = np.arange(len(d))
    ax.bar(x, d.mean_true_gap, 0.55, color=BLUE, label="乱数で組んだ結果（点数の差10点以下の組）")
    fx = {"小×小": (f["小×小_誤差だけ"], f["小×小_力の分布も入れる"]), "小×大": (f["小×大_誤差だけ"], None), "大×大": (f["大×大_誤差だけ"], f["大×大_力の分布も入れる"])}
    for xi, (ty, v) in enumerate(zip(d.type, d.mean_true_gap)):
        a, b = fx[ty]
        ax.text(xi + 0.31, v, f"{v:.1f}", ha="left", va="center", fontsize=9, color=BLUE)
        ax.plot([xi - 0.3, xi + 0.3], [a, a], color=ORANGE, lw=2, label="式：誤差だけ" if xi == 0 else None)
        if b is not None:
            ax.plot([xi - 0.3, xi + 0.3], [b, b], color=GREEN, lw=2, ls="--", label="式：力の分布も入れる" if xi == 0 else None)
    ax.set_xticks(x); ax.set_xticklabels([f"{t}の組" for t in d.type])
    ax.set_ylabel("本当の力の差の平均（点）"); ax.set_ylim(0, None)
    ax.set_title("点数がほぼ同じでも、誤差の大きい人を含む組は本当の差が大きい（まざる割合25%）", fontsize=11.5)
    ax.legend(frameon=False, fontsize=8.5, loc="upper left")
    save(fig, "a1504_near_same.png", SRC)
    # 図3：小×大の組で、誤差の小さい人が勝つ見込み
    fig, ax = plt.subplots(figsize=(7.6, 4.4))
    x = np.arange(len(byr))
    ax.bar(x, byr.small_win_pct, 0.6, color=[ORANGE if v > 50 else BLUE for v in byr.small_win_pct])
    for xi, v, n in zip(x, byr.small_win_pct, byr.pairs):
        ax.text(xi, v, f"{v:.1f}%\n({n}組)", ha="center", va="bottom", fontsize=8)
    ax.axhline(50, color=GRAY, lw=1, ls="--")
    ax.set_xticks(x); ax.set_xticklabels(byr.band, fontsize=8.5)
    ax.set_ylim(0, 100); ax.set_xlabel("組んだ2人の力の点数の平均"); ax.set_ylabel("誤差の小さい人が勝つ見込み（%）")
    ax.set_title("誤差の小さい人と大きい人の組（まざる割合25%）：点数の端ほど勝つ見込みが5割から離れる", fontsize=11, pad=12)
    save(fig, "a1504_mixed_by_rating.png", SRC)


if __name__ == "__main__":
    main()
