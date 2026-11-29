"""1434 2つの商品の詰め合わせを売り始めると、ばらで一緒に買われる組の強さはどれだけ弱く見えるのか？（架空のデータ）

作成者が置いた架空のスーパーの買い物のかご。1週2,000かご×52週。27週目から「パスタとソースの詰め合わせ」を売り始める。
注目の2品（パスタ＝A、パスタソース＝B）は、かごごとに客の欲しいものを先に決める：
  両方欲しい p2（基本0.03）、Aだけ pA（0.05）、Bだけ pB（0.04）、どちらも要らない（残り）。欲しいものは1年を通して変えない。
27週目から、両方欲しい客は確率 m（基本0.5）で、ばらの2品の代わりに詰め合わせを買う。
片方だけ欲しい客も確率 r（基本0.05）で、ばらの代わりに詰め合わせを買う。
数え方：①ばらのAとBだけで数える（詰め合わせは別の品） ②詰め合わせをAとB1つずつに開いて数える。
ほかの品（100品、売れやすさは 1÷k に比例、1かご 1＋平均3の数の乱数 回選ぶ、結びついた組12組。数えた持ち上げの度合いは results/other_pairs_boost.csv）は、組の順位を見るためだけに使う。
基本は200回作り直す。確かめ：m（0.2・0.4・0.6・0.8）×r（0・0.05・0.1）×p2（0.015・0.03・0.06）の36通り各20回。seed 1434
"""
import json
import time
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from common import RES, DATA, save, BLUE, ORANGE, GRAY, INK, LIGHT, GREEN

SEED = 1434
SRC = "架空のスーパーの買い物のかご（作成者が置いた客の欲しいもの・詰め合わせへの移り方からの乱数、seed 1434）"
NW, W, LAUNCH = 2000, 52, 26  # 1週のかご・週の数・売り始める週（0から数えて26＝27週目）
P2, PA, PB = 0.03, 0.05, 0.04
M, R = 0.5, 0.05
REPS, REPS_RANK, REPS_GRID = 200, 20, 20
KBG = 100
# ほかの品の結びついた組12組（前→後）。足す確率は、ねらいの値 BG_LIFT と後の品の売れやすさから決める（数えた値はねらいより小さく出る）
BG_PAIRS = [(2, 31), (3, 34), (5, 37), (6, 41), (8, 44), (9, 47), (11, 52), (13, 57), (14, 63), (16, 70), (19, 78), (21, 86)]
BG_LIFT = np.linspace(2.5, 8.0, len(BG_PAIRS))


def r_(x, d=4):
    return round(float(x), d) + 0.0


def focus(rng, p2=P2, pa=PA, pb=PB, m=M, r=R, nw=NW):
    """週・ばらA・ばらB・詰め合わせの印（かごごと）"""
    N = nw * W
    week = np.repeat(np.arange(W), nw)
    u = rng.random(N)
    both = u < p2
    onlya = (u >= p2) & (u < p2 + pa)
    onlyb = (u >= p2 + pa) & (u < p2 + pa + pb)
    after = week >= LAUNCH
    v = rng.random(N)
    to_bundle = after & ((both & (v < m)) | ((onlya | onlyb) & (v < r)))
    a = (both | onlya) & ~to_bundle
    b = (both | onlyb) & ~to_bundle
    d = to_bundle
    return week, a, b, d


def stats(a, b, d):
    N = len(a)
    out = {}
    for key, A, B in (("loose", a, b), ("open", a | d, b | d)):
        nA, nB, co = int(A.sum()), int(B.sum()), int((A & B).sum())
        out[key] = {"baskets": N, "nA": nA, "nB": nB, "together": co,
                    "boost": co * N / (nA * nB), "given_AB": co / nA, "given_BA": co / nB}
    out["bundle"] = int(d.sum())
    return out


def halves(week, a, b, d):
    f = week < LAUNCH
    return stats(a[f], b[f], d[f]), stats(a[~f], b[~f], d[~f])


def expected(p2=P2, pa=PA, pb=PB, m=M, r=R):
    """式どおりの見込み（かごの数が限りなく多いとき）"""
    true = p2 / ((p2 + pa) * (p2 + pb))
    lb = p2 * (1 - m)
    la, lb_ = lb + pa * (1 - r), lb + pb * (1 - r)
    loose_after = lb / (la * lb_)
    dd = p2 * m + (pa + pb) * r
    oa, ob, oc = la + dd, lb_ + dd, lb + dd
    open_after = oc / (oa * ob)
    return {"true_boost": true, "loose_after_boost": loose_after, "open_after_boost": open_after,
            "true_given_AB": p2 / (p2 + pa), "loose_after_given_AB": lb / la, "open_after_given_AB": oc / oa}


def background(rng, N):
    p = 1.0 / np.arange(1, KBG + 1)
    p /= p.sum()
    sizes = 1 + rng.poisson(3.0, N)
    items = rng.choice(KBG, sizes.sum(), p=p)
    X = np.zeros((N, KBG), bool)
    X[np.repeat(np.arange(N), sizes), items] = True
    share = 1 - (1 - p) * np.exp(-3.0 * p)  # その品がかごに入る見込み（式）
    for (i, j), L in zip(BG_PAIRS, BG_LIFT):
        i, j = i - 1, j - 1
        qq = (L - 1) * share[j] / (1 - share[j])
        X[:, j] |= X[:, i] & ~X[:, j] & (rng.random(N) < qq)
    return X


def pair_rank(X, ia, ib, min_co=5):
    Xf = X.astype(np.float64)
    co = np.rint(Xf.T @ Xf)
    n = np.diag(co).copy()
    N = X.shape[0]
    iu = np.triu_indices(X.shape[1], 1)
    c = co[iu]
    boost = c * N / (n[iu[0]] * n[iu[1]])
    ok = c >= min_co
    target = boost[(iu[0] == min(ia, ib)) & (iu[1] == max(ia, ib))][0]
    return int((boost[ok] > target).sum() + 1), int(ok.sum())


def main():
    t0 = time.time()
    rng = np.random.default_rng(SEED)
    ex = expected()

    # ---- 基本：200回 ----
    rows, weekly = [], []
    for rep in range(REPS):
        week, a, b, d = focus(rng)
        pre, post = halves(week, a, b, d)
        rows.append({"rep": rep,
                     **{f"pre_loose_{k}": pre["loose"][k] for k in ("boost", "given_AB", "given_BA", "together")},
                     **{f"post_loose_{k}": post["loose"][k] for k in ("boost", "given_AB", "given_BA", "together")},
                     **{f"post_open_{k}": post["open"][k] for k in ("boost", "given_AB", "given_BA", "together")},
                     "post_bundle": post["bundle"]})
        wl = np.zeros((W, 2))
        for w in range(W):
            f = week == w
            s = stats(a[f], b[f], d[f])
            wl[w] = s["loose"]["boost"], s["open"]["boost"]
        weekly.append(wl)
        if rep == 0:
            one = {"pre": pre, "post": post}
            wc = pd.DataFrame({"week": np.arange(1, W + 1),
                               "baskets": NW,
                               "loose_A": [int(a[week == w].sum()) for w in range(W)],
                               "loose_B": [int(b[week == w].sum()) for w in range(W)],
                               "loose_together": [int((a & b)[week == w].sum()) for w in range(W)],
                               "bundle": [int(d[week == w].sum()) for w in range(W)]})
            wc.to_csv(DATA / "weekly_counts_one_run.csv", index=False)
    df = pd.DataFrame(rows)
    weekly = np.array(weekly)

    # 詰め合わせのない世界（m=0, r=0）での前半→後半の動き（偶然の振れ）
    null = []
    for rep in range(REPS):
        week, a, b, d = focus(rng, m=0.0, r=0.0)
        pre, post = halves(week, a, b, d)
        null.append({"boost_ratio": post["loose"]["boost"] / pre["loose"]["boost"],
                     "given_ratio": post["loose"]["given_AB"] / pre["loose"]["given_AB"]})
    null = pd.DataFrame(null)
    lo_l, hi_l = np.quantile(null["boost_ratio"], [0.025, 0.975])
    lo_c, hi_c = np.quantile(null["given_ratio"], [0.025, 0.975])
    df["boost_ratio_loose"] = df["post_loose_boost"] / df["pre_loose_boost"]
    df["given_ratio_loose"] = df["post_loose_given_AB"] / df["pre_loose_given_AB"]
    df["boost_ratio_open"] = df["post_open_boost"] / df["pre_loose_boost"]
    df.round(6).to_csv(RES / "reps200.csv", index=False)

    def q(col):
        return [r_(np.quantile(df[col], 0.1)), r_(np.quantile(df[col], 0.9))]

    main_res = {
        "setting": {"baskets_per_week": NW, "weeks": W, "launch_week": LAUNCH + 1, "p_both": P2, "p_only_A": PA,
                    "p_only_B": PB, "m_both_to_bundle": M, "r_single_to_bundle": R, "reps": REPS},
        "formula": {k: r_(v) for k, v in ex.items()},
        "reps200_mean": {c: r_(df[c].mean()) for c in df.columns if c != "rep"},
        "reps200_p10_p90": {c: q(c) for c in ["pre_loose_boost", "post_loose_boost", "post_open_boost",
                                               "pre_loose_given_AB", "post_loose_given_AB", "post_open_given_AB",
                                               "boost_ratio_loose", "given_ratio_loose", "boost_ratio_open"]},
        "no_bundle_world": {"boost_ratio_2.5_97.5": [r_(lo_l), r_(hi_l)], "given_ratio_2.5_97.5": [r_(lo_c), r_(hi_c)]},
        "share_reps_drop_beyond_chance": {"boost": r_((df["boost_ratio_loose"] < lo_l).mean()),
                                          "given_AB": r_((df["given_ratio_loose"] < lo_c).mean())},
        "share_reps_open_above_pre": r_((df["post_open_boost"] > df["pre_loose_boost"]).mean()),
        "one_run": {h: {k: ({kk: (r_(vv) if isinstance(vv, float) else vv) for kk, vv in v.items()}
                            if isinstance(v, dict) else v) for k, v in s.items()} for h, s in one.items()},
    }

    # ---- 組の順位（ほかの100品と一緒に、20回） ----
    rk, bgl = [], []
    for rep in range(REPS_RANK):
        week, a, b, d = focus(rng)
        Xbg = background(rng, NW * W)
        nb = Xbg.sum(0).astype(float)
        for (i, j), L in zip(BG_PAIRS, BG_LIFT):
            c = float((Xbg[:, i - 1] & Xbg[:, j - 1]).sum())
            bgl.append({"rep": rep, "pair": f"品{i:03d}・品{j:03d}", "boost_aimed": r_(L), "boost": c * len(Xbg) / (nb[i - 1] * nb[j - 1])})
        for half, f in (("pre", week < LAUNCH), ("post", week >= LAUNCH)):
            Xl = np.column_stack([Xbg[f], a[f], b[f], d[f]])
            Xo = np.column_stack([Xbg[f], a[f] | d[f], b[f] | d[f]])
            r1, n1 = pair_rank(Xl, KBG, KBG + 1)
            r2, n2 = pair_rank(Xo, KBG, KBG + 1)
            rk.append({"rep": rep, "half": half, "rank_loose": r1, "pairs_min5_loose": n1,
                       "rank_open": r2, "pairs_min5_open": n2})
    rk = pd.DataFrame(rk)
    rk.to_csv(RES / "pair_rank20.csv", index=False)
    bgl = pd.DataFrame(bgl).groupby("pair", sort=False).agg(boost_aimed=("boost_aimed", "first"), boost_mean=("boost", "mean")).reset_index().round(4)
    bgl.to_csv(RES / "other_pairs_boost.csv", index=False)
    main_res["other_pairs_boost_range"] = [r_(bgl.boost_mean.min()), r_(bgl.boost_mean.max())]
    main_res["other_pairs_above_pre_AB"] = int((bgl.boost_mean > main_res["reps200_mean"]["pre_loose_boost"]).sum())
    main_res["rank_mean"] = {f"{h}_{c}": r_(rk[rk.half == h][c].mean(), 2)
                             for h in ("pre", "post") for c in ("rank_loose", "rank_open")}
    main_res["rank_range"] = {f"{h}_{c}": [int(rk[rk.half == h][c].min()), int(rk[rk.half == h][c].max())]
                              for h in ("pre", "post") for c in ("rank_loose", "rank_open")}

    # ---- 確かめ：36通り ----
    g = []
    for p2 in (0.015, 0.03, 0.06):
        for r in (0.0, 0.05, 0.1):
            for m in (0.2, 0.4, 0.6, 0.8):
                acc = []
                for rep in range(REPS_GRID):
                    week, a, b, d = focus(rng, p2=p2, m=m, r=r)
                    pre, post = halves(week, a, b, d)
                    acc.append((post["loose"]["boost"] / pre["loose"]["boost"],
                                post["loose"]["given_AB"] / pre["loose"]["given_AB"],
                                post["open"]["boost"] / pre["loose"]["boost"],
                                pre["loose"]["boost"], post["loose"]["boost"], post["open"]["boost"]))
                acc = np.array(acc).mean(0)
                e = expected(p2=p2, m=m, r=r)
                g.append({"p_both": p2, "r_single_to_bundle": r, "m_both_to_bundle": m,
                          "boost_pre_loose": r_(acc[3]), "boost_post_loose": r_(acc[4]), "boost_post_open": r_(acc[5]),
                          "boost_ratio_loose": r_(acc[0]), "given_ratio_loose": r_(acc[1]),
                          "boost_ratio_open": r_(acc[2]),
                          "formula_boost_ratio_loose": r_(e["loose_after_boost"] / e["true_boost"]),
                          "formula_boost_ratio_open": r_(e["open_after_boost"] / e["true_boost"])})
    g = pd.DataFrame(g)
    g.to_csv(RES / "grid36.csv", index=False)
    main_res["grid36"] = {"boost_ratio_loose_range": [r_(g.boost_ratio_loose.min()), r_(g.boost_ratio_loose.max())],
                          "given_ratio_loose_range": [r_(g.given_ratio_loose.min()), r_(g.given_ratio_loose.max())],
                          "boost_ratio_open_range": [r_(g.boost_ratio_open.min()), r_(g.boost_ratio_open.max())],
                          "boost_ratio_open_range_r0": [r_(g[g.r_single_to_bundle == 0].boost_ratio_open.min()),
                                                       r_(g[g.r_single_to_bundle == 0].boost_ratio_open.max())],
                          "share_given_drop_bigger_than_boost_drop": r_((g.given_ratio_loose < g.boost_ratio_loose).mean())}

    # ---- 週ごとの持ち上げの度合い ----
    wk = pd.DataFrame({"week": np.arange(1, W + 1),
                       "loose_mean": weekly[:, :, 0].mean(0), "loose_p10": np.quantile(weekly[:, :, 0], 0.1, 0),
                       "loose_p90": np.quantile(weekly[:, :, 0], 0.9, 0),
                       "open_mean": weekly[:, :, 1].mean(0)}).round(4)
    wk.to_csv(RES / "weekly_boost.csv", index=False)

    main_res["run_sec"] = None
    # ---- 図 ----
    fig, ax = plt.subplots(figsize=(8, 4.2))
    ax.fill_between(wk.week, wk.loose_p10, wk.loose_p90, color=LIGHT, alpha=0.6, lw=0, label="①の10〜90%の範囲")
    ax.plot(wk.week, wk.loose_mean, color=BLUE, lw=2, label="①ばらのAとBだけで数える")
    ax.plot(wk.week, wk.open_mean, color=ORANGE, lw=2, label="②詰め合わせをAとBに開いて数える")
    ax.axhline(ex["true_boost"], color=INK, ls="--", lw=1)
    ax.text(1, ex["true_boost"] + 0.15, f"客の欲しいものから出した値 {r_(ex['true_boost'])}（1年を通して同じ）", fontsize=8.5)
    ax.axvline(LAUNCH + 0.5, color=GRAY, lw=1)
    ax.text(LAUNCH + 1, 0.5, "27週目から\n詰め合わせを売る", fontsize=8.5, color=GRAY)
    ax.set_ylim(0, 9)
    ax.set_xlim(1, W)
    ax.set_xlabel("週")
    ax.set_ylabel("パスタとパスタソースの持ち上げの度合い")
    ax.set_title("週ごとの持ち上げの度合い（200回の平均）")
    ax.legend(fontsize=8.5, loc="upper right", frameon=False)
    save(fig, "a1434_weekly.png", SRC)

    fig, axes = plt.subplots(1, 2, figsize=(9, 4))
    mean = main_res["reps200_mean"]
    for ax, key, lab, true in ((axes[0], "boost", "持ち上げの度合い", ex["true_boost"]),
                               (axes[1], "given_AB", "Aを買ったかごのうちBも買った割合", ex["true_given_AB"])):
        vals = [mean[f"pre_loose_{key}"], mean[f"post_loose_{key}"], mean[f"post_open_{key}"]]
        bars = ax.bar(["前半26週\n①ばら", "後半26週\n①ばら", "後半26週\n②開く"], vals, color=[GRAY, BLUE, ORANGE])
        for bb, v in zip(bars, vals):
            ax.text(bb.get_x() + bb.get_width() / 2, v, f"{v}", ha="center", va="bottom", fontsize=9)
        ax.axhline(true, color=INK, ls="--", lw=1)
        ax.set_ylim(0, max(vals) * 1.2)
        ax.set_title(lab, fontsize=11)
    fig.suptitle("詰め合わせを売る前と後（200回の平均。点線は客の欲しいものから出した値）", fontsize=12, y=1.03)
    save(fig, "a1434_before_after.png", SRC)

    fig, axes = plt.subplots(1, 3, figsize=(11, 3.8), sharey=True)
    for ax, p2 in zip(axes, (0.015, 0.03, 0.06)):
        for r, c in zip((0.0, 0.05, 0.1), (BLUE, GREEN, ORANGE)):
            s = g[(g.p_both == p2) & (g.r_single_to_bundle == r)]
            ax.plot(s.m_both_to_bundle, s.boost_ratio_loose, "o-", color=c, label=f"①ばら（片方だけの客の移り {r}）")
            ax.plot(s.m_both_to_bundle, s.boost_ratio_open, "s--", color=c, alpha=0.7, label=f"②開く（同 {r}）")
        ax.axhline(1, color=INK, lw=0.8)
        ax.set_title(f"両方欲しい客 {p2}", fontsize=10.5)
        ax.set_xlabel("両方欲しい客が詰め合わせへ移る割合")
        ax.set_ylim(0, 1.8)
    axes[0].set_ylabel("後半の持ち上げの度合い÷前半（①）")
    axes[2].legend(fontsize=7, frameon=False, loc="upper left")
    fig.suptitle("置き方を変えた36通り（各20回の平均）", fontsize=12)
    save(fig, "a1434_grid.png", SRC)

    main_res["run_sec"] = "README に記載"
    with open(RES / "a1434_main.json", "w", encoding="utf-8") as f:
        json.dump(main_res, f, ensure_ascii=False, indent=1)
    print(json.dumps(main_res, ensure_ascii=False, indent=1))
    print("sec", round(time.time() - t0, 1))


if __name__ == "__main__":
    main()
