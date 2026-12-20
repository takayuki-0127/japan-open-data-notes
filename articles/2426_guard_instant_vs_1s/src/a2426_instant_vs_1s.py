"""2426 見える所に一瞬入れば見つかる決まりを、続けて1秒入ったら見つかる決まりに変えると、見つかる割合は何%から何%になるのか？（見張りの視界）

企画136の共通の場（場の種2421）の通る人10,000人に、既定の3人（G1〜G3、90度・距離5、5秒ごとに90度）を当てる。
「一瞬」＝どれかの見張りの見える所に1点でも入る。「続けて1秒」＝同じ見張りの見える所に続けて10点（0.1秒×10）入る。
別の見張りに続けて入った分は足さない。
確かめ：続けて0.5秒（5点）・2秒（20点）、刻み0.05秒（点を2倍にして同じ秒数。1秒＝20点）、見張りを止めた場合、
どれかの見張りに続けて1秒（見張りをまたいで足す）、通る人を作り直す（make_walkers(seed=242601〜242605)）。
この場面は場面の乱数を使わない（通る人の作り直しだけ seed=2426×100+k）。
"""
import json
import time
import numpy as np
import matplotlib.pyplot as plt
from common import (make_walkers, walker_points, guard, seen_points, longest_run_by_walker, field_check,
                    FIELD_EXPECTED, DEFAULT_GUARDS, CONT_N, DT, RES, DATA, save, BLUE, ORANGE, GRAY, INK, LIGHT, GREEN)

NO = 2426
SRC = f"出典：作成者が置いた架空のデータ（記事{NO}）。見張りの視界の共通の場（通る人10,000人、乱数 seed 2421）"
NEED_SEC = (0.5, 1.0, 2.0)


def runs(pts, gs):
    """runs[i, w]：見張り i の見える所に人 w が続けて入った点の数のいちばん長いもの。cross[w]：どれかの見張りに続けて入った点の数"""
    flags = [seen_points(pts, g) for g in gs]
    r = np.array([longest_run_by_walker(f, pts) for f in flags])
    u = np.zeros_like(flags[0])
    for f in flags:
        u |= f
    return r, longest_run_by_walker(u, pts)


def rates_from(r, cross, dt):
    """一瞬・続けて0.5・1・2秒（同じ見張り）と、続けて1秒（見張りをまたぐ）の見つかる割合"""
    best = r.max(axis=0)
    out = {"instant": float((best >= 1).mean())}
    for s in NEED_SEC:
        n = int(round(s / dt))
        out[f"cont_{s}s"] = float((best >= n).mean())
    out["cont_1.0s_cross"] = float((cross >= int(round(1.0 / dt))).mean())
    return out


def chunked_runs(wk, gs, dt, n_chunk=2):
    """刻みを細かくするときは、通る人を分けて数える（メモリを抑える）"""
    n = len(wk["speed"]); rs = []; cs = []
    for idx in np.array_split(np.arange(n), n_chunk):
        sub = {k: v[idx] for k, v in wk.items()}
        p = walker_points(sub, dt=dt)
        r, c = runs(p, gs)
        rs.append(r); cs.append(c)
        del p
    return np.concatenate(rs, axis=1), np.concatenate(cs)


def main():
    t0 = time.time()
    got, raw = field_check()
    out = {"field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}}
    wk = make_walkers()
    pts = walker_points(wk)
    gs = [guard(n) for n in DEFAULT_GUARDS]
    gs_st = [guard(n, turn=None) for n in DEFAULT_GUARDS]

    # ---- 主な比べ（回る3人、刻み0.1秒） ----
    r, cross = runs(pts, gs)
    best = r.max(axis=0)
    main = rates_from(r, cross, DT)
    main["diff_pt_1s"] = main["cont_1.0s"] - main["instant"]
    main["ratio_1s"] = main["cont_1.0s"] / main["instant"]
    main["by_guard_instant"] = (r >= 1).mean(axis=1).tolist()
    main["by_guard_cont1s"] = (r >= CONT_N).mean(axis=1).tolist()
    # 一瞬で見つかる人のうち、同じ見張りに続けて入った長さ（いちばん長い見張りで）
    fi = best >= 1
    bsec = best[fi] * DT
    main["instant_found_n"] = int(fi.sum())
    main["lost_by_1s_n"] = int((fi & (best < CONT_N)).sum())
    main["lost_share_of_instant"] = float((fi & (best < CONT_N)).sum() / fi.sum())
    main["longest_sec_among_found"] = {"mean": float(bsec.mean()), "q10": float(np.quantile(bsec, 0.1, method="inverted_cdf")),
                                       "q50": float(np.quantile(bsec, 0.5, method="inverted_cdf")),
                                       "q90": float(np.quantile(bsec, 0.9, method="inverted_cdf"))}
    main["cross_gain_n"] = int(((cross >= CONT_N) & (best < CONT_N)).sum())
    out["main"] = main
    # 図2のもと：一瞬で見つかる人の、続けて入った点の数のいちばん長いもの
    hist = np.bincount(best[fi], minlength=best.max() + 1)
    print("main", round(time.time() - t0, 1))

    # ---- 確かめ1：止まった3人 ----
    r2, c2 = runs(pts, gs_st)
    out["static"] = rates_from(r2, c2, DT)
    del pts
    print("static", round(time.time() - t0, 1))

    # ---- 確かめ2：刻み0.05秒（回る3人・止まった3人） ----
    rr, cc = chunked_runs(wk, gs, 0.05)
    out["dt005"] = rates_from(rr, cc, 0.05)
    rr, cc = chunked_runs(wk, gs_st, 0.05)
    out["dt005_static"] = rates_from(rr, cc, 0.05)
    del rr, cc
    print("dt", round(time.time() - t0, 1))

    # ---- 確かめ3：通る人を作り直す ----
    seeds = []
    for k in range(1, 6):
        sd = NO * 100 + k
        p = walker_points(make_walkers(seed=sd))
        a, b = runs(p, gs)
        seeds.append(dict(seed=sd, **rates_from(a, b, DT)))
        del p
    out["by_seed"] = seeds
    print("seed", round(time.time() - t0, 1))

    # ---- 書き出し ----
    with open(RES / f"a{NO}_main.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)

    def wcsv(path, rows):
        with open(path, "w", encoding="utf-8") as f:
            ks = list(rows[0].keys()); f.write(",".join(ks) + "\n")
            for x in rows:
                f.write(",".join(f"{x[k]:.6f}" if isinstance(x[k], float) else str(x[k]) for k in ks) + "\n")
    keys = ["instant", "cont_0.5s", "cont_1.0s", "cont_2.0s", "cont_1.0s_cross"]
    pick = lambda d: {k: d[k] for k in keys}
    wcsv(RES / "rates_by_rule.csv",
         [dict(variant="回る3人・刻み0.1秒（共通の場）", **pick(main)), dict(variant="止まった3人・刻み0.1秒", **out["static"]),
          dict(variant="回る3人・刻み0.05秒", **out["dt005"]), dict(variant="止まった3人・刻み0.05秒", **out["dt005_static"])]
         + [dict(variant=f"通る人の種{x['seed']}", **pick(x)) for x in seeds])
    wcsv(DATA / "longest_run_among_instant_found.csv",
         [{"points": int(k), "seconds": round(k * DT, 1), "walkers": int(hist[k])} for k in range(1, len(hist))])

    # ---- 図1：決まりの長さと見つかる割合 ----
    fig, ax = plt.subplots(figsize=(8.4, 4.6))
    labs = ["一瞬\n（1点）", "続けて\n0.5秒", "続けて\n1秒", "続けて\n2秒"]
    ks = ["instant", "cont_0.5s", "cont_1.0s", "cont_2.0s"]
    x = np.arange(4); w = 0.38
    for j, (d, lb, c) in enumerate(((main, "5秒ごとに回る3人（既定）", BLUE), (out["static"], "止まった3人", GRAY))):
        v = [d[k] * 100 for k in ks]
        xx = x + (j - 0.5) * w
        ax.bar(xx, v, w, color=c, label=lb)
        for xi, vi in zip(xx, v):
            ax.text(xi, vi + 1, f"{vi:.2f}", ha="center", va="bottom", fontsize=8.5)
    ax.set_xticks(x); ax.set_xticklabels(labs)
    ax.set_ylim(0, 100); ax.set_ylabel("見つかる割合（%）")
    ax.legend(frameon=False, fontsize=9, loc="upper right")
    ax.set_title("同じ見張りに続けて1秒の決まりでは、76.45% が59.38% に下がった")
    save(fig, f"a{NO}_rule_length.png", SRC + "。90度・距離5、刻み0.1秒。続けて入るのは同じ見張りの見える所だけを数える")

    # ---- 図2：一瞬で見つかる人の、同じ見張りに続けて入った長さ ----
    fig, ax = plt.subplots(figsize=(8.4, 4.4))
    kk = np.arange(1, len(hist))
    cap = 60
    hv = hist[1:].copy()
    show = kk <= cap
    cols = [ORANGE if k < CONT_N else BLUE for k in kk[show]]
    ax.bar(kk[show] * DT, hv[show], width=DT * 0.85, color=cols)
    over = int(hv[~show].sum())
    ax.axvline((CONT_N - 0.5) * DT, color=INK, lw=1, ls="--")
    ax.text((CONT_N - 0.5) * DT + 0.05, ax.get_ylim()[1] * 0.92, "ここから右が「続けて1秒」でも見つかる", fontsize=9, va="top")
    ax.text(cap * DT, ax.get_ylim()[1] * 0.55, f"{cap * DT:.0f}秒より長い人：{over:,}人", fontsize=9, ha="right")
    ax.set_xlabel("同じ見張りの見える所に続けて入った長さ（秒、いちばん長い見張りで）")
    ax.set_ylabel("人数（一瞬で見つかる人のうち）")
    ax.set_title(f"一瞬で見つかる{main['instant_found_n']:,}人のうち{main['lost_by_1s_n']:,}人は1秒続けて入らない")
    save(fig, f"a{NO}_longest_run.png", SRC + "。回る3人、刻み0.1秒（10点＝1秒）")

    # ---- 図3：確かめ ----
    var = [("共通の場（刻み0.1秒）", main), ("刻み0.05秒", out["dt005"]), ("止まった3人", out["static"]),
           ("止まった3人・刻み0.05秒", out["dt005_static"])] + [(f"通る人の種{x['seed']}", x) for x in seeds]
    fig, ax = plt.subplots(figsize=(9, 5))
    yy = np.arange(len(var))[::-1]
    for y, (nm, d) in zip(yy, var):
        ax.plot([d["cont_1.0s"] * 100, d["instant"] * 100], [y, y], color=LIGHT, lw=3, zorder=1)
        ax.plot(d["instant"] * 100, y, "o", color=BLUE, ms=7, label="一瞬" if y == yy[0] else None, zorder=3)
        ax.plot(d["cont_1.0s"] * 100, y, "s", color=ORANGE, ms=7, label="同じ見張りに続けて1秒" if y == yy[0] else None, zorder=3)
        ax.plot(d["cont_1.0s_cross"] * 100, y, "^", color=GREEN, ms=4.5, label="どれかの見張りに続けて1秒" if y == yy[0] else None, zorder=3)
        ax.text(d["instant"] * 100 + 0.6, y, f"{(d['cont_1.0s'] - d['instant']) * 100:+.2f}ポイント", va="center", fontsize=8.5)
    ax.set_yticks(yy); ax.set_yticklabels([v[0] for v in var], fontsize=9)
    ax.set_xlim(50, 92); ax.set_xlabel("見つかる割合（%）")
    ax.legend(frameon=False, fontsize=8.5, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=3)
    ax.set_title("回る3人では17ポイント前後、止まった3人では9ポイントほど下がった", pad=28)
    save(fig, f"a{NO}_checks.png", SRC + "。通る人の作り直しは make_walkers(seed=242601〜242605)。▲は■と同じ値で重なる")
    print("done", round(time.time() - t0, 1))


if __name__ == "__main__":
    main()
