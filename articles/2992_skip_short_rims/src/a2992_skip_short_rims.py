"""2992 1周の1割に届かない短いふちのかけらを数えないことにすると、ふちの長さの合計から見込む器の数は何%少なくなり、細かく割れた場所では何%になるのか？（かけらの数）

共通の場（場の種2985）の残ったふちから、長さが0.1未満の片を外して見込みを出し直す。片の数を2倍・3倍にした場所でも同じことをする。
"""
import json
import numpy as np
import matplotlib.pyplot as plt
from common import *

SRC = "出典：作成者が置いた架空の器のかけら（記事2992、乱数の種 2985）"


def band(v):
    """回ごとの値：平均、平均の幅（±1.96×標準偏差÷√回数）、1回の振れ（10%点〜90%点）"""
    m, lo, hi = mean_band(v)
    return {"mean": m, "lo": lo, "hi": hi, "q10": float(q_inv(v, .1)), "q90": float(q_inv(v, .9))}


def pct(v):
    """回ごとの当てはまる・当てはまらないから、割合（%）と幅。幅は0〜100で止める"""
    m, lo, hi = mean_band(100. * np.asarray(v))
    return {"mean": m, "lo": max(0., lo), "hi": min(100., hi)}


def rband(fn, *cols):
    """平均どうしの割り算と、回を束にした引き直しの幅"""
    m, lo, hi = boot_band(fn, *cols)
    return {"mean": m, "lo": lo, "hi": hi}


def flat(**cols):
    """幅つきの値を、csv の1行に平らに並べる"""
    r = {}
    for k, b in cols.items():
        r.update({f"{k}_{z}": b[z] for z in ("mean", "lo", "hi")} if isinstance(b, dict) else {k: b})
    return r


def wcsv(folder, name, rows):
    ks = list(rows[0])
    with open(folder / name, "w", encoding="utf-8") as f:
        f.write(",".join(ks) + "\n")
        for r in rows:
            f.write(",".join(f"{r[k]:.6f}" if isinstance(r[k], float) else str(r[k]) for k in ks) + "\n")


def err(bs):
    """誤差の線の長さ（下・上）"""
    return [[b["mean"] - b["lo"] for b in bs], [b["hi"] - b["mean"] for b in bs]]


def r2(x, nd=2):
    return f"{round_half_up(x, nd):.{nd}f}"


def finish(out, name):
    with open(RES / name, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)


def checked():
    got = rounded(field_check())
    assert got == FIELD_EXPECTED
    return {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}


# ---- 場を250回ずつに分けて作る（メモリを抑える） ----
def field_parts(seed=FIELD_SEED, runs=RUNS, split=1, rim_share=RIM_SHARE, shape=SHAPE, step=250):
    """共通の場と同じ順に乱数を引き、step 回分ずつ返す。つなげると make_field と同じ場になる（片の広さは使わないので返さない）"""
    kind = np.repeat(np.arange(len(COUNTS)), COUNTS); lo, hi = np.array(N_LO)[kind], np.array(N_HI)[kind]
    gv, gw, gu = (np.random.default_rng([seed, j]) for j in (0, 1, 2))
    m = max(N_HI) * split; i = np.arange(m)
    for a in range(0, runs, step):
        s = min(step, runs - a)
        n = (lo + np.floor(gv.random((s, len(kind))) * (hi - lo + 1)).astype(np.int64)) * split
        w = gw.standard_gamma(shape, (s, len(kind), m)); u = gu.random((s, len(kind), m))
        real = i < n[:, :, None]; u = np.where(real, u, 2.0)
        k = np.maximum(2, np.floor(rim_share * (n - 1) + 0.5 + 1e-9).astype(np.int64))
        rim = np.where(real & (i >= 1) & (i <= k[:, :, None]), w, 0.0); rim /= rim.sum(2, keepdims=True)
        yield {"kind": kind, "n": n, "rim": rim, "u": u}


def gather(fn, **kw):
    """分けて作った場ごとに fn で回ごとの値を出し、つなげる"""
    rs = [fn(F) for F in field_parts(**kw)]
    return {k: np.concatenate([r[k] for r in rs]) for k in rs[0]}


def parts_check():
    """分けて作った場が、共通の場の作り方と1つも違わないことを、200回分で確かめる"""
    rows = []
    for kw in (dict(), dict(split=2), dict(split=3), dict(shape=1.), dict(shape=10., split=2), dict(rim_share=.3)):
        A = make_field(runs=200, **kw); P = list(field_parts(runs=200, step=60, **kw))
        B = {x: np.concatenate([q[x] for q in P]) for x in ("n", "rim", "u")}
        same = all(np.array_equal(A[x], B[x]) for x in B)
        for p in KEEPS:
            k = keep_even(A, p); same &= bool(np.array_equal(count_linked(k), np.concatenate([count_linked(keep_even(q, p)) for q in P])))
            same &= bool(np.array_equal(sum_rim(A, k), np.concatenate([sum_rim(q, keep_even(q, p)) for q in P])))
        assert same
        rows.append({"setting": kw, "runs": 200, "same": same})
    return rows


CUTS = (.05, .1, .15)


def key(p):
    return f"p{round(100 * p)}"


def counts(F):
    """残る割合ごと・線ごとの、ふちの合計（回ごと）。短い片の数と長さ（残る前）も数える"""
    r = F["rim"]; o = {"rim_pieces": (r > 0).sum((1, 2)), "short_pieces": ((r > 0) & (r < .1)).sum((1, 2))}
    for q in range(3):
        z = r[:, F["kind"] == q]; o[f"short_len{q}"], o[f"len{q}"] = (z * (z < .1)).sum((1, 2)), z.sum((1, 2)); o[f"pieces{q}"] = (z > 0).sum((1, 2))
    for p in KEEPS:
        k = keep_even(F, p); o[f"{key(p)}_all"] = sum_rim(F, k); o[f"{key(p)}_out"] = (k & (r > 0) & (r < .1)).sum((1, 2)); o[f"{key(p)}_n"] = (k & (r > 0)).sum((1, 2))
        for c in CUTS: o[f"{key(p)}_cut{round(100 * c)}"] = (r * k * (r >= c)).sum((1, 2))
        if p == .3:
            for q in range(3): s = F["kind"] == q; z = r[:, s] * k[:, s]; o[f"p30_all{q}"], o[f"p30_cut10_{q}"] = z.sum((1, 2)), (z * (z >= .1)).sum((1, 2))
    return o


def less(cut, whole):
    return rband(lambda a, b: 100 * (1 - a / b), cut, whole)


def share(a, b):
    return rband(lambda x, y: 100 * x / y, a, b)


def main():
    out = {"field_check": checked(), "parts_check": parts_check()}
    S = {"usual": gather(counts), "fine": gather(counts, split=2), "fine3": gather(counts, split=3), "wide": gather(counts, shape=1.), "wide_fine": gather(counts, shape=1., split=2),
         "even": gather(counts, shape=10.), "even_fine": gather(counts, shape=10., split=2)}
    JP = {"usual": "もとの割れ方", "fine": "片の数が2倍", "fine3": "片の数が3倍", "wide": "ばらつき大・もとの割れ方", "wide_fine": "ばらつき大・片の数が2倍", "even": "そろう・もとの割れ方", "even_fine": "そろう・片の数が2倍"}
    out["main"] = {w: {"less_pct": less(S[w]["p30_cut10"], S[w]["p30_all"]), "estimate_all": band(S[w]["p30_all"] / .3), "estimate_cut": band(S[w]["p30_cut10"] / .3),
                       "less_each_run": band(100 * (1 - S[w]["p30_cut10"] / S[w]["p30_all"])),
                       "short_piece_share_pct": share(S[w]["short_pieces"], S[w]["rim_pieces"]), "short_piece_share_kept_pct": share(S[w]["p30_out"], S[w]["p30_n"]),
                       "short_length_share_before_pct": share(sum(S[w][f"short_len{q}"] for q in range(3)), sum(S[w][f"len{q}"] for q in range(3))),
                       "rim_pieces_per_vessel": float(S[w]["rim_pieces"].mean() / 200)} for w in ("usual", "fine", "fine3")}
    out["fine_over_usual"] = out["main"]["fine"]["less_pct"]["mean"] / out["main"]["usual"]["less_pct"]["mean"]
    rows = [flat(setting=JP[w], keep_pct=round(100 * p), cut_pct=round(100 * c), less_pct=less(S[w][f"{key(p)}_cut{round(100 * c)}"], S[w][f"{key(p)}_all"]),
                 estimate_all=band(S[w][f"{key(p)}_all"] / p), estimate_cut=band(S[w][f"{key(p)}_cut{round(100 * c)}"] / p)) for w in S for p in KEEPS for c in CUTS]
    wcsv(RES, "by_setting.csv", rows); out["by_setting"] = rows
    kinds = [flat(setting=JP[w], kind=KINDS[q], rim_pieces_per_vessel=float(S[w][f"pieces{q}"].mean() / COUNTS[q]), less_pct=less(S[w][f"p30_cut10_{q}"], S[w][f"p30_all{q}"]),
                  before_pct=share(S[w][f"short_len{q}"], S[w][f"len{q}"])) for w in ("usual", "fine") for q in range(3)]
    wcsv(RES, "by_size.csv", kinds); out["by_size"] = kinds
    remade = []
    for s in range(299201, 299206):
        a, b = gather(counts, seed=s), gather(counts, seed=s, split=2)
        remade.append({"seed": s, "less_pct_usual": float(100 * (1 - a["p30_cut10"].mean() / a["p30_all"].mean())), "less_pct_fine": float(100 * (1 - b["p30_cut10"].mean() / b["p30_all"].mean()))})
    wcsv(RES, "remade_fields.csv", remade); out["remade_fields"] = remade

    # ---- ふちの長さの分かれ方（残る前、5%きざみ） ----
    H = {}; e = np.arange(0, 1.0001, .05)
    for w, kw in (("usual", {}), ("fine", dict(split=2))):
        n = np.zeros(20); L = np.zeros(20)
        for F in field_parts(**kw):
            r = F["rim"][F["rim"] > 0]; n += np.histogram(r, e)[0]; L += np.histogram(r, e, weights=r)[0]
        H[w] = (100 * n / n.sum(), 100 * L / L.sum())
    wcsv(DATA, "rim_length_hist.csv", [{"from_pct": 5 * i, "to_pct": 5 * i + 5, **{f"{t}_{w}": float(H[w][j][i]) for w in H for j, t in enumerate(("piece_share_pct", "length_share_pct"))}} for i in range(20)])
    finish(out, "a2992_main.json")

    # ---- 図 ----
    m = out["main"]; fig, ax = plt.subplots(figsize=(8, 4.5))
    for i, w in enumerate(("usual", "fine", "fine3")):
        a, c, l = (m[w][z] for z in ("estimate_all", "estimate_cut", "less_pct"))
        ax.bar(i - .2, a["mean"], .38, color=GREEN, label="全部のふちから" if i == 0 else None); ax.bar(i + .2, c["mean"], .38, color="white", edgecolor=GREEN, hatch="///", label="1割に届かないふちを外して" if i == 0 else None)
        ax.errorbar([i - .2, i + .2], [a["mean"], c["mean"]], err([a, c]), fmt="none", ecolor=INK, lw=1.2, capsize=3)
        ax.text(i - .2, a["mean"] + 5, r2(a["mean"], 1), ha="center", fontsize=10); ax.text(i + .2, c["mean"] + 5, f"{r2(c['mean'], 1)}\n（{r2(l['mean'], 1)}%減）", ha="center", fontsize=10, bbox=dict(fc="white", ec="none", pad=1))
    ax.axhline(200, color=GRAY, lw=2, zorder=0, label="本当の数（200個）"); ax.set_xticks(range(3)); ax.set_xticklabels(["もとの割れ方", "片の数が2倍", "片の数が3倍"]); ax.set_ylim(0, 285)
    ax.set_ylabel("見込んだ器の数（個）"); ax.legend(frameon=False, fontsize=9.5, loc="upper right", ncol=3); ax.set_title("短いふちを外すと、細かく割れた場所ほど少なく見込む")
    save(fig, "a2992_estimate.png", SRC + "。残る割合30%、2,000回の平均。黒い線は幅")

    fig, axs = plt.subplots(2, 1, figsize=(8, 5.6), sharex=True, sharey=True); x = np.arange(0, 100, 5) + 2.5
    for ax, w, t in ((axs[0], "usual", "もとの割れ方"), (axs[1], "fine", "片の数が2倍")):
        ax.bar(x - 1, H[w][0], 1.9, color=PURPLE, label="片の数で見た割合"); ax.bar(x + 1, H[w][1], 1.9, color=GREEN, label="長さで見た割合"); ax.axvline(10, color=INK, lw=1.1, ls=":")
        ax.set_ylabel("割合（%）"); ax.text(.98, .55, t, transform=ax.transAxes, ha="right", fontsize=12); ax.text(10.8, 33, "左が1割に届かないふち", fontsize=9.5)
    axs[0].legend(frameon=False, fontsize=9.5, loc="upper right"); axs[0].set_ylim(0, 38); axs[1].set_xlabel("ふちの片の長さ（1周の何%か）"); axs[0].set_title("細かく割れると、1割に届かないふちが増える"); fig.tight_layout()
    save(fig, "a2992_rim_lengths.png", SRC + "。残る前の全部のふちの片。5%きざみ")

    fig, axs = plt.subplots(1, 2, figsize=(9.5, 4.3), sharey=True)
    for w, ls, mk, fc, lb in (("usual", "-", "o", GREEN, "もとの割れ方"), ("fine", "--", "s", "white", "片の数が2倍")):
        y = [r["less_pct_mean"] for r in rows if r["setting"] == JP[w] and r["keep_pct"] == 30]; axs[0].plot([5, 10, 15], y, color=GREEN, ls=ls, lw=2, marker=mk, mfc=fc, ms=7, label=lb)
        for a, b in zip((5, 10, 15), y): left = w == "usual" and a == 5; axs[0].text(a - .35 * left, b + (.5 if left else 2), r2(b, 1), ha="right" if left else "center", fontsize=9.5)
        y = [r["less_pct_mean"] for r in kinds if r["setting"] == JP[w]]; dx = -.2 if w == "usual" else .2
        axs[1].bar(np.arange(3) + dx, y, .38, color=GREEN if w == "usual" else "white", edgecolor=GREEN, hatch=None if w == "usual" else "///", label=lb)
        for a, b in enumerate(y): axs[1].text(a + dx, b + 1.2, r2(b, 1), ha="center", fontsize=9.5)
    axs[0].set_xticks([5, 10, 15]); axs[0].set_xticklabels(["5%", "10%", "15%"]); axs[0].set_xlim(3.5, 16.5); axs[0].set_xlabel("この長さに届かないふちを外す"); axs[0].set_ylabel("見込みが何%少なくなるか"); axs[0].set_title("外す線ごと", fontsize=12)
    axs[1].set_xticks(range(3)); axs[1].set_xticklabels(KINDS); axs[1].set_xlabel("器の大きさ（外す線は10%）"); axs[1].set_title("大きさごと", fontsize=12); axs[0].set_ylim(0, 68)
    for ax in axs: ax.legend(frameon=False, fontsize=9.5, loc="upper left")
    fig.tight_layout(); save(fig, "a2992_by_cut_and_size.png", SRC + "。残る割合30%、2,000回")


if __name__ == "__main__":
    main()
