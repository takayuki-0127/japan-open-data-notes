"""2990 同じ200個の器でも1個あたりの片の数が2倍に細かく割れた場所では、かけらの数・つないでまとめた数・底の数は、それぞれ何倍に見えるのか？（かけらの数）

共通の場（場の種2985）の片の数だけをちょうど2倍（確かめに3倍）にし、3つの数え方の平均を割り算する。底は1個に1片のまま。
"""
import json
import numpy as np
import matplotlib.pyplot as plt
from common import *

SRC = "出典：作成者が置いた架空の器のかけら（記事2990、乱数の種 2985）"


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


NAMES = ("pieces", "linked", "base", "rim")
ALL_P = (.05, .1, .15, .2, .3, .4, .6, .8, 1.)


def key(p):
    return f"p{round(100 * p)}"


def counts(F):
    """残る割合ごとの、かけら・つないだ数・底・ふちの合計（回ごと）と、大きさごとのつないだ数、底も2片に割れたときの数"""
    r = {}; j = (F["n"] - 1)[:, :, None]
    for p in ALL_P:
        k = keep_even(F, p); t = key(p); v = k.any(2)
        r[f"{t}_pieces"], r[f"{t}_linked"], r[f"{t}_base"], r[f"{t}_rim"] = count_pieces(k), v.sum(1), count_base(k), sum_rim(F, k)
        for q in range(3): r[f"{t}_linked{q}"] = v[:, F["kind"] == q].sum(1)
        last = np.take_along_axis(k, j, 2)[:, :, 0]                                    # いちばん後ろの胴の片を、底のもう半分とみなす
        r[f"{t}_base_two"] = k[:, :, 0].sum(1) + last.sum(1); r[f"{t}_base_any"] = (k[:, :, 0] | last).sum(1)
    return r


def times(A, B, name, p, q=None):
    """B の数は A の数の何倍か"""
    return rband(lambda x, y: x / y, B[f"{key(p if q is None else q)}_{name}"], A[f"{key(p)}_{name.split('_')[0]}"])


def f_linked(p, split):
    """式：つないだ数の平均"""
    return float(200 * (1 - none_share(p, split=split) @ (np.array(COUNTS) / sum(COUNTS))))


def main():
    out = {"field_check": checked(), "parts_check": parts_check()}
    A, B, C = gather(counts), gather(counts, split=2), gather(counts, split=3)
    out["main"] = {key(p): {**{f"{n}_times": times(A, B, n, p) for n in NAMES}, **{f"{n}_usual": band(A[f"{key(p)}_{n}"]) for n in NAMES},
                            **{f"{n}_fine": band(B[f"{key(p)}_{n}"]) for n in NAMES}, "linked_times_formula": f_linked(p, 2) / f_linked(p, 1)} for p in KEEPS}
    rows = [flat(keep_pct=round(100 * p), linked2=times(A, B, "linked", p), formula2=f_linked(p, 2) / f_linked(p, 1), linked3=times(A, C, "linked", p),
                 formula3=f_linked(p, 3) / f_linked(p, 1), usual=band(A[f"{key(p)}_linked"]), fine2=band(B[f"{key(p)}_linked"]), fine3=band(C[f"{key(p)}_linked"])) for p in ALL_P]
    wcsv(RES, "linked_by_keep.csv", rows); out["linked_by_keep"] = rows
    out["three_times"] = {key(p): {n: times(A, C, n, p) for n in NAMES} for p in KEEPS}
    kinds = [flat(keep_pct=round(100 * p), kind=KINDS[q], usual=band(A[f"{key(p)}_linked{q}"]), fine=band(B[f"{key(p)}_linked{q}"]),
                  times=rband(lambda x, y: x / y, B[f"{key(p)}_linked{q}"], A[f"{key(p)}_linked{q}"])) for p in KEEPS for q in range(3)]
    wcsv(RES, "linked_by_size.csv", kinds); out["linked_by_size"] = kinds
    out["base_also_split"] = {key(p): {"pieces_of_base": times(A, B, "base_two", p), "either_piece": times(A, B, "base_any", p)} for p in KEEPS}
    # 細かく割れた場所だけ、残る割合が半分のとき
    out["fine_keep_half"] = {"p10_vs_p5": {n: times(A, B, n, .1, .05) for n in NAMES}, "p30_vs_p15": {n: times(A, B, n, .3, .15) for n in NAMES}, "p60_vs_p30": {n: times(A, B, n, .6, .3) for n in NAMES}}

    remade = []
    for sd in range(299001, 299006):
        a, b = gather(counts, seed=sd), gather(counts, seed=sd, split=2)
        remade.append({"seed": sd, **{f"{n}_{key(p)}": float(b[f"{key(p)}_{n}"].mean() / a[f"{key(p)}_{n}"].mean()) for p in KEEPS for n in NAMES}})
    wcsv(RES, "remade_fields.csv", remade); out["remade_fields"] = remade
    wcsv(DATA, "runs_keep10.csv", [{"run": i + 1, **{f"{n}_{w}": int(X[f"p10_{n}"][i]) for w, X in (("usual", A), ("fine", B)) for n in NAMES[:3]}} for i in range(RUNS)])
    finish(out, "a2990_main.json")

    # ---- 図 ----
    fig, ax = plt.subplots(figsize=(8, 4.5))
    for dx, n, c, lb in ((-.27, "pieces", PURPLE, "かけらの数"), (0, "linked", BLUE, "つないだ数"), (.27, "base", ORANGE, "底の数")):
        bs = [out["main"][key(p)][f"{n}_times"] for p in KEEPS]; x = np.arange(3) + dx
        ax.bar(x, [b["mean"] for b in bs], .25, color=c, label=lb); ax.errorbar(x, [b["mean"] for b in bs], err(bs), fmt="none", ecolor=INK, lw=1.2, capsize=3)
        for a, b in zip(x, bs): ax.text(a, b["mean"] + .05, r2(b["mean"]), ha="center", fontsize=10)
    ax.axhline(1, color=INK, lw=1, ls=":"); ax.set_xticks(range(3)); ax.set_xticklabels(["残る10%", "残る30%", "残る60%"]); ax.set_ylim(0, 2.6)
    ax.set_ylabel("もとの割れ方の何倍か"); ax.legend(frameon=False, ncol=3, fontsize=9.5, loc="upper right")
    ax.set_title("底が1個に1片のままなら、つないだ数の倍率だけが残る割合で変わる")
    save(fig, "a2990_three_counts.png", SRC + "。片の数を2倍にした場所÷もとの場所。黒い線は幅、点線は1倍")

    fig, ax = plt.subplots(figsize=(8, 4.5)); x = [r["keep_pct"] for r in rows]
    for n, ls, mk, lb in ((2, "-", "o", "片の数が2倍"), (3, "--", "s", "片の数が3倍")):
        ax.plot(x, [r[f"linked{n}_mean"] for r in rows], color=BLUE, lw=2, ls=ls, marker=mk, ms=6, label=lb)
        ax.plot(x, [r[f"formula{n}"] for r in rows], ls="none", marker="x", ms=9, color=GRAY, mew=1.6, label="式の値" if n == 3 else None, zorder=5)
    for r in rows:
        if r["keep_pct"] in (10, 30, 60): ax.annotate(r2(r["linked2_mean"]), (r["keep_pct"], r["linked2_mean"]), (0, -17), textcoords="offset points", ha="center", fontsize=9.5)
    ax.axhline(1, color=INK, lw=1, ls=":"); ax.set_ylim(.8, 2.3); ax.set_xticks([10, 20, 30, 40, 60, 80, 100]); ax.set_xlabel("残る割合（%）"); ax.set_ylabel("つないだ数が、もとの割れ方の何倍か"); ax.legend(frameon=False)
    ax.set_title("残る割合が高いほど、細かく割れてもつないだ数は伸びない")
    save(fig, "a2990_linked_by_keep.png", SRC + "。2,000回の平均どうしの割り算。縦軸は0.8倍から")

    fig, axs = plt.subplots(1, 3, figsize=(9.5, 4.2), sharey=True)
    for ax, p in zip(axs, KEEPS):
        ks = [r for r in kinds if r["keep_pct"] == round(100 * p)]
        for dx, w, hatch, lb in ((-.2, "usual", None, "もとの割れ方"), (.2, "fine", "///", "片の数が2倍")):
            y = [100 * r[f"{w}_mean"] / COUNTS[i] for i, r in enumerate(ks)]
            ax.bar(np.arange(3) + dx, y, .38, color=BLUE if not hatch else "white", hatch=hatch, edgecolor=BLUE, label=lb)
            for i, v in enumerate(y): ax.text(i + dx, v + 1.5, r2(v, 1), ha="center", fontsize=8)
        ax.set_xticks(range(3)); ax.set_xticklabels(KINDS); ax.set_title(f"残る{round(100 * p)}%", fontsize=12); ax.set_ylim(0, 122); ax.set_xlabel("器の大きさ")
    axs[0].set_ylabel("1片以上残った器の割合（%）"); axs[0].legend(frameon=False, fontsize=9.5, loc="upper left")
    fig.suptitle("もとの割れ方で1片も残らない器が多いほど、伸びる余地がある", y=.97, fontsize=13); fig.tight_layout()
    save(fig, "a2990_by_size.png", SRC + "。2,000回の平均。100%が頭打ち")


if __name__ == "__main__":
    main()
