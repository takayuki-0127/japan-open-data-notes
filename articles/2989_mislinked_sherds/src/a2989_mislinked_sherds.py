"""2989 同じ器のかけらと気づかない分が2割、別の器のかけらをまとめてしまう分が5%あると、つないで数えた器の数は本当の200個より多くなるのか、少なくなるのか？（かけらの数）

共通の場（場の種2985）で残った片に、片ごとの0〜1の値（種 [2989, 4]）でつなぎまちがいを足し、数えた器の数を200個と比べる。
"""
import json
import numpy as np
import matplotlib.pyplot as plt
from common import *

SRC = "出典：作成者が置いた架空の器のかけら（記事2989、乱数の種 2985）"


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


# ---- この場面の数え方 ----
def mislink(k, e, miss=.2, wrong=.05):
    """気づかない片（e が miss より小さい）は1片で1個と数える。まとめまちがいの片（次の wrong の幅）は別の器に入り、数に出ない。
    残りの片が1片でもある器を1個と数える。返り値：1片だけで数えた数、残りの片でまとめた器の数"""
    return (k & (e < miss)).sum((1, 2)), (k & (e >= miss + wrong)).any(2).sum(1)


def formula(p, miss=.2, wrong=.05):
    """式の平均：200×6.9×p×miss ＋ 200×（残りの片が1片以上ある割合）"""
    s = np.array(COUNTS) / sum(COUNTS); n = sum(a * (b + c) / 2 for a, b, c in zip(s, N_LO, N_HI))
    return float(200 * n * p * miss + 200 * (1 - none_share(p * (1 - miss - wrong)) @ s))


def solve(f, lo, hi):
    """f が200になる所（増える向きの f）"""
    for _ in range(60):
        m = (lo + hi) / 2
        lo, hi = (m, hi) if f(m) < 200 else (lo, m)
    return float((lo + hi) / 2)


def cross(xs, ys):
    """数えた値をまっすぐつないで、200個になる所"""
    return float(np.interp(200, ys, xs))


KS = [round(.1 + .02 * i, 2) for i in range(26)]


def key(p):
    return f"p{round(100 * p)}"


def main():
    out = {"field_check": checked()}
    F = make_field(); e = np.random.default_rng([2989, 4]).random(F["u"].shape)
    M = {}
    for p in KEEPS:
        k = keep_even(F, p); a, c = mislink(k, e); t = a + c; right = count_linked(k)
        m1, m2 = sum(mislink(k, e, .2, 0)), sum(mislink(k, e, 0, .05))
        lump = (k & (e < .2)).any(2).sum(1) + c
        M[key(p)] = {"counted": band(t), "formula": formula(p), "diff_from_200": band(t - 200), "over200_pct": pct(t > 200), "single": band(a), "rest": band(c),
                     "linked_right": band(right), "only_miss": band(m1), "only_wrong": band(m2), "lump": band(lump), "lump_over200_pct": pct(lump > 200),
                     "added_by_mistakes": band(t - right), "lost_vessels": band(200 - right)}
    out["main"] = M

    # ---- 残る割合ごと（2%きざみ） ----
    rows, lum = [], []
    for p in KS:
        k = keep_even(F, p); a, c = mislink(k, e); t = a + c; lp = (k & (e < .2)).any(2).sum(1) + c
        lum.append(lp.mean())
        rows.append(flat(keep_pct=round(100 * p), counted=band(t), formula=formula(p), over200_pct=pct(t > 200), linked_right=band(count_linked(k)), lump=band(lp)))
    wcsv(RES, "by_keep.csv", rows); out["by_keep"] = rows
    ys = [r["counted_mean"] for r in rows]
    out["cross_keep"] = {"counted_pct": 100 * cross(KS, ys), "formula_pct": 100 * solve(formula, .05, .6), "lump_pct": 100 * cross(KS, lum)}
    other = []
    for miss, wrong in ((.1, .05), (.2, 0.), (.2, .05), (.2, .1), (.2, .2), (.3, .05)):
        v = [sum(mislink(keep_even(F, p), e, miss, wrong)).mean() for p in KS]
        other.append({"miss_pct": round(100 * miss), "wrong_pct": round(100 * wrong), "cross_keep_pct": 100 * cross(KS, v), "formula_pct": 100 * solve(lambda p: formula(p, miss, wrong), .05, .9)})
    wcsv(RES, "cross_by_mistakes.csv", other); out["cross_by_mistakes"] = other

    # ---- 残る30%で、気づかない分とまとめまちがいを変える ----
    k = keep_even(F, .3); ms = [round(.05 * i, 2) for i in range(9)]; grid, gc = [], []
    for w in (0., .05, .1, .2):
        v = []
        for m in ms:
            b = band(sum(mislink(k, e, m, w))); v.append(b["mean"])
            grid.append(flat(wrong_pct=round(100 * w), miss_pct=round(100 * m), counted=b, formula=formula(.3, m, w)))
        gc.append({"wrong_pct": round(100 * w), "cross_miss_pct": 100 * cross(ms, v), "formula_pct": 100 * solve(lambda m: formula(.3, m, w), 0, .6)})
    wcsv(RES, "by_mistakes_keep30.csv", grid); out["by_mistakes_keep30"] = grid; out["cross_miss_keep30"] = gc

    # ---- 場の作り直し ----
    remade = []
    for sd in range(298901, 298906):
        G = make_field(sd); g = np.random.default_rng([sd, 4]).random(G["u"].shape); r = {"seed": sd}
        for p in KEEPS:
            r[f"counted_{key(p)}"] = float(sum(mislink(keep_even(G, p), g)).mean())
        q = KS[4:10]; r["cross_keep_pct"] = 100 * cross(q, [sum(mislink(keep_even(G, p), g)).mean() for p in q]); remade.append(r)
    wcsv(RES, "remade_fields.csv", remade); out["remade_fields"] = remade
    wcsv(DATA, "runs_keep30.csv", [{"run": i + 1, "single": int(x), "rest": int(y), "counted": int(x + y), "linked_right": int(z)}
                                   for i, (x, y, z) in enumerate(zip(*mislink(k, e), count_linked(k)))])
    finish(out, "a2989_main.json")

    # ---- 図 ----
    import matplotlib.patheffects as pe
    edge = [pe.Stroke(linewidth=4, foreground=INK), pe.Normal()]
    fig, ax = plt.subplots(figsize=(8, 4.5))
    for j, (dx, nm, c, h, lb) in enumerate(((-.2, "linked_right", BLUE, None, "まちがいなくつないだ数"), (.2, "counted", LIGHT, "///", "つなぎまちがいがあるときに数えた器の数"))):
        bs = [M[key(p)][nm] for p in KEEPS]; x = np.arange(3) + dx
        ax.bar(x, [b["mean"] for b in bs], .38, color=c, hatch=h, edgecolor=INK if h else c, lw=.8, label=lb)
        ax.errorbar(x, [b["mean"] for b in bs], err(bs), fmt="none", ecolor=INK, lw=1.2, capsize=3)
        for a, b in zip(x, bs): ax.text(a, b["mean"] + 7, r2(b["mean"], 1), ha="center", fontsize=10, bbox=dict(fc="white", ec="none", pad=.8))
    ax.axhline(200, color=GRAY, lw=2, label="本当の数（200個）", zorder=0)
    ax.set_xticks(range(3)); ax.set_xticklabels(["残る10%", "残る30%", "残る60%"]); ax.set_ylim(0, 410); ax.set_ylabel("器の数（個）")
    ax.legend(frameon=False, fontsize=9.5, loc="upper left"); ax.set_title("残る10%では200個より少なく、30%と60%では多い")
    save(fig, "a2989_three_keeps.png", SRC + "。気づかない分2割・まとめまちがい5%。2,000回の平均。黒い線は平均の幅")

    fig, ax = plt.subplots(figsize=(8, 4.5)); x = [100 * p for p in KS]; cr = out["cross_keep"]["counted_pct"]
    ax.axhline(200, color=GRAY, lw=2, label="本当の数（200個）")
    ax.plot(x, ys, color=LIGHT, lw=2.6, path_effects=edge, label="つなぎまちがいがあるときに数えた器の数")
    ax.plot(x, [r["linked_right_mean"] for r in rows], color=BLUE, lw=2.2, ls="--", label="まちがいなくつないだ数")
    ax.axvline(cr, color=INK, lw=1, ls=":"); ax.text(cr + .8, 60, f"この置き方の平均は、約{r2(cr, 0)}%で200個をまたぐ", fontsize=10)
    ax.text(cr - .8, 385, "← 200個より少ない", fontsize=10, ha="right"); ax.text(cr + .8, 385, "200個より多い →", fontsize=10)
    ax.set_xlabel("残る割合（%）"); ax.set_ylabel("器の数（個）"); ax.set_ylim(0, 410); ax.set_xlim(9, 61); ax.legend(frameon=False, fontsize=9.5, loc="lower right", bbox_to_anchor=(1, .17))
    ax.set_title("同じまちがい方でも、残る割合で多い・少ないが入れかわる（平均）")
    save(fig, "a2989_by_keep.png", SRC + "。気づかない分2割・まとめまちがい5%。残る割合は2%きざみ、2,000回の平均")

    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.axhline(200, color=GRAY, lw=2, label="本当の数（200個）")
    for w, ls, mk in ((0, "-", "o"), (5, "--", "s"), (10, "-.", "^"), (20, ":", "D")):
        g = [r for r in grid if r["wrong_pct"] == w]
        ax.plot([r["miss_pct"] for r in g], [r["counted_mean"] for r in g], color=INK, lw=.9, ls=ls, marker=mk, ms=7, mfc=LIGHT, mec=INK, label=f"まとめまちがい {w}%")
    ax.set_xlabel("同じ器のかけらと気づかない分（%）"); ax.set_ylabel("数えた器の数（個）"); ax.set_ylim(140, 330); ax.legend(frameon=False, fontsize=9.5, loc="upper left")
    ax.set_title("残る30%では、気づかない分が1割前後で200個をまたぐ")
    save(fig, "a2989_by_mistakes.png", SRC + "。残る割合30%、2,000回の平均。縦軸は140個から")


if __name__ == "__main__":
    main()
