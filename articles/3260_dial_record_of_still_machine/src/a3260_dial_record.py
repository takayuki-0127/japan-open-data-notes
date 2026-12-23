"""3260 ずれのない機械の設定の記録だけを見ると、毎回全部直す決まりと2割直す決まりとで、500個のうちに設定は端から端までいくつずつ動いて見えるのか？（設定の直しすぎ）

共通の場（場の種3249）の、1〜500個目を作ったときの設定（始めの0も入れる）の最大−最小を数える。
全部直す側は式で決まるので、式と数えた値を分けて並べる。場面の種は使っていない。
"""
import json
from math import erf, sqrt
import numpy as np
from common import (make_noise, still, wander, make, mean_band, ratio_band, q_inv, field_check, rounded, round_half_up,
                    FIELD_EXPECTED, ITEMS, RES, DATA, save, plt, BLUE, ORANGE, BROWN, GRAY, INK)

SRC = "出典：作成者が置いた架空の機械と品（記事3260。乱数の種 3249）"
SEEDS = range(324901, 324906)


def band(v, k=1.0):
    """回ごとの値なら平均と幅、3つ組ならそのまま。k を掛けて並びで返す"""
    return [k * x for x in (v if isinstance(v, tuple) else mean_band(v))]


def low_mid_high(v):
    """回ごとの値の10・50・90%点"""
    return [float(q_inv(v, q)) for q in (.1, .5, .9)]


def flat(d):
    """値・幅の下・幅の上の並びを、csv の3列に開く"""
    out = {}
    for k, v in d.items():
        if isinstance(v, list):
            out[k], out[k + "_low"], out[k + "_high"] = v
        else:
            out[k] = v
    return out


def wcsv(path, rows):
    rows = [flat(r) for r in rows]
    with open(path, "w", encoding="utf-8") as f:
        ks = list(rows[0]); f.write(",".join(ks) + "\n")
        for x in rows:
            f.write(",".join(f"{x[k]:.6f}" if isinstance(x[k], float) else str(x[k]) for k in ks) + "\n")


def lab(v, nd=2):
    """図の数字：四捨五入で小数 nd 桁。負の符号は−"""
    return f"{round_half_up(round(v, 9), nd):.{nd}f}".replace("-", "−")


def bars(ax, x, trio, **k):
    """幅［値・下・上］を細い線で描く"""
    v, lo, hi = trio
    ax.errorbar(x, v, [[v - lo], [hi - v]], color=INK, lw=1, capsize=3, zorder=5, **k)


def checked():
    got = rounded(field_check())
    return {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}


def dump(name, out):
    with open(RES / name, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)


def width(a):
    """端から端［回］"""
    return a.max(0) - a.min(0)


def dial(z, m, *rule, **k):
    return make(z, m, *rule, **k)["dial"]


def rule_width(n=ITEMS):
    """式：全部直すときの端から端の平均。n−1個のばらつきと始めの0の、最大の平均の2倍（左右対称なので）"""
    h = .0005; x = np.arange(0, 9, h) + h / 2
    f = np.array([.5 * (1 + erf(v / sqrt(2))) for v in x])
    return float(2 * h * (1 - f ** (n - 1)).sum())


def wider(a, b):
    """動かない機械の記録 a の方が、別の回の、動く機械の記録 b より広い割合。同じ回どうしはばらつきが同じなので、1回ずらして組にする"""
    return band(a > np.roll(b, 1), 100)


def main():
    out = {"field_check": checked()}
    z, s0, w = make_noise(), still(), wander()
    A, B = dial(z, s0, 1), dial(z, s0, .2); a, b = width(A), width(B)
    out["main"] = {"all": band(a), "fifth": band(b), "times": band(ratio_band(a, b)), "all_rule": rule_width(),
                   "all_q10_q50_q90": low_mid_high(a), "fifth_q10_q50_q90": low_mid_high(b),
                   "dial_sd_all": float(A[100:].std()), "dial_sd_fifth": float(B[100:].std()), "dial_sd_all_rule": 1.0, "dial_sd_fifth_rule": sqrt(.2 / 1.8),
                   "all_is_minus_last_noise": bool(np.abs(A[1:] + z[:-1]).max() < 1e-9)}
    out["by_length"] = [{"items": n, "all": band(width(A[:n])), "all_rule": rule_width(n), "fifth": band(width(B[:n])),
                         "times": band(ratio_band(width(A[:n]), width(B[:n])))} for n in (20, 50, 100, 200, 500)]
    wcsv(RES / "by_length.csv", out["by_length"])
    trace = {"all": A[:, 0].copy(), "fifth": B[:, 0].copy()}; del A, B
    trace["moving_fifth"] = dial(z[:, :1], w[:, :1], .2)[:, 0]; trace["machine_moving"] = w[:, 0].copy()
    wcsv(DATA / "dial_run1.csv", [{"item": i + 1, **{k: float(v[i]) for k, v in trace.items()}} for i in range(ITEMS)])
    out["other_rules"] = [{"rule": nm, "width": band(width(dial(z, s0, *r)))} for nm, r in
                          (("毎回5%", (.05,)), ("毎回1割", (.1,)), ("毎回2割", (.2,)), ("毎回半分", (.5,)), ("毎回全部", (1,)),
                           ("±2を越えたら全部", (1, 2)), ("±3を越えたら全部", (1, 3)))]
    wcsv(RES / "other_rules.csv", out["other_rules"])
    # ---- 動く機械の記録 ----
    out["moving"] = []
    for d in (.02, .05, .1, .2):
        v = wander(d); p, q = width(dial(z, v, 1)), width(dial(z, v, .2))
        out["moving"].append({"size": d, "all": band(p), "fifth": band(q), "machine": band(width(v)), "still_all_wider_than_moving_all_pct": wider(a, p),
                              "still_all_wider_than_moving_fifth_pct": wider(a, q), "still_fifth_wider_than_moving_fifth_pct": wider(b, q)})
    wcsv(RES / "moving.csv", out["moving"])
    out["shapes"] = {}
    for s in ("flat", "tails", "alike"):
        y = make_noise(shape=s); p, q = width(dial(y, s0, 1)), width(dial(y, s0, .2))
        out["shapes"][s] = {"all": band(p), "fifth": band(q), "times": band(ratio_band(p, q))}
    out["remake"] = []
    for s in SEEDS:
        y = make_noise(s); p, q = width(dial(y, s0, 1)), width(dial(y, s0, .2))
        out["remake"].append({"seed": s, "all": band(p), "fifth": band(q), "times": band(ratio_band(p, q))})
    dump("a3260_main.json", out)

    # ---- 図1 ----
    fig, ax = plt.subplots(2, 1, figsize=(9.4, 5.6), sharex=True, sharey=True); x = np.arange(1, ITEMS + 1)
    for q, k, c, nm in ((ax[0], "all", ORANGE, "毎回、外れの全部を直す"), (ax[1], "fifth", BLUE, "毎回、外れの2割を直す")):
        t = trace[k]; q.plot(x, t, color=c, lw=.9, label=nm); q.axhline(0, color=INK, ls="-", lw=1, label="機械のずれ（ずっと0）" if k == "all" else None)
        for e in (t.max(), t.min()): q.axhline(e, color=INK, ls=":", lw=1)
        q.set_ylim(-4.6, 5.6); q.set_ylabel("設定"); q.text(498, t.max() + .15, f"端から端 {lab(t.max() - t.min())}", ha="right", fontsize=10)
        q.legend(frameon=False, fontsize=9.5, loc="upper left", ncol=2)
    ax[1].set_xlabel("何個目の品か"); ax[1].set_xlim(0, 500)
    fig.suptitle("機械は一度も動いていないのに、設定の記録は動き続ける（1回目の500個）", y=.98, fontsize=12.5); fig.tight_layout()
    save(fig, "a3260_dial_record_run1.png", SRC)
    # ---- 図2 ----
    fig, ax = plt.subplots(figsize=(8.8, 4.4)); L = out["by_length"]; xs = np.arange(len(L))
    ax.plot(xs, [r["all_rule"] for r in L], color=GRAY, lw=6, alpha=.6, label="全部直すときの式")
    for k, c, nm in (("all", ORANGE, "全部直す（数えた値）"), ("fifth", BLUE, "2割直す（数えた値）")):
        ax.plot(xs, [r[k][0] for r in L], color=c, marker="o", ms=7, label=nm)
        for i, r in enumerate(L): ax.text(i, r[k][0] + .27, lab(r[k][0]), ha="center", fontsize=10)
    ax.set_xticks(xs); ax.set_xticklabels([f"{r['items']}個" for r in L]); ax.set_ylim(0, 8); ax.set_xlabel("記録の長さ"); ax.set_ylabel("設定の端から端（10,000回の平均）")
    ax.legend(frameon=False, fontsize=9.5, loc="upper left", ncol=3); ax.set_title("同じ機械・同じ決まりでも、記録が長いほど広く動いて見える（ずれのない機械）", fontsize=12)
    save(fig, "a3260_wider_with_length.png", SRC + "。幅は点より小さい")
    # ---- 図3 ----
    M = {r["size"]: r for r in out["moving"]}
    items = [("ずれなし\n全部", out["main"]["all"], ORANGE, 0), ("動く0.02\n全部", M[.02]["all"], ORANGE, 1), ("動く0.2\n全部", M[.2]["all"], ORANGE, 1),
             ("ずれなし\n2割", out["main"]["fifth"], BLUE, 0), ("動く0.02\n2割", M[.02]["fifth"], BLUE, 1), ("動く0.2\n2割", M[.2]["fifth"], BLUE, 1),
             ("動く0.02\n機械のずれ", M[.02]["machine"], BROWN, 1), ("動く0.2\n機械のずれ", M[.2]["machine"], BROWN, 1)]
    fig, ax = plt.subplots(figsize=(10, 4.6)); pos = [0, 1, 2, 3.5, 4.5, 5.5, 7, 8]
    for p, (nm, v, c, h) in zip(pos, items):
        ax.bar(p, v[0], .66, color="white" if h else c, edgecolor=c, hatch="///" if h else None); bars(ax, p, v); ax.text(p, v[2] + .17, lab(v[0]), ha="center", fontsize=10)
    ax.set_xticks(pos); ax.set_xticklabels([i[0] for i in items], fontsize=9.5); ax.set_ylim(0, 12.8); ax.set_ylabel("端から端（10,000回の平均）")
    from matplotlib.patches import Patch
    ax.legend(handles=[Patch(color=ORANGE, label="設定：毎回全部直す"), Patch(color=BLUE, label="設定：毎回2割直す"), Patch(color=BROWN, label="機械のずれそのもの"),
                       Patch(facecolor="white", edgecolor=INK, hatch="///", label="斜線：動く機械")], frameon=False, fontsize=9.5, ncol=4, loc="upper left")
    ax.set_title("直し方が違うか動きが小さいと、設定の幅だけでは機械が動いたか分からない（500個）", fontsize=12)
    save(fig, "a3260_still_or_moving.png", SRC)


if __name__ == "__main__":
    main()
