"""3259 設定を1刻みでしか回せない機械では、2割直す決まりの散らばりは、細かく回せるときの何倍になるのか？（設定の直しすぎ）

共通の場（場の種3249）の、でたらめに動く機械（0.2）を毎回2割直す。回す量を刻みへ四捨五入して端数を捨てる回し方と、
端数を覚えておき、本来の設定にいちばん近い刻みに合わせる回し方を、同じ回で比べる。場面の種は使っていない。
"""
import json
import numpy as np
from common import (make_noise, still, wander, drift, jump, make, square, spread_band, spread_ratio, mean_band,
                    field_check, rounded, round_half_up, FIELD_EXPECTED, RES, DATA, save, plt, BLUE, BROWN, INK)

SRC = "出典：作成者が置いた架空の機械と品（記事3259。乱数の種 3249）"
SEEDS = range(324901, 324906)


def band(v, k=1.0):
    """回ごとの値なら平均と幅、3つ組ならそのまま。k を掛けて並びで返す"""
    return [k * x for x in (v if isinstance(v, tuple) else mean_band(v))]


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


def short(R):
    """記録を、回ごとの数に縮める"""
    return {"sq": square(R["out"]), "turns": R["turn"].sum(0), "aim_sq": square(R["aim"])}


def compare(z, m, step=1.0, share=.2):
    """細かく回す・端数を捨てる・端数を覚える、の散らばりと、同じ回で対にした倍"""
    F, D, K = short(make(z, m, share)), short(make(z, m, share, step=step)), short(make(z, m, share, step=step, keep=True))
    return {"fine": band(spread_band(F["sq"])), "drop": band(spread_band(D["sq"])), "keep": band(spread_band(K["sq"])),
            "drop_times": band(spread_ratio(D["sq"], F["sq"])), "keep_times": band(spread_ratio(K["sq"], F["sq"])),
            "drop_over_keep": band(spread_ratio(D["sq"], K["sq"])), "drop_turns": band(D["turns"]), "keep_turns": band(K["turns"]),
            "aim_spread": [float(np.sqrt(X["aim_sq"].mean())) for X in (F, D, K)]}


def main():
    out = {"field_check": checked()}
    z, w = make_noise(), wander()
    out["main"] = compare(z, w); aim3 = out["main"].pop("aim_spread")
    out["main"].update(dict(zip(("aim_spread_fine", "aim_spread_drop", "aim_spread_keep"), aim3)))
    D = make(z, w, step=1.0); t = D["turn"]; hit = np.abs(D["out"])
    out["how_drop_turns"] = {"smallest_miss_when_turned": float(hit[t].min()), "largest_miss_when_not_turned": float(hit[~t].max()),
                             "one_step_pct": float(100 * (hit[t] < 7.5).mean())}
    trace = {"machine": w[:, 0], "fine": make(z[:, :1], w[:, :1])["dial"][:, 0], "drop": D["dial"][:, 0],
             "keep": make(z[:, :1], w[:, :1], step=1.0, keep=True)["dial"][:, 0]}; del D, t, hit
    wcsv(DATA / "dial_run1.csv", [{"item": i + 1, **{k: float(v[i]) for k, v in trace.items()}} for i in range(500)])

    def rows(items, name):
        r = []
        for nm, a in items:
            c = compare(*a[:2], **a[2]); c.pop("aim_spread"); r.append({"case": nm, **c})
        wcsv(RES / name, r); return r
    out["by_step"] = rows([(str(s), (z, w, dict(step=s))) for s in (.1, .25, .5, 1.0, 2.0, 3.0)], "by_step.csv")
    s0 = still()
    out["cases"] = rows([("動く0.2・2割（主な場）", (z, w, {})), ("動く0.1・2割", (z, wander(.1), {})), ("動く0.5・2割", (z, wander(.5), {})),
                         ("同じ向きに0.05・2割", (z, drift(), {})), ("急に2・2割", (z, jump(), {})), ("ずれなし・2割", (z, s0, {})),
                         ("ずれなし・2割・刻み2", (z, s0, dict(step=2.0))), ("動く0.2・1割", (z, w, dict(share=.1))),
                         ("動く0.2・半分", (z, w, dict(share=.5))), ("動く0.2・全部", (z, w, dict(share=1)))], "cases.csv")
    out["shapes"] = {s: {k: v for k, v in compare(make_noise(shape=s), w).items() if k != "aim_spread"} for s in ("flat", "tails", "alike")}
    out["remake"] = []
    for s in SEEDS:
        c = compare(make_noise(s), wander(seed=s)); out["remake"].append({"seed": s, "drop_times": c["drop_times"], "keep_times": c["keep_times"]})
    dump("a3259_main.json", out)

    look = {"fine": dict(color=BLUE, edgecolor=BLUE), "drop": dict(color="white", edgecolor=BLUE, hatch="///"), "keep": dict(color="white", edgecolor=BLUE, lw=1.6)}
    names = {"fine": "細かく回せる", "drop": "1刻み・端数を捨てる", "keep": "1刻み・端数を覚える"}
    # ---- 図1 ----
    q = out["main"]; fig, ax = plt.subplots(1, 2, figsize=(10, 4.3))
    for i, k in enumerate(names):
        ax[0].bar(i, q[k][0], .58, label=names[k], **look[k]); bars(ax[0], i, q[k]); ax[0].text(i, q[k][0] + .03, lab(q[k][0], 4), ha="center", fontsize=10.5)
        tv = [500.0] * 3 if k == "fine" else q[k + "_turns"]
        ax[1].bar(i, tv[0], .58, **look[k]); bars(ax[1], i, tv); ax[1].text(i, tv[0] + 9, lab(tv[0], 0 if k == "fine" else 1), ha="center", fontsize=10.5)
    for a, yl, tt, top in ((ax[0], "散らばり", "品の散らばり", 1.6), (ax[1], "設定が動いた回数（500個のうち）", "設定が動いた回数", 580)):
        a.set_xticks(range(3)); a.set_xticklabels(["細かく\n回せる", "端数を\n捨てる", "端数を\n覚える"]); a.set_ylim(0, top); a.set_ylabel(yl); a.set_title(tt, fontsize=12)
    ax[0].legend(frameon=False, fontsize=9, loc="upper left", ncol=2)
    fig.suptitle("1刻みでしか回せないとき（動く機械0.2・毎回2割）", y=1.0, fontsize=12.5); fig.tight_layout()
    save(fig, "a3259_drop_or_keep.png", SRC)
    # ---- 図2 ----
    fig, ax = plt.subplots(figsize=(9.6, 4.4)); x = np.arange(1, 501)
    ax.plot(x, -trace["machine"], color=BROWN, lw=1.6, label="ちょうど打ち消す設定（機械のずれの逆）")
    ax.step(x, trace["drop"], where="post", color=BLUE, lw=2, label="端数を捨てる"); ax.step(x, trace["keep"], where="post", color=BLUE, lw=1, ls=":", label="端数を覚える")
    ax.set_xlim(0, 500); ax.set_xlabel("何個目の品か"); ax.set_ylabel("設定"); hi = max(v.max() for v in (trace["drop"], trace["keep"], -trace["machine"]))
    ax.set_ylim(top=hi + 1.6); ax.legend(frameon=False, fontsize=9.5, ncol=3, loc="upper left")
    ax.set_title("端数を捨てると、設定は長く止まったままになる（1回目の500個）", fontsize=12)
    save(fig, "a3259_dial_trace.png", SRC)
    # ---- 図3 ----
    pick = ["動く0.2・2割（主な場）", "同じ向きに0.05・2割", "急に2・2割", "ずれなし・2割", "動く0.2・全部", "ずれなし・2割・刻み2"]
    fig, ax = plt.subplots(figsize=(9.4, 4.5))
    for j, p in enumerate(pick):
        c = next(c for c in out["cases"] if c["case"] == p); yy = len(pick) - 1 - j
        for k, dy, fc in (("drop_times", .13, "left"), ("keep_times", -.13, "none")):
            v = c[k]; ax.errorbar(v[0], yy + dy, xerr=[[v[0] - v[1]], [v[2] - v[0]]], color=INK, lw=1, capsize=2)
            ax.plot(v[0], yy + dy, "s" if k == "drop_times" else "o", color=BLUE, mfcalt="white", fillstyle=fc, ms=9, label={"drop_times": "端数を捨てる", "keep_times": "端数を覚える"}[k] if j == 0 else None)
            ax.text(v[0] + .006, yy + dy, lab(v[0], 4), va="center", fontsize=9)
    ax.axvline(1, color=INK, ls=":", lw=1); ax.text(1.001, 5.55, "細かく回せるときと同じ", fontsize=9)
    ax.set_yticks(range(len(pick))); ax.set_yticklabels(pick[::-1]); ax.set_ylim(-.5, 5.85); ax.set_xlim(.93, 1.24)
    ax.set_xlabel("散らばりが、細かく回せるときの何倍か（軸は0からではない）"); ax.legend(frameon=False, fontsize=9.5, loc="lower right")
    ax.set_title("どちらの回し方の散らばりが大きいかは、機械と直す割合で入れかわる", fontsize=12)
    save(fig, "a3259_order_flips.png", SRC + "。刻みは、書いていない行は1")


if __name__ == "__main__":
    main()
