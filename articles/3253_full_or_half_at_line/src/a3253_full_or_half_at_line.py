"""3253 0.2ずつ動く機械で、線±3を越えたときに外れの全部を直すのと半分だけ直すのとで、散らばりは何%違うのか？（設定の直しすぎ）

共通の場（場の種3249）の10,000回をそのまま使う。同じ回どうしで、全部直す決まりと半分直す決まりの散らばりを比べる。
場面の種は使わない。
"""
import json
from common import *

SRC = "出典：作成者が置いた架空の場（乱数の種 3249）"
SEEDS = [324901, 324902, 324903, 324904, 324905]


def L3(t, k=1):
    """（値・幅の下・幅の上）を k 倍した列にする"""
    return [float(k * v) for v in t]


def flat_row(name, d):
    o = {"case": name}
    for k, v in d.items():
        if isinstance(v, list):
            o[k], o[k + "_low"], o[k + "_high"] = v
        else:
            o[k] = v
    return o


def wcsv(path, rows):
    with open(path, "w", encoding="utf-8") as f:
        ks = list(rows[0]); f.write(",".join(ks) + "\n")
        for x in rows:
            f.write(",".join(f"{x[k]:.6f}" if isinstance(x[k], float) else str(x[k]) for k in ks) + "\n")


def lab(v, nd=2):
    """図の数字：四捨五入（round half up）で小数 nd 桁。負の符号は−"""
    return f"{round_half_up(v, nd):.{nd}f}".replace("-", "−")


def checked():
    got = rounded(field_check())
    return {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}


def dump(name, out):
    with open(RES / name, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)


def back_and_forth(R):
    """直した所だけで、直す前と直した次の1個の、狙いの外れの大きさ。遠ざけた割合の幅は回を1つの単位にする"""
    T = R["turn"][:-1]; bf, af = np.abs(R["aim"][:-1]), np.abs(R["aim"][1:]); n = T.sum(0)
    far = ((af > bf) & T).sum(0)
    return {"before": L3(ratio_band((bf * T).sum(0), n)), "after": L3(ratio_band((af * T).sum(0), n)), "farther_pct": L3(ratio_band(far, n), 100)}


def compare(z, m, line=LINE, why=False):
    d = {}; S = {}
    for nm, g in (("all", 1), ("half", .5)):
        R = make(z, m, g, line); S[nm] = square(R["out"])
        d[nm + "_spread"] = L3(spread_band(S[nm])); d[nm + "_turns"] = L3(mean_band(R["turn"].sum(0)))
        if why:
            d.update({f"{nm}_{k}": v for k, v in back_and_forth(R).items()})
        del R
    r = spread_ratio(S["half"], S["all"]); d["half_minus_all_pct"] = [100 * (v - 1) for v in r]
    return d


def main():
    out = {"field_check": checked()}
    z, w = make_noise(), wander(); out["main"] = compare(z, w, why=True)
    # ---- 線±3のまま、直す割合を変える ----
    shares = []
    for g in (.1, .2, .3, .4, .5, .6, .7, .8, .9, 1.0):
        R = make(z, w, g, LINE); shares.append(flat_row(f"{round(g * 100)}%", {"share": g, "spread": L3(spread_band(square(R["out"]))), "turns": L3(mean_band(R["turn"].sum(0)))}))
    del R
    out["shares"] = shares; wcsv(DATA / "by_share.csv", shares)
    # ---- 機械を変える ----
    mach = []
    for d in (0, .05, .1, .2, .3, .5, .7, 1, 1.1, 1.5, 2):
        mach.append(flat_row(f"動き{d:g}", {"kind": "wander", "size": float(d), **compare(z, wander(d) if d else still(), why=True)}))
    for r in (.05, .08, .1, .2):
        mach.append(flat_row(f"同じ向きに{r:g}", {"kind": "drift", "size": r, **compare(z, drift(r), why=True)}))
    out["machines"] = mach; wcsv(DATA / "by_machine.csv", mach)
    # ---- 線・ばらつきの形・作り直し ----
    rows = [flat_row(f"線±{l}", compare(z, w, l)) for l in (1, 2, 3, 4, 5, 6, 8)]
    del z
    for sh, nm in (("flat", "均しいばらつき"), ("tails", "時々大きいばらつき"), ("alike", "隣どうしが似るばらつき")):
        rows.append(flat_row(nm, compare(make_noise(shape=sh), w)))
    del w
    out["cases"] = rows; wcsv(RES / "cases.csv", rows)
    out["remake"] = [flat_row(str(s), compare(make_noise(s), wander(seed=s))) for s in SEEDS]
    dump("a3253_main.json", out)

    # ---- 図1：直す割合 ----
    fig, ax = plt.subplots(figsize=(8.5, 4.4)); xs = [100 * s["share"] for s in shares]; ys = [s["spread"] for s in shares]
    ax.plot(xs, ys, "-", color=GRAY, lw=1, zorder=1)
    ax.plot(xs[:-1], ys[:-1], "o", color=PURPLE, ms=8, label="線を越えたら一部だけ直す"); ax.plot(xs[-1:], ys[-1:], "o", color=GREEN, ms=9, label="線を越えたら全部直す")
    for x, y in zip(xs, ys):
        ax.text(x + (4.5 if x < 25 else 0), y + .02, lab(y, 4), ha="center", fontsize=9)
    ax.set_ylim(1.2, 1.65); ax.set_xticks(xs); ax.set_xlabel("線±3を越えたとき、外れの何%を直すか"); ax.set_ylabel("散らばり（1個ごとのばらつき＝1）")
    ax.legend(frameon=False, fontsize=9.5, loc="upper left"); ax.set_title("動き0.2の機械では、4割のあたりがいちばん小さい", fontsize=12)
    save(fig, "a3253_by_share.png", SRC + "。1個ごとに0.2動く機械、500個×10,000回。縦の軸は1.2から")

    # ---- 図2：機械ごとの差 ----
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.4), sharey=True, gridspec_kw={"width_ratios": [11, 5]})
    for ax, kd, xl in ((axes[0], "wander", "1個ごとのでたらめな動き"), (axes[1], "drift", "1個ごとの同じ向きのずれ")):
        q = [m for m in mach if m["kind"] == kd]
        for j, m in enumerate(q):
            v, lo, hi = (m["half_minus_all_pct" + e] for e in ("", "_low", "_high"))
            ax.bar(j, v, .62, color="white", edgecolor=INK, lw=1.1, label="半分の散らばりは全部より何%違うか" if j == 0 else None)
            ax.plot([j, j], [lo, hi], color=INK, lw=1); ax.text(j, v + (.6 if v > 0 else -.6), lab(v), ha="center", va="bottom" if v > 0 else "top", fontsize=8)
        ax.axhline(0, color=INK, ls=":", lw=1.2); ax.set_xticks(range(len(q))); ax.set_xticklabels([f"{m['size']:g}" for m in q]); ax.set_xlabel(xl)
    axes[0].set_ylim(-20, 17); axes[0].set_ylabel("差（%）。0より下なら半分の方が小さい"); axes[0].legend(frameon=False, fontsize=9, loc="upper left")
    fig.suptitle("線±3では、動きが小さいと半分、大きいと全部の方が散らばりが小さい", fontsize=12); fig.tight_layout()
    save(fig, "a3253_by_machine.png", SRC + "。線±3、500個×10,000回")

    # ---- 図3：直す前と直した後 ----
    m = out["main"]; fig, ax = plt.subplots(figsize=(8.5, 4.4))
    for j, (k, c, nm) in enumerate((("all", GREEN, "線を越えたら全部直す"), ("half", PURPLE, "線を越えたら半分だけ直す"))):
        a, b = m[k + "_before"][0], m[k + "_after"][0]
        ax.bar(j * 2.6, a, .8, color="white", edgecolor=c, hatch="///", label=nm + "：直す前"); ax.bar(j * 2.6 + .9, b, .8, color=c, label=nm + "：直した次の1個")
        ax.text(j * 2.6, a + .03, lab(a, 4), ha="center", fontsize=10); ax.text(j * 2.6 + .9, b + .03, lab(b, 4), ha="center", fontsize=10)
        ax.text(j * 2.6 + .45, 2.12, f"狙いを遠ざけた直し {lab(m[k + '_farther_pct'][0])}%", ha="center", fontsize=10)
    ax.set_xticks([.45, 3.05]); ax.set_xticklabels(["全部直す", "半分だけ直す"]); ax.set_ylim(0, 3); ax.set_ylabel("狙いの外れの大きさ（直した所の平均）")
    ax.legend(frameon=False, fontsize=9, loc="upper center", ncol=2); ax.set_title("直す前と、直した次の1個の、狙いの外れの大きさ", fontsize=12)
    save(fig, "a3253_before_after.png", SRC + "。1個ごとに0.2動く機械、線±3、500個×10,000回")


if __name__ == "__main__":
    main()
