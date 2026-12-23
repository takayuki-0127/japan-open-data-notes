"""3410 両隣の2つだけが見える輪で、灯りを10個から60個に増やすと、強さ2のそろい具合はいくつからいくつに落ちるのか？（点滅のそろい）

共通の場（場の種3405）の灯りを頭から10〜100個使って輪に並べ、両隣の2つの平均に合わせる。場面の種は使わない。
ねじれ＝終わりの時刻に、隣との角度の差（−180〜180度）を輪に沿って足した合計が、0でなく1回り以上になっていること。
"""
import json
from common import *

SRC = "出典：作成者が置いた架空の灯りの場（乱数の種 %s）"
REMAKES = (340501, 340502, 340503, 340504, 340505)


def band(v):
    return dict(zip(("mean", "low", "high"), mean_band(v)))


def rband(p, q):
    return dict(zip(("ratio", "low", "high"), ratio_band(p, q)))


def spreadout(v):
    """1回ごとの振れ：標準偏差と、5%・50%・95%の点"""
    return {"sd": float(np.std(v, ddof=1)), "q05": float(q_inv(v, .05)), "q50": float(q_inv(v, .5)), "q95": float(q_inv(v, .95))}


def flat(prefix, d):
    return {prefix + "_" + k: v for k, v in d.items()}


def wcsv(path, rows):
    ks = list(rows[0])
    with open(path, "w", encoding="utf-8") as f:
        f.write(",".join(ks) + "\n")
        for r in rows:
            f.write(",".join("%.6f" % r[k] if isinstance(r[k], float) else str(r[k]) for k in ks) + "\n")


def start_results():
    got = rounded(field_check())
    return {"field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}}


def bars(ax, x, bs, key="mean", width=.6, nd=4, gap=.02, unit="", **kw):
    """幅つきの棒と、上に値"""
    m = [b[key] for b in bs]
    ax.bar(x, m, width, yerr=[[b[key] - b["low"] for b in bs], [b["high"] - b[key] for b in bs]],
           error_kw={"ecolor": INK, "elinewidth": 1, "capsize": 3}, **kw)
    for i, b in zip(x, bs):
        ax.text(i, b["high"] + gap, ("%%.%df" % nd) % round_half_up(b[key], nd) + unit, ha="center", fontsize=9)


SRC = SRC % "3405"
NS = (10, 20, 30, 40, 60, 100)


def twist(end):
    d = np.roll(end, -1, 0) - end
    return np.rint(((d + np.pi) % (2 * np.pi) - np.pi).sum(0) / (2 * np.pi)).astype(int)


def go(z, a, n, K=2.0, see="ring", spread=SPREAD, seconds=60):
    o = shine(spread * z[:n], a[:n], K, see, seconds=seconds)
    return settled(o["level"]), o["end"]


def pair(name, z, a, K=2.0, **kw):
    """10個と60個の組"""
    p, q = (go(z, a, n, K, **kw)[0] for n in (10, 60))
    return {"name": name, "strength": float(K), **flat("n10", band(p)), **flat("n60", band(q)), **rband(q, p)}, p, q


def main():
    out = start_results(); z, a = make_field()
    by_n, keep = [], {}
    for n in NS:
        v, e = go(z, a, n); keep[n] = v, e
        by_n.append({"lights": n, **flat("ring", {**band(v), **spreadout(v)}), **flat("all", band(go(z, a, n, see="all")[0])), **flat("none", band(go(z, a, n, 0.0)[0]))})
    v10, v60 = keep[10][0], keep[60][0]; w10 = twist(keep[10][1])
    out["main"] = {"n10": {**band(v10), **spreadout(v10)}, "n60": {**band(v60), **spreadout(v60)}, **rband(v60, v10), "n60_over_floor": by_n[4]["ring_mean"] / by_n[4]["none_mean"],
                   "n10_over_0.9_pct": float(100 * (v10 > .9).mean()), "n10_under_0.5_pct": float(100 * (v10 < .5).mean()), "runs_n60_higher_pct": float(100 * (v60 > v10).mean())}
    rem = [pair(str(s), *make_field(s))[0] for s in REMAKES]
    out["remake"] = {k: [min(r[k] for r in rem), max(r[k] for r in rem)] for k in ("n10_mean", "n60_mean", "ratio")}
    # ねじれ
    tw = []
    for n, K, sp in ((10, 2., .5), (10, 4., .5), (10, 8., .5), (10, 2., 0.), (60, 2., .5), (60, 8., .5)):
        v, e = go(z, a, n, K, spread=sp); w = twist(e) != 0
        tw.append({"lights": n, "strength": K, "speed_spread": sp, "twisted_pct": float(100 * w.mean()), **flat("twisted", band(v[w])), **flat("flat", band(v[~w]))})
    # 強さ
    ks, base = [], None
    for K in (0., 1., 2., 4., 8.):
        r, p, q = pair("強さ%g" % K, z, a, K); ks.append(r)
        if K == 2:
            base = p, q
        if K > 2:
            r = {"strength": K, "n10_diff": band(p - base[0]), "n60_diff": band(q - base[1])}; out.setdefault("minus_strength2", []).append(r)
    # 何個離れているか
    far = []
    for n in (10, 60):
        e = keep[n][1]
        far += [{"lights": n, "apart": d, "cos": float(np.cos(np.roll(e, d, 0) - e).mean())} for d in ((1, 2, 3, 4, 5) if n == 10 else (1, 2, 3, 4, 5, 7, 10, 15, 20, 25, 30))]
    # 置き方を替える
    var = [pair("主", z, a)[0], pair("端のある1列", z, a, see="line")[0], pair("120秒", z, a, seconds=120)[0], pair("300秒", z, a, seconds=300)[0],
           pair("速さのばらつき0.3", z, a, spread=.3)[0], pair("始めの角度を全部そろえる", z, 0 * a)[0]]
    for s, n in (("flat", "速さの形：均しい"), ("camps", "速さの形：速い組と遅い組"), ("tails", "速さの形：散らばりの大きい灯りがまざる")):
        var.append(pair(n, make_field(shape=s)[0], a)[0])
    out.update(by_lights=by_n, twist=tw, by_strength=ks, by_distance=far, variants=var)

    json.dump(out, open(RES / "a3410_main.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    wcsv(RES / "by_lights.csv", by_n); wcsv(RES / "by_strength.csv", ks); wcsv(RES / "twist.csv", tw); wcsv(RES / "variants.csv", var); wcsv(RES / "remake.csv", rem)
    wcsv(DATA / "by_distance.csv", far)
    wcsv(DATA / "runs.csv", [{"run": i + 1, "n10": float(v10[i]), "n10_twist": int(w10[i]), "n60": float(v60[i])} for i in range(RUNS)])

    # 図1：個数
    fig, ax = plt.subplots(figsize=(8.4, 4.5))
    for key, col, mk, ls, lab in (("all", BLUE, "s", "-", "全部が見える・強さ2"), ("ring", ORANGE, "o", "-", "両隣だけが見える輪・強さ2"), ("none", INK, ".", ":", "だれも合わせない（強さ0）")):
        y = np.array([r[key + "_mean"] for r in by_n]); er = [y - [r[key + "_low"] for r in by_n], np.array([r[key + "_high"] for r in by_n]) - y]
        ax.errorbar(NS, y, er, color=col, marker=mk, ls=ls, lw=1.6 if key != "none" else 1.1, ecolor=INK, elinewidth=1, capsize=3, label=lab)
    for n, r in zip(NS, by_n):
        ax.text(n + 1, r["ring_mean"] + .035, "%.4f" % round_half_up(r["ring_mean"], 4), fontsize=9)
    ax.set_xticks(NS); ax.set_xlim(5, 108); ax.set_ylim(0, 1.05); ax.set_xlabel("灯りの個数"); ax.set_ylabel("そろい具合（0〜1）")
    ax.legend(frameon=False, fontsize=9, loc="center right", bbox_to_anchor=(1, .72)); ax.set_title("両隣だけの輪は個数を増やすと落ち、全部が見えればほとんど落ちない")
    save(fig, "a3410_by_lights.png", SRC + "。1,000回の平均")

    # 図2：10個の内わけ
    fig, ax = plt.subplots(figsize=(8.4, 4.2)); b = np.arange(0, 1.01, .05)
    _, _, ps = ax.hist([v10[w10 == 0], v10[w10 != 0]], bins=b, stacked=True, color=[ORANGE, "white"], edgecolor=ORANGE, label=["ねじれの残らない回", "ねじれの残った回"])
    for q in ps[1]:
        q.set_hatch("////")
    ax.axvline(v10.mean(), color=INK, ls=":", lw=1.4); ax.text(v10.mean() - .01, ax.get_ylim()[1] * .96, "平均 %.4f" % round_half_up(v10.mean(), 4), ha="right", fontsize=10)
    ax.set_xlim(0, 1); ax.set_xlabel("1回のそろい具合（0〜1）"); ax.set_ylabel("回の数（1,000回のうち）"); ax.legend(frameon=False, fontsize=9, loc="upper left")
    ax.set_title("10個の輪：よくそろう回と、ねじれの残った回がまざる")
    save(fig, "a3410_ten_lights.png", SRC + "。両隣だけが見える輪・強さ2")

    # 図3：強さ（上：10個、下：60個）
    fig, axes = plt.subplots(1, 2, figsize=(9.4, 4.2), sharey=True); x = np.arange(len(ks))
    for ax, n in zip(axes, (10, 60)):
        bars(ax, x, [{k: r["n%d_%s" % (n, k)] for k in ("mean", "low", "high")} for r in ks], color=ORANGE)
        ax.set_xticks(x); ax.set_xticklabels(["%g" % r["strength"] for r in ks]); ax.set_xlabel("合わせる強さ"); ax.set_title("%d個の輪" % n, fontsize=12); ax.set_ylim(0, 1)
    axes[0].set_ylabel("そろい具合（0〜1）"); fig.suptitle("10個では強さ8が強さ2より低く、60個では強くするほど上がる", y=1.0)
    save(fig, "a3410_by_strength.png", SRC + "。両隣だけが見える輪・1,000回の平均", y=-.04)

    # 図4：離れた灯り
    fig, ax = plt.subplots(figsize=(8.4, 4.0)); f60 = [r for r in far if r["lights"] == 60]
    ax.plot([r["apart"] for r in f60], [r["cos"] for r in f60], "o-", color=ORANGE, label="60個の輪・強さ2"); ax.axhline(0, color=INK, ls=":", lw=1)
    ax.set_ylim(-.1, 1); ax.set_xlabel("何個離れているか（30個が真向かい）"); ax.set_ylabel("角度の近さ（1＝同じ、0＝近いとも遠いとも言えない）", fontsize=9)
    ax.legend(frameon=False, fontsize=9); ax.set_title("60個の輪：隣とはそろい、離れるほどそろわない")
    save(fig, "a3410_by_distance.png", SRC + "。60秒の時点。角度の差の cos の平均")
    print(json.dumps(out["main"], ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
