"""3411 強さ2の100個で、両隣だけが見える輪、縦横の4つが見える格子、全部が見える並べ方とでは、そろい具合はそれぞれいくつなのか？（点滅のそろい）

共通の場（場の種3405）の同じ100個を、見える相手だけを替えて流す。強さは相手の数で割る（相手の平均に合わせる）。場面の種は使わない。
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
SEES = (("ring", "両隣だけが見える輪", ORANGE), ("grid", "縦横の4つが見える格子", GREEN), ("all", "全部が見える", BLUE))


def three(name, z, a, K=2.0, spread=SPREAD, **kw):
    v = {s: settled(shine(spread * z, a, K, s, **kw)["level"]) for s, _, _ in SEES}; r = {"name": name, "strength": float(K)}
    for s in v:
        r.update(flat(s, {**band(v[s]), "sd": float(v[s].std(ddof=1))}))
    r.update(flat("grid_minus_ring", band(v["grid"] - v["ring"]))); r.update(flat("all_minus_grid", band(v["all"] - v["grid"])))
    return r, v


def main():
    out = start_results(); z, a = make_field()
    r, v = three("主", z, a); g = v["grid"]
    out["main"] = {**r, **{s: spreadout(v[s]) for s in v}, "grid_under_0.5_pct": float(100 * (g < .5).mean()), "grid_over_0.8_pct": float(100 * (g > .8).mean()),
                   "runs_grid_above_all": int((g > v["all"]).sum()), "runs_ring_above_grid": int((v["ring"] > g).sum())}
    rem = [three(str(s), *make_field(s))[0] for s in REMAKES]
    out["remake"] = {k: [min(q[k] for q in rem), max(q[k] for q in rem)] for k in ("ring_mean", "grid_mean", "all_mean", "grid_minus_ring_mean", "all_minus_grid_mean")}
    ks = [r if K == 2 else three("強さ%g" % K, z, a, K)[0] for K in (0., .6, 1., 1.5, 2., 3., 4.)]
    add = three("割らずに足す（1つの相手あたり0.02）", z, a, .02, plain=True)[0]
    var = [r, add, three("120秒", z, a, seconds=120)[0], three("300秒", z, a, seconds=300)[0], three("速さのばらつき0.3", z, a, spread=.3)[0], three("始めの角度を全部そろえる", z, 0 * a)[0]]
    for s, n in (("flat", "速さの形：均しい"), ("camps", "速さの形：速い組と遅い組"), ("tails", "速さの形：散らばりの大きい灯りがまざる")):
        var.append(three(n, make_field(shape=s)[0], a)[0])
    out.update(by_strength=ks, variants=var)

    json.dump(out, open(RES / "a3411_main.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    wcsv(RES / "by_strength.csv", ks); wcsv(RES / "variants.csv", var); wcsv(RES / "remake.csv", rem)
    wcsv(DATA / "runs.csv", [{"run": i + 1, **{s: float(v[s][i]) for s in v}} for i in range(RUNS)])

    # 図1：1回ごとの散らばり
    fig, axes = plt.subplots(3, 1, figsize=(8.4, 6.2), sharex=True); b = np.arange(0, 1.001, .025)
    for ax, (s, n, c) in zip(axes, SEES):
        ax.hist(v[s], bins=b, color=c, label=n); ax.set_ylim(0, ax.get_ylim()[1] * 1.28); m = v[s].mean(); ax.axvline(m, color=INK, ls=":", lw=1.3); left = s == "all"
        ax.text(m + (-.03 if left else .012), ax.get_ylim()[1] * .88, "平均 %.4f" % round_half_up(m, 4), ha="right" if left else "left", fontsize=10)
        ax.legend(frameon=False, fontsize=9.5, loc="upper left" if s != "ring" else "upper right"); ax.set_ylabel("回の数")
    axes[2].set_xlim(0, 1); axes[2].set_xlabel("1回のそろい具合（0〜1）"); axes[0].set_title("強さ2の100個：格子だけ、展示ごとの振れが大きい")
    save(fig, "a3411_three_layouts.png", SRC + "。1,000回。縦の目もりは段ごとに違う", y=.03)

    # 図2：強さ
    fig, ax = plt.subplots(figsize=(8.4, 4.5)); x = [q["strength"] for q in ks]
    for (s, n, c), mk in zip(SEES, "o^s"):
        y = np.array([q[s + "_mean"] for q in ks]); ax.errorbar(x, y, [y - [q[s + "_low"] for q in ks], np.array([q[s + "_high"] for q in ks]) - y], color=c, marker=mk, lw=1.7, ecolor=INK, elinewidth=1, capsize=3, label=n)
    ax.axvline(2, color=INK, ls=":", lw=1); ax.set_xlim(-.1, 4.15); ax.set_ylim(0, 1.05); ax.set_xticks(x); ax.set_xticklabels(["%g" % q for q in x])
    ax.set_xlabel("合わせる強さ（点線は主な場の2）"); ax.set_ylabel("そろい具合（0〜1）"); ax.legend(frameon=False, fontsize=9, loc="center right", bbox_to_anchor=(1, .42))
    ax.set_title("並べ方の差の開き方は、合わせる強さで変わる")
    save(fig, "a3411_by_strength.png", SRC + "。100個・1,000回の平均。強さは相手の数で割る")

    # 図3：割る決まりと割らない決まり
    fig, axes = plt.subplots(1, 2, figsize=(9.6, 4.3), sharey=True)
    for ax, q, t in zip(axes, (r, add), ("相手の平均に合わせる（強さ2）", "割らずに足す（1つの相手あたり0.02）")):
        for i, (s, n, c) in enumerate(SEES):
            bars(ax, [i], [{k: q[s + "_" + k] for k in ("mean", "low", "high")}], color=c)
        ax.set_xticks(range(3)); ax.set_xticklabels(["輪\n（2つ）", "格子\n（4つ）", "全部"]); ax.set_ylim(0, 1.1); ax.set_yticks(np.arange(0, 1.01, .2)); ax.set_title(t, fontsize=11.5)
    axes[0].set_ylabel("そろい具合（0〜1）"); fig.suptitle("相手の数で割るかどうかで、並べ方の比べ方が変わる", y=1.0)
    save(fig, "a3411_divide_or_add.png", SRC + "。100個・1,000回の平均", y=-.04)
    print(json.dumps(out["main"], ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
