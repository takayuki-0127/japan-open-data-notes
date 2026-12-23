"""3412 強さ2の60個の輪に、離れた2つの灯りが見え合う線を10本足すと、そろい具合は何倍になり、30本では何倍になるのか？（点滅のそろい）

共通の場（場の種3405）の頭の60個を輪に並べ、隣どうしでない2つをでたらめに結ぶ線を足す。線の乱数は場面の種3412（[3412, 0]）。
近い所の線（2つ隣か3つ隣）は [3412, 1]。強さは、その灯りの相手の数（2＋線の数）で割る。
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


SRC = SRC % "3405、足した線 3412"
N = 60


def go(z, a, links, n, K=2.0, spread=SPREAD, **kw):
    return settled(shine(spread * z[:N], a[:N], K, "ring", links=links[:, :n] if n else None, **kw)["level"])


def rows(name, z, a, links, ns=(0, 10, 30), K=2.0, **kw):
    """線の数ごとのそろい具合と、線のない輪に対する倍率"""
    v = {n: go(z, a, links, n, K, **kw) for n in ns}; r = {"name": name, "strength": float(K), **flat("n0", band(v[0]))}
    for n in ns[1:]:
        r.update(flat("n%d" % n, band(v[n]))); r.update({"x%d" % n: rband(v[n], v[0])["ratio"], "x%d_low" % n: rband(v[n], v[0])["low"], "x%d_high" % n: rband(v[n], v[0])["high"]})
        r["lower_runs_%d_pct" % n] = float(100 * (v[n] < v[0]).mean())
    return r, v


def near_links(seed):
    """2つ隣か3つ隣を結ぶ線（120通り）から、でたらめに60本"""
    g = np.random.default_rng([seed, 1]); i = np.stack([g.permutation(2 * N)[:60] for _ in range(RUNS)], 1)
    return np.stack([i % N, (i % N + 2 + i // N) % N])


def main():
    out = start_results(); z, a = make_field(); links = make_links(3412, 60); ns = (0, 5, 10, 20, 30, 60)
    r, v = rows("主", z, a, links, ns); full = settled(shine(SPREAD * z[:N], a[:N], 2.0)["level"])
    by_n = [{"links": n, **band(v[n]), **spreadout(v[n]), **{"x" + k: q for k, q in rband(v[n], v[0]).items()}, "lower_runs_pct": float(100 * (v[n] < v[0]).mean()), "partners_mean": 2 + 2 * n / N} for n in ns]
    out["main"] = {"x10": rband(v[10], v[0]), "x30": rband(v[30], v[0]), "n0": band(v[0]), "n10": band(v[10]), "n30": band(v[30]), "all60": band(full),
                   "lower_runs_10_pct": r["lower_runs_10_pct"], "lower_runs_30_pct": r["lower_runs_30_pct"]}
    out["links_run1_first3"] = links[:, :3, 0].tolist()
    rem = []
    for s in REMAKES:
        zz, aa = make_field(s); rem.append(rows(str(s), zz, aa, make_links(3412 + s - FIELD_SEED, 60))[0])
    out["remake"] = {k: [min(q[k] for q in rem), max(q[k] for q in rem)] for k in ("n0_mean", "n10_mean", "n30_mean", "x10", "x30")}
    ks = [rows("強さ%g" % K, z, a, links, K=K)[0] for K in (1., 1.5, 2., 3., 4.)]
    near = rows("近い所（2つ隣・3つ隣）の線", z, a, near_links(3412), ns)[0]
    var = [ks[2] | {"name": "主"}, rows("割らずに足す（1つの相手あたり1）", z, a, links, K=1., plain=True)[0], rows("速さのばらつき0.3", z, a, links, spread=.3)[0], rows("120秒", z, a, links, seconds=120)[0]]
    for s, n in (("flat", "速さの形：均しい"), ("camps", "速さの形：速い組と遅い組"), ("tails", "速さの形：散らばりの大きい灯りがまざる")):
        var.append(rows(n, make_field(shape=s)[0], a, links)[0])
    out.update(by_links=by_n, by_strength=ks, near=near, variants=var)

    json.dump(out, open(RES / "a3412_main.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    wcsv(RES / "by_links.csv", by_n); wcsv(RES / "by_strength.csv", ks); wcsv(RES / "variants.csv", var); wcsv(RES / "remake.csv", rem); wcsv(RES / "near_links.csv", [near])
    wcsv(DATA / "runs.csv", [{"run": i + 1, **{"links%d" % n: float(v[n][i]) for n in ns}} for i in range(RUNS)])

    # 図1：線の数
    fig, ax = plt.subplots(figsize=(8.4, 4.5)); x = np.arange(len(ns))
    bars(ax, x[:1], by_n[:1], color=ORANGE, label="線のない輪"); bars(ax, x[1:], by_n[1:], color=PURPLE, label="離れた2つを結ぶ線を足した輪")
    ax.axhline(full.mean(), color=BLUE, lw=1.5, label="60個の全部が見える"); ax.set_xticks(x); ax.set_xticklabels(["%d本" % n for n in ns])
    ax.set_ylim(0, 1.32); ax.set_yticks(np.arange(0, 1.01, .2)); ax.set_xlabel("足した線の数"); ax.set_ylabel("そろい具合（0〜1）"); ax.legend(frameon=False, fontsize=9, loc="upper left")
    ax.set_title("離れた線を足すほどそろうが、60本でも全部が見える場には届かない")
    save(fig, "a3412_by_links.png", SRC + "。60個の輪・強さ2・1,000回の平均")

    # 図2：強さと倍率
    fig, axes = plt.subplots(1, 2, figsize=(9.6, 4.2), sharey=True); x = np.arange(len(ks))
    for ax, n in zip(axes, (10, 30)):
        bars(ax, x, [{"ratio": q["x%d" % n], "low": q["x%d_low" % n], "high": q["x%d_high" % n]} for q in ks], key="ratio", nd=2, gap=.06, unit="倍", color="white", edgecolor=INK, linewidth=1.4)
        ax.axhline(1, color=INK, ls=":", lw=1); ax.set_xticks(x); ax.set_xticklabels(["%g" % q["strength"] for q in ks]); ax.set_xlabel("合わせる強さ"); ax.set_title("線を%d本足す" % n, fontsize=12)
    axes[0].set_ylim(0, 3.8); axes[0].set_ylabel("線のない輪の何倍か（点線は1倍）"); fig.suptitle("同じ本数の線でも、倍率は合わせる強さで変わる", y=1.0)
    save(fig, "a3412_ratio_by_strength.png", SRC + "。60個の輪・1,000回", y=-.04)

    # 図3：離れた線と近い線
    fig, ax = plt.subplots(figsize=(8.4, 4.5)); x = np.arange(2)
    get = lambda q, n: {k: q["n%d_%s" % (n, k)] for k in ("mean", "low", "high")}
    bars(ax, [-.9], [by_n[0]], width=.36, color=ORANGE, label="線のない輪"); bars(ax, x - .2, [get(near, n) for n in (10, 30)], width=.36, color="white", edgecolor=PURPLE, linewidth=1.6, label="近い所（2つ隣・3つ隣）を結ぶ線")
    bars(ax, x + .2, [get(r, n) for n in (10, 30)], width=.36, color=PURPLE, label="離れた2つをでたらめに結ぶ線")
    ax.set_xticks([-.9, 0, 1]); ax.set_xticklabels(["0本", "10本", "30本"]); ax.set_ylim(0, 1); ax.set_xlabel("足した線の数"); ax.set_ylabel("そろい具合（0〜1）"); ax.legend(frameon=False, fontsize=9, loc="upper left")
    ax.set_title("同じ本数でも、近い所を結ぶ線ではあまり増えない")
    save(fig, "a3412_far_or_near.png", SRC + "。60個の輪・強さ2・1,000回の平均")
    print(json.dumps(out["main"], ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
