"""3643 毎年同じ1割の株を抜くとき、でたらめに抜く・外側から抜く・真ん中から抜くの3通りで、20年後の端はそれぞれ何mになるのか？（種の飛び方）

共通の場（場の種3633）で、株が立ったあとに、その年の株の決めた割合を抜く。抜く順の乱数は [3643, 回の番号]。
"""
import csv
import json
import time
import matplotlib
from common import *

SRC = "出典：作成者が置いた架空のデータ（記事3643）。架空の草地（乱数の種 3633・3643）"
REDO = range(363301, 363306)
CHECK = 100
WAYS = {"random": "でたらめ", "outer": "外側から", "inner": "真ん中から"}
SHARES = (.1, .2, .3, .4)
RULES = {"もとのまま": {}, "ばらつく": {"kernel": "wide"}, "まれに遠くへ飛ぶ": {"kernel": "far"}, "種2粒": {"seeds": 2.0}, "種4粒": {"seeds": 4.0}, "種の数みな同じ": {"equal": True}, "親が残る": {"stay": True},
         "始め25株": {"start": [(i, j) for i in range(-2, 3) for j in range(-2, 3)]}}


def pick(how, share, key, log):
    """share の割合（株の数×割合を四捨五入）を抜く。log に、その年に抜いた数を足していく"""
    rng = np.random.default_rng(key)

    def f(t, x, y):
        m = int(np.floor(share * len(x) + .5)); r = rng.random(len(x)); d = x * x + y * y
        o = np.argsort(r) if how == "random" else np.lexsort((r, -d if how == "outer" else d))
        keep = np.ones(len(x), bool); keep[o[:m]] = False; log.append(m); return keep
    return f


def pull_all(how, share, runs=RUNS, seed=FIELD_SEED, **kw):
    """返り値：株の数［回×年］、端［回×年］、20年で抜いた数［回］"""
    N, E, P = [], [], []
    for i in range(runs):
        log = []; key = [3643, i] if seed == FIELD_SEED else [3643, seed, i]
        n, e, _, _ = grow(i, seed=seed, remove=pick(how, share, key, log), **kw); N.append(n); E.append(e); P.append(sum(log))
    return np.array(N), np.array(E), np.array(P)


def plants(ax, x, y, color, lim):
    """株の場所を、1m角のマスを塗って描く（真ん中から±lim m）"""
    g = np.zeros((2 * lim + 1, 2 * lim + 1, 4)); g[..., :3] = matplotlib.colors.to_rgb(color); ok = (abs(x) <= lim) & (abs(y) <= lim); g[y[ok] + lim, x[ok] + lim, 3] = 1
    ax.imshow(g, origin="lower", extent=(-lim - .5, lim + .5, -lim - .5, lim + .5), interpolation="antialiased")


def write(path, head, rows):
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, lineterminator="\n"); w.writerow(head)
        for r in rows:
            w.writerow([f"{v:.6f}" if isinstance(v, float) else v for v in r])
    with open(path, encoding="utf-8", newline="") as f:
        assert {len(r) for r in csv.reader(f)} == {len(head)}


def main():
    t0 = time.time(); got = rounded(field_check())
    out = {"field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}}
    print("field", got == FIELD_EXPECTED, round(time.time() - t0, 1), flush=True)
    n0, e0 = grow_all(); z = e0[:, -1]
    out["none"] = {"edge": edge_mean(z), "plants": mean_band(n0[:, -1])}
    out["main"] = {}; ends = {}
    for sh in SHARES:
        for how in WAYS:
            n, e, p = pull_all(how, sh); ok = e[:, -1] > 0; ends[sh, how] = e[:, -1]
            back = (n[:, 1:] * sh / (1 - sh)).sum(1)
            out["main"][f"{how}_{round(100 * sh)}pct"] = {"edge": edge_mean(e[:, -1]), "edge_ratio_to_none": ratio_band(e[ok, -1], z[ok]), "edge_diff_to_none": mean_band((e[:, -1] - z)[ok]), "plants": mean_band(n[:, -1]),
                                                          "pulled_20years": mean_band(p), "pulled_back_calculated": float(back.mean()), "gone_runs": int((~ok).sum()), "not_nearer_runs": int((e[:, -1] >= z).sum()),
                                                          "edge_by_year": {t: float(e[:, t].mean()) for t in (5, 10, 15, 20)}}
        print("share", sh, round(time.time() - t0, 1), flush=True)
    a, b, c = (ends[.1, h] for h in WAYS)
    out["order_at_10pct"] = {"outer_nearest_runs": int(((b < a) & (b < c)).sum()), "random_nearer_than_inner_runs": int((a < c).sum())}
    out["formula"] = {"none_2_3654_times_20": far_speed("near") * 20, "random_10pct_as_2_7_seeds": far_speed("near", 2.7) * 20}
    m10 = out["main"]
    write(RES / "by_share.csv", ["way", "pulled_pct", "edge_m", "low", "high", "plants_left", "pulled_20years", "gone_runs"], [[WAYS[h], round(100 * s), *m10[f"{h}_{round(100 * s)}pct"]["edge"], m10[f"{h}_{round(100 * s)}pct"]["plants"][0], m10[f"{h}_{round(100 * s)}pct"]["pulled_20years"][0], m10[f"{h}_{round(100 * s)}pct"]["gone_runs"]] for s in SHARES for h in WAYS])
    write(DATA / "each_run_edge.csv", ["run", "none_m", "random_m", "outer_m", "inner_m"], [[i + 1, float(z[i]), float(a[i]), float(b[i]), float(c[i])] for i in range(RUNS)])

    # ---- 作り直し5通り（各100回。比べる主な値も始めの100回） ----
    redo = {}
    for s in REDO:
        redo[s] = {"none": float(grow_all(CHECK, seed=s)[1][:, -1].mean())}
        for how in WAYS:
            _, e, p = pull_all(how, .1, CHECK, s); redo[s][how] = float(e[:, -1].mean()); redo[s][how + "_pulled"] = float(p.mean())
    out["redo_100runs"] = redo; out["redo_range"] = {k: [min(redo[s][k] for s in REDO), max(redo[s][k] for s in REDO)] for k in redo[363301]}
    print("redo", round(time.time() - t0, 1), flush=True)

    # ---- 決まりを1つ変える（各100回） ----
    rules = {}
    for name, kw in RULES.items():
        w = (e0[:CHECK, -1] if not kw else grow_all(CHECK, **kw)[1][:, -1]); rules[name] = {"none": edge_mean(w)}
        for sh, how in ((.1, "random"), (.1, "outer"), (.1, "inner"), (.3, "inner")):
            e = pull_all(how, sh, CHECK, **kw)[1][:, -1]; ok = (e > 0) & (w > 0); k = f"{how}_{round(100 * sh)}pct"
            rules[name][k] = edge_mean(e); rules[name][k + "_ratio"] = ratio_band(e[ok], w[ok]); rules[name][k + "_gone"] = int((e == 0).sum()); rules[name][k + "_median"] = float(q_inv(e[ok], .5))
        rules[name]["none_median"] = float(q_inv(w[w > 0], .5)); rules[name]["none_gone"] = int((w == 0).sum())
        print(name, round(time.time() - t0, 1), flush=True)
    out["rules_100runs"] = rules; cols = ("random_10pct", "outer_10pct", "inner_10pct", "inner_30pct")
    write(RES / "rules.csv", ["rule", "none_m"] + [k + "_m" for k in cols] + ["inner_30pct_ratio", "low", "high"], [[r, v["none"][0], *[v[k][0] for k in cols], *v["inner_30pct_ratio"]] for r, v in rules.items()])
    with open(RES / "a3643_main.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)

    # ---- 図1：端と、抜いた株の数 ----
    style = {"random": dict(color=ORANGE), "outer": dict(color="white", edgecolor=ORANGE, hatch="///", lw=1.5), "inner": dict(color="white", edgecolor=ORANGE, lw=1.8)}
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(11, 4.5), width_ratios=[4, 3]); rows = [("none", "抜かない", dict(color=BLUE))] + [(h, WAYS[h], style[h]) for h in WAYS]
    for i, (h, lab, st) in enumerate(rows):
        v, lo, hi = out["none"]["edge"] if h == "none" else m10[h + "_10pct"]["edge"]; ax.bar(i, v, .6, label=lab, **st); ax.plot([i, i], [lo, hi], color=INK, lw=1.2); ax.text(i, hi + 1.4, f"{round_half_up(v, 1)}m", ha="center", fontsize=10.5)
        ax.plot(i + np.linspace(-.15, .15, 5), [redo[s][h] for s in REDO], "o", ms=3.8, color=GRAY, mec="white", mew=.4)
        if h != "none":
            v, lo, hi = m10[h + "_10pct"]["pulled_20years"]; bx.bar(i, v, .6, **st); bx.plot([i, i], [lo, hi], color=INK, lw=1.2); bx.text(i, hi + 60, f"{round_half_up(v, 1):,}株", ha="center", fontsize=10.5)
    ax.plot([], [], "o", color=GRAY, ms=4, label="場を作り直した5通り（100回ずつ）"); ax.set_xticks(range(4)); ax.set_xticklabels([r[1] for r in rows]); ax.set_ylim(0, 72); ax.set_ylabel("20年後の端（m）"); ax.legend(frameon=False, fontsize=9, ncol=2, loc="upper center"); ax.set_title("20年後の端", fontsize=12)
    bx.set_xticks([1, 2, 3]); bx.set_xticklabels(list(WAYS.values())); bx.set_ylabel("20年で抜いた株の合計"); bx.set_ylim(0, 2850); bx.set_title("抜いた株の数は、外側からがいちばん少ない", fontsize=12)
    fig.suptitle("毎年1割の株を抜く（近くにそろう飛び方・400回の平均）", y=1.02, fontsize=13); fig.tight_layout(); save(fig, "a3643_three_ways.png", SRC)

    # ---- 図2：1回目の草地 ----
    fig, axes = plt.subplots(1, 4, figsize=(12.6, 3.7), sharex=True, sharey=True, layout="constrained")
    for ax, (h, lab, _) in zip(axes, rows):
        kw = {} if h == "none" else {"remove": pick(h, .1, [3643, 0], [])}
        n, e, x, y = grow(0, **kw); plants(ax, x, y, BLUE if h == "none" else ORANGE, 52); ax.set_aspect("equal"); ax.set_xlabel("横（m）"); ax.set_title(f"{lab}\n端 {round_half_up(e[-1], 1)}m・{n[-1]:,}株", fontsize=11)
    axes[0].set_ylabel("縦（m）"); fig.suptitle("毎年1割を抜いた20年後の株の場所（1回目の草地。塗った所が株の立つマス）", fontsize=12.5)
    fig.legend([plt.Rectangle((0, 0), 1, 1, color=c) for c in (BLUE, ORANGE)], ["抜かない草地の株", "抜いた草地に残った株"], frameon=False, ncol=2, fontsize=9.5, loc="outside lower center"); save(fig, "a3643_first_run.png", SRC)

    # ---- 図3：抜く割合と、成り立たない飛び方 ----
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(11, 4.5), width_ratios=[3, 2]); xs = [0, 10, 20, 30, 40]
    for h, mk, ls, fc in (("random", "o", "-", ORANGE), ("outer", "s", "--", "white"), ("inner", "^", "-", "white")):
        v = [out["none"]["edge"][0]] + [m10[f"{h}_{s}pct"]["edge"][0] for s in xs[1:]]; ax.plot(xs, v, ls=ls, marker=mk, color=ORANGE, mfc=fc, mec=ORANGE, ms=7, lw=1.8, label=WAYS[h])
        ax.text(41.2, v[-1], f"{round_half_up(v[-1], 1)}m", va="center", fontsize=9.5)
    ax.plot(0, out["none"]["edge"][0], "o", color=BLUE, ms=8, label="抜かない", zorder=5); ax.set_xlim(-2, 47); ax.set_ylim(0, 60); ax.set_xticks(xs); ax.set_xlabel("毎年抜く割合（%）"); ax.set_ylabel("20年後の端（m）"); ax.legend(frameon=False, fontsize=9.5, ncol=4, loc="upper center", columnspacing=1.0); ax.set_title("近くにそろう飛び方（400回）", fontsize=12)
    for i, (k, c) in enumerate((("もとのまま", ORANGE), ("ばらつく", ORANGE), ("まれに遠くへ飛ぶ", BROWN))):
        r = [100 * q for q in rules[k]["inner_30pct_ratio"]]; bx.bar(i, r[0], .55, color="white", edgecolor=c, lw=2); bx.plot([i, i], r[1:], color=INK, lw=1.2); bx.text(i, r[2] + 2, f"{round_half_up(r[0], 1)}%", ha="center", fontsize=10.5)
    bx.axhline(100, color=BLUE, lw=1.2, ls="--"); bx.text(2.45, 101.5, "抜かない", color=BLUE, fontsize=9, ha="right"); bx.set_xticks(range(3)); bx.set_xticklabels(["近くにそろう", "ばらつく", "まれに\n遠くへ飛ぶ"]); bx.set_ylim(0, 125); bx.set_ylabel("端の、抜かないときに対する割合（%）"); bx.set_title("真ん中から3割抜く（100回）", fontsize=12)
    fig.tight_layout(); save(fig, "a3643_by_share.png", SRC)
    print("done", round(time.time() - t0, 1), "cpu", round(time.process_time(), 1))


if __name__ == "__main__":
    main()
