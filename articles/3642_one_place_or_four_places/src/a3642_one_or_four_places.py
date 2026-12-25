"""3642 20株を1か所に植えるのと、30m離した4か所に5株ずつ植えるのとで、5年後と10年後の株の数は何倍違うのか？（種の飛び方）

共通の場（場の種3633）の決まりのまま、始めの株の置き方だけを変える。場面で足す乱数はない。
"""
import csv
import json
import time
import matplotlib
from common import *

SRC = "出典：作成者が置いた架空のデータ（記事3642）。架空の草地（乱数の種 3633）"
REDO = range(363301, 363306)
CHECK = 100
ONE = [(i, j) for i in range(4) for j in range(5)]                    # 4×5マスにすき間なく20株
GAPS = (5, 10, 20, 30, 60)
RULES = {"もとのまま": {}, "ばらつく": {"kernel": "wide"}, "まれに遠くへ飛ぶ": {"kernel": "far"}, "種2粒": {"seeds": 2.0}, "種4粒": {"seeds": 4.0}, "種の数みな同じ": {"equal": True}, "親が残る": {"stay": True}}


def four(d):
    """d m角の四隅に、真ん中とその上下左右の5株ずつ"""
    return [(a + i, b + j) for a in (0, d) for b in (0, d) for i, j in START]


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
    yrs = range(1, YEARS + 1)
    n1 = grow_all(start=ONE)[0]; nd = {d: grow_all(start=four(d))[0] for d in GAPS}; n5, e5 = grow_all()
    twenty = grow_all(start=[(30 * i, 30 * j) for i in range(4) for j in range(5)])[0]
    n4 = nd[30]; print("main", round(time.time() - t0, 1), flush=True)
    out["main"] = {t: {"one": mean_band(n1[:, t]), "four": mean_band(n4[:, t]), "ratio": ratio_band(n4[:, t], n1[:, t]), "four_not_more_runs": int((n4[:, t] <= n1[:, t]).sum()),
                       "one_grow": float(n1[:, t].mean() / n1[:, t - 1].mean()), "four_grow": float(n4[:, t].mean() / n4[:, t - 1].mean()),
                       "single_five": mean_band(n5[:, t]), "four_over_4_singles": ratio_band(n4[:, t], 4 * n5[:, t]), "single_edge": float(e5[:, t].mean())} for t in yrs}
    out["gone_runs"] = {"one": int((n1[:, -1] == 0).sum()), "four": int((n4[:, -1] == 0).sum())}
    out["by_gap"] = {d: {t: ratio_band(nd[d][:, t], n1[:, t]) for t in yrs} for d in GAPS}
    out["peak_year_by_gap"] = {d: max(yrs, key=lambda t: out["by_gap"][d][t][0]) for d in GAPS}
    out["twenty_places_30m"] = {t: ratio_band(twenty[:, t], n1[:, t]) for t in yrs}
    write(RES / "by_year.csv", ["year", "one_place", "four_places", "ratio", "low", "high", "one_grow", "four_grow", "four_over_4_singles"], [[t, v["one"][0], v["four"][0], *v["ratio"], v["one_grow"], v["four_grow"], v["four_over_4_singles"][0]] for t, v in out["main"].items()])
    write(RES / "by_gap.csv", ["gap_m", "year", "ratio", "low", "high"], [[d, t, *out["by_gap"][d][t]] for d in GAPS for t in yrs])
    write(DATA / "each_run.csv", ["run", "one_year5", "four_year5", "one_year10", "four_year10"], [[i + 1, int(n1[i, 5]), int(n4[i, 5]), int(n1[i, 10]), int(n4[i, 10])] for i in range(RUNS)])

    # ---- 作り直し5通り（各400回）と、決まりを1つ変える（各100回） ----
    redo = {}
    for s in REDO:
        a, b = grow_all(start=ONE, years=10, seed=s)[0], grow_all(start=four(30), years=10, seed=s)[0]
        redo[s] = {t: {"one": float(a[:, t].mean()), "four": float(b[:, t].mean()), "ratio": ratio_band(b[:, t], a[:, t])[0]} for t in (5, 10)}
    out["redo"] = redo; out["redo_range"] = {t: {m: [min(redo[s][t][m] for s in REDO), max(redo[s][t][m] for s in REDO)] for m in ("one", "four", "ratio")} for t in (5, 10)}
    print("redo", round(time.time() - t0, 1), flush=True)
    rules = {}
    for name, kw in RULES.items():
        a, b = grow_all(CHECK, start=ONE, **kw)[0], grow_all(CHECK, start=four(30), **kw)[0]
        rules[name] = {t: {"one": float(a[:, t].mean()), "four": float(b[:, t].mean()), "ratio": ratio_band(b[:, t], a[:, t]), "four_not_more_runs": int((b[:, t] <= a[:, t]).sum())} for t in (5, 10, 15, 20)}
        print(name, round(time.time() - t0, 1), flush=True)
    out["rules_100runs"] = rules
    write(RES / "rules.csv", ["rule", "year", "one_place", "four_places", "ratio", "low", "high", "four_not_more_runs"], [[a, t, v["one"], v["four"], *v["ratio"], v["four_not_more_runs"]] for a, d in rules.items() for t, v in d.items()])
    with open(RES / "a3642_main.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    M = out["main"]

    # ---- 図1：5年後と10年後の株の数 ----
    fig, ax = plt.subplots(figsize=(8, 4.5))
    for i, t in enumerate((5, 10)):
        for dx, key, c, lab in ((-.2, "one", BLUE, "1か所に20株"), (.2, "four", ORANGE, "30m離した4か所に5株ずつ")):
            a, lo, hi = M[t][key]; ax.bar(i + dx, a, .36, color=c, label=lab if i == 0 else None); ax.plot([i + dx] * 2, [lo, hi], color=INK, lw=1.2); ax.text(i + dx, hi + 50, f"{round_half_up(a, 1):,}株", ha="center", fontsize=10)
            ax.plot(i + dx + np.linspace(-.1, .1, 5), [redo[s][t][key] for s in REDO], "o", ms=3.5, color=GRAY, mec="white", mew=.4)
        ax.text(i, M[t]["four"][2] + 330, f"{round_half_up(M[t]['ratio'][0], 2)}倍", ha="center", fontsize=13, fontweight="bold")
    ax.plot([], [], "o", color=GRAY, ms=4, label="場を作り直した5通り"); ax.set_xticks([0, 1]); ax.set_xticklabels(["5年後", "10年後"]); ax.set_ylim(0, 4100); ax.set_ylabel("株の数"); ax.legend(frameon=False, fontsize=9.5, loc="upper left")
    ax.set_title("同じ20株でも、4か所に離すと5年後も10年後も多い（400回の平均）", fontsize=12.5)
    save(fig, "a3642_year5_year10.png", SRC)

    # ---- 図2：1回目の草地 ----
    fig, axes = plt.subplots(2, 3, figsize=(10.2, 7.2), sharex=True, sharey=True)
    for r, (st, c, name, off) in enumerate(((ONE, BLUE, "1か所", 2), (four(30), ORANGE, "4か所", 15))):
        snap = {}; grow(0, start=st, watch=lambda t, x, y: snap.__setitem__(t, (x, y)))
        for ax, t in zip(axes[r], (5, 10, 20)):
            x, y = snap[t]; plants(ax, x - off, y - off, c, 68); ax.plot([], [], "s", color=c, ms=7, label=name); ax.set_aspect("equal"); ax.set_title(f"{name}　{t}年後　{len(x):,}株", fontsize=11); ax.set_xticks([-50, 0, 50]); ax.set_yticks([-50, 0, 50])
        axes[r][0].set_ylabel("縦（m）")
        axes[r][0].legend(frameon=False, fontsize=9, loc="upper left")
    for ax in axes[1]: ax.set_xlabel("横（m）")
    fig.suptitle("離した4か所は、広がるうちに1つにつながる（1回目の草地。塗った所が株の立つマス）", fontsize=12.5); fig.tight_layout(h_pad=2.2)
    save(fig, "a3642_first_run.png", SRC)

    # ---- 図3：離す距離ごとの、年ごとの倍率 ----
    fig, axes = plt.subplots(1, 5, figsize=(12.5, 3.9), sharey=True)
    for ax, d in zip(axes, GAPS):
        v = np.array([(1, 1, 1)] + [out["by_gap"][d][t] for t in yrs]); p = out["peak_year_by_gap"][d]
        ax.fill_between(range(21), v[:, 1], v[:, 2], color=ORANGE, alpha=.25, lw=0); ax.plot(range(21), v[:, 0], color=ORANGE, lw=2, label="4か所÷1か所"); ax.axhline(1, color=BLUE, lw=1.2, ls="--", label="1か所と同じ")
        ax.plot(p, v[p, 0], "o", color=INK, ms=5, label="いちばん大きい年"); ax.text(p if p < 15 else 13.5, v[p, 0] + .14, f"{p}年後 {round_half_up(v[p, 0], 2)}倍", ha="center" if 6 < p < 15 else ("left" if p <= 6 else "center"), fontsize=9.5)
        ax.set_title(f"{d}m離す", fontsize=11.5); ax.set_xticks([0, 5, 10, 15, 20]); ax.set_xlabel("年"); ax.set_ylim(0, 4)
    axes[0].set_ylabel("株の数の比（倍）"); h, l = axes[0].get_legend_handles_labels(); fig.legend(h, l, frameon=False, ncol=3, fontsize=9.5, loc="lower center", bbox_to_anchor=(.5, -.09)); fig.suptitle("差の山が来る年は、離す距離で変わる", y=1.0, fontsize=13); fig.tight_layout()
    save(fig, "a3642_by_gap.png", SRC, y=-.1)
    print("done", round(time.time() - t0, 1), "cpu", round(time.process_time(), 1))


if __name__ == "__main__":
    main()
