"""3641 広がりを「いちばん遠い株までの距離」で測るのと「株の数を円に直した半径」で測るのとで、まれに遠くへ飛ぶ種では何倍違うのか？（種の飛び方）

共通の場（場の種3633）で、同じ草地を2つの測り方で測る。飛び方は3つ。場面で足す乱数はない。
"""
import csv
import json
import time
import matplotlib
from common import *

SRC = "出典：作成者が置いた架空のデータ（記事3641）。架空の草地（乱数の種 3633）"
COL = {"near": BLUE, "wide": GREEN, "far": PURPLE}
REDO = range(363301, 363306)
CHECK = 100
RULES = {"もとのまま": {}, "種2粒": {"seeds": 2.0}, "種4粒": {"seeds": 4.0}, "種の数みな同じ": {"equal": True}, "親が残る": {"stay": True},
         "始め25株": {"start": [(i, j) for i in range(-2, 3) for j in range(-2, 3)]}}


def dist_of(v):
    v = np.asarray(v, float)
    return {"min": float(v.min()), "p10": float(q_inv(v, .1)), "median": float(q_inv(v, .5)), "p90": float(q_inv(v, .9)), "max": float(v.max()), "sd": float(v.std(ddof=1))}


def ratio(n, e, t=-1):
    ok = n[:, t] > 0
    return ratio_band(e[ok, t], circle_radius(n[ok, t]))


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
    out = {"field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}, "main": {}}
    print("field", got == FIELD_EXPECTED, round(time.time() - t0, 1), flush=True)
    keep = {}; first = {}
    for k in KERNELS:
        N, E, r90, r99, beyond_circle = [], [], [], [], []
        for i in range(RUNS):
            n, e, x, y = grow(i, k); N.append(n); E.append(e); d = np.sort(np.sqrt(x * x + y * y)); c = circle_radius(len(d))
            r90.append(d[int(np.ceil(.9 * len(d))) - 1]); r99.append(d[int(np.ceil(.99 * len(d))) - 1]); beyond_circle.append(100 * (d > c).mean())
            if i == 0: first[k] = (x, y)
        N, E = np.array(N), np.array(E); R = circle_radius(N); keep[k] = (N, E)
        out["main"][k] = {"edge": edge_mean(E[:, -1]), "circle": mean_band(R[:, -1]), "ratio": ratio(N, E), "edge_dist": dist_of(E[:, -1]), "circle_dist": dist_of(R[:, -1]),
                          "ratio_dist": dist_of(E[:, -1] / R[:, -1]), "swing_pct_edge": float(100 * E[:, -1].std(ddof=1) / E[:, -1].mean()), "swing_pct_circle": float(100 * R[:, -1].std(ddof=1) / R[:, -1].mean()),
                          "r90": mean_band(r90), "r99": mean_band(r99), "edge_minus_r99": mean_band(E[:, -1] - np.array(r99)), "outside_circle_pct": mean_band(beyond_circle),
                          "edge_shorter_runs": int((E[:, -1] < R[:, -1]).sum()), "plants": mean_band(N[:, -1]), "gone_runs": int((N[:, -1] == 0).sum()),
                          "run1": {"edge": float(E[0, -1]), "circle": float(R[0, -1]), "ratio": float(E[0, -1] / R[0, -1])},
                          "by_year": {t: {"edge": float(E[:, t].mean()), "circle": float(R[:, t].mean()), "ratio": ratio(N, E, t)} for t in range(1, YEARS + 1)}}
        print(k, round(time.time() - t0, 1), flush=True)
    write(DATA / "each_run.csv", ["run"] + [f"{k}_{m}" for k in KERNELS for m in ("edge_m", "circle_m")],
          [[i + 1] + [v for k in KERNELS for v in (float(keep[k][1][i, -1]), float(circle_radius(keep[k][0][i, -1])))] for i in range(RUNS)])
    write(RES / "by_year.csv", ["kernel", "year", "edge_m", "circle_m", "ratio", "low", "high"],
          [[JP[k], t, v["edge"], v["circle"], *v["ratio"]] for k in KERNELS for t, v in out["main"][k]["by_year"].items()])

    # ---- 作り直し5通り（各400回） ----
    redo = {}
    for s in REDO:
        redo[s] = {}
        for k in KERNELS:
            n, e = grow_all(RUNS, kernel=k, seed=s)
            redo[s][k] = {"edge": float(e[:, -1].mean()), "edge_median": float(q_inv(e[:, -1], .5)), "circle": float(circle_radius(n[:, -1]).mean()), "ratio": ratio(n, e)[0],
                          "swing_pct_edge": float(100 * e[:, -1].std(ddof=1) / e[:, -1].mean()), "ratio_median": float(q_inv(e[:, -1] / circle_radius(n[:, -1]), .5))}
        print("redo", s, round(time.time() - t0, 1), flush=True)
    out["redo"] = redo
    out["redo_range"] = {k: {m: [min(redo[s][k][m] for s in REDO), max(redo[s][k][m] for s in REDO)] for m in redo[363301][k]} for k in KERNELS}

    # ---- 決まりを1つ変える（各100回） ----
    rules = {}
    for name, kw in RULES.items():
        rules[name] = {}
        for k in KERNELS:
            n, e = (keep[k][0][:CHECK], keep[k][1][:CHECK]) if not kw else grow_all(CHECK, kernel=k, **kw)
            rules[name][k] = {"edge": edge_mean(e[:, -1])[0], "circle": float(circle_radius(n[n[:, -1] > 0, -1]).mean()), "ratio": ratio(n, e), "gone_runs": int((n[:, -1] == 0).sum())}
        print(name, round(time.time() - t0, 1), flush=True)
    out["rules_100runs"] = rules
    write(RES / "rules.csv", ["rule", "kernel", "edge_m", "circle_m", "ratio", "low", "high", "gone_runs"], [[a, JP[k], v["edge"], v["circle"], *v["ratio"], v["gone_runs"]] for a, d in rules.items() for k, v in d.items()])
    with open(RES / "a3641_main.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    M = out["main"]

    # ---- 図1：2つの測り方 ----
    fig, ax = plt.subplots(figsize=(8.6, 4.6)); x = np.arange(3)
    for i, k in enumerate(KERNELS):
        m = M[k]
        for dx, key, kw in ((-.2, "edge", dict(color=COL[k])), (.2, "circle", dict(color="white", edgecolor=COL[k], lw=1.6))):
            a, lo, hi = m[key]; ax.bar(i + dx, a, .36, **kw); ax.plot([i + dx] * 2, [lo, hi], color=INK, lw=1.2)
            ax.text(i + dx, hi + 4, f"{round_half_up(a, 1)}m", ha="center", fontsize=10)
            ax.plot(i + dx + np.linspace(-.1, .1, 5), [redo[s][k][key] for s in REDO], "o", ms=3.5, color=GRAY, mec="white", mew=.4)
        ax.text(i, m["edge"][2] + 21, f"{round_half_up(m['ratio'][0], 2)}倍", ha="center", fontsize=12, color=COL[k], fontweight="bold")
    ax.plot(2.45, M["far"]["edge_dist"]["median"], "D", color=INK, ms=5); ax.text(2.5, M["far"]["edge_dist"]["median"], f"端の真ん中の値\n{round_half_up(M['far']['edge_dist']['median'], 1)}m", fontsize=8.5, va="center")
    ax.bar(0, 0, color=GRAY, label="いちばん遠い株までの距離（塗り）"); ax.bar(0, 0, color="white", edgecolor=GRAY, lw=1.6, label="株の数を円に直した半径（白抜き）"); ax.plot([], [], "o", color=GRAY, ms=4, label="場を作り直した5通り")
    ax.set_xticks(x); ax.set_xticklabels([JP[k] for k in KERNELS]); ax.set_ylabel("20年後の広がり（m）"); ax.set_ylim(0, 235); ax.set_xlim(-.55, 3.0); ax.legend(frameon=False, fontsize=9, loc="upper left")
    ax.set_title("2つの測り方の開きは、飛び方の形で変わる（この場・400回の平均）", fontsize=12.5)
    save(fig, "a3641_two_measures.png", SRC)

    # ---- 図2：1回目の草地 ----
    fig, axes = plt.subplots(1, 3, figsize=(11.4, 4.5), sharex=True, sharey=True); a = np.linspace(0, 2 * np.pi, 400)
    for ax, k in zip(axes, KERNELS):
        px, py = first[k]; q = M[k]["run1"]; plants(ax, px, py, COL[k], 200)
        ax.plot(q["circle"] * np.cos(a), q["circle"] * np.sin(a), color=INK, lw=1.3, label="株の数を円に直した半径"); ax.plot(q["edge"] * np.cos(a), q["edge"] * np.sin(a), color=INK, lw=1, ls=":", label="いちばん遠い株までの距離")
        ax.set_aspect("equal"); ax.set_title(f"{JP[k]}\n{round_half_up(q['edge'], 1)}m と {round_half_up(q['circle'], 1)}m（{round_half_up(q['ratio'], 2)}倍）", fontsize=11); ax.set_xlabel("横（m）")
    axes[0].set_ylabel("縦（m）"); h, l = axes[0].get_legend_handles_labels(); fig.legend(h, l, frameon=False, ncol=2, fontsize=9.5, loc="lower center", bbox_to_anchor=(.5, -.07))
    fig.suptitle("20年後の株の場所（1回目の草地。塗った所が株の立つマス）", y=1.03, fontsize=13)
    save(fig, "a3641_first_run.png", SRC, y=-.09)

    # ---- 図3：年ごとの倍率と、1回ごとの倍率 ----
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(11, 4.4)); yr = np.arange(1, YEARS + 1)
    for k in KERNELS:
        v = np.array([M[k]["by_year"][t]["ratio"] for t in yr]); ax.fill_between(yr, v[:, 1], v[:, 2], color=COL[k], alpha=.18, lw=0); ax.plot(yr, v[:, 0], color=COL[k], lw=2, label=JP[k])
    ax.axhline(1, color=INK, lw=.8, ls=":"); ax.set_ylim(0, None); ax.set_xlim(1, 20); ax.set_xticks([1, 5, 10, 15, 20]); ax.set_xlabel("年"); ax.set_ylabel("遠い株までの距離÷円に直した半径（倍）"); ax.legend(frameon=False, fontsize=9.5, loc="upper right"); ax.set_title("2年後からは、年がたつほど2つの測り方は近づく", fontsize=12)
    b = np.arange(1, 11, .1)
    for k in KERNELS:
        r = keep[k][1][:, -1] / circle_radius(keep[k][0][:, -1]); bx.hist(r, bins=b, color=COL[k], alpha=.75, label=JP[k])
    bx.set_xlabel("1回ごとの倍率（20年後）"); bx.set_ylabel("回の数（400回のうち）"); bx.set_xlim(1, 11); bx.legend(frameon=False, fontsize=9.5)
    bx.annotate(f"いちばん大きい回\n{round_half_up(M['far']['ratio_dist']['max'], 1)}倍", (M["far"]["ratio_dist"]["max"], 1.5), xytext=(8.3, 45), fontsize=9, arrowprops=dict(arrowstyle="-", color=INK, lw=.8)); bx.set_title("まれに遠くへ飛ぶ形は、1回ごとの開きが大きい", fontsize=12)
    fig.tight_layout(); save(fig, "a3641_by_year_and_run.png", SRC)
    print("done", round(time.time() - t0, 1), "cpu", round(time.process_time(), 1))


if __name__ == "__main__":
    main()
