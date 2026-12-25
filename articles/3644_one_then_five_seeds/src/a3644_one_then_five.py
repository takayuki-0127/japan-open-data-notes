"""3644 芽の出る種が毎年3粒ずつの草地と、1粒の年と5粒の年が交互に来る草地とで、平均は同じなのに、
近くにそろう飛び方とまれに遠くへ飛ぶ飛び方で、20年後の端は何%ずつ近くなるのか？（種の飛び方）

共通の場（場の種3633）で、1株が出す種の数の平均だけを年ごとに変える。場面で足す乱数はない。
"""
import csv
import json
import time
from common import *

SRC = "出典：作成者が置いた架空のデータ（記事3644）。架空の草地（乱数の種 3633）"
COL = {"near": BLUE, "wide": GREEN, "far": PURPLE}
REDO = range(363301, 363306)
CHECK = 100
PAIRS = ((2., 4.), (1., 5.), (.5, 5.5))
RULES = {"もとのまま": {}, "種2粒": {"seeds": 2.0}, "種4粒": {"seeds": 4.0}, "種の数みな同じ": {"equal": True}, "親が残る": {"stay": True},
         "始め25株": {"start": [(i, j) for i in range(-2, 3) for j in range(-2, 3)]}}


def wave(lo, hi, low_first=True):
    return lambda t: lo if (t % 2 == 1) == low_first else hi


def compare(n, e, e0):
    """交互の草地（n・e）と毎年同じ草地（e0）の20年後の端。株がなくなった回は比べる組から除く"""
    a, b = e[:, -1], e0[:, -1]; ok = (a > 0) & (b > 0)
    return {"edge": edge_mean(a), "median": float(q_inv(a[a > 0], .5)), "ratio": ratio_band(a[ok], b[ok]), "plants": mean_band(n[:, -1]), "gone_runs": int((n[:, -1] == 0).sum()), "not_nearer_runs": int((a >= b).sum())}


def write(path, head, rows):
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, lineterminator="\n"); w.writerow(head)
        for r in rows:
            w.writerow([f"{v:.6f}" if isinstance(v, float) else v for v in r])
    with open(path, encoding="utf-8", newline="") as f:
        assert {len(r) for r in csv.reader(f)} == {len(head)}


def main():
    t0 = time.time(); got = rounded(field_check())
    out = {"field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}, "main": {}, "formula": {}}
    print("field", got == FIELD_EXPECTED, round(time.time() - t0, 1), flush=True)
    E0, E1 = {}, {}
    for k in KERNELS:
        n0, e0 = grow_all(kernel=k); E0[k] = e0; q = e0[:, -1]
        out["main"][k] = {"same": {"edge": edge_mean(q), "median": float(q_inv(q, .5)), "p10": float(q_inv(q, .1)), "p90": float(q_inv(q, .9)), "plants": mean_band(n0[:, -1])}}
        for lo, hi in PAIRS:
            for low in (True, False):
                n, e = grow_all(kernel=k, seeds=wave(lo, hi, low)); c = compare(n, e, e0); out["main"][k][f"{lo:g}_{hi:g}_{'low' if low else 'high'}_first"] = c
                if (lo, hi, low) == (1., 5., True):
                    E1[k] = e; a = e[e[:, -1] > 0]; c["p10"], c["p90"] = float(q_inv(a[:, -1], .1)), float(q_inv(a[:, -1], .9)); c["first_gone_year"] = sorted(int(np.argmin(r > 0)) for r in n if r[-1] == 0)
                    c["edge_by_year"] = [float(a[:, t].mean()) for t in range(YEARS + 1)]; out["main"][k]["same"]["edge_by_year"] = [float(e0[:, t].mean()) for t in range(YEARS + 1)]
                    step = np.diff(a.mean(0)); c["step_1_seed_years"], c["step_5_seed_years"] = float(step[10::2].mean()), float(step[11::2].mean()); out["main"][k]["same"]["step_last10"] = float(np.diff(e0.mean(0))[10:].mean())
        f = far_speed(k); out["formula"][k] = None if f is None else {f"{lo:g}_{hi:g}": far_speed(k, float(np.sqrt(lo * hi))) / f for lo, hi in PAIRS}
        print(k, round(time.time() - t0, 1), flush=True)
    write(RES / "by_wave.csv", ["kernel", "low_seeds", "high_seeds", "first_year", "edge_m", "ratio", "low", "high", "plants", "gone_runs", "not_nearer_runs", "formula_ratio"],
          [[JP[k], lo, hi, "少ない年" if low else "多い年", v["edge"][0], *v["ratio"], v["plants"][0], v["gone_runs"], v["not_nearer_runs"], out["formula"][k][f"{lo:g}_{hi:g}"] if out["formula"][k] else ""]
           for k in KERNELS for lo, hi in PAIRS for low in (True, False) for v in [out["main"][k][f"{lo:g}_{hi:g}_{'low' if low else 'high'}_first"]]])
    write(DATA / "each_run_edge.csv", ["run", "near_same_m", "near_1_5_m", "far_same_m", "far_1_5_m"], [[i + 1, *[float(v[k][i, -1]) for k in ("near", "far") for v in (E0, E1)]] for i in range(RUNS)])

    # ---- 作り直し5通り（各400回） ----
    redo = {}
    for s in REDO:
        redo[s] = {}
        for k in ("near", "far"):
            e0 = grow_all(kernel=k, seed=s)[1]; n, e = grow_all(kernel=k, seed=s, seeds=wave(1., 5.)); c = compare(n, e, e0)
            redo[s][k] = {"same": float(e0[:, -1].mean()), "same_median": float(q_inv(e0[:, -1], .5)), "wave": c["edge"][0], "ratio": c["ratio"][0], "gone_runs": c["gone_runs"]}
        print("redo", s, round(time.time() - t0, 1), flush=True)
    out["redo"] = redo; out["redo_range"] = {k: {m: [min(redo[s][k][m] for s in REDO), max(redo[s][k][m] for s in REDO)] for m in redo[363301][k]} for k in ("near", "far")}

    # ---- 決まりを1つ変える（各100回。1粒の年から） ----
    rules = {}
    for name, kw in RULES.items():
        m = kw.get("seeds", 3.0); lo, hi = m / 3, 5 * m / 3; rules[name] = {"low_seeds": lo, "high_seeds": hi}
        for k in ("near", "far"):
            e0 = grow_all(CHECK, kernel=k, **kw)[1]; n, e = grow_all(CHECK, kernel=k, **(kw | {"seeds": wave(lo, hi)})); rules[name][k] = compare(n, e, e0) | {"same_edge": edge_mean(e0[:, -1])[0], "same_gone_runs": int((e0[:, -1] == 0).sum())}
        print(name, round(time.time() - t0, 1), flush=True)
    n, e = grow_all(CHECK, kernel="wide", seeds=wave(1., 5.)); rules["ばらつく飛び方"] = {"low_seeds": 1.0, "high_seeds": 5.0, "wide": compare(n, e, E0["wide"][:CHECK])}
    out["rules_100runs"] = rules
    write(RES / "rules.csv", ["rule", "kernel", "low_seeds", "high_seeds", "ratio", "low", "high", "gone_runs"], [[a, JP[k], d["low_seeds"], d["high_seeds"], *d[k]["ratio"], d[k]["gone_runs"]] for a, d in rules.items() for k in KERNELS if k in d])
    with open(RES / "a3644_main.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    M = out["main"]

    # ---- 図1：20年後の端 ----
    fig, ax = plt.subplots(figsize=(8.4, 4.6))
    for i, k in enumerate(("near", "far")):
        w = M[k]["1_5_low_first"]
        for dx, v, key, st in ((-.2, M[k]["same"], "same", dict(color=COL[k])), (.2, w, "wave", dict(color="white", edgecolor=COL[k], hatch="///", lw=1.5))):
            a, lo, hi = v["edge"]; ax.bar(i + dx, a, .36, **st); ax.plot([i + dx] * 2, [lo, hi], color=INK, lw=1.2); ax.text(i + dx, hi + 4, f"{round_half_up(a, 1)}m", ha="center", fontsize=10.5)
            ax.plot(i + dx + np.linspace(-.1, .1, 5), [redo[s][k][key] for s in REDO], "o", ms=3.8, color=GRAY, mec="white", mew=.4)
            if k == "far": ax.plot(i + dx, v["median"], "D", color=INK, ms=5, label="真ん中の値（まれに遠くへ飛ぶ）" if dx < 0 else None)
        ax.text(i, M[k]["same"]["edge"][2] + 20, f"約{round_half_up(100 * (1 - w['ratio'][0]), 0):.0f}%近い", ha="center", fontsize=12.5, color=COL[k], fontweight="bold")
    ax.bar(0, 0, color=GRAY, label="毎年3粒"); ax.bar(0, 0, color="white", edgecolor=GRAY, hatch="///", label="1粒の年と5粒の年が交互"); ax.plot([], [], "o", color=GRAY, ms=4, label="場を作り直した5通り")
    ax.set_xticks([0, 1]); ax.set_xticklabels([JP["near"], JP["far"]]); ax.set_ylim(0, 240); ax.set_ylabel("20年後の端（m）"); ax.legend(frameon=False, fontsize=9.5, loc="upper left"); ax.set_title("平均が同じ3粒でも、多い年と少ない年が交互だと端は近い（400回の平均）", fontsize=12)
    save(fig, "a3644_edge_year20.png", SRC)

    # ---- 図2：年ごとの端 ----
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.4))
    for ax, k in zip(axes, ("near", "far")):
        ax.plot(range(21), M[k]["same"]["edge_by_year"], color=COL[k], lw=2, marker="o", ms=4, label="毎年3粒"); ax.plot(range(21), M[k]["1_5_low_first"]["edge_by_year"], color=COL[k], lw=1.6, ls="--", marker="o", ms=5, mfc="white", label="1粒の年（奇数年）と5粒の年（偶数年）")
        ax.set_xticks(range(0, 21, 2)); ax.set_xlim(0, 20.4); ax.set_ylim(0, None); ax.set_xlabel("年"); ax.set_title(JP[k], fontsize=12); ax.legend(frameon=False, fontsize=9.5, loc="upper left")
    axes[0].set_ylabel("端（m）"); fig.suptitle("年ごとの端の平均（左右で縦の目盛りが違う）", y=1.0, fontsize=12.5); fig.tight_layout(); save(fig, "a3644_by_year.png", SRC)

    # ---- 図3：振れの大きさ ----
    fig, ax = plt.subplots(figsize=(8.4, 4.6)); xs = [0, 1, 2, 2.5]
    for k in KERNELS:
        v = np.array([(1, 1, 1)] + [M[k][f"{lo:g}_{hi:g}_low_first"]["ratio"] for lo, hi in PAIRS]) * 100
        ax.errorbar(xs, v[:, 0], yerr=[v[:, 0] - v[:, 1], v[:, 2] - v[:, 0]], color=COL[k], marker="o", ms=5.5, lw=2, elinewidth=1, label=JP[k])
        if out["formula"][k]: ax.plot(xs, [100] + [100 * z for z in out["formula"][k].values()], ls=":", color=INK, lw=1.3, label="計算の値（まれに遠くへ飛ぶ形にはない）" if k == "near" else None)
    ax.set_xticks(xs); ax.set_xticklabels(["毎年3粒", "2粒と4粒", "1粒と5粒", "0.5粒と\n5.5粒"]); ax.set_ylim(0, 112); ax.set_ylabel("20年後の端の、毎年3粒に対する割合（%）"); ax.legend(frameon=False, fontsize=9.5, loc="lower left"); ax.set_title("年ごとの振れが大きいほど、端は近い（少ない年から始める・400回）", fontsize=12)
    save(fig, "a3644_wave_size.png", SRC)
    print("done", round(time.time() - t0, 1), "cpu", round(time.process_time(), 1))


if __name__ == "__main__":
    main()
