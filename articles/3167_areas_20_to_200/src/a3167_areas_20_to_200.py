"""3167 区画を20個から200個に増やすと、使う色の数の平均は、でたらめな順と隣の多い順とで、それぞれ何色増えるか（塗り分けの色の数）"""
import json
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from common import (make_field, colors_of, ORDERS, mean_band, round_half_up, field_check, rounded, save, FIELD_EXPECTED, FIELD_SEED, DATA, RES, BLUE, ORANGE, GREEN, INK)

NO = 3167
KINDS = (("空き地2割", "blank", dict(kind="blank")), ("形のそろった区画", "even", dict(kind="even")), ("短い境は隣としない", "short", dict(shortest=0.02)))
JP = {"random": "でたらめな順", "many": "隣の多い順", "last": "後回しの順"}
COL = {"random": ORANGE, "many": GREEN, "last": BLUE}
REMAKE = tuple(FIELD_SEED * 100 + k for k in range(1, 6))          # 場を作り直すときの種
SRC = f"出典：作成者が置いた架空の図（乱数の種 {FIELD_SEED}）。"


def show(v, nd=2):
    """図の数字（四捨五入）。引き算で出る小数の細かいずれを先に消す"""
    return f"{round_half_up(round(v, 10), nd):.{nd}f}"


def signed(v, nd=2):
    s = show(abs(v), nd); return ("+" if v >= 0 else "−") + s


def band(v):
    """図ごとの値の［平均, 幅の下, 幅の上］"""
    return list(mean_band(v))


def used(F, o="random"):
    """1枚ごとの使った色の数"""
    return colors_of(F, o).max(1)


def neighbors_mean(F):
    return float(np.mean([2 * len(e) / F["n"] for e in F["E"]]))


def span(v):
    """作り直した場の値の［いちばん小さい, いちばん大きい］"""
    return [min(v), max(v)]


def write_csv(path, rows):
    ks = list(rows[0])
    with open(path, "w", encoding="utf-8") as h:
        h.write(",".join(ks) + "\n")
        for r in rows:
            h.write(",".join(f"{r[k]:.6f}" if isinstance(r[k], float) else str(r[k]) for k in ks) + "\n")


def flat(name, m):
    """［値, 下, 上］を csv の3列に広げる"""
    return {name: m[0], name + "_lo": m[1], name + "_hi": m[2]}


def check_field():
    """共通の場の確かめの値と照らす"""
    raw = field_check(); got = rounded(raw)
    return {"expected": FIELD_EXPECTED, "got": got, "got_raw": raw, "all_equal": got == FIELD_EXPECTED}


def order_legend(ax, names, **kw):
    ax.legend(handles=[Patch(color=COL[o], label=JP[o]) for o in names], frameon=False, fontsize=10, **kw)


def growth(seed=FIELD_SEED, keep=None, **kw):
    """20区画と200区画の色の数の平均と、増え（別々の図なので、2つの標準誤差を2乗して足す）"""
    U, g = {}, {"mean": {}, "neighbors_mean": {}}
    for n in (20, 200):
        F = make_field(n, seed=seed, **kw); U[n] = {o: used(F, o) for o in ORDERS}; g["neighbors_mean"][str(n)] = neighbors_mean(F)
        for o in ORDERS: g["mean"].setdefault(o, {})[str(n)] = band(U[n][o])
        if keep is not None: keep[n] = U[n]
    se2 = lambda *v: sum(x.var(ddof=1) / len(x) for x in v)
    around = lambda d, s: [float(d), float(d - 1.96 * s ** .5), float(d + 1.96 * s ** .5)]
    g["gain"] = {o: around(U[200][o].mean() - U[20][o].mean(), se2(U[200][o], U[20][o])) for o in ORDERS}
    d = {n: U[n]["random"] - U[n]["many"] for n in U}; g["gain_random_minus_many"] = around(d[200].mean() - d[20].mean(), se2(d[200], d[20]))
    return g


def main():
    out = {"field_check": check_field()}; U = {}
    out["main"] = growth(keep=U); out["between"] = {}
    for n, m in ((50, 4000), (100, 1000), (400, 200)):
        F = make_field(n, m); U[n] = {o: used(F, o) for o in ORDERS}; out["between"][str(n)] = {"maps": m, "neighbors_mean": neighbors_mean(F), "mean": {o: band(U[n][o]) for o in ORDERS}}
    out["kinds"] = {k: growth(**kw) for _, k, kw in KINDS}
    out["remake"] = [{"seed": s, **growth(seed=s)} for s in REMAKE]
    out["remake_range"] = {**{"gain_" + o: span([e["gain"][o][0] for e in out["remake"]]) for o in ORDERS}, "gain_random_minus_many": span([e["gain_random_minus_many"][0] for e in out["remake"]])}
    out["remake_zero_inside"] = sum(e["gain_random_minus_many"][1] <= 0 <= e["gain_random_minus_many"][2] for e in out["remake"])
    (RES / f"a{NO}_main.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    cases = [("でたらめな点（主）", out["main"])] + [(f"作り直し{i + 1}", e) for i, e in enumerate(out["remake"])] + [(a, out["kinds"][k]) for a, k, _ in KINDS]
    write_csv(RES / "cases.csv", [{"case": a, "neighbors_20": v["neighbors_mean"]["20"], "neighbors_200": v["neighbors_mean"]["200"], **{f"mean_{o}_{n}": v["mean"][o][str(n)][0] for o in ORDERS for n in (20, 200)}, **{x: y for o in ORDERS for x, y in flat("gain_" + o, v["gain"][o]).items()}, **flat("gain_random_minus_many", v["gain_random_minus_many"])} for a, v in cases])
    N = (20, 50, 100, 200, 400)
    write_csv(DATA / "colors_count.csv", [{"areas": n, "order": o, "colors": k, "maps": int((U[n][o] == k).sum())} for n in N for o in ORDERS for k in range(3, 9)])

    # ---- 図1：区画の数と、使う色の数の平均 ----
    M = {n: (out["main"] if n in (20, 200) else out["between"][str(n)])["mean"] for n in N}; val = lambda n, o: M[n][o][str(n)] if n in (20, 200) else M[n][o]
    fig, axes = plt.subplots(1, 3, figsize=(12.5, 4.7), sharey=True)
    for ax, o in zip(axes, ("random", "many", "last")):
        for x, n in enumerate(N):
            b = val(n, o); ax.bar(x, b[0], width=.62, color=COL[o]); ax.plot([x, x], b[1:], color=INK, lw=1.5); ax.text(x, b[2] + .1, show(b[0]), ha="center", fontsize=10)
        ax.set_xticks(range(5)); ax.set_xticklabels(N); ax.set_xlabel("区画の数"); ax.set_ylim(0, 7.6); order_legend(ax, [o], loc="upper left"); ax.set_title(f"20→200区画で{signed(out['main']['gain'][o][0])}色", fontsize=12)
    axes[0].set_ylabel("使う色の数の平均"); fig.suptitle("区画の数と、使う色の数の平均（主な場）", y=1.0, fontsize=13); fig.tight_layout()
    save(fig, f"a{NO}_mean_by_areas.png", SRC + "20・50区画は4,000枚、100・200区画は1,000枚、400区画は200枚。細い縦線は95%の幅")

    # ---- 図2：置き方ごとの増え ----
    K = [cases[0]] + cases[-3:]; yy = np.arange(4)[::-1]; fig, ax = plt.subplots(figsize=(9, 4.8))
    for y, (a, v) in zip(yy, K):
        for d, o in ((.19, "random"), (-.19, "many")):
            b = v["gain"][o]; ax.barh(y + d, b[0], height=.36, color=COL[o]); ax.plot(b[1:], [y + d] * 2, color=INK, lw=1.4); ax.text(b[2] + .02, y + d, signed(b[0]), va="center", fontsize=10)
    ax.set_yticks(yy); ax.set_yticklabels([a for a, _ in K]); ax.set_xlim(0, 1.95); ax.set_xlabel("20区画から200区画への、使う色の数の平均の増え（色）"); order_legend(ax, ["random", "many"], loc="upper right")
    ax.set_title("どちらの順が多く増えるかは、図の置き方で入れかわる"); save(fig, f"a{NO}_gain_by_layout.png", SRC + "細い横線は95%の幅", y=-.02)

    # ---- 図3：2つの増えの差 ----
    yy = np.arange(len(cases))[::-1]; fig, ax = plt.subplots(figsize=(9, 5.2))
    for y, (a, v) in zip(yy, cases):
        b = v["gain_random_minus_many"]; ax.barh(y, b[0], height=.6, facecolor="white", edgecolor=INK, lw=1.1); ax.plot(b[1:], [y, y], color=INK, lw=2); ax.text(.128, y, signed(b[0], 3), va="center", fontsize=10)
    ax.axvline(0, color=INK, lw=1); ax.set_yticks(yy); ax.set_yticklabels([a for a, _ in cases]); ax.set_xlim(-.23, .18); ax.set_xticks((-.2, -.1, 0, .1)); ax.set_xticklabels(("−0.2", "−0.1", "0", "+0.1")); ax.set_xlabel("増えの差（でたらめな順の増え − 隣の多い順の増え、色）")
    ax.legend(handles=[Patch(facecolor="white", edgecolor=INK, label="増えの差"), Line2D([], [], color=INK, lw=2, label="95%の幅")], frameon=False, fontsize=10, loc="lower left", bbox_to_anchor=(0, .32))
    ax.set_title("2つの増えの差は、作り直しで0をまたぎ、置き方で逆になる"); save(fig, f"a{NO}_gain_difference.png", SRC + f"作り直しは種 {REMAKE[0]}〜{REMAKE[-1]}", y=-.02)


if __name__ == "__main__":
    main()
