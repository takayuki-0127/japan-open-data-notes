"""2951 同じ密度15%でも、9×9と30×16とで、運に頼って開ける回数の平均は何回違うのか？（マスを開けるパズル）

共通の場（場の種2949）の9×9と30×16の盤10,000枚ずつ。確実に決まるマスがなくなるたびに、
印のありそうな割合の見込みがいちばん低いマスを1つ開ける。印を開けても、印と分かったことにして最後まで続け、その回数を数える。
"""
import json
import numpy as np
import matplotlib.pyplot as plt
from common import (SMALL, LARGE, N_BOARDS, make_field, n_marks, place, solve, field_check, FIELD_EXPECTED, se_pct,
                    se_mean, round_half_up, save, COL, INK, RES, DATA)

NO = 2951
SRC = "出典：作成者が置いた架空の盤（記事2951、乱数の種 2949）"
DENS = (0.10, 0.15, 0.20)
NAME = {SMALL: "9×9", LARGE: "30×16"}
CELLS = {s: s[0] * s[1] for s in (SMALL, LARGE)}
Z95 = 1.96


def rate(x):
    """割合（%）と標準誤差・95%の幅"""
    x = np.asarray(x, dtype=bool)
    p = 100 * float(x.mean()); s = se_pct(p, len(x))
    return {"n": len(x), "count": int(x.sum()), "pct": p, "se": s, "lo": p - Z95 * s, "hi": p + Z95 * s}


def gap(a, b):
    """同じ盤どうしの差（a−b、ポイント）と標準誤差・95%の幅"""
    d = 100 * (np.asarray(a, dtype=float) - np.asarray(b, dtype=float))
    m, s = float(d.mean()), se_mean(d)
    return {"diff": m, "se": s, "lo": m - Z95 * s, "hi": m + Z95 * s}


def tidy(o):
    """小数6桁にそろえて書き出す"""
    if isinstance(o, dict):
        return {k: tidy(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [tidy(v) for v in o]
    if isinstance(o, (float, np.floating)):
        return round_half_up(o, 6)
    if isinstance(o, np.integer):
        return int(o)
    return o


def write_csv(path, rows):
    keys = list(rows[0])
    with open(path, "w", encoding="utf-8") as f:
        f.write(",".join(keys) + "\n")
        for r in rows:
            f.write(",".join("" if r[k] is None else f"{r[k]:.6f}" if isinstance(r[k], float) else str(r[k]) for k in keys) + "\n")


def keep(fig, name, source, y=-0.06):
    """軸の題と重ならない高さに出典の行を置いて保存する"""
    save(fig, name, source, y)


def write_json(name, out):
    with open(RES / name, "w", encoding="utf-8") as f:
        json.dump(tidy(out), f, ensure_ascii=False, indent=1)


def check_field():
    got = field_check()
    ok = got == FIELD_EXPECTED
    print("共通の場の確かめ", ok, flush=True)
    return {"expected": FIELD_EXPECTED, "got": got, "all_equal": ok}


def mean(x):
    m, s = float(np.mean(x)), se_mean(x)
    return {"mean": m, "se": s, "lo": m - Z95 * s, "hi": m + Z95 * s}


def compare(a, b):
    """別の盤どうし（a＝9×9、b＝30×16）の平均の差と比"""
    d = float(b.mean() - a.mean()); s = float(np.hypot(se_mean(a), se_mean(b)))
    r = float(b.mean() / a.mean()); sr = r * float(np.hypot(se_mean(a) / a.mean(), se_mean(b) / b.mean()))
    return {"diff": d, "se": s, "lo": d - Z95 * s, "hi": d + Z95 * s, "ratio": r, "ratio_lo": r - Z95 * sr, "ratio_hi": r + Z95 * sr}


def main():
    out = {"field_check": check_field()}
    cell_ratio = CELLS[LARGE] / CELLS[SMALL]
    rows, gaps, dist, hold = [], [], [], {}
    for rule, ar in (("周りも", True), ("1マスだけ", False)):
        for d in DENS:
            g = {}
            for size in (SMALL, LARGE):
                fd = make_field(size)
                r = solve(place(fd, d, around=ar), fd); x = r["guesses"]; g[size] = x
                m = mean(x); per = 100 / CELLS[size]
                z = rate(x == 0)
                rows.append({"board": NAME[size], "rule": rule, "density_pct": 100 * d, "marks": n_marks(d, size), **m,
                             "median": float(np.median(x)), "q90": float(np.percentile(x, 90)), "max": int(x.max()),
                             "zero_pct": z["pct"], "zero_se": z["se"], "mean_if_any": float(x[x > 0].mean()),
                             "per_100_cells": m["mean"] * per, "per_100_cells_se": m["se"] * per, "hits_mean": float(r["hits"].mean())})
                if ar and d == 0.15:
                    hold[size] = x
                    for k in range(7):
                        v = rate(x == k if k < 6 else x >= 6)
                        dist.append({"board": NAME[size], "guesses": str(k) if k < 6 else "6以上", **v})
                print(rows[-1], flush=True)
            c = compare(g[SMALL], g[LARGE])
            gaps.append({"rule": rule, "density_pct": 100 * d, **c, "if_same_as_cells": float(g[SMALL].mean() * cell_ratio)})
    out["by_board"], out["gaps"], out["distribution_15"] = rows, gaps, dist
    pick = lambda nm, rule="周りも": [r for r in rows if r["board"] == nm and r["rule"] == rule]
    s, l = pick("9×9")[1], pick("30×16")[1]
    a, b = (hold[z] * 100 / CELLS[z] for z in (SMALL, LARGE))
    out["main"] = {"small": s, "large": l, **gaps[1], "cell_ratio": cell_ratio, "per_100_cells_gap": compare(a, b),
                   "zero_gap_pt": s["zero_pct"] - l["zero_pct"]}

    remade = []
    for size, n, times in ((SMALL, N_BOARDS, 5), (LARGE, 3000, 3)):
        for k in range(1, times + 1):
            f = make_field(size, n, NO * 100 + k); x = solve(place(f, 0.15), f)["guesses"]
            remade.append({"board": NAME[size], "boards": n, "seed": NO * 100 + k, **mean(x), "zero_pct": 100 * float((x == 0).mean())})
    out["remade"] = remade

    write_json("a2951_main.json", out)
    write_csv(RES / "by_board.csv", rows)
    write_csv(RES / "gaps.csv", gaps)
    write_csv(RES / "remade_fields.csv", remade)
    write_csv(DATA / "distribution_15.csv", dist)

    cols = {"9×9": COL["small"], "30×16": COL["large"]}

    # ---- 図1：平均の回数と、マスの数に合わせて増やした値 ----
    fig, ax = plt.subplots(figsize=(7.6, 4.5))
    for i, (nm, r) in enumerate((("9×9", s), ("30×16", l))):
        ax.bar(i, r["mean"], color=cols[nm], width=0.5, label=f"{nm}の盤")
        ax.errorbar(i, r["mean"], yerr=Z95 * r["se"], fmt="none", ecolor=INK, elinewidth=1, capsize=5, label="95%の幅" if i else None)
        ax.text(i, r["mean"] + 0.1, f"{r['mean']:.4f}回", ha="center", fontsize=10.5)
    y = gaps[1]["if_same_as_cells"]
    ax.plot([0.7, 1.3], [y, y], color=INK, ls=":", lw=1.8, label="9×9の回数をマスの数の比（5.93倍）で増やした値")
    ax.text(1, y + 0.08, f"{y:.2f}回", ha="center", fontsize=10.5)
    ax.set_xticks([0, 1]); ax.set_xticklabels(["9×9（81マス、印12個）", "30×16（480マス、印72個）"])
    ax.set_xlim(-0.6, 1.6); ax.set_ylim(0, 4.6); ax.set_ylabel("運に頼って開けた回数（1枚の平均）")
    ax.legend(frameon=False, fontsize=9.5, loc="upper left")
    ax.set_title("マスは5.93倍でも、運に頼る回数は1.58倍")
    keep(fig, "a2951_mean_two_sizes.png", SRC + "。密度15%、10,000枚ずつ、最初の1マスとその周りは印でない")

    # ---- 図2：回数の散らばり ----
    fig, ax = plt.subplots(figsize=(8, 4.5))
    for k, nm in enumerate(("9×9", "30×16")):
        q = [r for r in dist if r["board"] == nm]; x = np.arange(7) + (k - 0.5) * 0.4
        ax.bar(x, [r["pct"] for r in q], width=0.38, color=cols[nm], label=f"{nm}の盤")
        ax.errorbar(x, [r["pct"] for r in q], yerr=[Z95 * r["se"] for r in q], fmt="none", ecolor=INK, elinewidth=1, capsize=2, label="95%の幅" if k else None)
        for u, r in zip(x, q):
            ax.text(u, r["pct"] + 1.8, f"{r['pct']:.1f}", ha="center", fontsize=8.5)
    ax.set_xticks(range(7)); ax.set_xticklabels([r["guesses"] for r in q]); ax.set_ylim(0, 80)
    ax.set_xlabel("1枚の盤で運に頼って開けた回数（回）"); ax.set_ylabel("盤の割合（%）")
    ax.legend(frameon=False, fontsize=9.5); ax.set_title("どちらの盤も、いちばん多いのは0回")
    keep(fig, "a2951_distribution.png", SRC + "。密度15%、10,000枚ずつ")

    # ---- 図3：密度を変えたとき、1枚当たりと100マス当たり ----
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.3))
    for ax, key, se, yl, tt, fm in ((axes[0], "mean", "se", "1枚当たりの回数", "1枚当たりでは広い盤が多い", "{:.2f}"),
                                    (axes[1], "per_100_cells", "per_100_cells_se", "100マス当たりの回数", "100マス当たりでは小さい盤が多い", "{:.2f}")):
        for nm, mk in (("9×9", "o"), ("30×16", "s")):
            q = pick(nm); xx = [r["density_pct"] for r in q]
            ax.errorbar(xx, [r[key] for r in q], yerr=[Z95 * r[se] for r in q], color=cols[nm], marker=mk, ms=6, lw=2, ecolor=INK, elinewidth=1, capsize=3,
                        label=f"{nm}の盤")
            top = (nm == "30×16") == (key == "mean")
            for u, r in zip(xx, q):
                ax.annotate(fm.format(r[key]), (u, r[key]), (-14 if top and u > 10 else 0, 8 if top else -15), textcoords="offset points", ha="center", fontsize=9)
        ax.set_xticks([10, 15, 20]); ax.set_xlim(9, 21); ax.margins(y=0.15); ax.set_xlabel("印の密度（%）"); ax.set_ylabel(yl); ax.set_title(tt, fontsize=12)
        lo, hi = ax.get_ylim(); ax.set_ylim(-0.12 * hi, hi)
        ax.legend(frameon=False, fontsize=9.5, loc="upper left")
    keep(fig, "a2951_by_density.png", SRC + "。黒い棒は95%の幅")


if __name__ == "__main__":
    main()
