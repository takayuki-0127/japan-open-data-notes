"""2955 印の密度が20%の盤で、最初の1マスの数が0になる割合は何%で、0のとき広がって開く範囲は平均何マスなのか？（マスを開けるパズル）

最初の1マスだけに印を置かない決まりで、最初の数が0になる盤と、0のときに広がって開くマスの数を数える。
0になる割合は、組み合わせの数の式と並べる。
"""
import json
import time
from math import comb
import numpy as np
import matplotlib.pyplot as plt
from common import *

SRC = "出典：作成者が置いた架空のデータ（記事2955）。作成者が置いた架空の場（乱数の種 2949）"
NAME = {SMALL: "9×9", LARGE: "30×16"}
MAIN_COLOR = {SMALL: COL["small"], LARGE: COL["large"]}


def share(flag):
    """割合（%）・標準誤差・95%の幅"""
    n = len(flag); p = 100 * int(np.sum(flag)) / n; se = se_pct(p, n)
    return {"value": p, "se": se, "low": p - 1.96 * se, "high": p + 1.96 * se, "boards": n}


def mean_of(x, k=1.0):
    """平均・標準誤差・95%の幅"""
    x = np.asarray(x, dtype=float); m = k * float(x.sum()) / len(x); se = k * se_mean(x)
    return {"value": m, "se": se, "low": m - 1.96 * se, "high": m + 1.96 * se, "boards": len(x)}


def diff_pt(a, b):
    """同じ盤どうしの差 a−b（ポイント）"""
    return mean_of(a.astype(float) - b.astype(float), 100)


def err(items):
    return 1.96 * np.array([i["se"] for i in items])


def t(x, nd=2):
    return f"{round_half_up(x, nd):.{nd}f}"


def flat(row):
    out = {}
    for k, v in row.items():
        if isinstance(v, dict):
            out.update({k if a == "value" else f"{k}_{a}": b for a, b in v.items()})
        else:
            out[k] = v
    return out


def write_csv(path, rows):
    rows = [flat(r) for r in rows]
    with open(path, "w", encoding="utf-8") as f:
        f.write(",".join(rows[0]) + "\n")
        for r in rows:
            f.write(",".join(f"{v:.6f}" if isinstance(v, float) else str(v) for v in r.values()) + "\n")


def start():
    got = field_check()
    return {"field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}}


def finish(out, name):
    with open(RES / name, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)


PLACES = ("真ん中", "端", "角")
AROUND = (8, 5, 3)                       # 場所ごとの、周りのマスの数


def formula(size, d):
    """最初の数が0になる割合（%）：場所ごとと、場所の数で重みを付けた全体"""
    cells, m = size[0] * size[1], n_marks(d, size); kind = place_kind(size)
    p = [100 * comb(cells - 1 - k, m) / comb(cells - 1, m) for k in AROUND]
    return p, sum(p[i] * int((kind == i).sum()) for i in range(3)) / cells


def run(field, d):
    size = field["size"]; cells = size[0] * size[1]; m = n_marks(d, size)
    kind = place_kind(size)[field["first"]]
    num, area = first_open(place(field, d, around=False), field); z = num == 0
    fp, fall = formula(size, d); a = area[z]
    row = {"size": NAME[size], "density": d, "marks": m, "safe_cells": cells - m, "zero": share(z), "zero_boards": int(z.sum()), "zero_formula": fall,
           "area": mean_of(a), "median": float(np.median(a)), "p10": float(np.percentile(a, 10)), "p90": float(np.percentile(a, 90)),
           "min": int(a.min()), "max": int(a.max()), "area_pct_of_safe": 100 * float(a.mean()) / (cells - m), "area_all_boards": mean_of(area),
           "half_or_more_of_safe": share(a >= (cells - m) / 2), "area_sd": float(a.std(ddof=1))}
    # 確かめ：周りにも印を置かない決まりで、同じ場所から広がるマスの数
    n2, a2 = first_open(place(field, d, around=True), field)
    places = [{"size": NAME[size], "density": d, "place": PLACES[i], "around_cells": AROUND[i], "cells": int((place_kind(size) == i).sum()), "boards": int((kind == i).sum()),
               "zero": share(z[kind == i]), "zero_formula": fp[i], "area": mean_of(area[z & (kind == i)]),
               "area_around_rule": mean_of(a2[kind == i])} for i in range(3)]
    return row, places, a


def main():
    t0 = time.time(); out = start(); rows, places, spread = [], [], {}
    for size in (SMALL, LARGE):
        fd = make_field(size)
        for d in (.10, .15, .20):
            r, p, a = run(fd, d); rows.append(r); places += p; spread[size, d] = a
            print(r["size"], d, round(time.time() - t0, 1), flush=True)
    out["main"] = [r for r in rows if r["density"] == .20]; out["settings"] = rows; out["places"] = places; out["remake"] = []
    for size, n, ks in ((SMALL, N_BOARDS, range(1, 6)), (LARGE, 3000, range(1, 4))):
        for k in ks:
            r = run(make_field(size, n, 295500 + k), .20)[0]
            out["remake"].append({"size": NAME[size], "seed": 295500 + k, "boards": n, "zero": r["zero"], "area": r["area"]})
    finish(out, "a2955_main.json")
    write_csv(RES / "settings.csv", rows); write_csv(RES / "places.csv", places); write_csv(RES / "remake.csv", out["remake"])
    hist = []; width = {SMALL: 5, LARGE: 10}
    for size in (SMALL, LARGE):
        a = spread[size, .20]; w = width[size]
        for lo in range(1, int(a.max()) + 1, w):
            hist.append({"size": NAME[size], "cells_from": lo, "cells_to": lo + w - 1, "boards": int(((a >= lo) & (a < lo + w)).sum())})
    write_csv(DATA / "spread_hist.csv", hist)

    c = COL["first_only"]; x = np.arange(4)
    fig, axes = plt.subplots(1, 2, figsize=(10.6, 4.6), sharey=True)
    for ax, size in zip(axes, (SMALL, LARGE)):
        p = [q for q in places if q["size"] == NAME[size] and q["density"] == .20]; r = next(q for q in rows if q["size"] == NAME[size] and q["density"] == .20)
        v = [r["zero"]] + [q["zero"] for q in p]; f = [r["zero_formula"]] + [q["zero_formula"] for q in p]
        ax.bar(x, [i["value"] for i in v], .6, color=c, yerr=err(v), error_kw={"ecolor": INK, "lw": 1, "capsize": 3}, label="数えた割合（最初の1マスだけ印でない決まり）")
        ax.plot(x + .2, f, "D", color=INK, ms=5, label="式の値")
        for xi, i, g in zip(x, v, f):
            ax.text(xi, max(i["value"] + 1.96 * i["se"], g) + 1.6, t(i["value"]) + "%", ha="center", fontsize=9)
        ax.set_xticks(x); ax.set_xticklabels(["全部", "真ん中\n（周り8）", "端\n（周り5）", "角\n（周り3）"]); ax.set_title(f"{NAME[size]}（印{r['marks']}個）"); ax.set_xlabel("最初の1マスの場所"); ax.set_ylim(0, 80)
        ax.legend(frameon=False, fontsize=9, loc="upper left")
    axes[0].set_ylabel("最初の数が0になる割合（%）"); fig.suptitle("密度20%：周りのマスが少ない場所ほど、最初の数は0になりやすい", y=1.0); fig.tight_layout()
    save(fig, "a2955_zero_share.png", SRC + "。各10,000枚、細い棒は95%の幅")

    fig, axes = plt.subplots(1, 2, figsize=(10.6, 4.6))
    for ax, size in zip(axes, (SMALL, LARGE)):
        r = next(q for q in rows if q["size"] == NAME[size] and q["density"] == .20); h = [q for q in hist if q["size"] == NAME[size]]; w = width[size]
        ax.bar([q["cells_from"] - .5 + w / 2 for q in h], [q["boards"] for q in h], w * .92, color=c, label=f"最初の数が0の盤（{r['zero_boards']:,}枚）")
        ax.axvline(r["area"]["value"], color=INK, ls=":", lw=1.4, label=f"平均 {t(r['area']['value'])}マス")
        ax.axvline(r["median"], color=INK, lw=1, label=f"中央値 {r['median']:g}マス")
        ax.set_xlim(0, None); ax.set_title(f"{NAME[size]}（印でないマスは{r['safe_cells']}）"); ax.set_xlabel(f"広がって開いたマスの数（{w}マス刻み、最初の1マスも入れる）"); ax.legend(frameon=False, fontsize=9)
    axes[0].set_ylabel("盤の数"); fig.suptitle("密度20%：0のときの広がりは、盤によって大きく違う", y=1.0); fig.tight_layout()
    save(fig, "a2955_spread_hist.png", SRC + "。最初の1マスだけ印でない決まり")

    fig, axes = plt.subplots(1, 2, figsize=(10.6, 4.4), sharey=True)
    for ax, size in zip(axes, (SMALL, LARGE)):
        p = [q for q in places if q["size"] == NAME[size] and q["density"] == .20]; v = [q["area"] for q in p]
        ax.bar(x[:3], [i["value"] for i in v], .55, color=c, yerr=err(v), error_kw={"ecolor": INK, "lw": 1, "capsize": 3}, label="最初の1マスだけ印でない決まり")
        for xi, i in zip(x, v):
            ax.text(xi, i["value"] + 1.96 * i["se"] + .8, t(i["value"]) + "マス", ha="center", fontsize=9)
        ax.set_xticks(x[:3]); ax.set_xticklabels([f"{q['place']}\n（0の盤{q['area']['boards']:,}枚）" for q in p]); ax.set_title(f"{NAME[size]}の盤"); ax.set_xlabel("最初の1マスの場所"); ax.set_ylim(0, 52)
        ax.legend(frameon=False, fontsize=9, loc="upper right")
    axes[0].set_ylabel("0のとき広がって開くマスの数の平均"); fig.suptitle("密度20%：広がりの平均は、真ん中から始めた盤のほうが大きい", y=1.0); fig.tight_layout()
    save(fig, "a2955_spread_by_place.png", SRC + "。細い棒は95%の幅")
    print("done", round(time.time() - t0, 1))


if __name__ == "__main__":
    main()
