"""2954 確実に開けられるマスがなくなって止まる盤は何%で、止まる所は盤を開けた割合で何%の所に多いのか？（マスを開けるパズル）

手がかりだけで解き、確実に決まるマスが初めてなくなった時の、開いたマス÷印でないマスの数（%）を10%刻みで数える。
"""
import json
import time
import numpy as np
import matplotlib.pyplot as plt
from common import *

SRC = "出典：作成者が置いた架空のデータ（記事2954）。作成者が置いた架空の場（乱数の種 2949）"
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


BINS = np.arange(0, 101, 10)


def run(field, d, around=True):
    mk = place(field, d, around=around); r = solve(mk, field, guess=None)
    s = ~r["solved"]; q = r["open_share"][s]; safe = mk.shape[1] - n_marks(d, field["size"])
    left = safe - r["stuck_open"][s]
    num, area = first_open(mk, field)
    h = np.histogram(q, bins=BINS)[0]
    at_mean = int(np.floor(q.mean() / 10))
    row = {"size": NAME[field["size"]], "density": d, "marks": n_marks(d, field["size"]), "safe_cells": safe,
           "first_rule": "周りも" if around else "1マスだけ", "stopped": share(s), "stopped_boards": int(s.sum()),
           "under10": share(q < 10), "under20": share(q < 20), "middle_20_to_80": share((q >= 20) & (q < 80)), "over80": share(q >= 80), "over90": share(q >= 90),
           "median_share": float(np.median(q)), "mean_share": float(q.mean()),
           "mean_bin_from": 10 * at_mean, "mean_bin": share((q >= 10 * at_mean) & (q < 10 * at_mean + 10)),
           "first_area_only": share(r["stuck_open"][s] == area[s]), "one_cell_only": share(r["stuck_open"][s] == 1),
           "left_median": float(np.median(left)), "left_over90_median": float(np.median(left[q >= 90])),
           "left_1_or_2": share(left <= 2), "over90_of_all": share(r["open_share"][:] * s >= 90)}
    bins = [{"size": row["size"], "density": d, "first_rule": row["first_rule"], "from": int(BINS[i]), "to": int(BINS[i + 1]),
             "boards": int(h[i]), "share": share((q >= BINS[i]) & (q < BINS[i + 1]))} for i in range(10)]
    if not around:
        z = (num == 0) & s; w = r["open_share"][z]
        row["zero_stopped_boards"] = int(z.sum()); row["zero_median_share"] = float(np.median(w)); row["zero_over90"] = share(w >= 90)
    return row, bins


def main():
    t0 = time.time(); out = start(); rows, bins = [], {}
    for size in (SMALL, LARGE):
        fd = make_field(size)
        for ar in (True, False):
            for d in (.15, .20):
                r, b = run(fd, d, ar); rows.append(r); bins[size, d, ar] = b
                print(r["size"], r["first_rule"], d, round(time.time() - t0, 1), flush=True)
    out["main"] = [r for r in rows if r["density"] == .20 and r["first_rule"] == "周りも"]
    out["settings"] = rows; out["bins"] = [x for b in bins.values() for x in b]
    out["remake"] = []
    for size, n, ks in ((SMALL, N_BOARDS, range(1, 6)), (LARGE, 3000, range(1, 4))):
        for k in ks:
            r, b = run(make_field(size, n, 295400 + k), .20)
            top = max(b, key=lambda i: i["boards"])
            out["remake"].append({"size": NAME[size], "seed": 295400 + k, "boards": n, "stopped": r["stopped"]["value"],
                                  "under10": r["under10"]["value"], "over90": r["over90"]["value"], "median_share": r["median_share"],
                                  "mean_share": r["mean_share"], "largest_bin_from": top["from"]})
    finish(out, "a2954_main.json")
    keys = [k for k in rows[0]]
    write_csv(RES / "settings.csv", [{k: r[k] for k in keys} for r in rows])
    write_csv(RES / "remake.csv", out["remake"])
    write_csv(DATA / "stop_bins.csv", out["bins"])

    def panel(ax, size, d, ar, color, lab, ymax):
        b = bins[size, d, ar]; r = next(q for q in rows if (q["size"], q["density"], q["first_rule"]) == (NAME[size], d, "周りも" if ar else "1マスだけ"))
        v = [i["share"] for i in b]; x = np.arange(5, 100, 10)
        ax.bar(x, [i["value"] for i in v], 8.6, color=color, yerr=err(v), error_kw={"ecolor": INK, "lw": 1, "capsize": 2}, label=lab)
        for xi, i in zip(x, v):
            ax.text(xi, i["value"] + 1.96 * i["se"] + ymax * .012, t(i["value"], 1), ha="center", fontsize=8.5, zorder=5,
                    bbox={"facecolor": "white", "edgecolor": "none", "pad": .6})
        ax.set_xticks(BINS); ax.set_xlim(0, 100); ax.set_ylim(0, ymax)
        ax.set_xlabel("止まった時に開いていた割合（印でないマスのうちの%）")
        ax.set_title(f"{NAME[size]}：{r['stopped_boards']:,}枚（{t(r['stopped']['value'])}%）が止まる", fontsize=12)
        return r

    for d, ymax, name, title in ((.20, 66, "a2954_stop_20.png", "密度20%：90%以上開けた所がいちばん多く、30×16は始まりの側にも集まる"),
                                 (.15, 100, "a2954_stop_15.png", "密度15%：止まる盤は減り、終わりの側に寄る")):
        fig, axes = plt.subplots(1, 2, figsize=(11, 4.6), sharey=True)
        for ax, size in zip(axes, (SMALL, LARGE)):
            r = panel(ax, size, d, True, MAIN_COLOR[size], f"{NAME[size]}の止まった盤", ymax)
            ax.axvline(r["mean_share"], color=INK, ls=":", lw=1.4, label=f"平均 {t(r['mean_share'])}%")
            ax.axvline(r["median_share"], color=INK, ls="-", lw=1, label=f"中央値 {t(r['median_share'])}%")
            ax.legend(frameon=False, fontsize=9, loc="upper left")
        axes[0].set_ylabel("止まった盤のうちの割合（%）")
        fig.suptitle(title, y=1.0); fig.tight_layout()
        save(fig, name, SRC + "。各10,000枚、細い棒は95%の幅")

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.6), sharey=True)
    for ax, size in zip(axes, (SMALL, LARGE)):
        panel(ax, size, .20, False, COL["first_only"], "最初の1マスだけ印でない決まり", 105)
        ax.legend(frameon=False, fontsize=9, loc="upper right")
    axes[0].set_ylabel("止まった盤のうちの割合（%）")
    fig.suptitle("密度20%で最初の1マスだけを印でなくすると、ほとんどが始まりで止まる", y=1.0); fig.tight_layout()
    save(fig, "a2954_first_only.png", SRC + "。各10,000枚、細い棒は95%の幅")
    print("done", round(time.time() - t0, 1))


if __name__ == "__main__":
    main()
