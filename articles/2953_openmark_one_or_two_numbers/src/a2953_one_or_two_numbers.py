"""2953 1つのマスの数だけで決める解き方と、2つのマスの数を合わせて決める解き方とで、解ける割合は何ポイント違うのか？（マスを開けるパズル）

同じ盤を、1つのマスの数だけで決める解き方と、2つのマスの数も合わせる解き方で解き、運に頼らず最後まで解ける盤を数える。
"""
import json
import time
import numpy as np
import matplotlib.pyplot as plt
from common import *

SRC = "出典：作成者が置いた架空のデータ（記事2953）。作成者が置いた架空の場（乱数の種 2949）"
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


DENS = (.10, .15, .20)
LABEL = {1: "1つのマスの数だけ", 2: "2つのマスの数も合わせる"}


def run(field, d, around=True, with_total=True):
    mk = place(field, d, around=around)
    one, two = (solve(mk, field, level=k, guess=None) for k in (1, 2))
    a, b = one["solved"], two["solved"]
    row = {"size": NAME[field["size"]], "density": d, "marks": n_marks(d, field["size"]),
           "first_rule": "周りも" if around else "1マスだけ",
           "one_number": share(a), "two_numbers": share(b), "diff": diff_pt(b, a),
           "one_number_boards": int(a.sum()), "two_numbers_boards": int(b.sum()),
           "times": float(b.sum() / a.sum()),
           "only_one_number_solves": int((a & ~b).sum()),
           "rescued_in_stopped": share(b[~a])}
    if with_total:
        c = solve(mk, field, level=2, guess=None, use_total=True)["solved"]
        row["with_total"] = share(c); row["with_total_diff"] = diff_pt(c, b)
    return row, one, two


def main():
    t0 = time.time(); out = start(); rows = []; keep = None
    for size in (SMALL, LARGE):
        fd = make_field(size)
        for ar in (True, False):
            for d in DENS:
                row, one, two = run(fd, d, ar, with_total=ar)
                rows.append(row)
                if (size, ar, d) == (SMALL, True, .15):
                    keep = (one, two)
                print(row["size"], row["first_rule"], d, round(time.time() - t0, 1), flush=True)
    out["main"] = rows[1]; out["settings"] = rows
    out["remake"] = []
    for k in range(1, 6):
        r = run(make_field(SMALL, seed=295300 + k), .15, with_total=False)[0]
        out["remake"].append({"seed": 295300 + k, **{x: r[x] for x in ("one_number", "two_numbers", "diff", "times")}})

    # 止まった時に開いていた割合（9×9・15%）。解けた盤は別に数える
    bins = np.arange(0, 101, 10); where = []
    for i in range(10):
        r = {"open_share_from": int(bins[i]), "open_share_to": int(bins[i + 1])}
        for nm, s in zip(("one_number", "two_numbers"), keep):
            q = s["open_share"]; r[nm + "_boards"] = int((~s["solved"] & (q >= bins[i]) & (q < bins[i + 1])).sum())
        where.append(r)
    one, two = keep; z = ~one["solved"]
    out["stopped_main"] = {
        "one_number_median_open_share": float(np.median(one["open_share"][z])),
        "two_numbers_median_open_share": float(np.median(two["open_share"][~two["solved"]])),
        "one_number_stopped": int(z.sum()), "two_numbers_stopped": int((~two["solved"]).sum()),
        "more_open_not_solved": int((z & ~two["solved"] & (two["opened"] > one["opened"])).sum()),
        "same_open": int((z & (two["opened"] == one["opened"])).sum())}
    out["where_stopped"] = where
    finish(out, "a2953_main.json")
    write_csv(RES / "settings.csv", [{k: v for k, v in r.items() if not k.startswith("with_total")} for r in rows])
    write_csv(RES / "with_total.csv", [{k: r[k] for k in ("size", "density", "two_numbers", "with_total", "with_total_diff")} for r in rows if "with_total" in r])
    write_csv(RES / "remake.csv", out["remake"])
    write_csv(DATA / "where_stopped.csv", where)

    # 図1：解ける割合
    get = lambda size: [r for r in rows if r["size"] == NAME[size] and r["first_rule"] == "周りも"]
    x = np.arange(3); wd = .38
    fig, axes = plt.subplots(1, 2, figsize=(10.4, 4.6), sharey=True)
    for ax, size in zip(axes, (SMALL, LARGE)):
        rs = get(size)
        for off, key, c, lab in ((-wd / 2, "one_number", COL["one_number"], LABEL[1]), (wd / 2, "two_numbers", MAIN_COLOR[size], LABEL[2])):
            v = [r[key] for r in rs]
            ax.bar(x + off, [i["value"] for i in v], wd, color=c, yerr=err(v), error_kw={"ecolor": INK, "lw": 1, "capsize": 3}, label=lab)
            for xi, i in zip(x + off, v):
                ax.text(xi, i["value"] + 2.2, t(i["value"]) + "%", ha="center", fontsize=9)
        ax.set_xticks(x); ax.set_xticklabels([f"{100 * r['density']:.0f}%\n（印{r['marks']}個）" for r in rs])
        ax.set_title(f"{NAME[size]}の盤"); ax.set_xlabel("印の密度"); ax.set_ylim(0, 118); ax.set_yticks(range(0, 101, 20))
        ax.legend(frameon=False, fontsize=9, loc="upper right")
    axes[0].set_ylabel("手がかりだけで最後まで解けた盤（%）")
    fig.suptitle("2つのマスの数も合わせると、解ける盤が増える", y=1.0); fig.tight_layout()
    save(fig, "a2953_solved.png", SRC + "。各10,000枚、細い棒は95%の幅")

    # 図2：差と倍率
    fig, axes = plt.subplots(1, 2, figsize=(10.4, 4.4))
    for size, mkr in ((SMALL, "o"), (LARGE, "s")):
        rs = get(size); c = MAIN_COLOR[size]
        axes[0].errorbar(x, [r["diff"]["value"] for r in rs], yerr=err([r["diff"] for r in rs]), color=c, marker=mkr, capsize=3, label=f"{NAME[size]}の盤")
        for i, r in enumerate(rs):
            up = (r["diff"]["value"] > [q["diff"]["value"] for q in get(LARGE if size == SMALL else SMALL)][i])
            axes[0].text(i, r["diff"]["value"] + (2 if up else -3.6), t(r["diff"]["value"]), ha="center", fontsize=9, color=INK)
        rr = rs if size == SMALL else rs[:2]
        axes[1].plot(x[:len(rr)], [r["times"] for r in rr], color=c, marker=mkr, label=f"{NAME[size]}の盤" + ("" if size == SMALL else "（20%は出さない）"))
        for i, r in enumerate(rr):
            if i == 0 and size == SMALL:
                axes[1].text(0, .42, f"9×9 {t(r['times'])}倍\n30×16 {t(get(LARGE)[0]['times'])}倍", ha="center", fontsize=9)
            elif i:
                dx, dy = (.08, -.24) if size == SMALL and i == 1 else (0, .16)
                axes[1].text(i + dx, r["times"] + dy, t(r["times"]) + "倍", ha="left" if dx else "center", fontsize=9)
    axes[1].axhline(1, color=INK, ls=":", lw=1, label="1倍（同じ）")
    axes[0].set_ylim(0, 45); axes[1].set_ylim(0, 5.2)
    axes[0].set_ylabel("解ける割合の差（ポイント）"); axes[1].set_ylabel("解ける割合の比（倍）")
    axes[0].set_title("差は、3つの密度の中では15%でいちばん大きい"); axes[1].set_title("9×9の比は、20%でいちばん大きい")
    for ax in axes:
        ax.set_xticks(x); ax.set_xticklabels(["10%", "15%", "20%"]); ax.set_xlim(-.4, 2.4); ax.set_xlabel("印の密度"); ax.legend(frameon=False, fontsize=9, loc="upper left")
    fig.tight_layout()
    save(fig, "a2953_points_and_times.png", SRC + "。30×16・20%は1つのマスの数だけで解けた盤が少なく、比を出していない")

    # 図3：止まった所
    fig, ax = plt.subplots(figsize=(11.4, 4.8)); xx = np.arange(11)
    for off, nm, c, s, lab in ((-wd / 2, "one_number", COL["one_number"], one, LABEL[1]), (wd / 2, "two_numbers", COL["small"], two, LABEL[2])):
        v = [w[nm + "_boards"] for w in where] + [int(s["solved"].sum())]
        ax.bar(xx + off, v, wd, color=c, label=lab)
        for xi, q in zip(xx + off * 1.12, v):
            ax.text(xi, q + 80, f"{q:,}", ha="center", fontsize=7.5)
    ax.axvline(9.5, color=INK, ls=":", lw=1)
    ax.set_xticks(xx); ax.set_xticklabels([f"{b}〜{b + 10}%" for b in range(0, 100, 10)] + ["最後まで\n解けた"], fontsize=8.5)
    ax.yaxis.set_major_formatter(lambda y, _: f"{y:,.0f}")
    ax.set_xlabel("止まった時に開いていた割合（印でないマスのうち。区切りの大きい方の値は次に入れる）"); ax.set_ylabel("盤の数（10,000枚のうち）")
    ax.legend(frameon=False, loc="upper left"); ax.set_title("9×9・密度15%：どこまで開けて止まったか")
    save(fig, "a2953_where_stopped.png", SRC)
    print("done", round(time.time() - t0, 1))


if __name__ == "__main__":
    main()
