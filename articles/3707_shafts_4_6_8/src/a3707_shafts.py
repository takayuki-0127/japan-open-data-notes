"""3707 枠を4つから6つ・8つに増やし、毎段その半分をでたらめに上げると、5目以上の浮きは何倍ずつになるのか？（織り柄の糸の浮き）

共通の場と同じ乱数で、枠の数と1段に上げる数（枠の半分）だけを変えて数える。
1目ごとに半々で決めた布は [3707, 1] から引く。
"""
import csv, json
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from common import *

SRC = "出典：作成者が置いた架空のデータ（記事3707。架空の織り柄の布、乱数の種 3705）"
REMAKE = [FIELD_SEED * 100 + k for k in range(1, 6)]          # 場の作り直し5通り
MODES = [                                                      # 場の決まりを1つだけ変える
    ("主な場", {}),
    ("隣の縦糸も同じ枠でよい", dict(same_end=True)),
    ("続けて同じ踏み方でよい", dict(same_pick=True)),
    ("枠に順に通す", dict(straight=True)),
    ("上げる枠を1〜3つからでたらめに", dict(sizes=(1, 2, 3))),
    ("80本×80段", dict(ends=80, picks=80)),
    ("布の端に触れた浮きを除く", dict(inner=True)),
]


def cloth_of(seed=FIELD_SEED, runs=RUNS, ends=ENDS, picks=PICKS, shafts=SHAFTS, sizes=(LIFT,),
             same_end=False, same_pick=False, straight=False):
    if not straight:
        return field_cloth(seed, runs, ends, picks, shafts, sizes, same_end, same_pick)
    u, v = draw_field(seed, runs)
    table = lift_table(shafts, sizes)
    th = np.repeat((np.arange(ends) % shafts)[None], runs, 0)
    tr = (pick_free if same_pick else pick_no_repeat)(v[:, :picks], len(table))
    return weave(th, table[tr])


def hist_of(inner=False, **k):
    return float_hist(cloth_of(**k), inner)


def check_field():
    got = rounded(field_check())
    assert got == FIELD_EXPECTED, "共通の場の確かめの値が合わない"
    return {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}


def clean(x):
    """json に書ける形にする（小数は小数10桁で切りそろえる）"""
    if isinstance(x, dict):
        return {str(k): clean(v) for k, v in x.items()}
    if isinstance(x, (list, tuple, np.ndarray)):
        return [clean(v) for v in x]
    if isinstance(x, (bool, np.bool_)):
        return bool(x)
    if isinstance(x, (int, np.integer)):
        return int(x)
    if isinstance(x, (float, np.floating)):
        return round(float(x), 10)
    return x


def dump(name, out):
    with open(RES / name, "w", encoding="utf-8") as f:
        json.dump(clean(out), f, ensure_ascii=False, indent=1)


def wcsv(path, head, rows):
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, lineterminator="\n"); w.writerow(head)
        for r in rows:
            w.writerow([round_half_up(v, 4) if isinstance(v, (float, np.floating)) else v for v in r])
    with open(path, encoding="utf-8", newline="") as f:
        assert {len(r) for r in csv.reader(f)} == {len(head)} and len(set(head)) == len(head)


def num(v, nd=4):
    s = f"{round_half_up(v, nd):.{nd}f}"
    return s.rstrip("0").rstrip(".") if "." in s else s

def fix(v, nd=2):
    """図の中の数字。小数の桁をそろえる"""
    return f"{round_half_up(v, nd):.{nd}f}"


def by_formula(least=LONG, ends=ENDS, picks=PICKS, shafts=SHAFTS, sizes=(LIFT,), same_end=False, same_pick=False, straight=False, inner=False):
    """least 目以上の浮きの数の見込み（1枚あたり、式）。返り値は（縦糸の分、横糸の分）。
    同じ側が次の目でも続く割合を q、その側にいる割合を a とすると、n 目の糸1本では
    a×q^(least−1)×（1＋（n−least）×（1−q））か所。inner は両端に触れない浮きだけを足し合わせる"""
    def one(a, q, n):
        if inner:
            return sum((n - 1 - k) * a * (1 - q) ** 2 * q ** (k - 1) for k in range(least, n - 1))
        return a * q ** (least - 1) * (1 + (n - least) * (1 - q))
    t = lift_table(shafts, sizes); m = len(t); up = int(t[:, 0].sum())
    warp = sum(one(s / m, s / m if same_pick else (s - 1) / (m - 1), picks) for s in (up, m - up))
    if straight:                                               # 枠に順に通すと、横糸の浮きは上げ方だけで決まる
        d = t[:, np.arange(ends) % shafts][:, None, :]
        weft = float(count_long(float_hist(d, inner), least, KINDS[2:]).mean())
    else:
        weft = float(np.mean([sum(one(s / shafts, s / shafts if same_end else (s - 1) / (shafts - 1), ends) for s in (r.sum(), shafts - r.sum())) for r in t]))
    return ends * warp, picks * weft


SH = (4, 6, 8)


def half(k, **m):
    return hist_of(**{**m, "shafts": k, "sizes": (k // 2,)})


def row_formula(least=LONG, **m):
    """枠6つ・枠8つの、枠4つに対する倍率の見込み（式）"""
    f = [sum(by_formula(least, **{**m, "shafts": k, "sizes": (k // 2,)})) for k in SH]
    return [f[1] / f[0], f[2] / f[0]]


def main():
    out = {"field_check": check_field()}
    H = {k: half(k) for k in SH}; N = {k: count_long(H[k]) for k in SH}
    out["cases"] = {k: {"long_floats": mean_band(N[k]), "ratio_to_4": ratio_band(N[k], N[4]), "mean_longest": mean_band(longest(H[k])),
                        "warp": count_long(H[k], kinds=KINDS[:2]).mean(), "weft": count_long(H[k], kinds=KINDS[2:]).mean(), "ways": len(lift_table(k, (k // 2,)))} for k in SH}
    for k in SH:
        out["cases"][k]["formula"] = by_formula(shafts=k, sizes=(k // 2,))
    out["formula_ratio"] = row_formula()
    out["ratio_8_to_6"] = ratio_band(N[8], N[6])
    out["pair"] = {"pct_6_more_than_4": 100 * (N[6] > N[4]).mean(), "pct_8_more_than_4": 100 * (N[8] > N[4]).mean(), "pct_8_more_than_6": 100 * (N[8] > N[6]).mean()}
    ch = float_hist(np.random.default_rng([3707, 1]).random((RUNS, 40, 40)) < .5)
    out["coin"] = {"long_floats": mean_band(count_long(ch)), "mean_longest": longest(ch).mean(), "warp": count_long(ch, kinds=KINDS[:2]).mean(), "weft": count_long(ch, kinds=KINDS[2:]).mean()}
    out["lines"] = {}
    for L in (3, 4, 5, 6, 7, 8):
        c = {k: count_long(H[k], L) for k in SH}
        out["lines"][L] = {"counts": [c[k].mean() for k in SH], "ratio_6": ratio_band(c[6], c[4]), "ratio_8": ratio_band(c[8], c[4]), "formula_ratio": row_formula(L)}
    out["modes"] = {}
    for name, m in MODES:
        if "sizes" in m: continue
        c = {k: count_long(half(k, **m)) for k in SH}
        out["modes"][name] = {"counts": [c[k].mean() for k in SH], "ratio_6": ratio_band(c[6], c[4]), "ratio_8": ratio_band(c[8], c[4]), "formula_ratio": row_formula(**m)}
    c = {k: count_long(half(k, same_end=True, same_pick=True)) for k in SH}
    out["both_free"] = {"counts": [c[k].mean() for k in SH], "ratio_6": ratio_band(c[6], c[4]), "ratio_8": ratio_band(c[8], c[4]), "formula_ratio": row_formula(same_end=True, same_pick=True)}
    out["remake"] = []
    for s in REMAKE:
        c = [count_long(half(k, seed=s)).mean() for k in SH]; out["remake"].append({"seed": s, "ratio_6": c[1] / c[0], "ratio_8": c[2] / c[0], "ratio_8_to_6": c[2] / c[1]})
    dump("a3707_main.json", out)

    wcsv(RES / "cases.csv", ["枠の数", "上げ方の数_通り", "5目以上の浮き_か所", "数の幅の下", "数の幅の上", "枠4つとの比_倍", "比の幅の下", "比の幅の上", "縦糸の分", "横糸の分", "式の縦糸の分", "式の横糸の分", "いちばん長い浮きの平均_目"],
         [[k, v["ways"], *v["long_floats"], *v["ratio_to_4"], v["warp"], v["weft"], *v["formula"], v["mean_longest"][0]] for k, v in out["cases"].items()])
    head = ["枠4つ_か所", "枠6つ_か所", "枠8つ_か所", "6つの比_倍", "6つの比の幅の下", "6つの比の幅の上", "8つの比_倍", "8つの比の幅の下", "8つの比の幅の上", "式の6つの比", "式の8つの比"]
    wcsv(RES / "modes.csv", ["置き方", *head], [[n, *v["counts"], *v["ratio_6"], *v["ratio_8"], *v["formula_ratio"]] for n, v in {**out["modes"], "隣も前も同じでよい": out["both_free"]}.items()])
    wcsv(RES / "lines.csv", ["何目以上", *head], [[n, *v["counts"], *v["ratio_6"], *v["ratio_8"], *v["formula_ratio"]] for n, v in out["lines"].items()])
    wcsv(DATA / "per_cloth.csv", ["布", "枠4つ_か所", "枠6つ_か所", "枠8つ_か所"], [[i + 1, *(int(N[k][i]) for k in SH)] for i in range(RUNS)])

    # 図1：縦糸の分と横糸の分
    fig, ax = plt.subplots(figsize=(8.8, 4.5)); x = np.arange(4)
    rows = [out["cases"][k] for k in SH] + [out["coin"]]; col = [BLUE, ORANGE, ORANGE, GRAY]
    wa, we = np.array([r["warp"] for r in rows]), np.array([r["weft"] for r in rows])
    ax.bar(x, wa, .6, color=col, edgecolor="white"); ax.bar(x, we, .6, bottom=wa, color=col, edgecolor="white", hatch="///")
    for i in range(4):
        ax.text(i, wa[i] / 2, fix(wa[i]), ha="center", va="center", color="white", fontsize=10)
        ax.text(i, wa[i] + we[i] / 2, fix(we[i]), ha="center", va="center", fontsize=10, bbox=dict(fc="white", ec="none", pad=1.5))
        ax.text(i, wa[i] + we[i] + 1.5, "合計 " + fix(rows[i]["long_floats"][0]), ha="center", fontsize=10)
    ax.set_xticks(x); ax.set_xticklabels(["枠4つ\n（2つ上げ）", "枠6つ\n（3つ上げ）", "枠8つ\n（4つ上げ）", "1目ごとに\n半々で決める"]); ax.set_ylim(0, 122)
    ax.set_ylabel("5目以上の浮き（1枚あたり、か所）")
    ax.legend(handles=[Patch(fc=BLUE, label="主な場（枠4つ）"), Patch(fc=ORANGE, label="枠を増やす"), Patch(fc=GRAY, label="織る決まりのない布"),
                       Patch(fc="white", ec=INK, label="塗り：縦糸の浮き"), Patch(fc="white", ec=INK, hatch="///", label="斜線：横糸の浮き")], frameon=False, fontsize=9, ncol=2, loc="upper left")
    ax.set_title("枠を増やすと長い浮きは増えるが、この場では増え方が鈍る")
    save(fig, "a3707_counts.png", SRC + "。10,000枚の平均")

    # 図2：布ごとのばらつき
    fig, ax = plt.subplots(figsize=(8.8, 4.3)); b = np.arange(0, 151, 5)
    for k, c, ls in ((4, BLUE, "-"), (6, ORANGE, "-"), (8, ORANGE, "--")):
        assert N[k].max() < 150
        ax.hist(N[k], bins=b, histtype="step", color=c, ls=ls, lw=1.9, weights=np.full(RUNS, 100 / RUNS))
        ax.axvline(N[k].mean(), color=c, ls=ls, lw=1, alpha=.6)
    ax.set_xlim(0, 150); ax.set_xlabel("1枚の布の、5目以上の浮き（か所）"); ax.set_ylabel("布の割合（%）")
    ax.legend(handles=[Line2D([], [], color=c, ls=ls, lw=1.9, label=f"枠{k}つ（平均 {fix(N[k].mean())}か所）") for k, c, ls in ((4, BLUE, "-"), (6, ORANGE, "-"), (8, ORANGE, "--"))], frameon=False, fontsize=9.5)
    ax.set_title("平均は増えても、布ごとのばらつきは大きく重なる")
    save(fig, "a3707_spread.png", SRC + "。10,000枚。縦の細い線は平均。5か所ずつに分けた")

    # 図3：決まりを1つ変えたときの倍率
    fig, ax = plt.subplots(figsize=(9.2, 5.0)); M = {**out["modes"], "隣も前も同じでよい": out["both_free"]}; y = np.arange(len(M))[::-1]
    for d, key, hatch in ((.19, "ratio_6", None), (-.19, "ratio_8", "///")):
        v = np.array([q[key] for q in M.values()])
        ax.barh(y + d, v[:, 0], .36, color=[ORANGE] + [GRAY] * (len(M) - 1), edgecolor="white", hatch=hatch); ax.hlines(y + d, v[:, 1], v[:, 2], color=INK, lw=1.2)
        for a, q in zip(y + d, v): ax.text(q[2] + .03, a, fix(q[0]) + "倍", va="center", fontsize=9)
    ax.axvline(1, color=INK, ls=":", lw=1); ax.set_yticks(y); ax.set_yticklabels(M.keys(), fontsize=9.5); ax.set_xlim(0, 3.1); ax.set_xlabel("枠4つの長い浮きの数を1としたとき（倍）")
    ax.legend(handles=[Patch(fc=ORANGE, label="主な場"), Patch(fc=GRAY, label="決まりを変えた場"), Patch(fc="white", ec=INK, label="塗り：枠6つ"), Patch(fc="white", ec=INK, hatch="///", label="斜線：枠8つ"),
                       Line2D([], [], color=INK, lw=1.2, label="平均の幅")], frameon=False, fontsize=9, loc="center right", bbox_to_anchor=(1.02, .5))
    ax.set_title("隣や前と同じものを選べると倍率は小さく、両方選べると1倍になる")
    save(fig, "a3707_modes.png", SRC + "。10,000枚の平均どうしの比")


if __name__ == "__main__":
    main()
