"""3706 1段に上げる枠を4つのうち2つから1つに変えると、5目以上の浮きは1枚あたり何倍に増えるのか？（織り柄の糸の浮き）

共通の場と同じ乱数で、1段に上げる枠の数だけを変えて数える。この場面だけの乱数は使わない。
"""
import csv, json
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, Rectangle
from common import *

SRC = "出典：作成者が置いた架空のデータ（記事3706。架空の織り柄の布、乱数の種 3705）"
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


def draw_cloth(ax, c, box=LONG, title="", which="both"):
    """布の図。縦糸が表の目は黒、横糸が表の目は白。box 目以上の浮きを茶色の枠で囲む（which で縦糸だけ・横糸だけにできる。1段目がいちばん下）"""
    p, e = c.shape
    ax.imshow(np.where(c, 0.96, 0.0), cmap="Greys", vmin=0, vmax=1, origin="lower", extent=(0, e, 0, p), interpolation="nearest")
    def runs(v):
        cut = np.flatnonzero(np.diff(v.astype(int))) + 1
        return zip(np.r_[0, cut], np.r_[cut, len(v)])
    if box:
        for j in range(e if which != "weft" else 0):
            for a, b in runs(c[:, j]):
                if b - a >= box:
                    ax.add_patch(Rectangle((j + .08, a + .08), .84, b - a - .16, fill=False, ec=BROWN, lw=1.3))
        for i in range(p if which != "warp" else 0):
            for a, b in runs(c[i]):
                if b - a >= box:
                    ax.add_patch(Rectangle((a + .08, i + .08), b - a - .16, .84, fill=False, ec=BROWN, lw=1.3))
    ax.set_xticks([]); ax.set_yticks([])
    for s in ax.spines.values():
        s.set_visible(True); s.set_color(GRAY)
    ax.set_title(title, fontsize=11)

FACES = ["縦糸の表", "縦糸の裏", "横糸の表", "横糸の裏"]
LINES = (2, 3, 4, 5, 6, 7, 8)


def main():
    out = {"field_check": check_field()}
    C = {"2つ（主な場）": cloth_of(), "1つ": cloth_of(sizes=(1,)), "3つ": cloth_of(sizes=(3,)), "1〜3つからでたらめに": cloth_of(sizes=(1, 2, 3))}
    H = {n: float_hist(c) for n, c in C.items()}; base = H["2つ（主な場）"]
    out["cases"] = {}
    for n, h in H.items():
        c = count_long(h)
        out["cases"][n] = {"long_floats": mean_band(c), "ratio": ratio_band(c, count_long(base)), "mean_longest": longest(h).mean(),
                           "faces": {f: count_long(h, kinds=(k,)).mean() for f, k in zip(FACES, KINDS)}, "pct_warp_up": 100 * C[n].mean(),
                           "all_floats": sum(h[k].sum() for k in KINDS) / RUNS}
    a, b = count_long(H["1つ"]), count_long(base)
    out["pair"] = {"pct_cloths_more": 100 * (a > b).mean(), "cloths_not_more": int((a <= b).sum()), "min_1": a.min(), "max_2": b.max()}
    one = H["1つ"]
    names = {"2つ（主な場）": (2,), "1つ": (1,), "3つ": (3,), "1〜3つからでたらめに": (1, 2, 3)}
    out["formula"] = {n: by_formula(sizes=z) for n, z in names.items()}
    out["formula_ratio"] = {n: sum(v) / sum(out["formula"]["2つ（主な場）"]) for n, v in out["formula"].items()}
    out["one_shaft_front_longest"] = {"warp_front": longest(one, KINDS[:1]).max(), "weft_back": longest(one, KINDS[3:]).max()}
    out["lines"] = {L: {"two": count_long(base, L).mean(), "one": count_long(one, L).mean(), "ratio": ratio_band(count_long(one, L), count_long(base, L))} for L in LINES}
    for L, v in out["lines"].items():
        v["formula"] = [sum(by_formula(L)), sum(by_formula(L, sizes=(1,)))]; v["formula_ratio"] = v["formula"][1] / v["formula"][0]
    out["modes"] = {}
    for name, k in MODES + [("隣も前も同じでよい", dict(same_end=True, same_pick=True))]:
        if "sizes" in k: continue
        a, b = count_long(hist_of(**{**k, "sizes": (1,)})), count_long(hist_of(**k))
        out["modes"][name] = {"two": b.mean(), "one": a.mean(), "ratio": ratio_band(a, b)}
        f = [sum(by_formula(**{**k, "sizes": z})) for z in ((2,), (1,))]; out["modes"][name]["formula"] = f; out["modes"][name]["formula_ratio"] = f[1] / f[0]
    out["remake"] = []
    for q in REMAKE:
        a, b = count_long(hist_of(seed=q, sizes=(1,))), count_long(hist_of(seed=q))
        out["remake"].append({"seed": q, "ratio": a.mean() / b.mean(), "cloths_not_more": int((a <= b).sum())})
    dump("a3706_main.json", out)

    wcsv(RES / "cases.csv", ["1段に上げる枠", "5目以上の浮き_か所", "数の幅の下", "数の幅の上", "2つとの比_倍", "比の幅の下", "比の幅の上", *FACES, "いちばん長い浮きの平均_目"],
         [[n, *v["long_floats"], *v["ratio"], *v["faces"].values(), v["mean_longest"]] for n, v in out["cases"].items()])
    wcsv(RES / "lines.csv", ["何目以上", "2つ上げ_か所", "1つ上げ_か所", "比_倍", "比の幅の下", "比の幅の上", "式の比_倍"], [[L, v["two"], v["one"], *v["ratio"], v["formula_ratio"]] for L, v in out["lines"].items()])
    wcsv(RES / "modes.csv", ["置き方", "2つ上げ_か所", "1つ上げ_か所", "比_倍", "比の幅の下", "比の幅の上", "式の比_倍"], [[n, v["two"], v["one"], *v["ratio"], v["formula_ratio"]] for n, v in out["modes"].items()])
    wcsv(DATA / "length_counts.csv", ["浮きの長さ_目", "上げる枠", "面", "10000枚の合計_か所"],
         [[L, s, f, int(h[k][:, L].sum())] for s, h in (("2つ", base), ("1つ", one)) for f, k in zip(FACES, KINDS) for L in range(1, 41) if h[k][:, L].sum()])

    # 図1：1枚目の布
    fig, ax = plt.subplots(1, 3, figsize=(13, 4.7))
    n1 = [int(count_long(one, kinds=k)[0]) for k in (KINDS[2:], KINDS[:2])]
    draw_cloth(ax[0], C["2つ（主な場）"][0], 5, f"2つ上げ：5目以上の浮きは全部で{count_long(base)[0]}か所")
    draw_cloth(ax[1], C["1つ"][0], 5, f"1つ上げ：横糸の浮きだけを囲む（{n1[0]}か所）", "weft")
    draw_cloth(ax[2], C["1つ"][0], 5, f"1つ上げ：縦糸の浮きだけを囲む（{n1[1]}か所）", "warp")
    fig.legend(handles=[Patch(fc=INK, ec=GRAY, label="縦糸が表の目"), Patch(fc="white", ec=GRAY, label="横糸が表の目"),
                        Patch(fc="white", ec=BROWN, lw=1.6, label="5目以上の浮き")], loc="lower center", ncol=3, frameon=False, fontsize=9.5, bbox_to_anchor=(.5, .01))
    fig.suptitle("同じ通し方で、1段に上げる枠を2つから1つにした布（1枚目）", y=.99)
    save(fig, "a3706_cloths.png", SRC + "。中央と右は同じ布。横に並ぶ白は横糸の表の浮き、縦に並ぶ白は縦糸の裏の浮き", y=-.02)

    # 図2：面ごと
    fig, ax = plt.subplots(figsize=(8.8, 4.4)); x = np.arange(4)
    for d, n, col, lab in ((-.19, "2つ（主な場）", BLUE, "2つ上げ"), (.19, "1つ", ORANGE, "1つ上げ")):
        v = list(out["cases"][n]["faces"].values()); ax.bar(x + d, v, .36, color=col, label=f"{lab}（4つの合計 {num(sum(v))}か所）")
        for a, b in zip(x + d, v): ax.text(a, b + 1, fix(b), ha="center", fontsize=9)
    ax.set_xticks(x); ax.set_xticklabels(FACES); ax.set_ylim(0, 92); ax.set_ylabel("5目以上の浮き（1枚あたり、か所）")
    ax.legend(frameon=False, fontsize=9.5, loc="upper right"); ax.set_title("1つ上げでは、表に横糸、裏に縦糸の長い浮きが並ぶ")
    save(fig, "a3706_faces.png", SRC + "。10,000枚の平均。1つ上げの0は作りどおり")

    # 図3：何目以上を数えるか
    fig, ax = plt.subplots(figsize=(8.8, 4.4)); L = [k for k in LINES if k <= 7]; v = [out["lines"][k]["ratio"] for k in L]
    ax.bar(np.arange(len(L)), [q[0] for q in v], .6, color=[ORANGE if k == 5 else GRAY for k in L])
    ax.vlines(np.arange(len(L)), [q[1] for q in v], [q[2] for q in v], color=INK, lw=1.2)
    for i, q in enumerate(v): ax.text(i, max(q[2], 1 if i == 0 else 0) + .25, fix(q[0]) + "倍", ha="center", fontsize=9.5)
    ax.axhline(1, color=INK, lw=1, ls=":"); ax.set_ylim(0, 16)
    ax.set_xticks(range(len(L))); ax.set_xticklabels([f"{k}目以上" for k in L]); ax.set_ylabel("1つ上げ÷2つ上げ（倍）")
    ax.legend(handles=[Patch(fc=ORANGE, label="置いた決まり（5目以上）"), Patch(fc=GRAY, label="ほかの線で数えた値"), Line2D([], [], color=INK, lw=1.2, label="平均の幅"), Line2D([], [], color=INK, ls=":", label="1倍（同じ数）")], frameon=False, fontsize=9.5, loc="upper left")
    ax.set_title("何目以上を長いと数えるかで、倍率は大きく動く")
    save(fig, "a3706_lines.png", SRC + "。10,000枚の平均どうしの比")


if __name__ == "__main__":
    main()
