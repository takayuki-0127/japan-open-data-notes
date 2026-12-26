"""3705 通し方も踏み方もでたらめに決めた40本×40段の布では、いちばん長く浮く糸は平均何目で、7目以上浮く布は何%あるのか？（織り柄の糸の浮き）

共通の場の10,000枚で、1枚ごとにいちばん長い浮きを数える。
1目ごとに半々で決めた布は [3705, 1]、確かめの別の4万枚は [3705, 11]〜[3705, 14]、
別の布の糸を集める並べかえは [3705, 2] から引く。
"""
import csv, json
from matplotlib.patches import Patch, Rectangle
from common import *

SRC = "出典：作成者が置いた架空のデータ（記事3705。架空の織り柄の布、乱数の種 3705）"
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


def draw_cloth(ax, c, box=LONG, title=""):
    """布の図。縦糸が表の目は黒、横糸が表の目は白。box 目以上の浮きを茶色の枠で囲む（1段目がいちばん下）"""
    p, e = c.shape
    ax.imshow(np.where(c, 0.96, 0.0), cmap="Greys", vmin=0, vmax=1, origin="lower", extent=(0, e, 0, p), interpolation="nearest")
    def runs(v):
        cut = np.flatnonzero(np.diff(v.astype(int))) + 1
        return zip(np.r_[0, cut], np.r_[cut, len(v)])
    if box:
        for j in range(e):
            for a, b in runs(c[:, j]):
                if b - a >= box:
                    ax.add_patch(Rectangle((j + .08, a + .08), .84, b - a - .16, fill=False, ec=BROWN, lw=1.3))
        for i in range(p):
            for a, b in runs(c[i]):
                if b - a >= box:
                    ax.add_patch(Rectangle((a + .08, i + .08), b - a - .16, .84, fill=False, ec=BROWN, lw=1.3))
    ax.set_xticks([]); ax.set_yticks([])
    for s in ax.spines.values():
        s.set_visible(True); s.set_color(GRAY)
    ax.set_title(title, fontsize=11)

def pair(h):
    t = longest(h)
    return t, mean_band(t), mean_band(100 * (t >= 7))


def thread_longest(x):
    """x：[布, 糸, 目]。1本の糸の中のいちばん長い浮き [布, 糸]"""
    run = np.ones(x.shape[:2], np.int16); best = run.copy()
    for k in range(1, x.shape[2]):
        run = np.where(x[:, :, k] == x[:, :, k - 1], run + 1, 1); best = np.maximum(best, run)
    return best


def main():
    out = {"field_check": check_field()}
    cloth = cloth_of(); h = float_hist(cloth); top, m, p7 = pair(h)
    out["main"] = {"mean_longest": m, "pct_7up": p7, "max": top.max(), "q10_q50_q90": [q_inv(top, q) for q in (.1, .5, .9)],
                   "dist_pct": {k: 100 * (top == k).mean() for k in np.unique(top)}, "pct_10up": 100 * (top >= 10).mean(),
                   "warp": mean_band(longest(h, KINDS[:2])), "weft": mean_band(longest(h, KINDS[2:]))}
    # 長い浮きの数の平均は式でも出る（いちばん長い浮きの平均と、7目以上の布の割合は、数えて出す）
    out["counts"] = {L: {"counted": mean_band(count_long(h, L)), "formula_warp_weft": by_formula(L), "formula": sum(by_formula(L)), "pct_cloths_with": 100 * (count_long(h, L) > 0).mean()} for L in (5, 7)}
    # 1本の糸の中のいちばん長い浮き（はじめの2,000枚、はじめの5本・5段。全部の糸でも数える）
    wa, we = thread_longest(cloth.transpose(0, 2, 1)), thread_longest(cloth)
    assert (np.maximum(wa.max(1), we.max(1)) == top).all()
    # 80本の糸を、どれも別の布から集める（同じ布の糸どうしは枠と踏み方を分け合うので、その分け合いをなくす）
    al = np.concatenate([wa, we], 1); rng = np.random.default_rng([3705, 2])
    mix = np.stack([al[rng.permutation(RUNS), j] for j in range(80)], 1).max(1)
    out["one_thread"] = {"warp_2000_first5": wa[:2000, :5].mean(), "weft_2000_first5": we[:2000, :5].mean(),
                         "warp_all": wa.mean(), "weft_all": we.mean(),
                         "eighty_from_other_cloths": mean_band(mix), "eighty_from_other_cloths_pct_7up": mean_band(100 * (mix >= 7))}
    # 布の大きさと、決まりを1つ変えた値
    out["size"] = {}
    for n in (20, 40, 80):
        _, a, b = pair(hist_of(ends=n, picks=n)); out["size"][n] = {"mean_longest": a, "pct_7up": b}
    out["modes"] = {}
    for name, k in MODES:
        _, a, b = pair(hist_of(**k)); out["modes"][name] = {"mean_longest": a, "pct_7up": b}
    # 1目ごとに半々で決めた布（織る決まりがない）。別の種の4万枚でも、7目に届かない布があるかを数える
    tc, a, b = pair(float_hist(np.random.default_rng([3705, 1]).random((RUNS, 40, 40)) < .5))
    few = [longest(float_hist(np.random.default_rng([3705, s]).random((RUNS, 40, 40)) < .5)) for s in (11, 12, 13, 14)]
    out["coin"] = {"mean_longest": a, "pct_7up": b, "min": tc.min(), "other_40000_under_7": sum(int((t < 7).sum()) for t in few), "other_40000_min": min(int(t.min()) for t in few)}
    out["remake"] = []
    for s in REMAKE:
        _, a, b = pair(hist_of(seed=s)); out["remake"].append({"seed": s, "mean_longest": a[0], "pct_7up": b[0]})
    out["regular"] = {"twill": longest(float_hist(twill()))[0], "plain": longest(float_hist(plain()))[0]}
    dump("a3705_main.json", out)

    wcsv(RES / "modes.csv", ["置き方", "いちばん長い浮きの平均_目", "平均の幅の下", "平均の幅の上", "7目以上の布_%", "割合の幅の下", "割合の幅の上"],
         [[n, *v["mean_longest"], *v["pct_7up"]] for n, v in out["modes"].items()])
    wcsv(RES / "distribution.csv", ["いちばん長い浮き_目", "布の枚数", "割合_%"], [[int(k), int((top == k).sum()), 100 * float((top == k).mean())] for k in np.unique(top)])
    wcsv(DATA / "longest_per_cloth.csv", ["布", "いちばん長い浮き_目", "縦糸だけ_目", "横糸だけ_目"],
         [[i + 1, int(top[i]), int(wa[i].max()), int(we[i].max())] for i in range(RUNS)])

    # 図1：3つの布
    i = int(np.flatnonzero(top >= 6)[0])
    fig, ax = plt.subplots(1, 3, figsize=(11.5, 4.1))
    draw_cloth(ax[0], cloth[i], 5, f"でたらめな柄（{i + 1}枚目。いちばん長い浮き{top[i]}目）")
    draw_cloth(ax[1], twill()[0], 5, "綾織り（2目。端だけ1目）")
    draw_cloth(ax[2], plain()[0], 5, "平織り（1目）")
    fig.legend(handles=[Patch(fc=INK, ec=GRAY, label="縦糸が表の目"), Patch(fc="white", ec=GRAY, label="横糸が表の目"),
                        Patch(fc="white", ec=BROWN, lw=1.6, label="5目以上の浮き")], loc="lower center", ncol=3, frameon=False, fontsize=9.5, bbox_to_anchor=(.5, .02))
    fig.suptitle("40本×40段の布。でたらめな柄だけに、長い浮きが出る", y=.98)
    save(fig, "a3705_cloths.png", SRC + f"。でたらめな柄は、いちばん長い浮きが平均に近い6目以上になる最初の布（{i + 1}枚目）", y=.0)

    # 図2：いちばん長い浮きの分布
    fig, ax = plt.subplots(figsize=(8.6, 4.3))
    x = np.arange(1, top.max() + 1); v = np.array([100 * (top == k).mean() for k in x])
    ax.bar(x[x < 7], v[x < 7], color=LIGHT, width=.75, label="6目まで")
    ax.bar(x[x >= 7], v[x >= 7], color=BLUE, width=.75, label=f"7目以上（合わせて{num(p7[0])}%）")
    for a, b in zip(x, v):
        if b > 0:
            ax.text(a - (.12 if a == 6 else 0), b + .5, fix(b), ha="center", fontsize=8.5)
    ax.plot([m[0]] * 2, [0, 34], color=INK, lw=1.2, ls="--", label=f"平均 {num(m[0])}目")
    ax.axvline(2, color=GREEN, lw=2, label="綾織り 2目"); ax.axvline(1, color=PURPLE, lw=2, label="平織り 1目")
    ax.set_xticks(x); ax.set_ylim(0, 40); ax.set_xlabel("1枚の布でいちばん長い浮き（目）"); ax.set_ylabel("布の割合（%）")
    ax.legend(frameon=False, fontsize=9.5); ax.set_title("いちばん長い浮きは、この場では5〜7目の布が8割")
    save(fig, "a3705_distribution.png", SRC + "。10,000枚")

    # 図3：決まりを1つ変える
    fig, axs = plt.subplots(1, 2, figsize=(11.5, 4.4), sharey=True)
    names = [n for n, _ in MODES] + ["1目ごとに半々で決める"]
    vals = [out["modes"][n] for n, _ in MODES] + [out["coin"]]
    y = np.arange(len(names))[::-1]
    for ax, key, lab in ((axs[0], "mean_longest", "いちばん長い浮きの平均（目）"), (axs[1], "pct_7up", "7目以上浮く布（%）")):
        z = [v[key][0] for v in vals]
        ax.barh(y[:1], z[:1], color=BLUE, height=.65, label="主な場"); ax.barh(y[1:], z[1:], color=GRAY, height=.65, label="決まりを変えた場")
        for a, b in zip(y, z):
            ax.text(b + max(z) * .012, a, fix(b), va="center", fontsize=9)
        ax.set_xlabel(lab); ax.set_xlim(0, max(z) * 1.16)
    axs[0].set_yticks(y); axs[0].set_yticklabels(names, fontsize=9.5)
    axs[1].legend(frameon=False, fontsize=9, loc="upper right", bbox_to_anchor=(1.02, 1.02))
    fig.suptitle("置いた決まりしだいで、いちばん長い浮きは大きく動く", y=.99); fig.tight_layout()
    save(fig, "a3705_modes.png", SRC + "。どれも10,000枚の平均")


if __name__ == "__main__":
    main()
