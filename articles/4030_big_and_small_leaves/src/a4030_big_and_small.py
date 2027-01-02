"""4030 大きい葉と小さい葉が200枚ずつ落ちた地面で、大きい葉は、見える広さ・丸見えの葉・半分以上見える葉の、それぞれ何%を占めるのか"""
import csv, json
from common import *

NO = 4030
r4 = lambda v: round_half_up(v, 4)
t1 = lambda v, nd=1: f"{round_half_up(v, nd):.{nd}f}"
SRC = f"出典：作成者が置いた架空のデータ（記事{NO}、乱数の種 {NO}）"


def run(f, k, remake=0):
    """地面 k 枚を1枚ずつ数えた表（行＝地面）。作り直しの番号は、主な値と置き方を変えた値が0、作り直しが1〜5、回数を増やした値が9"""
    return np.array([f(ground_rng(NO, g, remake)) for g in range(k)], float)


def ci(x):
    """地面1枚を1つの単位にした平均と、±1.96×標準誤差の下・上"""
    x = np.asarray(x, float); h = 1.96 * x.std(ddof=1) / len(x) ** .5
    return [r4(x.mean()), r4(x.mean() - h), r4(x.mean() + h)]


def write_csv(path, head, rows):
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f, lineterminator="\n"); w.writerow(head); w.writerows(rows)
    back = list(csv.reader(open(path, encoding="utf-8")))
    assert len({len(q) for q in back}) == 1, path


def dump(obj):
    got = rounded(field_check())
    obj = {"no": NO, "field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}, **obj}
    json.dump(obj, open(RES / f"a{NO}_main.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print("場の確かめ", obj["field_check"]["all_equal"])


def keep(name, value):
    print(name, value, flush=True); return value


def pct(a, i, j):
    """合わせた割合（％）と幅。地面ごとの i 列の合計÷j 列の合計"""
    q = a[:, i].sum() / a[:, j].sum(); d = a[:, i] - q * a[:, j]; h = 196 * d.std(ddof=1) / len(a) ** .5 / a[:, j].mean()
    return [r4(100 * q), r4(100 * q - h), r4(100 * q + h)]


def each(a, i, j):
    """地面1枚ごとの割合（％）の平均"""
    return r4(float((100 * a[:, i] / a[:, j]).mean()))


KEYS = ["area", "any", "half", "uncovered"]                # 見える広さ・少しでも・半分以上・丸見え
JP = {"area": "見える広さ", "any": "少しでも見える葉", "half": "半分以上見える葉", "uncovered": "丸見えの葉"}


def scene(n=400, radii=(2., 4.), grid=GRID, order=None):
    """大きい葉の分と全部の分を、4つの数え方で並べる。order は大きい葉が落ちる順（None はでたらめ、first は先に全部、last はあとに全部）"""
    def f(rng):
        L = drop(rng, n, "mixed", radii=radii); big = L[:, 2] > (min(radii) + max(radii)) / 2
        if order:
            o = np.argsort(~big if order == "first" else big, kind="stable"); L, big = L[o], big[o]
        c = cells_of(L, grid); s = look_down(c, grid)[2]; v = []
        for w in (s * [len(q) for q in c] * (SIDE / grid) ** 2, s > 0, s >= .5, uncovered(overlaps(L))): v += [w[big].sum(), w.sum()]
        return v + [100 * (s[big] >= .5).mean(), 100 * (s[~big] >= .5).mean()]
    return f


def shares(a):
    return {k: pct(a, 2 * i, 2 * i + 1) for i, k in enumerate(KEYS)}


def formula(small=2., big=4., nb=200, ns=200, order=None):
    """見える広さと丸見えの、大きい葉の割合（％）。落ちる順ごとに、あとから落ちる葉に隠されない見込みを足す"""
    A = SIDE ** 2; ab, as_ = pi * big ** 2 / A, pi * small ** 2 / A
    bb, bs, ss = meet_share(big, big, big, big), meet_share(big, big, small, small), meet_share(small, small, small, small)
    if order is None:                                        # 葉1枚の落ちた時を決めると、ほかの葉は1枚ずつ別々に、同じ見込み t であとに落ちる。t を0〜1で平均する
        t = (np.arange(20_000) + .5) / 20_000
        part = lambda p, q, b, s: float(((1 - t * p) ** b * (1 - t * q) ** s).mean())
        B, S = ab * nb * part(ab, as_, nb - 1, ns), as_ * ns * part(ab, as_, nb, ns - 1)
        U, V = nb * part(bb, bs, nb - 1, ns), ns * part(bs, ss, nb, ns - 1)
        return {"area": r4(100 * B / (B + S)), "uncovered": r4(100 * U / (U + V)), "uncovered_big": r4(U), "uncovered_small": r4(V)}
    run_ = lambda p, m: (1 - (1 - p) ** m) / p               # 同じ組の中で、あとの葉に隠されない分の合計
    over_b, over_s = (ns, 0) if order == "first" else (0, nb)
    B, S = ab * run_(ab, nb) * (1 - as_) ** over_b, as_ * run_(as_, ns) * (1 - ab) ** over_s
    U, V = run_(bb, nb) * (1 - bs) ** over_b, run_(ss, ns) * (1 - bs) ** over_s
    return {"area": r4(100 * B / (B + S)), "uncovered": r4(100 * U / (U + V)), "uncovered_big": r4(U), "uncovered_small": r4(V)}


def main():
    a = run(scene(), 100)
    out = {"main_100grounds": keep("主な値", {k: {"big_share_pct": pct(a, 2 * i, 2 * i + 1), "each_ground_mean_pct": each(a, 2 * i, 2 * i + 1), "big": ci(a[:, 2 * i]), "small": ci(a[:, 2 * i + 1] - a[:, 2 * i])} for i, k in enumerate(KEYS)})}
    out["half_seen_rate_pct"] = keep("半分以上の割合", {"big": ci(a[:, 8]), "small": ci(a[:, 9]), "big_minus_small": ci(a[:, 8] - a[:, 9])})
    z = [shares(run(scene(), 100, r)) for r in range(1, 6)]
    out["redo_min_max"] = keep("作り直し", {k: [min(q[k][0] for q in z), max(q[k][0] for q in z)] for k in KEYS})
    b = run(scene(), 1000, 9); out["more_1000grounds"] = keep("1000枚", shares(b) | {"half_rate_big_minus_small": ci(b[:, 8] - b[:, 9])})
    F = {None: formula(), "first": formula(order="first"), "last": formula(order="last")}
    out["formula"] = keep("式", {"でたらめ": F[None], "大きい葉が先": F["first"], "大きい葉があと": F["last"]})
    cases = [("主な場（2cmと4cm、200枚ずつ、順はでたらめ）", a), ("大きい葉が先に全部落ちる", run(scene(order="first"), 100)), ("大きい葉があとに全部落ちる", run(scene(order="last"), 100)),
             ("100枚ずつ", run(scene(200), 100)), ("400枚ずつ", run(scene(800), 100)), ("大きい葉100枚・小さい葉300枚", run(scene(400, (2., 2., 2., 4.)), 100)),
             ("半径2.5cmと3.5cm", run(scene(radii=(2.5, 3.5)), 100)), ("半径1.5cmと4.5cm", run(scene(radii=(1.5, 4.5)), 100))]
    form = [F[None], F["first"], F["last"], formula(nb=100, ns=100), formula(nb=400, ns=400), formula(nb=100, ns=300), formula(2.5, 3.5), formula(1.5, 4.5)]
    out["cases"] = {}; rows = []
    for (name, x), q in zip(cases, form):
        s = shares(x); out["cases"][name] = keep(name, s | {"formula_area": q["area"], "formula_uncovered": q["uncovered"], "half_rate_big_minus_small": ci(x[:, 8] - x[:, 9])})
        rows.append([name, len(x)] + [v for k in KEYS for v in s[k]] + [q["area"], q["uncovered"]])
    write_csv(RES / "cases.csv", ["case", "grounds"] + [f"{k}_big_pct{e}" for k in KEYS for e in ("", "_ci_low", "_ci_high")] + ["area_formula_pct", "uncovered_formula_pct"], rows)
    out["grid"] = {"2.5mm": shares(a)} | {w: keep(w, shares(run(scene(grid=g), 40))) for w, g in (("5mm", 200), ("1.25mm", 800))}
    write_csv(DATA / "counts_by_ground.csv", ["ground"] + [f"{k}_{w}" for k in KEYS for w in ("big", "all")], [[g + 1, r4(q[0]), r4(q[1])] + [int(v) for v in q[2:8]] for g, q in enumerate(a)])
    dump(out)

    from matplotlib.patches import Patch
    # ---- 図1：地面（200枚の地面を描く） ----
    n = 200; b2 = run(scene(n), 100); g = int((np.abs(b2[:, 4] / b2[:, 5] - b2[:, 4].sum() / b2[:, 5].sum()) + np.abs(b2[:, 6] / b2[:, 7] - b2[:, 6].sum() / b2[:, 7].sum())).argmin())
    L = drop(ground_rng(NO, g), n, "mixed"); big = L[:, 2] > 3; u = uncovered(overlaps(L))
    fig, ax = plt.subplots(figsize=(7.2, 7.2)); draw_ground(ax, L, [BLUE if q else LIGHT for q in big])
    ax.plot(L[u, 0], L[u, 1], "o", color=INK, ms=3.2, zorder=9)
    ax.legend(handles=[Patch(color=BLUE, label="大きい葉（半径4cm）100枚"), Patch(color=LIGHT, label="小さい葉（半径2cm）100枚"), plt.Line2D([], [], color=INK, marker="o", ls="", ms=4, label=f"丸見えの葉（大{int(u[big].sum())}枚・小{int(u[~big].sum())}枚）")],
              loc="upper center", bbox_to_anchor=(.5, -.09), ncol=3, frameon=False, fontsize=9)
    ax.set_xlabel("横（cm）"); ax.set_ylabel("縦（cm）"); ax.set_title("広さは大きい葉、丸見えの枚数は小さい葉が多い（100枚ずつの地面）", loc="left", fontsize=12)
    save(fig, "a4030_ground.png", SRC + f"。100枚の地面のうち、大きい葉の割合が平均にいちばん近い{g + 1}番目。端は反対側につながる", y=-.03)

    # ---- 図2：4つの数え方 ----
    def stack(ax, s, title):
        for i, k in enumerate(KEYS):
            ax.bar(i, s[k][0], color=BLUE, width=.62); ax.bar(i, 100 - s[k][0], bottom=s[k][0], color=LIGHT, width=.62)
            hi = s[k][0] > 9; ax.text(i, s[k][0] / 2 if hi else s[k][0] + 2, f"{t1(s[k][0])}%", ha="center", va="center" if hi else "bottom", color="white" if hi else INK, fontsize=10)
        ax.axhline(50, color=INK, ls=":", lw=1.2); ax.set_xticks(range(4)); ax.set_ylim(0, 100); ax.set_title(title, loc="left", fontsize=11.5)
    fig, ax = plt.subplots(figsize=(7.6, 4.8)); stack(ax, shares(a), "大きい葉の割合は、数え方で8割から3割台まで動く（落ちる順はでたらめ）")
    ax.set_xticklabels([f"見える広さ\n（式で{t1(F[None]['area'])}%）", "少しでも\n見える葉", "半分以上\n見える葉", f"丸見えの葉\n（式で{t1(F[None]['uncovered'])}%）"]); ax.set_ylabel("占める割合（%）"); ax.set_xlabel("見える線（右ほどきびしい）")
    fig.legend(handles=[Patch(color=BLUE, label="大きい葉"), Patch(color=LIGHT, label="小さい葉")], loc="upper right", bbox_to_anchor=(1.06, .86), frameon=False, fontsize=9.5)
    save(fig, "a4030_four_counts.png", SRC + "。半径4cmと2cmの葉が200枚ずつ、地面100枚を合わせた割合。点線は枚数の割合50%", y=-.05)

    # ---- 図3：落ちる順 ----
    fig, axs = plt.subplots(1, 3, figsize=(12, 4.4), sharey=True)
    for ax, i, t in zip(axs, (1, 0, 2), ("大きい葉が先に全部", "でたらめな順（主な場）", "大きい葉があとに全部")):
        stack(ax, shares(cases[i][1]), t); ax.set_xticklabels(["広さ", "少しでも", "半分以上", "丸見え"], fontsize=10)
    axs[0].set_ylabel("占める割合（%）"); fig.suptitle("落ちる順を変えると、半分以上も丸見えも多い側が逆になる", x=.01, y=1.02, ha="left", fontsize=13)
    fig.legend(handles=[Patch(color=BLUE, label="大きい葉"), Patch(color=LIGHT, label="小さい葉")], loc="lower center", bbox_to_anchor=(.5, -.09), ncol=2, frameon=False, fontsize=9.5)
    save(fig, "a4030_order.png", SRC + "。半径4cmと2cmの葉が200枚ずつ、地面100枚ずつを合わせた割合。点線は50%", y=-.08)


main()
