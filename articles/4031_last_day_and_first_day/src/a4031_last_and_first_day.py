"""4031 10日の間、毎日80枚ずつ落ちた地面で、最後の日の葉と最初の日の葉は、見える広さと、少しでも見える葉の枚数の、それぞれ何%ずつなのか"""
import csv, json
from common import *

NO = 4031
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
EVEN = [80] * 10
HILL = [20, 40, 60, 120, 160, 160, 120, 60, 40, 20]        # 真ん中の日が多い
FALL = [152, 136, 120, 104, 88, 72, 56, 40, 24, 8]         # だんだん減る
RISE = FALL[::-1]                                          # だんだん増える


def scene(days=EVEN, grid=GRID, shape=True, **kw):
    """日ごとの、見える広さ（平方cm）・少しでも・半分以上・丸見え の枚数。列は 数え方×日"""
    ends = np.r_[0, np.cumsum(days)]
    def f(rng):
        L = drop(rng, int(ends[-1]), **kw); c = cells_of(L, grid); s = look_down(c, grid)[2]
        w = [s * [len(q) for q in c] * (SIDE / grid) ** 2, s > 0, s >= .5, uncovered(overlaps(L)) if shape else np.zeros(len(L))]
        return np.concatenate([np.add.reduceat(q.astype(float), ends[:-1]) for q in w])
    return f


def day_share(a, k, d):
    """数え方 k（0〜3）で、d 番目の日が占める割合（％）と幅、地面ごとの割合の平均"""
    D = a.shape[1] // 4; b = np.c_[a[:, k * D + d], a[:, k * D:(k + 1) * D].sum(1)]
    return pct(b, 0, 1), each(b, 0, 1) if (b[:, 1] > 0).all() else None


def ends_of(a):
    """最後の日と最初の日の割合（％）"""
    D = a.shape[1] // 4; return {k: {"last": day_share(a, i, D - 1)[0], "first": day_share(a, i, 0)[0]} for i, k in enumerate(KEYS)}


def formula(days):
    """日ごとの見える広さの割合（％。式）：葉1枚が、あとから落ちる葉に隠されない分を足す"""
    q = 1 - pi * RADIUS ** 2 / SIDE ** 2; later = np.r_[np.cumsum(days[::-1])[::-1][1:], 0]; w = q ** later * (1 - q ** np.array(days)); return [r4(100 * v) for v in w / w.sum()]


def main():
    a = run(scene(), 100); out = {"main_100grounds": keep("主な値", ends_of(a))}
    out["each_ground_mean_pct"] = {k: {"last": day_share(a, i, 9)[1], "first": day_share(a, i, 0)[1]} for i, k in enumerate(KEYS[:3])}
    out["formula_area"] = {"last": formula(EVEN)[-1], "first": formula(EVEN)[0]}
    out["leaves_seen"] = keep("80枚のうち", {f"{k}_{w}": ci(a[:, i * 10 + d]) for i, k in enumerate(KEYS) for w, d in (("last", 9), ("first", 0))} | {k + "_all": ci(a[:, i * 10:i * 10 + 10].sum(1)) for i, k in enumerate(KEYS)})
    z = [ends_of(run(scene(), 100, r)) for r in range(1, 6)]
    out["redo_min_max"] = keep("作り直し", {k: {w: [min(q[k][w][0] for q in z), max(q[k][w][0] for q in z)] for w in ("last", "first")} for k in KEYS})
    b = run(scene(shape=False), 1000, 9); out["more_1000grounds"] = keep("1000枚", {k: v for k, v in ends_of(b).items() if k != "uncovered"})
    write_csv(RES / "by_day.csv", ["day"] + [f"{k}_pct{e}" for k in KEYS for e in ("", "_ci_low", "_ci_high")] + ["area_formula_pct"], [[d + 1] + [v for i in range(4) for v in day_share(a, i, d)[0]] + [formula(EVEN)[d]] for d in range(10)])
    cases = [("主な場（1日80枚・10日）", EVEN, {}, 100), ("1日40枚・10日", [40] * 10, {}, 100), ("1日160枚・10日", [160] * 10, {}, 100), ("1日80枚・5日", [80] * 5, {}, 40), ("1日80枚・20日", [80] * 20, {}, 40),
             ("縦横4対1の細長い葉", EVEN, dict(kind="long"), 40), ("半径2cmと4cmが半分ずつ", EVEN, dict(kind="mixed"), 40),
             ("真ん中の日が多い（20枚→160枚→20枚）", HILL, {}, 100), ("だんだん増える（8枚→152枚）", RISE, {}, 100), ("だんだん減る（152枚→8枚）", FALL, {}, 100)]
    out["cases"] = {}; rows = []
    for name, days, kw, k in cases:
        x = a if name.startswith("主な") else run(scene(days, **kw), k); s = ends_of(x); q = formula(days)
        out["cases"][name] = keep(name, {"area": s["area"], "any": s["any"], "half": s["half"], "leaves_share": {"last": r4(100 * days[-1] / sum(days)), "first": r4(100 * days[0] / sum(days))}, "formula_area": None if kw.get("kind") == "mixed" else {"last": q[-1], "first": q[0]}})
        rows.append([name, k, r4(100 * days[-1] / sum(days)), r4(100 * days[0] / sum(days))] + [v for m in ("area", "any", "half") for w in ("last", "first") for v in s[m][w]] + (["", ""] if kw.get("kind") == "mixed" else [q[-1], q[0]]))
    write_csv(RES / "cases.csv", ["case", "grounds", "leaves_last_pct", "leaves_first_pct"] + [f"{m}_{w}_pct{e}" for m in ("area", "any", "half") for w in ("last", "first") for e in ("", "_ci_low", "_ci_high")] + ["area_formula_last_pct", "area_formula_first_pct"], rows)
    out["grid"] = {"2.5mm": {k: ends_of(a)[k] for k in KEYS[:3]}}
    for g, k in ((200, 40), (800, 40), (1600, 10)): s = ends_of(run(scene(grid=g, shape=False), k)); out["grid"][f"{r4(1000 / g)}mm"] = keep(f"ます{g}（{k}枚）", {m: s[m] for m in KEYS[:3]})
    out["grid_2.5mm_same_grounds"] = {f"{k}grounds": {m: ends_of(a[:k])[m] for m in KEYS[:3]} for k in (40, 10)}   # ますを変えた行と同じ地面だけで見た、主な場のます
    write_csv(DATA / "last_and_first_by_ground.csv", ["ground"] + [f"{k}_{w}" for k in KEYS for w in ("last", "first", "all")], [[g + 1] + [r4(v) for i in range(4) for v in (q[i * 10 + 9], q[i * 10], q[i * 10:i * 10 + 10].sum())] for g, q in enumerate(a)])
    dump(out)

    from matplotlib.patches import Patch
    col = [BROWN] + [GRAY] * 8 + [BLUE]
    # ---- 図1：日ごとの割合 ----
    fig, axs = plt.subplots(1, 2, figsize=(11, 4.6), sharey=True); f = formula(EVEN)
    for ax, i, t in ((axs[0], 0, "見える広さ（丸は式の値）"), (axs[1], 1, "少しでも見える葉の枚数")):
        v = [day_share(a, i, d)[0][0] for d in range(10)]; ax.bar(range(1, 11), v, color=col, width=.72)
        for d in (0, 9): ax.text(d + 1, v[d] + (1.1 if i == 0 else .5), f"{t1(v[d])}%", ha="center", fontsize=10.5, color=col[d])
        if i == 0: ax.plot(range(1, 11), f, "o", color=INK, ms=4)
        ax.axhline(10, color=INK, ls=":", lw=1.2); ax.set_xticks(range(1, 11)); ax.set_xlabel("葉の落ちた日（10日目が最後）"); ax.set_title(t, loc="left", fontsize=12); ax.set_ylim(0, 26)
    axs[0].set_ylabel("その日の葉が占める割合（%）"); axs[0].text(1, 10.4, "均しければ10%", fontsize=9)
    fig.suptitle("最初の日の葉は、広さでは約3%でも、枚数では約8%残る", x=.01, y=1.02, ha="left", fontsize=13)
    save(fig, "a4031_by_day.png", SRC + "。1日80枚・10日、地面100枚を合わせた割合。枚数は2.5mmのますで1つ以上見える葉")

    # ---- 図2：地面の一部 ----
    share_ = a[:, 9] / a[:, :10].sum(1); sf = a[:, 0] / a[:, :10].sum(1); g = int((np.abs(share_ - share_.mean()) / share_.std() + np.abs(sf - sf.mean()) / sf.std()).argmin()); L = drop(ground_rng(NO, g), 800)
    fig, ax = plt.subplots(figsize=(7.2, 7.2)); draw_ground(ax, L, [BROWN if i < 80 else BLUE if i >= 720 else "#cfcec8" for i in range(800)], side=50)
    ax.legend(handles=[Patch(color=BLUE, label="最後の日の葉"), Patch(color="#cfcec8", label="2〜9日目の葉"), Patch(color=BROWN, label="最初の日の葉")], loc="upper center", bbox_to_anchor=(.5, -.09), ncol=3, frameon=False, fontsize=9.5)
    ax.set_xlabel("横（cm）"); ax.set_ylabel("縦（cm）"); ax.set_title("最初の日の葉は、すき間から少しずつ見える（1m四方の左下50cm）", loc="left", fontsize=12)
    save(fig, "a4031_ground.png", SRC + f"。100枚の地面のうち、最後の日と最初の日の広さが平均にいちばん近い{g + 1}番目", y=-.03)

    # ---- 図3：日ごとの枚数を変える ----
    pick = [7, 8, 0, 9]; fig, axs = plt.subplots(1, 2, figsize=(11.5, 4.6), sharey=True); y = np.arange(4)[::-1]
    for ax, m, t in ((axs[0], "area", "見える広さ"), (axs[1], "any", "少しでも見える葉の枚数")):
        for j, w, c in ((.2, "last", BLUE), (-.2, "first", BROWN)):
            v = [out["cases"][cases[p][0]][m][w][0] for p in pick]; ax.barh(y + j, v, height=.36, color=c, label={"last": "最後の日", "first": "最初の日"}[w])
            for yy, q in zip(y + j, v): ax.text(q + .4, yy, f"{t1(q)}%", va="center", fontsize=9.5)
        ax.set_xlim(0, 44); ax.set_title(t, loc="left", fontsize=12); ax.set_xlabel("占める割合（%）")
    axs[0].set_yticks(y); axs[0].set_yticklabels(["真ん中の日が多い\n（20→160→20枚）", "だんだん増える\n（8→152枚）", "毎日80枚\n（主な場）", "だんだん減る\n（152→8枚）"], fontsize=9.5); axs[1].legend(frameon=False, fontsize=9.5, loc="lower right")
    fig.suptitle("日ごとの枚数がだんだん減る場では、最初の日の方が多くなる", x=.01, y=1.02, ha="left", fontsize=13)
    save(fig, "a4031_uneven_days.png", SRC + "。どの場も10日で800枚、地面100枚を合わせた割合")


main()
