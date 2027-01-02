"""4032 どこも隠れていない葉だけを1巡ごとに全部拾うと、200枚・400枚・800枚の地面は、それぞれ何巡で空になるのか"""
import csv, json
import common as C
from common import *

NO = 4032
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


MAIN = (200, 400, 800)
NAMES = ["rounds", "first_round_pct", "rounds_to_half", "rounds_to_90pct", "mean_round", "last_round_leaves"]


def summary(per_round, n):
    """巡ごとに拾った枚数から：空になる巡・1巡目の割合（％）・半分／9割を拾い終える巡・葉ごとの平均の巡・最後の巡の枚数"""
    c = np.asarray(per_round); k = np.cumsum(c)
    return [len(c), 100 * c[0] / n, np.searchsorted(k, n / 2) + 1, np.searchsorted(k, .9 * n) + 1, (c * np.arange(1, len(c) + 1)).sum() / n, c[-1]]


def picked(leaves):
    return np.bincount(pick_round(C.overlaps(leaves)))[1:]


def plain(n, **kw):
    return lambda rng: summary(picked(C.drop(rng, n, **kw)), n)


def gather(n, sd=25.):
    """真ん中に寄って落ちる（縦横の標準偏差 sd cm。端を出たら反対側へ）"""
    def f(rng):
        L = drop(rng, n); L[:, :2] = (50 + rng.normal(0, sd, (n, 2))) % SIDE; return summary(picked(L), n)
    return f


def by_line(n, line, grid=GRID):
    """見える割合が line 以上の葉を、1巡ごとに全部拾う（ますで見る）"""
    def f(rng):
        c = cells_of(drop(rng, n), grid); left = np.arange(n); o = []
        while len(left):
            go = look_down([c[i] for i in left], grid)[2] >= line; o.append(int(go.sum())); left = left[~go]
        return summary(o, n)
    return f


def by_hand(leaves):
    """別の作り：残った葉の組を1つずつ見て、上に何も乗っていない葉を本当に取り除いていく（表も巡の式も使わない）"""
    def far(p, q):
        d = abs(p - q); return min(d, SIDE - d)
    left = [(i, *q[:3]) for i, q in enumerate(leaves.tolist())]; o = []
    while left:
        free = [p for j, p in enumerate(left) if not any(far(p[1], q[1]) ** 2 + far(p[2], q[2]) ** 2 < (p[3] + q[3]) ** 2 for q in left[j + 1:])]
        gone = {p[0] for p in free}; o.append(len(free)); left = [p for p in left if p[0] not in gone]
    return o


def chain(leaves):
    """いちばん長い、上から下への列（1巡目の葉から、最後に拾われる葉まで）"""
    hit = overlaps(leaves); r = pick_round(hit); i = int(r.argmax()); way = [i]
    while r[i] > 1:
        i = next(j for j in range(i + 1, len(r)) if hit[i, j] and r[j] == r[i] - 1); way.append(i)
    return r, way[::-1]


def main():
    out = {}; first = {}; rows = []
    out["main_100grounds"] = {}
    for n in MAIN + (1600,):
        a = first[n] = run(plain(n), 100)
        out["main_100grounds"][n] = keep(n, dict(zip(NAMES, [ci(a[:, i]) for i in range(6)])) | {"rounds_min": int(a[:, 0].min()), "rounds_max": int(a[:, 0].max()), "first_round_pct_formula": r4(100 * uncovered_by_formula(n) / n),
                                                                "rounds_after_90pct_share": r4(100 * (1 - a[:, 3].sum() / a[:, 0].sum()))})
    out["redo_rounds_min_max"] = {n: keep(f"作り直し{n}", [r4(min(z)), r4(max(z))]) for n in MAIN for z in [[run(plain(n), 100, r)[:, 0].mean() for r in range(1, 6)]]}
    out["more_1000grounds"] = {n: keep(f"1000枚 {n}", ci(run(plain(n), 1000, 9)[:, 0])) for n in MAIN}
    def put(group, name, k, arrs):
        for n, a in zip(MAIN, arrs): rows.append([group, name, n, k] + [v for i in range(4) for v in ci(a[:, i])])
        out.setdefault("cases_rounds", {})[name] = keep(name, {n: ci(a[:, 0]) for n, a in zip(MAIN, arrs)})
    put("主な場", "1m四方・どこも隠れていない葉だけ", 100, [first[n] for n in MAIN])
    for side, k in ((50., 200), (200., 30)):                 # 1平方mあたりの枚数はそろえる
        C.SIDE = side; put("地面の広さ", f"{side / 100:g}m四方", k, [run(plain(int(n * (side / 100) ** 2)), k) for n in MAIN]); C.SIDE = 100.
    for line, w in ((.9, "9割以上"), (.75, "4分の3以上"), (.5, "半分以上")): put("拾う線", f"{w}見える葉も拾う", 40, [run(by_line(n, line), 40) for n in MAIN])
    put("葉の形", "縦横4対1の細長い葉", 40, [run(plain(n, kind="long"), 40) for n in MAIN]); put("葉の形", "半径2cmと4cmが半分ずつ", 40, [run(plain(n, kind="mixed"), 40) for n in MAIN])
    put("落ちる所", "真ん中に寄って落ちる（標準偏差25cm）", 60, [run(gather(n), 60) for n in MAIN])
    write_csv(RES / "cases.csv", ["group", "case", "leaves_per_m2", "grounds"] + [f"{w}{e}" for w in NAMES[:4] for e in ("", "_ci_low", "_ci_high")], rows)
    out["grid"] = {f"{r4(1000 / g)}mm": keep(f"ます{g}", {w: {n: ci(run(by_line(n, line, g), 20)[:, 0]) for n in MAIN} for w, line in (("ますの全部が見える葉", 1.), ("9割以上", .9), ("半分以上", .5))}) for g in (200, 400, 800)}
    out["shape_rule_same_20grounds"] = {n: ci(first[n][:20, 0]) for n in MAIN}
    same = [by_hand(L) == picked(L).tolist() for n, k in ((200, 20), (400, 20), (800, 5)) for g in range(k) for L in [drop(ground_rng(NO, g), n)]]
    out["by_hand_check"] = keep("別の作り", {"grounds": len(same), "same": int(sum(same))})
    curve = {}
    for n in MAIN:
        p = np.zeros(60)
        for g in range(100): q = picked(drop(ground_rng(NO, g), n)); p[:len(q)] += q / 100
        curve[n] = p
    top = max(int(np.nonzero(p)[0].max()) + 1 for p in curve.values())
    write_csv(DATA / "picked_by_round.csv", ["round"] + [f"picked_{n}_leaves" for n in MAIN], [[t + 1] + [r4(curve[n][t]) for n in MAIN] for t in range(top)])
    write_csv(DATA / "rounds_by_ground.csv", ["ground"] + [f"rounds_{n}_leaves" for n in MAIN], [[g + 1] + [int(first[n][g, 0]) for n in MAIN] for g in range(100)])
    dump(out)

    # ---- 図1：置き方ごとの巡 ----
    fig, axs = plt.subplots(1, 3, figsize=(12, 5), sharey=True); names = ["半分以上見える葉も拾う", "4分の3以上見える葉も拾う", "9割以上見える葉も拾う", "0.5m四方", "1m四方・どこも隠れていない葉だけ", "2m四方", "半径2cmと4cmが半分ずつ", "縦横4対1の細長い葉", "真ん中に寄って落ちる（標準偏差25cm）"]; y = np.arange(len(names))[::-1]
    for ax, n in zip(axs, MAIN):
        v = [out["cases_rounds"][w][n][0] for w in names]; ax.barh(y, v, color=[BLUE if w.startswith("1m") else GRAY for w in names], height=.66)
        for yy, q in zip(y, v): ax.text(q + .02 * max(v), yy, t1(q), va="center", fontsize=10)
        ax.set_xlim(0, max(v) * 1.2); ax.set_title(f"1平方mに{n}枚", loc="left", fontsize=12); ax.set_xlabel("空になる巡（平均）"); ax.xaxis.set_major_locator(plt.MaxNLocator(5, integer=True, steps=[1, 2, 5, 10]))
    axs[0].set_yticks(y); axs[0].set_yticklabels(["半分以上見えたら拾う", "4分の3以上見えたら拾う", "9割以上見えたら拾う", "0.5m四方（込み具合は同じ）", "主な場：1m四方・丸見えだけ", "2m四方（込み具合は同じ）", "大小まざりの葉", "細長い葉", "真ん中に寄って落ちる"])
    fig.suptitle("空になる巡の数は、拾う線・地面の広さ・落ちる所で変わる", x=.01, y=1.01, ha="left", fontsize=13)
    save(fig, "a4032_cases.png", SRC + "。地面20〜200枚の平均。横軸の目盛りは枚数ごとに違う")

    # ---- 図2：巡ごとに拾う枚数 ----
    fig, axs = plt.subplots(3, 1, figsize=(8.4, 7.2), sharex=True)
    for ax, n in zip(axs, MAIN):
        q = curve[n][:top]; m = out["main_100grounds"][n]; ax.bar(range(1, top + 1), q, color=BLUE, width=.8); ax.bar(1, q[0], color=GREEN, width=.8); ax.set_ylim(0, 100); ax.set_ylabel("拾う葉（枚）")
        for k, w in (("rounds_to_half", "半分"), ("rounds_to_90pct", "9割"), ("rounds", "空")): ax.axvline(m[k][0], color=INK, ls=":", lw=1.1); ax.text(m[k][0] + .1, 97, f"{w} {t1(m[k][0])}巡", fontsize=8, va="top")
        ax.set_title(f"{n}枚の地面", loc="left", fontsize=11.5)
    axs[2].set_xlabel("巡（1巡目の緑は、始めから丸見えの葉）"); axs[2].set_xticks(range(1, top + 1, 2)); fig.tight_layout()
    save(fig, "a4032_by_round.png", SRC + "。1m四方の地面100枚の平均。点線は、半分・9割を拾い終える巡と、空になる巡の平均")

    # ---- 図3：いちばん長い列 ----
    n = 200; m = first[n][:, 0].mean(); g = int((np.abs(first[n][:, 0] - m) + np.abs(first[n][:, 1] - first[n][:, 1].mean()) / 10).argmin()); L = drop(ground_rng(NO, g), n); r, way = chain(L)
    colour = [BROWN if i in way else GREEN if r[i] == 1 else LIGHT for i in range(n)]
    from matplotlib.patches import Circle, Patch, Rectangle
    fig, axs = plt.subplots(1, 2, figsize=(13, 6.8)); near = L[way, :2].copy(); near = near[0] + apart(near - near[0]); mid = (near.min(0) + near.max(0)) / 2; half = 9
    M = L.copy(); M[:, :2] = 50 + apart(M[:, :2] - mid)                     # 右の図は、列を真ん中に置き直して大きく描く
    draw_ground(axs[0], L, colour); draw_ground(axs[1], M, colour); axs[0].add_patch(Rectangle(mid - half, 2 * half, 2 * half, fill=False, ec=INK, lw=1.6, zorder=9))
    axs[1].set_xlim(50 - half, 50 + half); axs[1].set_ylim(50 - half, 50 + half)
    for k, i in enumerate(way):
        axs[1].add_patch(Circle(M[i, :2], RADIUS, fill=False, ec="white", ls=":", lw=1.2, zorder=9)); axs[1].text(M[i, 0], M[i, 1], str(k + 1), color="white", fontsize=14, fontweight="bold", ha="center", va="center", zorder=10)
    fig.legend(handles=[Patch(color=BROWN, label=f"いちばん長い列（{len(way)}枚。数字は拾われる巡）"), Patch(color=GREEN, label="ほかの1巡目の葉（丸見え）"), Patch(color=LIGHT, label="2巡目より後の葉")], loc="lower center", bbox_to_anchor=(.5, .02), ncol=3, frameon=False, fontsize=10)
    axs[0].set_xlabel("横（cm）"); axs[0].set_ylabel("縦（cm）"); axs[0].set_title(f"200枚の地面（{len(way)}巡で空になる）", loc="left", fontsize=12)
    axs[1].set_xticks([]); axs[1].set_yticks([]); axs[1].set_title("四角の中（18cm四方）。数字は葉の真ん中、点線は葉のふち", loc="left", fontsize=11.5); fig.suptitle("空になる巡は、いちばん長い重なりの列の枚数で決まる", x=.12, y=.93, ha="left", fontsize=13)
    save(fig, "a4032_longest_chain.png", SRC + f"。100枚の地面のうち、巡と1巡目の割合が平均にいちばん近い{g + 1}番目。端は反対側につながる", y=-.03)


main()
