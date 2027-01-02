"""4029 落ちた葉が200枚・400枚・800枚と増えると、半分以上見えている葉は、それぞれ何枚になるのか"""
import csv, json
from common import *

NO = 4029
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


NAMES = ["half", "uncovered", "any", "quarter", "three_quarters"]
MAIN = (200, 400, 800)


def count(leaves, grid=GRID, shape=True):
    """半分以上・丸見え・少しでも・4分の1以上・4分の3以上 見える葉の枚数"""
    s = look_down(cells_of(leaves, grid), grid)[2]
    return [(s >= .5).sum(), uncovered(overlaps(leaves)).sum() if shape else 0, (s > 0).sum(), (s >= .25).sum(), (s >= .75).sum()]


def plain(n, grid=GRID, **kw):
    return lambda rng: count(drop(rng, n, **kw), grid)


def gather(n, sd=25.):
    """真ん中に寄って落ちる（縦横の標準偏差 sd cm。端を出たら反対側へ）"""
    def f(rng):
        L = drop(rng, n); L[:, :2] = (50 + rng.normal(0, sd, (n, 2))) % SIDE; return count(L)
    return f


def small_then_big(n):
    """始めの400枚は半径2cm、そのあとは半径4cm。n 枚まで落ちた時"""
    def f(rng):
        L = drop(rng, 800); L[:400, 2:4], L[400:, 2:4] = 2., 4.; return count(L[:n])
    return f


def curve(rng, top=1600, step=50):
    """同じ地面に50枚ずつ足していく（半分以上・少しでも）"""
    L = drop(rng, top); c = cells_of(L); v = []
    for n in range(step, top + 1, step):
        s = look_down(c[:n])[2]; v += [(s >= .5).sum(), (s > 0).sum()]
    return v


def main():
    out = {}; first = {}
    out["main_100grounds"] = {}
    for n in (100, 200, 400, 800, 1600):
        a = first[n] = run(plain(n), 100)
        out["main_100grounds"][n] = dict(zip(NAMES, [ci(a[:, i]) for i in range(5)])) | {"uncovered_formula": r4(uncovered_by_formula(n)), "hidden_pct_formula": r4(100 * hidden_share(n))}
        keep(n, out["main_100grounds"][n])
    out["redo_half_min_max"] = {}
    for n in MAIN:
        z = [run(plain(n), 100, r)[:, 0].mean() for r in range(1, 6)]; out["redo_half_min_max"][n] = keep(f"作り直し{n}", [r4(min(z)), r4(max(z))])
    out["more_1000grounds"] = {}
    for n in MAIN:
        a = run(lambda rng: count(drop(rng, n), shape=False), 1000, 9); out["more_1000grounds"][n] = keep(f"1000枚の地面 {n}", {"half": ci(a[:, 0]), "any": ci(a[:, 2])})
    cases = {"半径3cm（主な場）": (first, None), "半径2cm": (dict(radii=(2.,)), 40), "半径4cm": (dict(radii=(4.,)), 40), "縦横4対1の細長い葉": (dict(kind="long"), 40),
             "半径2cmと4cmが半分ずつ": (dict(kind="mixed"), 40)}
    out["cases_half"] = {}; rows = []
    def put(name, k, arrs):
        out["cases_half"][name] = keep(name, {n: ci(arrs[n][:, 0]) for n in MAIN})
        for n in MAIN: rows.append([name, n, k] + [v for i in range(5) for v in ci(arrs[n][:, i])])
    for name, (kw, k) in cases.items():
        put(name, k or 100, kw if k is None else {n: run(plain(n, **kw), k) for n in MAIN})
    put("真ん中に寄って落ちる（標準偏差25cm）", 60, {n: run(gather(n), 60) for n in MAIN})
    put("始めの400枚が半径2cm、あとの400枚が半径4cm", 100, {n: run(small_then_big(n), 100) for n in MAIN})
    write_csv(RES / "cases.csv", ["case", "leaves", "grounds"] + [f"{w}{e}" for w in NAMES for e in ("", "_ci_low", "_ci_high")], rows)
    out["grid"] = {}
    for g in (200, 400, 800):
        out["grid"][f"{r4(1000 / g)}mm"] = keep(f"ます{g}", {n: {"half": ci(a[:, 0]), "any": ci(a[:, 2])} for n in MAIN for a in [run(plain(n, g), 40) if g != GRID else first[n]]})
    a = run(curve, 100, 20); N = np.arange(50, 1601, 50); half, seen = a[:, ::2], a[:, 1::2]; m = half.mean(0)
    write_csv(DATA / "curve_by_50.csv", ["leaves", "half_seen", "half_ci_low", "half_ci_high", "any_seen", "uncovered_formula"],
              [[int(n)] + ci(half[:, i]) + [r4(seen[:, i].mean()), r4(uncovered_by_formula(int(n)))] for i, n in enumerate(N)])
    at = {int(n): i for i, n in enumerate(N)}
    out["curve"] = keep("曲線", {"half": {int(n): r4(v) for n, v in zip(N, m)}, "leaves_reaching_pct_of_1600": {p: int(N[np.argmax(m >= p / 100 * m[-1])]) for p in (80, 90, 95, 99)},
                    "grounds_with_fewer_half_at_1600_than_800": int((half[:, at[1600]] < half[:, at[800]]).sum()), "grounds_with_fewer_half_at_800_than_400": int((half[:, at[800]] < half[:, at[400]]).sum()),
                    "gain_800_to_1600": ci(half[:, at[1600]] - half[:, at[800]])})
    write_csv(DATA / "half_seen_by_ground.csv", ["ground"] + [f"half_{n}_leaves" for n in MAIN], [[g + 1] + [int(first[n][g, 0]) for n in MAIN] for g in range(100)])
    dump(out)

    # ---- 図1：200枚の地面 ----
    d = np.abs(first[200][:, 0] - first[200][:, 0].mean()) + np.abs(first[200][:, 1] - first[200][:, 1].mean()); g = int(d.argmin())
    L = drop(ground_rng(NO, g), 200); s = look_down(cells_of(L))[2]; u = uncovered(overlaps(L))
    fig, ax = plt.subplots(figsize=(7.2, 7.2))
    draw_ground(ax, L, [GREEN if u[i] else BLUE if s[i] >= .5 else LIGHT for i in range(200)])
    from matplotlib.patches import Patch
    ax.legend(handles=[Patch(color=GREEN, label=f"丸見え {int(u.sum())}枚"), Patch(color=BLUE, label=f"重なっているが半分以上見える {int(((s >= .5) & ~u).sum())}枚"), Patch(color=LIGHT, label=f"半分も見えない {int((s < .5).sum())}枚")],
              loc="upper center", bbox_to_anchor=(.5, -.09), ncol=3, frameon=False, fontsize=9.5)
    ax.set_xlabel("横（cm）"); ax.set_ylabel("縦（cm）"); ax.set_title(f"200枚落ちた1m四方の地面：半分以上見えるのは{int((s >= .5).sum())}枚", loc="left")
    save(fig, "a4029_ground_200.png", SRC + f"。100枚の地面のうち、丸見えと半分以上の枚数が平均にいちばん近い{g + 1}番目。端は反対側につながる", y=-.03)

    # ---- 図2：枚数と見える葉 ----
    fig, ax = plt.subplots(figsize=(8.6, 5))
    ax.plot(N, seen.mean(0), color=LIGHT, lw=2.6); ax.plot(N, m, color=BLUE, lw=2.8); ax.plot(N, [uncovered_by_formula(int(n)) for n in N], color=GREEN, lw=2, ls=":")
    for n in MAIN: ax.plot(n, m[at[n]], "o", color=BLUE, ms=7); ax.annotate(f"{n}枚で約{round_half_up(out['more_1000grounds'][n]['half'][0], 0):.0f}枚", (n, m[at[n]]), xytext=(14, -12) if n == 200 else (8, -17), textcoords="offset points", fontsize=10, color=BLUE)
    ax.text(1000, seen.mean(0)[at[1000]] - 95, "少しでも見える葉\n（2.5mmのます）", color="#5f8fc4", fontsize=10); ax.text(1230, m[at[1200]] + 22, "半分以上見える葉", color=BLUE, fontsize=10); ax.text(1230, 108, "丸見えの葉（式）", color=GREEN, fontsize=10)
    ax.set_xlim(0, 1620); ax.set_ylim(0, 1150); ax.set_xticks(range(0, 1601, 200)); ax.set_xlabel("落ちた葉（枚）"); ax.set_ylabel("見える葉（枚）")
    ax.set_title("半径3cmの葉では、半分以上見える葉は300枚の手前で並ぶ", loc="left")
    save(fig, "a4029_curve.png", SRC + "。1m四方の地面100枚に、葉を50枚ずつ足した平均")

    # ---- 図3：置き方 ----
    fig, ax = plt.subplots(figsize=(8.8, 5)); x = np.arange(3)
    look = {"半径2cm": (GRAY, "-", "s"), "半径3cm（主な場）": (BLUE, "-", "o"), "縦横4対1の細長い葉": (GRAY, "--", "v"), "半径2cmと4cmが半分ずつ": (GRAY, ":", "D"), "真ん中に寄って落ちる（標準偏差25cm）": (GRAY, "-", "^"),
            "半径4cm": (GRAY, "--", "s"), "始めの400枚が半径2cm、あとの400枚が半径4cm": (PURPLE, "-", "X")}
    for name, (c, ls, mk) in look.items():
        ax.plot(x, [out["cases_half"][name][n][0] for n in MAIN], color=c, ls=ls, marker=mk, ms=7, lw=2.8 if "主な場" in name else 1.8, label=name, zorder=3 if "主な場" in name else 2)
    ax.set_xticks(x); ax.set_xticklabels([f"{n}枚" for n in MAIN]); ax.set_ylim(0, 540); ax.set_xlim(-.15, 2.15); ax.set_xlabel("落ちた葉"); ax.set_ylabel("半分以上見える葉（枚）")
    ax.legend(frameon=False, fontsize=9, loc="upper left", bbox_to_anchor=(1.01, 1)); ax.set_title("小さい葉のあとに大きい葉が落ちると、見える葉は減る", loc="left")
    save(fig, "a4029_cases.png", SRC + "。1m四方の地面40〜100枚の平均")


main()
