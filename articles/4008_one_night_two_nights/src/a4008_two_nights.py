"""4008 2晩たった原で線に跡を付けた動物の数が1晩の何倍かを、2晩めの歩き始めの所ごとに数える"""
NO = 4008
import csv, json
from common import *

N = 20_000                                             # 主な値の晩の数
TURNS = (STRAIGHT, TURN, WINDING)
NAME = {10.0: "ほぼまっすぐ（10度）", 25.0: "共通の場（25度）", 60.0: "よく曲がる（60度）"}
COL = {10.0: GREEN, 25.0: BLUE, 60.0: ORANGE}
SEED = [NO, 1]
AGAIN = [[NO * 100 + j, 1] for j in range(1, 6)]       # 作り直し5通りの種
r4 = lambda v: round_half_up(v, 4)
t1 = lambda v, nd=1: f"{round_half_up(v, nd):.{nd}f}"
SRC = f"出典：作成者が置いた架空の雪の原（記事{NO}。乱数の種 {NO}、作り直しは {NO}01〜{NO}05）"


def pm(parts, scale=1.0):
    """まとまりごとの（分子, 分母）から、[値, ±の幅]"""
    v, e = ratio(parts); return [r4(scale * v), r4(scale * e)]


def spread(rows):
    """作り直し5通りの、いちばん小さい値と大きい値"""
    return [r4(min(rows)), r4(max(rows))]


def write_csv(path, head, rows):
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f, lineterminator="\n"); w.writerow(head); w.writerows(rows)
    back = list(csv.reader(open(path, encoding="utf-8")))
    assert len(set(head)) == len(head) and all(len(r) == len(head) for r in back)


def dump(obj):
    got = rounded(field_check())
    obj = {"no": NO, "field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}, **obj}
    json.dump(obj, open(RES / f"a{NO}_main.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print("場の確かめ", obj["field_check"]["all_equal"])


# ---- 2晩ぶんを歩く ----
STARTS = ("続きから", "でたらめな所から", "毎晩同じ所から")
KEYS = ("animals", "tracks", "again_marked", "again_unmarked")
SHIFTS = (0, 100, 250, 500, 750, 1000)                 # 前の晩の終わりから離す距離（m）


def begin_at(v, x, y):
    """歩いた道 v を、始めの場所が (x, y) になるように動かす"""
    return {**v, "x": v["x"] + (x[..., None] - v["x"][..., :1]), "y": v["y"] + (y[..., None] - v["y"][..., :1])}


def marks(w):
    return table(crossings(w), w)


def count(a, b):
    """1晩めの表 a と2晩めの表 b から（分子, 分母）を並べる"""
    on, two = a > 0, b > 0; n = on.sum()
    return [((on | two).sum(), n), (a.sum() + b.sum(), a.sum()), ((on & two).sum(), n), ((~on & two).sum(), (~on).sum())]


def two_nights(seed, nights=N, shifts=(), **kw):
    """歩き始めごとのまとまりの表。どの歩き始めでも、2晩めの長さと曲がり方は同じ乱数を使う。最後に、1晩で跡を付けた割合と、2つの歩き始めの差"""
    rng = np.random.default_rng(seed); side = np.random.default_rng([*seed, 9]); P = {s: [] for s in STARTS}; Q = {d: [] for d in shifts}; one, gap = [], []
    for _ in range(nights // BLOCK):
        w = walk(rng, **kw); v = walk(rng, **kw); a = marks(w); ex, ey = w["x"][..., -1], w["y"][..., -1]
        b = {"続きから": marks(begin_at(v, ex, ey)), "でたらめな所から": marks(v), "毎晩同じ所から": marks(begin_at(v, w["x"][..., 0], w["y"][..., 0]))}
        for s in STARTS: P[s].append(count(a, b[s]))
        one.append(((a > 0).sum(), a.size)); gap.append((P["でたらめな所から"][-1][0][0] - P["続きから"][-1][0][0], (a > 0).sum()))
        if shifts:
            way = 2 * np.pi * side.random(ex.shape)
            for d in shifts: Q[d].append(count(a, marks(begin_at(v, ex + d * np.cos(way), ey + d * np.sin(way)))))
    return {s: np.array(p, float) for s, p in P.items()}, np.array(one, float), np.array(gap, float), {d: np.array(q, float) for d, q in Q.items()}


def values(res):
    P, one, gap, _ = res; p = ratio(one)[0]
    return {**{s: {k: pm(P[s][:, i], 1 if i < 2 else 100) for i, k in enumerate(KEYS)} for s in STARTS},
            "one_night_marked_pct": pm(one, 100), "random_minus_continue": pm(gap), "formula_random": r4(2 - p)}


def seven(seed, nights=5000, days=7, **kw):
    """7晩まで。歩き始めごとに、1晩めの何倍か（動物の数・跡の数）と、1匹ずつばらばらの晩と置いた式の値"""
    rng = np.random.default_rng(seed); out = {s: [] for s in STARTS}; one = []
    for _ in range(nights // BLOCK):
        w = walk(rng, **kw); a = marks(w); got = {s: a > 0 for s in STARTS}; c = {s: a.sum() for s in STARTS}; p = w; n1, c1 = (a > 0).sum(), a.sum(); row = {s: [] for s in STARTS}
        one.append((n1, a.size))
        for _ in range(days - 1):
            v = walk(rng, **kw); go = begin_at(v, p["x"][..., -1], p["y"][..., -1])
            for s, u in zip(STARTS, (go, v, begin_at(v, w["x"][..., 0], w["y"][..., 0]))):
                t = marks(u); got[s] = got[s] | (t > 0); c[s] = c[s] + t.sum(); row[s].append([(got[s].sum(), n1), (c[s], c1)])
            p = go
        for s in STARTS: out[s].append(row[s])
    q = ratio(one)[0]
    return {**{s: {"animals": [[1.0, 0.0]] + [pm(np.array(o, float)[:, d, 0]) for d in range(days - 1)], "tracks": [[1.0, 0.0]] + [pm(np.array(o, float)[:, d, 1]) for d in range(days - 1)]} for s, o in out.items()},
            "formula_random": [r4((1 - (1 - q) ** d) / q) for d in range(1, days + 1)]}


main, remake, pooled, shift, week = {}, {}, {}, {}, {}
for t in TURNS:
    res = two_nights(SEED, shifts=SHIFTS, turn=t); main[t] = values(res); shift[t] = {d: {k: pm(q[:, i], 1 if i < 2 else 100) for i, k in enumerate(KEYS)} for d, q in res[3].items()}
    ag = [two_nights(s, turn=t) for s in AGAIN]
    remake[t] = {**{s: {k: spread([(1 if i < 2 else 100) * ratio(a[0][s][:, i])[0] for a in ag]) for i, k in enumerate(KEYS)} for s in STARTS}, "random_minus_continue": spread([ratio(a[2])[0] for a in ag])}
    pooled[t] = values(({s: np.concatenate([a[0][s] for a in ag]) for s in STARTS}, np.concatenate([a[1] for a in ag]), np.concatenate([a[2] for a in ag]), None))
    week[t] = seven(SEED, turn=t)
cases = [("歩く長さを2倍", dict(short=600.0, long=5400.0)), ("歩く長さを半分", dict(short=150.0, long=1350.0)),
         ("向きを変える刻み10m", dict(step=10.0)), ("向きを変える刻み5m（1万晩）", dict(step=5.0, nights=N // 2))]
sett = {c: {t: values(two_nights(SEED, turn=t, **kw)) for t in TURNS} for c, kw in cases}


# ---- 書き出し ----
S = lambda d: {str(int(t)): v for t, v in d.items()}
dump({"main": S(main), "remake5": S(remake), "remake5_together_100000": S(pooled), "shift_m": {str(int(t)): {str(d): v for d, v in q.items()} for t, q in shift.items()},
      "seven_nights_5000": S(week), "settings": {c: S(v) for c, v in sett.items()}})
write_csv(RES / "settings.csv", ["置き方", "向きの変わり方（度）", "2晩めの歩き始め", "動物の数（倍）", "動物の数の±", "跡の数（倍）", "跡の数の±", "1晩めに付けた動物が2晩めも付けた（%）", "1晩めに付けた動物の±", "1晩めに付けなかった動物が2晩めに付けた（%）", "1晩めに付けなかった動物の±"],
          [[c, int(t), s] + [x for k in KEYS for x in v[t][s][k]] for c, v in [("主な値", main)] + list(sett.items()) for t in TURNS for s in STARTS])
write_csv(RES / "shift.csv", ["向きの変わり方（度）", "前の晩の終わりから離した距離（m）", "動物の数（倍）", "動物の数の±", "1晩めに付けた動物が2晩めも付けた（%）", "1晩めに付けた動物の±"],
          [[int(t), d, *shift[t][d]["animals"], *shift[t][d]["again_marked"]] for t in TURNS for d in SHIFTS])
write_csv(DATA / "seven_nights.csv", ["向きの変わり方（度）", "2晩め以後の歩き始め", "晩の数", "動物の数（倍）", "動物の数の±", "跡の数（倍）", "跡の数の±"],
          [[int(t), s, d + 1, *week[t][s]["animals"][d], *week[t][s]["tracks"][d]] for t in TURNS for s in STARTS for d in range(7)])


# ---- 図 ----
def two_kinds(ax, get, top, fmt, up):
    for i, t in enumerate(TURNS):
        for j, s in enumerate(STARTS[:2]):
            v, e = get(t, s); x = i + (j - .5) * .38
            ax.bar(x, v, .36, yerr=e, color=COL[t] if j == 0 else "white", edgecolor=COL[t], hatch=None if j == 0 else "//", error_kw=dict(ecolor=INK, capsize=3)); ax.text(x, 2.03 if 1.88 < v < 2 else v + e + up, fmt(v), ha="center", fontsize=10)
    ax.set_xticks(range(3), [NAME[t] for t in TURNS]); ax.set_ylim(0, top)

KIND = [plt.Rectangle((0, 0), 1, 1, color=GRAY), plt.Rectangle((0, 0), 1, 1, fc="white", ec=GRAY, hatch="//")]
fig, ax = plt.subplots(figsize=(8.8, 4.9))
two_kinds(ax, lambda t, s: main[t][s]["animals"], 2.6, lambda v: f"{t1(v, 2)}倍", .03); ax.axhline(2, color=INK, ls=":", lw=1)
ax.legend(KIND + [plt.Line2D([], [], color=INK, ls=":")], ["前の晩の続きから歩く", "原のでたらめな場所から歩く", "2倍（跡の本数はここ。式どおり）"], frameon=False, fontsize=10, loc="upper left", ncol=2)
ax.set_ylabel("線に跡を付けた動物の数（1晩の何倍か）"); ax.set_title("曲がり方との向きは、2晩めの歩き始めで入れかわる")
save(fig, "a4008_two_starts.png", SRC + "。2万晩ずつ。縦の線は95%の幅")

fig, ax = plt.subplots(figsize=(8.8, 4.9))
two_kinds(ax, lambda t, s: main[t][s]["again_marked"], 60, lambda v: f"{t1(v)}%", .8)
for i, t in enumerate(TURNS): ax.plot([i - .42, i + .42], [main[t]["one_night_marked_pct"][0]] * 2, color=INK, ls=":", lw=1.4)
ax.legend(KIND + [plt.Line2D([], [], color=INK, ls=":")], ["前の晩の続きから歩く", "原のでたらめな場所から歩く", "どの動物でも、1晩で跡を付ける割合"], frameon=False, fontsize=10, loc="upper left")
ax.set_ylabel("2晩めも跡を付けた割合（%）"); ax.set_title("1晩めに線に跡を付けた動物が、2晩めも付けた割合")
save(fig, "a4008_marked_again.png", SRC + "。2万晩ずつ。縦の線は95%の幅")

fig, axs = plt.subplots(1, 2, figsize=(12.4, 4.9), constrained_layout=True)
for t in TURNS:
    y = np.array([shift[t][d]["animals"] for d in SHIFTS]); axs[0].errorbar(SHIFTS, y[:, 0], y[:, 1], fmt="o-", color=COL[t], capsize=2, label=NAME[t]); axs[0].axhline(main[t]["でたらめな所から"]["animals"][0], color=COL[t], ls="--", lw=1)
    axs[1].plot(range(1, 8), [v[0] for v in week[t]["続きから"]["animals"]], "o-", color=COL[t]); axs[1].plot(range(1, 8), [v[0] for v in week[t]["でたらめな所から"]["animals"]], "o--", mfc="white", color=COL[t])
axs[0].plot([], [], color=GRAY, ls="--", lw=1, label="でたらめな場所から歩いた値"); axs[0].set_ylim(1.5, 2.05); axs[0].set_xlabel("前の晩の終わりから、歩き始めを離した距離（m）"); axs[0].set_ylabel("2晩の動物の数（1晩の何倍か。軸は1.5から）")
axs[0].legend(frameon=False, fontsize=9.5, loc="lower right"); axs[0].set_title("歩き始めを離すと倍は上がり、でたらめな場所の値を超える", fontsize=12)
axs[1].plot([1, 7], [1, 7], color=INK, ls=":", lw=1)
axs[1].legend([plt.Line2D([], [], color=GRAY, marker="o"), plt.Line2D([], [], color=GRAY, marker="o", mfc="white", ls="--"), plt.Line2D([], [], color=INK, ls=":")], ["前の晩の続きから歩く", "毎晩、でたらめな場所から歩く", "晩の数と同じ倍"], frameon=False, fontsize=9.5, loc="upper left")
axs[1].set_ylim(0, 7.2); axs[1].set_xlabel("雪がやんでからの晩の数"); axs[1].set_ylabel("動物の数（1晩の何倍か）"); axs[1].set_title("よく曲がる動物ほど、2つの歩き始めの差が大きい", fontsize=12)
save(fig, "a4008_shift_and_week.png", SRC + "。左は2万晩、右は5千晩ずつ。色は左の図と同じ")
