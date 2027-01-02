"""記事4179：300個を2人・4人・8人で分けて数え、境目で取り違えが起きるとき、
ぴったり合う回は1人より増えるのか減るのか、取り違えが何割で逆になるのかを数える"""
import csv, json
from common import *

NO = 4179
SOURCE = "出典：作成者が置いた架空のデータ（記事4179）。見落としも二重も、置いた割合は300個の平均で0.3%"
OUT = {}


def rng_of(k=0):
    return np.random.default_rng([NO, 1] if k == 0 else [NO * 100 + k, 1])


def nice(x, nd=4):
    if isinstance(x, dict): return {str(k): nice(v, nd) for k, v in x.items()}
    if isinstance(x, (list, tuple, np.ndarray)): return [nice(v, nd) for v in x]
    if isinstance(x, (bool, np.bool_)): return bool(x)
    if isinstance(x, (int, np.integer)): return int(x)
    if isinstance(x, (float, np.floating)): return round_half_up(x, nd)
    return x


def write_csv(path, head, rows):
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f, lineterminator="\n"); w.writerow(head); w.writerows([nice(r) for r in rows])
    with open(path, encoding="utf-8") as f:
        assert all(len(r) == len(head) for r in csv.reader(f))


def r1(x, nd=1):
    return f"{round_half_up(x, nd):.{nd}f}"


def look(err):
    """数えた回のまとめ：ぴったり%と±、外れの平均と±、5個以上%、10個以上%"""
    e = np.asarray(err); s = summary(e)
    return {"exact_pct": s["exact_pct"], "exact_range": half_width(e == 0) * 100, "mean_off": s["mean_off"],
            "off_range": half_width(np.abs(e)), "off5_pct": s["off5_pct"], "off10_pct": s["off10_pct"]}


def of_table(p):
    """外れの割合の並び（真ん中がぴったり）のまとめ"""
    a = np.abs(np.arange(len(p)) - len(p) // 2)
    return {"exact_pct": p[a == 0].sum() * 100, "mean_off": (a * p).sum(), "off5_pct": p[a >= 5].sum() * 100, "off10_pct": p[a >= 10].sum() * 100}


def halfway(f, lo, hi, turns=40):
    """f が正から負へ変わる所を、半分ずつせばめて探す"""
    for _ in range(turns):
        mid = (lo + hi) / 2
        if f(mid) > 0: lo = mid
        else: hi = mid
    return (lo + hi) / 2


FLAT, GENTLE, STEEP = dict(first=.003, last=.003), dict(first=.002, last=.004), dict(first=.0005, last=.0055)
THIRD, MORE = dict(first=.001 / 3, last=.005 / 3), dict(first=.005 / 3, last=.025 / 3)
RULES = [("割合を3分の1に（平均0.1%）", THIRD), ("主な場（0.1→0.5%、平均0.3%）", {}), ("割合を3分の5倍に（平均0.5%）", MORE),
         ("いつも0.3%", FLAT), ("0.2→0.4%", GENTLE), ("0.05→0.55%", STEEP)]

check = rounded(field_check())
OUT["field_check"] = {"expected": FIELD_EXPECTED, "got": check, "all_equal": check == FIELD_EXPECTED}
assert OUT["field_check"]["all_equal"]
PEOPLE, CUTS = (2, 4, 8), (0, .05, .1, .2, .3, .5)


def split_error(rng, people, cut=.1, runs=RUNS, n=ITEMS, far=2, **kw):
    """等しく分け、1人ずつ1から数える。境目ごとに cut の割合で、1〜far 個を2人とも数えるか、だれも数えない"""
    r = np.concatenate([rate(len(x), **kw) for x in np.array_split(np.arange(n), people)]); m, d = slips(rng, runs, r, r); e = d - m
    for _ in range(people - 1):
        w = rng.integers(1, far + 1, runs) * np.where(rng.random(runs) < .5, 1, -1)
        e = e + np.where(rng.random(runs) < cut, w, 0)
    return e


def split_table(people, cut, n=ITEMS, far=2, **kw):
    """乱数を使わない表"""
    r = np.concatenate([rate(len(x), **kw) for x in np.array_split(np.arange(n), people)]); t = error_table(r, r)
    w = np.full(2 * far + 1, cut / (2 * far)); w[far] = 1 - cut
    for _ in range(people - 1): t = np.convolve(t, w)
    return t


def even_cut(people, key="exact_pct", **kw):
    """1人で数える値と並ぶ、取り違えの割合（%）。0%でも1人より良くなければ None"""
    base = of_table(split_table(1, 0, **kw))[key]; sign = 1 if key == "exact_pct" else -1
    f = lambda c: sign * (of_table(split_table(people, c, **kw))[key] - base)
    if f(1e-6) <= 0: return None
    if f(1.) > 0: return "10割でも並ばない"
    return 100 * halfway(f, 0., 1.)


# 主な値
OUT["one_person"] = {**look(split_error(rng_of(), 1)), "table": of_table(split_table(1, 0))}
rows = []
for c in CUTS:
    for p in PEOPLE:
        v, t = look(split_error(rng_of(), p, c)), of_table(split_table(p, c))
        rows.append([c * 100, p, v["exact_pct"], v["exact_range"], t["exact_pct"], v["mean_off"], t["mean_off"], v["off5_pct"]])
head = ["cut_slip_pct", "people", "exact_pct", "exact_range", "exact_table", "mean_off", "off_table", "off5_pct"]
write_csv(RES / "by_cut.csv", head, rows); OUT["by_cut"] = {f"{r[0]:g}%・{r[1]}人": dict(zip(head[2:], r[2:])) for r in rows}
again = []
for k in range(1, 6):
    g = rng_of(k); a = {"1人": look(split_error(g, 1))}
    for c in (.1, .3):
        for p in PEOPLE: a[f"{round(c * 100)}%・{p}人"] = look(split_error(g, p, c))
    again.append(a)
OUT["remake_range"] = {k: {h: [min(a[k][h] for a in again), max(a[k][h] for a in again)] for h in ("exact_pct", "mean_off")} for k in again[0]}

# 1人と並ぶ取り違えの割合（表）
SETS = [(nm, kw) for nm, kw in RULES] + [("取り違えは1個だけ", dict(far=1)), ("取り違えは1〜4個", dict(far=4)), ("100個の箱", dict(n=100)), ("1,000個の箱", dict(n=1000))]
rows = []
for nm, kw in SETS:
    one = of_table(split_table(1, 0, **kw)); t = [of_table(split_table(p, .1, **kw)) for p in PEOPLE]
    rows.append([nm, *[even_cut(p, **kw) for p in PEOPLE], *[even_cut(p, "mean_off", **kw) for p in PEOPLE], one["exact_pct"], *[a["exact_pct"] for a in t], one["mean_off"], *[a["mean_off"] for a in t]])
head = ["rule", *[f"even_exact_{p}" for p in PEOPLE], *[f"even_off_{p}" for p in PEOPLE], *[f"exact_at10_{p}" for p in (1, 2, 4, 8)], *[f"off_at10_{p}" for p in (1, 2, 4, 8)]]
write_csv(RES / "even_cut_table.csv", head, rows); OUT["even_cut"] = {r[0]: dict(zip(head[1:], r[1:])) for r in rows}
OUT["rule_counted_at10"] = {nm: [look(split_error(rng_of(), p, .1, runs=100_000, **kw))["exact_pct"] for p in (1, 2, 4, 8)] for nm, kw in SETS}

# 境目に印を置き、取り違えが1個だけになるとき
OUT["mark"] = {}
for c in (.1, .3):
    for p in PEOPLE:
        v = look(split_error(rng_of(), p, c, far=1)); OUT["mark"][f"{round(c * 100)}%・{p}人"] = {**v, "table": of_table(split_table(p, c, far=1))}
# 人数を2〜12人に（1割、表）
OUT["by_people_at10"] = {p: of_table(split_table(p, .1))["exact_pct"] for p in range(1, 13)}
OUT["by_people_even_cut"] = {p: even_cut(p) for p in range(2, 13)}

# 図1：取り違えの割合ごと
fig, axs = plt.subplots(1, 3, figsize=(10.6, 4.4), sharey=True); xs = np.linspace(0, .5, 26); rec = []
for ax, p in zip(axs, PEOPLE):
    ys = [of_table(split_table(p, c))["exact_pct"] for c in xs]; rec.append(ys); q = OUT["even_cut"][RULES[1][0]][f"even_exact_{p}"]; b = OUT["one_person"]["table"]["exact_pct"]
    ax.axhline(b, color=BLUE, lw=2, label="1人で数える"); ax.plot(xs * 100, ys, ":", color=INK, lw=1.3, label="分けて数える（表）")
    ax.plot([c * 100 for c in CUTS], [OUT["by_cut"][f"{c * 100:g}%・{p}人"]["exact_pct"] for c in CUTS], "o", color=ORANGE, label="分けて数える（数えた値）")
    ax.plot(q, b, "s", ms=9, mfc="none", mec=INK); ax.text(q + 1, b + 2, f"{r1(q)}%で並ぶ", fontsize=10); ax.set_title(f"{p}人", fontsize=12); ax.set_ylim(0, 62); ax.set_xlabel("境目1つごとの取り違え（%）")
axs[0].set_ylabel("ぴったり合う回（%）"); axs[0].legend(frameon=False, loc="lower left", fontsize=9.5)
fig.suptitle("人数が多いほど、少ない取り違えで1人と並ぶ（300個の箱）", fontsize=13); fig.tight_layout(); save(fig, "a4179_by_cut.png", SOURCE)
write_csv(DATA / "by_cut_table.csv", ["cut_slip_pct", "people2_pct", "people4_pct", "people8_pct"], [[c * 100, *[r[i] for r in rec]] for i, c in enumerate(xs)])

# 図2：並ぶ取り違えは置き方で動く
fig, axs = plt.subplots(1, 3, figsize=(11, 5), sharey=True); y = np.arange(len(SETS))[::-1]
for ax, p in zip(axs, PEOPLE):
    for j, (nm, _) in zip(y, SETS):
        q = OUT["even_cut"][nm][f"even_exact_{p}"]; c = ORANGE if nm == RULES[1][0] else GRAY
        ax.barh(j, q or 0, color=c, height=.66); ax.text((q or 0) + .8, j, "0.0（取り違えがあれば減る）" if q is None else r1(q), va="center", fontsize=9.5)
    ax.set_xlim(0, 56); ax.set_title(f"{p}人", fontsize=12); ax.set_xlabel("1人と並ぶ取り違え（%）")
axs[0].set_yticks(y, [nm for nm, _ in SETS], fontsize=9.5); fig.suptitle("1人と並ぶ取り違えの割合は、置き方で大きく動く", fontsize=13); fig.tight_layout(); save(fig, "a4179_even_cut.png", SOURCE)

# 図3：箱の大きさ（1割の取り違え）
fig, axs = plt.subplots(1, 3, figsize=(10.4, 4.2))
for ax, nm, t in zip(axs, ("100個の箱", RULES[1][0], "1,000個の箱"), ("100個の箱", "300個の箱（主な場）", "1,000個の箱")):
    v = [OUT["even_cut"][nm][f"exact_at10_{p}"] for p in (1, 2, 4, 8)]; ax.bar(range(4), v, color=[BLUE] + [ORANGE] * 3, width=.62); ax.set_ylim(0, max(v) * 1.18)
    for i, a in enumerate(v): ax.text(i, a + max(v) * .02, r1(a), ha="center", fontsize=10)
    ax.set_xticks(range(4), ["1人", "2人", "4人", "8人"]); ax.set_title(t, fontsize=12)
axs[0].set_ylabel("ぴったり合う回（%、表の値）"); fig.suptitle("取り違えが1割のとき、分けた損得は箱の大きさで入れかわる（縦の目盛りは箱ごと）", fontsize=12.5); fig.tight_layout(); save(fig, "a4179_by_items.png", SOURCE)

(RES / "a4179_main.json").write_text(json.dumps(nice(OUT), ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
