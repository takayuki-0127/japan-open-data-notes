"""記事4184：300個入りと書かれた30箱。300と違った箱だけ3回まで数え直すと、ぴったり合う箱と、30箱の合計の外れはどうなるか"""
import csv, json
from common import *

NO = 4184
SOURCE = "出典：作成者が置いた架空のデータ（記事4184）。見落としも二重も300個の平均で0.3%"
OUT = {}


def rng_of(k=0):
    """k=0 は主な値、1〜5 は作り直し"""
    return np.random.default_rng([NO, 1] if k == 0 else [NO * 100 + k, 1])


def nice(x, nd=4):
    if isinstance(x, dict): return {str(k): nice(v, nd) for k, v in x.items()}
    if isinstance(x, (list, tuple, np.ndarray)): return [nice(v, nd) for v in x]
    if isinstance(x, (bool, np.bool_)): return bool(x)
    if isinstance(x, (int, np.integer)): return int(x)
    if isinstance(x, (float, np.floating)): return round_half_up(x, nd)
    return x


def write_csv(path, rows):
    """辞書の並びを書く。書いたあと読み直して、全行の列の数が同じか確かめる"""
    head = list(rows[0])
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f, lineterminator="\n"); w.writerow(head); w.writerows([[nice(r[k]) for k in head] for r in rows])
    with open(path, encoding="utf-8") as f:
        assert len(set(head)) == len(head) and all(len(r) == len(head) for r in csv.reader(f))


def r1(x, nd=1):
    return f"{round_half_up(x, nd):.{nd}f}"


def remake_range(f, n=5):
    """作り直し n 通りの、値ごとの最小と最大"""
    v = [f(rng_of(k)) for k in range(1, n + 1)]
    return {k: {"low": min(x[k] for x in v), "high": max(x[k] for x in v)} for k in v[0]}


check = rounded(field_check())
OUT["field_check"] = {"expected": FIELD_EXPECTED, "got": check, "all_equal": check == FIELD_EXPECTED}
assert OUT["field_check"]["all_equal"]

BOOK, BOXES, LACK, FAR, TRIES, TIMES = 300, 30, .3, 3, 3, 20000     # 帳面の数、箱の数、少ない箱の割合、少ない数の最大、数える回数の上限、くり返し
ONE, UPTO, KEEP, TWICE = "1回ずつ", "300と違えば3回まで", "帳面の300のまま", "同じ数が2回続くまで"


def make_boxes(rng, boxes, lack=LACK, far=FAR, more=0.):
    """箱の本当の数。lack の割合で1〜far個（同じ割合）少なく、more の割合で多い"""
    u = rng.random(boxes)
    return BOOK - np.where(u < lack, rng.integers(1, far + 1, boxes), 0) + np.where(u > 1 - more, rng.integers(1, far + 1, boxes), 0)


def count(rng, true, **kw):
    """箱ごとに1回数えた数"""
    out = np.empty(len(true), int)
    for x in np.unique(true): z = np.flatnonzero(true == x); out[z] = x + count_error(rng, len(z), int(x), **kw)
    return out


def shipment(rng, times=TIMES, boxes=BOXES, tries=TRIES, lack=LACK, far=FAR, more=0., **kw):
    """本当の数と、1回ずつ・数え直しで書いた数"""
    true = make_boxes(rng, times * boxes, lack, far, more); once = count(rng, true, **kw); w = once.copy()
    for _ in range(tries - 1): z = np.flatnonzero(w != BOOK); w[z] = count(rng, true[z], **kw)
    return true, {ONE: once, UPTO: w}


def until_same(rng, true, cap=60, **kw):
    """帳面を見ずに、同じ数が2回続くまで数える。書いた数と数えた回数"""
    last = count(rng, true, **kw); fin = last.copy(); t = np.ones(len(true), int); live = np.arange(len(true))
    while len(live) and t.max() < cap:
        x = count(rng, true[live], **kw); t[live] += 1; same = x == last[live]; fin[live] = x; last[live] = x; live = live[~same]
    return fin, t


def look(true, w, boxes=BOXES):
    e = w - true; s = e.reshape(-1, boxes).sum(1)
    return {"right_boxes_pct": (e == 0).mean() * 100, "right_range": half_width(e == 0) * 100, "box_off": np.abs(e).mean(), "total_off": np.abs(s).mean(), "total_off_range": half_width(np.abs(s)),
            "total_lean": s.mean(), "total_spread": s.std(ddof=1), "total_over_box": np.abs(s).mean() / np.abs(e).mean()}


def table(boxes=BOXES, tries=TRIES, lack=LACK, far=FAR, more=0., miss_x=1., double_x=1., half=40):
    """乱数を使わない表。1箱の外れの割合を本当の数ごとに出して混ぜ、箱の数だけ重ねて合計の外れを出す"""
    share = {BOOK: 1 - lack - more}
    for d in range(1, far + 1): share[BOOK - d] = lack / far; share[BOOK + d] = more / far
    x = np.arange(-half, half + 1); mix = {ONE: np.zeros(len(x)), UPTO: np.zeros(len(x))}
    for true, p0 in share.items():
        if p0 <= 0: continue
        r = rate(true); p = error_table(r * miss_x, r * double_x, half); k = half + BOOK - true; q = 1 - p[k]
        up = p * q ** (tries - 1); up[k] = 1 - q ** tries; mix[ONE] += p0 * p; mix[UPTO] += p0 * up
    out = {}
    for n, p in mix.items():
        s = np.array([1.])
        for _ in range(boxes): s = np.convolve(s, p)
        y = np.arange(len(s)) - len(s) // 2; out[n] = {"right_boxes_pct": p[half] * 100, "box_off": (np.abs(x) * p).sum(), "total_off": (np.abs(y) * s).sum(), "total_lean": (y * s).sum(), "total_spread": np.sqrt((y * y * s).sum() - (y * s).sum() ** 2)}
    return out


true, main = shipment(rng_of()); OUT["main"] = {k: look(true, w) for k, w in main.items()}
OUT["main"][KEEP] = look(true, np.full(len(true), BOOK)); g = rng_of(6); fin, t = until_same(g, true); OUT["main"][TWICE] = {**look(true, fin), "counts_mean": t.mean()}
OUT["table"] = table()
# 数え直した合計の外れの内わけ：本当に300個の箱と、少ない箱で、書いた数がどちらへ寄るか（1つの山30箱あたり）
OUT["lean_from"] = {nm: {k: float(((w - true) * z).sum() / TIMES) for k, w in main.items()} for nm, z in (("本当に300個の箱", true == BOOK), ("少ない箱", true < BOOK))}
s1, s2 = [np.abs((main[k] - true).reshape(-1, BOXES).sum(1)) for k in (ONE, UPTO)]
OUT["same_shipment_pct"] = {"数え直した方が合計の外れが大きい": (s2 > s1).mean() * 100, "同じ": (s2 == s1).mean() * 100, "小さい": (s2 < s1).mean() * 100}


def key(g):
    t, w = shipment(g); a, b = look(t, w[ONE]), look(t, w[UPTO])
    return {"1回ずつ 合う箱": a["right_boxes_pct"], "数え直し 合う箱": b["right_boxes_pct"], "1回ずつ 合計の外れ": a["total_off"], "数え直し 合計の外れ": b["total_off"], "1回ずつ 向き": a["total_lean"], "数え直し 向き": b["total_lean"]}


OUT["remakes"] = remake_range(key)


def row(nm, times=TIMES, **kw):
    t, w = shipment(rng_of(), times=times, **kw); n = kw.get("boxes", BOXES); a, b = look(t, w[ONE], n), look(t, w[UPTO], n); q = table(**kw)
    return {"setting": nm, "once_right_pct": a["right_boxes_pct"], "recount_right_pct": b["right_boxes_pct"], "once_total_off": a["total_off"], "once_total_off_range": a["total_off_range"], "recount_total_off": b["total_off"], "recount_total_off_range": b["total_off_range"],
            "recount_lean": b["total_lean"], "table_once_total_off": q[ONE]["total_off"], "table_recount_total_off": q[UPTO]["total_off"]}


rows = [row(nm, **{"times": 10000, **kw}) for nm, kw in (("主な場（2万回）", dict(times=TIMES)), ("平均0.1%", dict(miss_x=1/3, double_x=1/3)), ("平均0.5%", dict(miss_x=5/3, double_x=5/3)), ("見落とし0.4%・二重0.2%", dict(miss_x=4/3, double_x=2/3)), ("見落とし0.5%・二重0.1%", dict(miss_x=5/3, double_x=1/3)),
        ("10箱", dict(boxes=10)), ("100箱（5,000回）", dict(boxes=100, times=5000)), ("少ない箱と多い箱が1割5分ずつ", dict(lack=.15, more=.15)), ("少ない箱は1〜10個少ない", dict(far=10)))]
write_csv(RES / "by_setting.csv", rows); OUT["by_setting"] = rows
tries = [{"tries": n, **row(f"{n}回まで", tries=n)} for n in (1, 2, 3, 5, 10)]; write_csv(RES / "by_tries.csv", tries); OUT["by_tries"] = tries
lack = [{"lack_pct": int(round(s * 100)), **row(f"少ない箱{s * 10:g}割", lack=s)} for s in (0, .1, .2, .3, .4, .5)]; write_csv(RES / "by_lack.csv", lack); OUT["by_lack"] = lack
OUT["table_cross_lack_pct"] = next(s / 10 for s in range(0, 1000) if (lambda q: q[UPTO]["total_off"] > q[ONE]["total_off"])(table(lack=s / 1000)))
OUT["table_cross_boxes"] = next(n for n in range(30, 300) if (lambda q: q[UPTO]["total_off"] > q[ONE]["total_off"])(table(boxes=n)))

edges = np.arange(-24, 25); tot = {k: (w - true).reshape(-1, BOXES).sum(1) for k, w in main.items()}
dist = [{"total_error": int(v), "once_pct": (tot[ONE] == v).mean() * 100, "recount_pct": (tot[UPTO] == v).mean() * 100} for v in edges]; write_csv(DATA / "total_spread.csv", dist)
(RES / f"a{NO}_main.json").write_text(json.dumps(nice(OUT), ensure_ascii=False, indent=1) + "\n", encoding="utf-8")

# 図1
fig, axs = plt.subplots(1, 2, figsize=(10.5, 4.3)); names = [ONE, UPTO, KEEP]; lab = ["1回ずつ", "300と違えば\n3回まで", "帳面の300のまま\n（数えない）"]
for ax, k, ttl, nd, rg in ((axs[0], "right_boxes_pct", "ぴったり合う箱（%）", 1, "right_range"), (axs[1], "total_off", "30箱の合計の外れの平均（個）", 2, "total_off_range")):
    v = [OUT["main"][n][k] for n in names]; ax.bar(range(3), v, color=[BLUE, ORANGE, GRAY], width=.62, yerr=[OUT["main"][n][rg] for n in names], ecolor=INK, capsize=3)
    for i, x in enumerate(v): ax.text(i, x + max(v) * .03, r1(x, nd), ha="center")
    ax.set_xticks(range(3), lab); ax.set_ylim(0, max(v) * 1.15); ax.set_ylabel(ttl)
fig.suptitle("数え直すと合う箱は大きく増えるのに、30箱の合計の外れは1割あまりしか縮まない", fontsize=12.5); fig.tight_layout()
save(fig, f"a{NO}_boxes_and_total.png", SOURCE + "。2万回、線は95%の幅")
# 図2
fig, ax = plt.subplots(figsize=(9.5, 4.4))
ax.bar(edges - .2, [r["once_pct"] for r in dist], .4, color=BLUE, label=ONE); ax.bar(edges + .2, [r["recount_pct"] for r in dist], .4, color=ORANGE, label=UPTO)
ax.axvline(0, color=INK, lw=1); ax.axvline(OUT["main"][UPTO]["total_lean"], color=ORANGE, lw=1.6, ls="--"); ax.set_ylim(0, 9)
ax.text(OUT["main"][UPTO]["total_lean"] + .3, 8.5, f"数え直しの平均 +{r1(OUT['main'][UPTO]['total_lean'])}個", fontsize=10); ax.text(-.3, 8.5, "本当の合計", ha="right", fontsize=10)
ax.set_xlabel("書いた数の合計 − 本当の合計（個）"); ax.set_ylabel("回の割合（%）"); ax.legend(frameon=False, loc="center left"); ax.set_title("数え直すと、合計の散らばりは狭まるが、多い方へずれる", fontsize=12.5)
save(fig, f"a{NO}_total_spread.png", SOURCE + "。30箱の合計を2万回")
# 図3
fig, axs = plt.subplots(1, 3, figsize=(13, 4.2)); x = np.arange(len(tries)); xl = [f"{r['tries']}回" for r in tries]; ax = axs[0]
ax.plot(x, [r["recount_right_pct"] for r in tries], "o-", color=ORANGE); ax.set_ylim(0, 80); ax.set_ylabel("ぴったり合う箱（%）"); ax.set_title("合う箱は増え続ける", fontsize=12)
ax = axs[1]; ax.plot(x, [r["recount_total_off"] for r in tries], "o-", color=ORANGE); ax.set_ylim(0, 9); ax.set_ylabel("30箱の合計の外れの平均（個）"); ax.set_title("合計の外れは、縮んでから広がる", fontsize=12)
for i, r in enumerate(tries): axs[0].text(i, r["recount_right_pct"] + 2.5, r1(r["recount_right_pct"]), ha="center", fontsize=9.5); axs[1].text(i, r["recount_total_off"] + .3, r1(r["recount_total_off"]), ha="center", fontsize=9.5)
for ax in axs[:2]: ax.set_xticks(x, xl); ax.set_xlabel("数える回数の上限"); ax.margins(x=.1)
ax = axs[2]; x = [r["lack_pct"] for r in lack]; ax.plot(x, [r["once_total_off"] for r in lack], "o-", color=BLUE, label=ONE); ax.plot(x, [r["recount_total_off"] for r in lack], "o-", color=ORANGE, label=UPTO)
ax.set_ylim(0, 9); ax.set_xlabel("本当は少ない箱の割合（%）"); ax.set_ylabel("30箱の合計の外れの平均（個）"); ax.legend(frameon=False, loc="lower right"); ax.set_title("少ない箱が多いと、数え直しの方が悪い", fontsize=12)
fig.tight_layout(); save(fig, f"a{NO}_tries_and_lack.png", SOURCE + "。2万回ずつ")
print(json.dumps(nice(OUT), ensure_ascii=False, indent=0)[1200:])
