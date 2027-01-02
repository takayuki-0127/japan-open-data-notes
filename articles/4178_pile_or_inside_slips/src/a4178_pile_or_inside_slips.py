"""記事4178：1,000個の箱を山に分けて数えたとき、5個以上外れた回を、山の数を数え違えた回と、
山の中のまちがいだけの回に分け、どの大きさの山で多い方が入れかわるかを数える"""
import csv, json
from common import *

NO, BOX, LINE = 4178, 1000, 5
SOURCE = "出典：作成者が置いた架空のデータ（記事4178）。見落としも二重も、置いた割合は300個の平均で0.3%"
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


def sizes_of(n):
    return [s for s in range(2, n // 2 + 1) if n % s == 0]


def middle(u):
    """1回の外れの割合の並びから、3回の真ん中の割合を出す（2回同じならその数、違えば3回目、と同じ）"""
    c = np.cumsum(u); return np.diff(3 * c ** 2 - 2 * c ** 3, prepend=0.)


def split_table(n=BOX, size=10, pile_rate=None, miss_x=1., double_x=1., line=LINE, piles_twice=False, inside_twice=False, **kw):
    """乱数を使わない表。line個以上外れる割合を「山の数が違った」「山の数は合い、山の中だけ」に分ける（%）"""
    r = rate(size, **kw); k = n // size
    if inside_twice:
        one = middle(error_table(r * miss_x, r * double_x, 30)); t = np.zeros(121); t[60] = 1.
        for _ in range(k): t = np.convolve(t, one)[30:-30]
    else:
        q = np.tile(r, k); t = error_table(q * miss_x, q * double_x)
    p = rate(k, **kw) if pile_rate is None else np.full(k, pile_rate)
    u = error_table(p * miss_x, p * double_x, 30)
    if piles_twice: u = middle(u)
    only = u[30] * t[np.abs(np.arange(121) - 60) >= line].sum()
    wide = np.zeros(60 * size + 1); wide[::size] = u; f = np.convolve(t, wide); a = np.abs(np.arange(len(f)) - len(f) // 2)
    total = f[a >= line].sum()
    return {"off_pct": total * 100, "pile_slip_pct": (total - only) * 100, "inside_only_pct": only * 100,
            "pile_share_pct": (total - only) / total * 100, "exact_pct": f[a == 0].sum() * 100}


def turn(n=BOX, **kw):
    """山の中だけの回の方が多くなる、いちばん小さい山（割り切れる大きさの中）。なければ None"""
    return next((s for s in sizes_of(n) if split_table(n, s, **kw)["pile_share_pct"] < 50), None)


def split_count(rng, n=BOX, size=10, runs=RUNS):
    """くり返しで数える。共通の場の pile_error と同じ順に乱数を引く"""
    r = np.tile(rate(size), n // size); m, d = slips(rng, runs, r, r); p = rate(n // size); a, b = slips(rng, runs, p, p)
    inside, pile = d - m, b - a; bad = np.abs(inside + size * pile) >= LINE; by_pile = bad & (pile != 0)
    share = by_pile.sum() / bad.sum()
    return {"off_pct": bad.mean() * 100, "off_range": half_width(bad) * 100, "pile_slip_pct": by_pile.mean() * 100,
            "inside_only_pct": (bad & (pile == 0)).mean() * 100, "pile_share_pct": share * 100,
            "share_range": 196 * np.sqrt(share * (1 - share) / bad.sum())}, inside + size * pile


check = rounded(field_check())
OUT["field_check"] = {"expected": FIELD_EXPECTED, "got": check, "all_equal": check == FIELD_EXPECTED}
assert OUT["field_check"]["all_equal"]

# 主な値
MAIN = (5, 10, 20, 50, 100, 125, 200, 500); rows = []
for s in MAIN:
    v, e = split_count(rng_of(), size=s); t = split_table(size=s)
    if s == 10: assert (e == pile_error(rng_of(), n=BOX, size=10)).all()
    rows.append([s, BOX // s, v["off_pct"], v["off_range"], t["off_pct"], v["pile_slip_pct"], t["pile_slip_pct"], v["inside_only_pct"], t["inside_only_pct"],
                 v["pile_share_pct"], v["share_range"], t["pile_share_pct"]])
head = ["pile_size", "piles", "off5_pct", "off5_range", "off5_table", "pile_slip_pct", "pile_slip_table", "inside_only_pct", "inside_only_table", "pile_share_pct", "pile_share_range", "pile_share_table"]
write_csv(RES / "by_size.csv", head, rows); OUT["by_size"] = {r[0]: dict(zip(head[1:], r[1:])) for r in rows}
again = {s: [split_count(rng_of(k), size=s)[0] for k in range(1, 6)] for s in (10, 100, 125, 500)}
OUT["remake_range"] = {s: {h: [min(a[h] for a in v), max(a[h] for a in v)] for h in ("off_pct", "pile_share_pct")} for s, v in again.items()}

# 割り切れる大きさを全部（表）。数え直す所を変えた値も並べる
rows = []
for s in sizes_of(BOX):
    t = split_table(size=s)
    rows.append([s, t["off_pct"], t["pile_slip_pct"], t["inside_only_pct"], t["pile_share_pct"], split_table(size=s, piles_twice=True)["off_pct"],
                 split_table(size=s, inside_twice=True)["off_pct"], split_table(size=s, piles_twice=True, inside_twice=True)["off_pct"], t["exact_pct"]])
head = ["pile_size", "off5_pct", "pile_slip_pct", "inside_only_pct", "pile_share_pct", "off5_recount_piles", "off5_recount_inside", "off5_recount_both", "exact_pct"]
write_csv(RES / "all_sizes_table.csv", head, rows); ALL = {r[0]: dict(zip(head[1:], r[1:])) for r in rows}; OUT["all_sizes"] = ALL

# 数え直す所を変えた値を、くり返しでも数える
rng = rng_of(6); OUT["recount_counted"] = {}
for s in (10, 100, 500):
    runs, k = 50_000, BOX // s; r = rate(s); p = rate(k); inside = [np.zeros(runs, int), np.zeros(runs, int)]; third_in = 0
    for _ in range(k):
        c = [np.subtract(*slips(rng, runs, r, r)[::-1]) for _ in range(3)]; inside[0] += c[0]; inside[1] += np.sort(c, 0)[1]; third_in += (c[0] != c[1]).mean()
    c = [np.subtract(*slips(rng, runs, p, p)[::-1]) for _ in range(3)]; pile = [c[0], np.sort(c, 0)[1]]
    bad = lambda a, b: float((np.abs(inside[a] + s * pile[b]) >= LINE).mean() * 100)
    OUT["recount_counted"][s] = {"once": bad(0, 0), "piles_twice": bad(0, 1), "inside_twice": bad(1, 0), "third_count_of_piles_pct": float((c[0] != c[1]).mean() * 100),
                                 "things_counted_once": BOX + k, "things_counted_piles_twice": BOX + k * (2 + (c[0] != c[1]).mean()), "things_counted_inside_twice": BOX * 2 + k + s * third_in}

# 置き方を変える（表）
SETS = [("割合を3分の1に（平均0.1%）", dict(first=.001 / 3, last=.005 / 3)), ("主な場（0.1→0.5%、平均0.3%）", {}), ("割合を3分の5倍に（平均0.5%）", dict(first=.005 / 3, last=.025 / 3)),
        ("いつも0.3%", dict(first=.003, last=.003)), ("0.05→0.55%", dict(first=.0005, last=.0055)), ("見落とし0.5%・二重0.1%", dict(miss_x=5 / 3, double_x=1 / 3)),
        ("山の数のまちがいだけ1%ずつ", dict(pile_rate=.01)), ("外れの線を3個以上に", dict(line=3)), ("外れの線を8個以上に", dict(line=8)), ("外れの線を10個以上に", dict(line=10))]
SHOW = (10, 50, 100, 125, 200, 500); rows = []
for nm, kw in SETS:
    v = {s: split_table(size=s, **kw) for s in SHOW}; rows.append([nm, turn(**kw) or ""] + [v[s]["pile_share_pct"] for s in SHOW] + [v[s]["off_pct"] for s in SHOW])
write_csv(RES / "by_rule_table.csv", ["rule", "turn_size"] + [f"share_{s}" for s in SHOW] + [f"off_{s}" for s in SHOW], rows); OUT["by_rule"] = {r[0]: r[1:] for r in rows}
rows = []
for n in (300, 600, 1000, 2000):
    for s in sizes_of(n):
        t = split_table(n, s); rows.append([n, s, t["off_pct"], t["pile_share_pct"], t["exact_pct"]])
write_csv(RES / "by_items_table.csv", ["items", "pile_size", "off5_pct", "pile_share_pct", "exact_pct"], rows)
OUT["turn_by_items"] = {n: turn(n) or "なし" for n in (300, 600, 1000, 2000)}
OUT["best_exact"] = {n: max((r for r in rows if r[0] == n), key=lambda r: r[4])[1::3] for n in (300, 600, 1000, 2000)}

# 図1：5個以上外れる回の中身
fig, axs = plt.subplots(2, 1, figsize=(8.4, 7.2)); x = np.arange(len(MAIN)); V = [OUT["by_size"][s] for s in MAIN]
a, b = np.array([v["pile_slip_pct"] for v in V]), np.array([v["inside_only_pct"] for v in V])
axs[0].bar(x, a, color=ORANGE, width=.62, label="山の数を数え違えた回"); axs[0].bar(x, b, bottom=a, color=GRAY, width=.62, label="山の中のまちがいだけの回")
for i, t in zip(x, a + b): axs[0].text(i, t + .7, r1(t), ha="center", fontsize=10)
axs[0].set_ylabel("5個以上外れる回（%）"); axs[0].set_ylim(0, 44); axs[0].legend(frameon=False, fontsize=10.5)
s = np.array([v["pile_share_pct"] for v in V]); axs[1].bar(x, s, color=ORANGE, width=.62); axs[1].bar(x, 100 - s, bottom=s, color=GRAY, width=.62); axs[1].axhline(50, color=INK, ls=":", lw=1.2)
for i, t in zip(x, s): axs[1].text(i, t + 2 if t < 42 or 50 < t < 90 else t - 8, r1(t), ha="center", fontsize=10)
axs[1].set_ylabel("うち、それぞれの割合（%）"); axs[1].set_ylim(0, 104)
for ax in axs: ax.set_xticks(x, [f"{s}個\n（{BOX // s}山）" for s in MAIN])
axs[1].set_xlabel("1つの山の大きさ（1,000個の箱）")
fig.suptitle("山を大きくすると、大きな外れの中身が入れかわる", fontsize=13); fig.tight_layout(); save(fig, "a4178_what_is_inside.png", SOURCE)

# 図2：数え直す所
fig, ax = plt.subplots(figsize=(8.4, 4.6)); S3 = (10, 50, 100, 200, 500); w = .26
for j, (key, c, nm) in enumerate((("off5_pct", BLUE, "どこも1回だけ"), ("off5_recount_piles", ORANGE, "山の数だけ数え直す"), ("off5_recount_inside", GREEN, "山の中だけ数え直す"))):
    v = [ALL[s][key] for s in S3]; ax.bar(np.arange(5) + (j - 1) * w, v, w * .94, color=c, label=nm)
    for i, t in enumerate(v): ax.text(i + (j - 1) * w, t + .4, r1(t), ha="center", fontsize=9)
ax.set_xticks(range(5), [f"{s}個" for s in S3]); ax.set_xlabel("1つの山の大きさ（1,000個の箱、表の値）"); ax.set_ylabel("5個以上外れる回（%）"); ax.set_ylim(0, 30); ax.legend(frameon=False, fontsize=10.5)
ax.set_title("小さい山は山の数、大きい山は山の中の数え直しが効く", fontsize=13); fig.tight_layout(); save(fig, "a4178_where_to_recount.png", SOURCE)

# 図3：箱の大きさごとの割合
fig, axs = plt.subplots(2, 2, figsize=(8.4, 6.4), sharey=True)
for ax, n in zip(axs.flat, (300, 600, 1000, 2000)):
    d = [(r[1], r[3]) for r in rows if r[0] == n]; ax.plot(*zip(*d), "o-", ms=4, color=ORANGE if n == BOX else GRAY); ax.axhline(50, color=INK, ls=":", lw=1.2); ax.set_xscale("log")
    t = [v for v in (2, 5, 10, 20, 50, 100, 200, 500, 1000) if v <= n // 2]; ax.set_xticks(t, t); ax.minorticks_off(); ax.set_ylim(0, 104); k = OUT["turn_by_items"][n]
    ax.set_title(f"{n:,}個の箱（" + ("入れかわらない" if k == "なし" else f"{k}個の山で入れかわる") + "）", fontsize=11)
for ax in axs[1]: ax.set_xlabel("1つの山の大きさ（個）")
for ax in axs[:, 0]: ax.set_ylabel("山の数の数え違いの割合（%）")
fig.suptitle("5個以上外れた回のうち、山の数を数え違えた回（表の値）", fontsize=13); fig.tight_layout(); save(fig, "a4178_by_items.png", SOURCE)
write_csv(DATA / "fig_by_size.csv", ["pile_size", "pile_slip_pct", "inside_only_pct", "pile_share_pct"], [[s, v["pile_slip_pct"], v["inside_only_pct"], v["pile_share_pct"]] for s, v in zip(MAIN, V)])

(RES / "a4178_main.json").write_text(json.dumps(nice(OUT), ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
