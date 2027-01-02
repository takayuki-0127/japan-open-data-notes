"""記事4177：300個を10個ずつの山にしてから山を数えると、1個ずつ数えるより、
ぴったり合う回と外れの平均がどう動くか。山の数だけを2回数える決まりも比べる"""
import csv, json
from common import *

NO = 4177
SOURCE = "出典：作成者が置いた架空のデータ（記事4177）。見落としも二重も、置いた割合は300個の平均で0.3%"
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


def pile_table(n=ITEMS, size=10, pile_rate=None, again=False, **kw):
    """乱数を使わない表。山の中の外れと、山の数の外れ（1つで size 個）を重ねる。again は山の数を3つの真ん中にする"""
    q = np.tile(rate(size, **kw), n // size); t = error_table(q, q)
    p = rate(n // size, **kw) if pile_rate is None else np.full(n // size, pile_rate)
    u = error_table(p, p, 30)
    if again: c = np.cumsum(u); u = np.diff(3 * c ** 2 - 2 * c ** 3, prepend=0.)
    wide = np.zeros(60 * size + 1); wide[::size] = u
    return np.convolve(t, wide)


def one_table(n=ITEMS, **kw):
    r = rate(n, **kw); return error_table(r, r)


def recount_piles(rng, runs=RUNS):
    """山の数だけを2回数え、違えば3回目を数えて真ん中の数を使う。（外れ、3回目を数えた回か、1回だけ数えた外れ）"""
    r = np.tile(rate(10), 30); m, d = slips(rng, runs, r, r); inside = d - m; p = rate(30)
    c = []
    for _ in range(3): a, b = slips(rng, runs, p, p); c.append(b - a)
    return inside + 10 * np.sort(c, 0)[1], c[0] != c[1], inside + 10 * c[0]


# 主な値
one, pile = count_error(rng_of()), pile_error(rng_of())
A, B = look(one), look(pile)
OUT["main"] = {"1個ずつ": {**A, "table": of_table(one_table())}, "10個の山": {**B, "table": of_table(pile_table())},
               "exact_gain_points": B["exact_pct"] - A["exact_pct"], "exact_gain_range": 1.96 * 100 * np.sqrt((one == 0).var() / RUNS + (pile == 0).var() / RUNS),
               "mean_off_ratio": B["mean_off"] / A["mean_off"], "off5_ratio": B["off5_pct"] / A["off5_pct"],
               "table_gain_points": of_table(pile_table())["exact_pct"] - of_table(one_table())["exact_pct"],
               "table_off_ratio": of_table(pile_table())["mean_off"] / of_table(one_table())["mean_off"],
               "table_off5_ratio": of_table(pile_table())["off5_pct"] / of_table(one_table())["off5_pct"]}
rows = []
for k in range(1, 6):
    g = rng_of(k); a, b = look(count_error(g)), look(pile_error(g))
    rows.append([k, a["exact_pct"], b["exact_pct"], b["exact_pct"] - a["exact_pct"], a["mean_off"], b["mean_off"], b["mean_off"] / a["mean_off"], a["off5_pct"], b["off5_pct"]])
head = ["remake", "one_exact_pct", "pile_exact_pct", "gain_points", "one_mean_off", "pile_mean_off", "off_ratio", "one_off5_pct", "pile_off5_pct"]
write_csv(RES / "remakes.csv", head, rows)
OUT["remake_range"] = {h: [min(c), max(c)] for h, c in zip(head[1:], list(zip(*rows))[1:])}

# 外れの大きさの内わけ
OUT["off_size_pct"] = {nm: {"0個": (np.abs(e) == 0).mean() * 100, "1〜4個": ((np.abs(e) >= 1) & (np.abs(e) <= 4)).mean() * 100,
                            "5〜14個": ((np.abs(e) >= 5) & (np.abs(e) <= 14)).mean() * 100, "15個以上": (np.abs(e) >= 15).mean() * 100} for nm, e in (("1個ずつ", one), ("10個の山", pile))}
bits = np.arange(-15, 16)
write_csv(DATA / "off_hist.csv", ["counted_minus_true", "one_pct", "pile_pct"], [[int(b), (one == b).mean() * 100, (pile == b).mean() * 100] for b in bits])

# 割合と増え方を変える
rows = []
for nm, kw in RULES:
    a, b, ta, tb = look(count_error(rng_of(), **kw)), look(pile_error(rng_of(), **kw)), of_table(one_table(**kw)), of_table(pile_table(**kw))
    rows.append([nm, a["exact_pct"], b["exact_pct"], ta["exact_pct"], tb["exact_pct"], a["mean_off"], b["mean_off"], ta["mean_off"], tb["mean_off"], a["off5_pct"], b["off5_pct"]])
for n in (100, 1000):
    a, b, ta, tb = look(count_error(rng_of(), n=n)), look(pile_error(rng_of(), n=n)), of_table(one_table(n)), of_table(pile_table(n))
    rows.append([f"{n}個の箱", a["exact_pct"], b["exact_pct"], ta["exact_pct"], tb["exact_pct"], a["mean_off"], b["mean_off"], ta["mean_off"], tb["mean_off"], a["off5_pct"], b["off5_pct"]])
write_csv(RES / "by_rule.csv", ["rule", "one_exact_pct", "pile_exact_pct", "one_exact_table", "pile_exact_table", "one_mean_off", "pile_mean_off", "one_off_table", "pile_off_table", "one_off5_pct", "pile_off5_pct"], rows)
OUT["by_rule"] = {r[0]: r[1:] for r in rows}

# 山の数のまちがいだけを変える
rows = []
for p in (0, .0005, .001, .003, .005, .01, .02):
    v, t = look(pile_error(rng_of(), pile_rate=p)), of_table(pile_table(pile_rate=p))
    rows.append([p * 100, v["exact_pct"], t["exact_pct"], v["mean_off"], t["mean_off"], v["off5_pct"]])
write_csv(RES / "by_pile_rate.csv", ["pile_slip_pct", "exact_pct", "exact_table", "mean_off", "off_table", "off5_pct"], rows)
T1 = of_table(one_table())
OUT["turns"] = {  # 1個ずつと並ぶ所（表から）
    "pile_slip_pct_same_exact": 100 * halfway(lambda p: of_table(pile_table(pile_rate=p))["exact_pct"] - T1["exact_pct"], 0, .05),
    "pile_slip_pct_same_off": 100 * halfway(lambda p: T1["mean_off"] - of_table(pile_table(pile_rate=p))["mean_off"], 0, .05)}
def both(f, key):
    kw = dict(first=f, last=.006 - f); return of_table(pile_table(**kw))[key] - of_table(one_table(**kw))[key]
OUT["turns"]["first_pct_same_exact"] = 100 * halfway(lambda f: both(f, "exact_pct"), .0005, .003)
OUT["turns"]["first_pct_same_off"] = 100 * halfway(lambda f: -both(f, "mean_off"), .0002, .003)

# 山の数だけを2回数える
e, third, single = recount_piles(rng_of())
assert (single == pile).all()
OUT["piles_twice"] = {**look(e), "table": of_table(pile_table(again=True)), "third_count_pct": third.mean() * 100,
                      "things_looked_at": 300 + 30 * (2 + third.mean())}
rr = [look(recount_piles(rng_of(k))[0]) for k in range(1, 6)]
OUT["piles_twice"]["remake_range"] = {h: [min(r[h] for r in rr), max(r[h] for r in rr)] for h in ("exact_pct", "mean_off", "off5_pct")}

# 図1：外れの分かれ方
fig, axs = plt.subplots(2, 1, figsize=(8.4, 5.8), sharex=True, sharey=True)
for ax, e, c, nm, s in ((axs[0], one, BLUE, "1個ずつ", A), (axs[1], pile, ORANGE, "10個の山", B)):
    v = [(e == b).mean() * 100 for b in bits]; ax.bar(bits, v, color=c, width=.8)
    ax.text(.6, v[15] - 1, f"ぴったり {r1(v[15])}%", fontsize=10.5, va="top"); ax.set_ylabel("回の割合（%）")
    ax.set_title(f"{nm}：5個以上外れる回は {r1(s['off5_pct'])}%", fontsize=12, loc="left")
for x0 in (-10, 10): axs[1].annotate("山1つ分", (x0, 3), (x0, 17), ha="center", fontsize=10, arrowprops=dict(arrowstyle="->", color=INK))
axs[1].set_xlabel("数えた数 − 本当の数（個）"); axs[1].set_xticks(range(-15, 16, 5)); fig.suptitle("山にすると、ぴったりが増え、10個前後の外れも出る（300個の箱）", fontsize=13); fig.tight_layout()
save(fig, "a4177_off_hist.png", SOURCE)

# 図2：置き方で入れかわる
fig, axs = plt.subplots(1, 2, figsize=(10, 4.8), sharey=True); lab = ["平均0.1%\n（3分の1）", "平均0.3%（主な場）\n0.1→0.5%", "平均0.5%\n（3分の5倍）", "平均0.3%\nいつも同じ", "平均0.3%\n0.2→0.4%", "平均0.3%\n0.05→0.55%"]
y = np.arange(6)[::-1]; rs = list(OUT["by_rule"].values())[:6]
for ax, i, t, nd in ((axs[0], 0, "ぴったり合う回（%）", 1), (axs[1], 4, "外れの平均（個）", 2)):
    for c, j, dy, nm in ((BLUE, i, .19, "1個ずつ"), (ORANGE, i + 1, -.19, "10個の山")):
        v = [r[j] for r in rs]; ax.barh(y + dy, v, .36, color=c, label=nm)
        for a, b in zip(v, y + dy): ax.text(a + max(v) * .015, b, r1(a, nd), va="center", fontsize=9)
    ax.set_title(t, fontsize=12); ax.set_xlim(0, 94 if i == 0 else 2.9)
axs[0].set_yticks(y, lab, fontsize=9.5); axs[1].legend(frameon=False, loc="upper right")
fig.suptitle("いつも同じ割合なら、山にした方がぴったりは減る", fontsize=13); fig.tight_layout(); save(fig, "a4177_by_rule.png", SOURCE)

# 図3：山の数のまちがい
fig, axs = plt.subplots(1, 2, figsize=(10, 4.2)); ps = np.linspace(0, .02, 41); tt = [of_table(pile_table(pile_rate=p)) for p in ps]
for ax, k, i, t in ((axs[0], "exact_pct", 1, "ぴったり合う回（%）"), (axs[1], "mean_off", 3, "外れの平均（個）")):
    ax.plot(ps * 100, [v[k] for v in tt], color=INK, ls=":", lw=1.3, label="山にする（表）"); ax.plot([r[0] for r in rows], [r[i] for r in rows], "o", color=ORANGE, label="山にする（数えた値）")
    ax.axhline(A[k], color=BLUE, lw=2, label="1個ずつ"); ax.set_title(t, fontsize=12); ax.set_ylim(0); ax.set_xlabel("山1つごとの見落とし・二重の割合（それぞれ %）")
axs[0].legend(frameon=False, loc="lower left", fontsize=9.5); fig.suptitle("山の数を数えるときのまちがいが増えると、どちらも悪くなる", fontsize=13); fig.tight_layout()
save(fig, "a4177_pile_slips.png", SOURCE)

(RES / "a4177_main.json").write_text(json.dumps(nice(OUT), ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
