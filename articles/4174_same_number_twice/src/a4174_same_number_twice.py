"""記事4174：300個・1,000個を2回数えて同じ数になったとき、その数が正しい割合。
まちがいの半分が、数えるたびにくり返しやすい決まった物で起きる箱とも比べる"""
import csv, json
from common import *

NO = 4174
SOURCE = "出典：作成者が置いた架空のデータ（記事4174）。見落としも二重も、置いた割合は300個の平均で0.3%"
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


def box_counts(rng, runs, n, share=.5, prone=.5, k=2, scale=1., mx=1., dx=1.):
    """1回ごとに新しい箱を作り、k 回数えた外れを返す。まちがいの share は箱の中の決まった物で起き、
    その物は数えるたびに prone の割合でまちがえる。share=0 は、どの物も同じ箱"""
    r = rate(n) * scale; mean = r.mean()
    a = rng.binomial(n, min(1, share * mean * mx / prone), runs)   # 見落としやすい物の数
    b = rng.binomial(n, min(1, share * mean * dx / prone), runs)   # 二重にしやすい物の数
    o = []
    for _ in range(k):
        m, d = slips(rng, runs, r * (1 - share) * mx, r * (1 - share) * dx)
        o.append(d - m + rng.binomial(b, prone) - rng.binomial(a, prone))
    return o


def chance(n, p, top):
    """n 個のうち k 個が当たる割合（k=0〜top）"""
    q = np.zeros(top + 1); q[0] = (1 - p) ** n
    for k in range(1, top + 1): q[k] = q[k - 1] * (n - k + 1) / k * p / (1 - p) if p < 1 else 0
    return q


def exact(n, share=0., prone=.5, mx=1., dx=1., scale=1.):
    """乱数を使わない表。決まった物の数ごとに、2回の外れの割合を掛けて足す。（同じ数%、そのとき正しい%）"""
    r = rate(n) * scale; mean = r.mean(); t = error_table(r * (1 - share) * mx, r * (1 - share) * dx)
    if share == 0: return (t ** 2).sum() * 100, t[60] ** 2 / (t ** 2).sum() * 100
    top = 24; same = right = 0.
    pa, pb = chance(n, share * mean * mx / prone, top), chance(n, share * mean * dx / prone, top)
    one = [chance(k, prone, k) for k in range(top + 1)]
    for a in range(top + 1):
        ta = np.convolve(t, one[a][::-1])           # 見落としの分だけ左へ
        for b in range(top + 1):
            e = np.convolve(ta, one[b]); w = pa[a] * pb[b]; same += w * (e ** 2).sum(); right += w * e[60 + a] ** 2
    return same * 100, right / same * 100


def look(a, b):
    z = a == b; c = a[z] == 0
    return {"same_pct": z.mean() * 100, "same_range": half_width(z) * 100, "right_when_same_pct": c.mean() * 100,
            "right_range": half_width(c) * 100, "one_count_right_pct": (a == 0).mean() * 100}


check = rounded(field_check())
OUT["field_check"] = {"expected": FIELD_EXPECTED, "got": check, "all_equal": check == FIELD_EXPECTED}
assert OUT["field_check"]["all_equal"]
A, B = "どの物も同じ", "決まった物"

# 主な値
OUT["main"], keep = {}, {}
for n in (100, 300, 1000):
    OUT["main"][str(n)] = {}
    for k, s in ((A, 0), (B, .5)):
        e = box_counts(rng_of(), RUNS, n, s); keep[n, k] = e
        OUT["main"][str(n)][k] = {**look(*e), "table_same_pct": exact(n, s)[0], "table_right_pct": exact(n, s)[1]}
again = []
for j in range(1, 6):
    g = rng_of(j); again.append([look(*box_counts(g, RUNS // 2, n, s))["right_when_same_pct"] for n in (300, 1000) for s in (0, .5)])
names = [f"{n}個・{k}" for n in (300, 1000) for k in (A, B)]
OUT["remake_right_pct"] = {nm: [min(c), max(c)] for nm, c in zip(names, zip(*again))}

# 2回の差が1個以内のとき、2回の平均が本当の数の1個以内に入る割合
OUT["within_one"] = {}
for n in (300, 1000):
    for k in (A, B):
        a, b = keep[n, k]; z = np.abs(a - b) <= 1; c = np.abs(a + b)[z] <= 2
        OUT["within_one"][f"{n}個・{k}"] = {"close_pct": z.mean() * 100, "mean_within_one_pct": c.mean() * 100, "range": half_width(c) * 100}

# 決まりを変える
rows = []
def add(name, n, s0=0., s1=.5, prone=.5, **k):
    a, b = (look(*box_counts(rng_of(), RUNS // 2, n, s, prone, **k)) for s in (s0, s1)); ta, tb = exact(n, s0, prone, **k), exact(n, s1, prone, **k)
    rows.append([n, name, a["same_pct"], a["right_when_same_pct"], ta[1], b["same_pct"], b["right_when_same_pct"], tb[1]])
for n in (300, 1000):
    add("割合を3分の1（300個の平均0.1%）", n, scale=1 / 3); add("主な場（300個の平均0.3%、10万回）", n); add("割合を3分の5倍（300個の平均0.5%）", n, scale=5 / 3)
    add("見落とし0.5%・二重0.1%", n, mx=5 / 3, dx=1 / 3); add("見落とし0.1%・二重0.5%", n, mx=1 / 3, dx=5 / 3)
write_csv(RES / "by_rate.csv", ["items", "rule", "same_things_same_pct", "same_things_right_pct", "same_things_right_table_pct",
                                "fixed_things_same_pct", "fixed_things_right_pct", "fixed_things_right_table_pct"], rows)
OUT["by_rate"] = {f"{r[0]}個・{r[1]}": r[2:] for r in rows}
part = []
for n in (300, 1000):
    for s, p in ((.25, .5), (.5, .5), (.75, .5), (1, .5), (.5, .2), (.5, .8), (.5, 1)):
        v = look(*box_counts(rng_of(), RUNS // 2, n, s, p)); part.append([n, s, p, v["same_pct"], v["right_when_same_pct"], v["right_range"]])
write_csv(RES / "by_fixed_things.csv", ["items", "share_on_fixed_things", "slip_rate_of_fixed_things", "same_pct", "right_pct", "right_range"], part)
OUT["by_fixed_things"] = part
# 見落としがどれだけ多いと、決まった物の箱の方が正しくなるか（表）
def gap(q, n): return exact(n, .5, mx=2 * q / (1 + q), dx=2 / (1 + q))[1] - exact(n, 0., mx=2 * q / (1 + q), dx=2 / (1 + q))[1]
OUT["ratio_when_order_turns"] = {}
for n in (300, 1000):
    lo, hi = 1., 5.
    for _ in range(14):
        mid = (lo + hi) / 2
        if gap(mid, n) < 0: lo = mid
        else: hi = mid
    OUT["ratio_when_order_turns"][f"{n}個"] = lo

# 3回とも同じ数
OUT["three_same"] = {}
for k, s in ((A, 0), (B, .5)):
    a, b, c = box_counts(rng_of(), RUNS, 300, s, k=3); z = (a == b) & (b == c); y = a[z] == 0
    OUT["three_same"][k] = {"same_pct": z.mean() * 100, "right_pct": y.mean() * 100, "range": half_width(y) * 100}

# 図1：同じ数のとき正しい割合
fig, ax = plt.subplots(figsize=(8, 4.6)); x = np.arange(3); w = .36
for k, c, dx in ((A, BLUE, -w / 2), (B, BROWN, w / 2)):
    v = [OUT["main"][str(n)][k]["right_when_same_pct"] for n in (100, 300, 1000)]
    ax.bar(x + dx, v, w * .94, color=c, label={A: "どの物も同じ箱", B: "まちがいの半分が決まった物の箱"}[k])
    for a, b in zip(x + dx, v): ax.text(a, b + 1.5, f"{r1(b)}%", ha="center", color=INK, fontsize=10.5, bbox=dict(facecolor="white", edgecolor="none", pad=.8))
ax.axhline(50, color=INK, lw=.9, ls=":", zorder=0); ax.text(2.48, 51.5, "半分", ha="right", fontsize=9)
ax.set_xticks(x, ["100個", "300個", "1,000個"]); ax.set_xlim(-.55, 2.55); ax.set_ylim(0, 108); ax.set_ylabel("2回が同じ数のとき、正しい割合（%）")
ax.set_title("2回数えて同じ数でも、正しいのは300個で約半分、1,000個で約5回に1回"); ax.legend(frameon=False, loc="upper right")
save(fig, "a4174_right_when_same.png", SOURCE)

# 図2：同じ数になった回の、その数（300個）
fig, ax = plt.subplots(figsize=(8, 4.4)); ks = np.arange(-4, 5); rec = []
for k, c, dx in ((A, BLUE, -w / 2), (B, BROWN, w / 2)):
    a, b = keep[300, k]; e = a[a == b]; v = [(e == j).mean() * 100 for j in ks]; rec.append(v)
    ax.bar(ks + dx, v, w * .94, color=c, label={A: "どの物も同じ箱", B: "まちがいの半分が決まった物の箱"}[k])
    i = list(ks).index(0); ax.text(0 + dx * 1.15, v[i] + 1, f"{r1(v[i])}%", ha="right" if dx < 0 else "left", fontsize=10)
ax.set_xticks(ks, [str(300 + j) for j in ks]); ax.set_ylim(0, 58)
ax.set_xlabel("2回とも出た数（本当は300個）"); ax.set_ylabel("同じ数になった回のうちの割合（%）")
ax.set_title("そろった数は、299個や301個のこともある"); ax.legend(frameon=False, loc="upper right")
save(fig, "a4174_which_number.png", SOURCE)
write_csv(DATA / "same_number_300.csv", ["counted", "same_things_pct", "fixed_things_pct"], [[300 + int(j), rec[0][i], rec[1][i]] for i, j in enumerate(ks)])

# 図3：同じ数になる割合と、そのとき正しい割合（300個）
fig, axs = plt.subplots(1, 2, figsize=(9.4, 4.4)); lab = ["平均\n0.1%", "平均\n0.3%", "平均\n0.5%", "見落とし0.5%\n二重0.1%"]
rr = [r for r in rows if r[0] == 300][:4]
for ax, i, t in zip(axs, (2, 3), ("2回が同じ数になる回（%）", "そのとき正しい割合（%）")):
    for c, j, dx in ((BLUE, i, -w / 2), (BROWN, i + 3, w / 2)):
        v = [r[j] for r in rr]; ax.bar(np.arange(4) + dx, v, w * .94, color=c, label="どの物も同じ箱" if c == BLUE else "決まった物の箱")
        for a, b in zip(np.arange(4) + dx, v): ax.text(a, b + 1.2, r1(b), ha="center", fontsize=9)
    ax.set_xticks(range(4), lab, fontsize=9); ax.set_ylim(0, 100); ax.set_title(t, fontsize=12)
axs[0].legend(frameon=False, loc="upper right"); fig.suptitle("300個：決まった物の箱は、そろう回が多い。正しい割合は、右端の置き方だけ逆", fontsize=12.5, y=1.02)
save(fig, "a4174_same_and_right.png", SOURCE, y=-.03)

(RES / "a4174_main.json").write_text(json.dumps(nice(OUT), ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
