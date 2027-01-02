"""記事4181：10ごとの変わり目で、10とばすか10戻ることのある数え方。2回の差が8個以上のときだけ3回目を数える"""
import csv, json
from common import *

NO = 4181
SOURCE = "出典：作成者が置いた架空のデータ（記事4181）。見落としも二重も300個の平均で0.3%、10とばし・10戻りは変わり目ごとに0.2%"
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

SKIP, LINE = .002, 8          # 変わり目1か所で10とばすか10戻る割合（合わせて）、3回目へ回る差（個）
WAYS = ["1回だけ", "2回の平均", "8個以上違えば3回目", "いつも3回の真ん中", "3回の平均"]
COLOR = dict(zip(WAYS, [BLUE, LIGHT, ORANGE, GREEN, PURPLE]))


def three_counts(rng, skip=SKIP, runs=RUNS, n=ITEMS, up=.5, same=0., prone=.5, **kw):
    """3回数えた「数えた数−本当の数」と、その回に10とばし・10戻りがあったか。
    up：とばす方の割合。same：とばしのうち、箱ごとに決まった変わり目で、いつも同じ向きに起きる分
    （その変わり目では、数えるたびに prone の割合で起きる）"""
    t = n // 10 - 1
    fixed = rng.random((runs, t)) < same * skip / prone
    way = np.where(rng.random((runs, t)) < up, 1, -1) if same else None
    E, J = [], []
    for _ in range(3):
        e = count_error(rng, runs, n, **kw); u = rng.random((runs, t)); q = skip * (1 - same)
        j = (u < q * up).sum(1) - ((u >= q * up) & (u < q)).sum(1); had = (u < q).any(1)
        if same:
            v = fixed & (rng.random((runs, t)) < prone); j = j + (v * way).sum(1); had |= v.any(1)
        E.append(e + 10 * j); J.append(had)
    return np.stack(E, 1), np.stack(J, 1)


def written(e, line=LINE):
    """5つの決め方で書く数の外れ（向きつき）と、3回目へ回った回"""
    a, b = e[:, 0], e[:, 1]; go = np.abs(a - b) >= line; two = (a + b) / 2; mid = np.median(e, 1)
    return dict(zip(WAYS, [a, two, np.where(go, mid, two), mid, e.mean(1)])), go


def look(o, line=LINE):
    e, had = o; w, go = written(e, line); had2 = had[:, :2].any(1)
    r = {"off5_pct": {k: (np.abs(v) >= 5).mean() * 100 for k, v in w.items()},
         "off5_range": {k: half_width(np.abs(v) >= 5) * 100 for k, v in w.items()},
         "mean_off": {k: np.abs(v).mean() for k, v in w.items()},
         "mean_off_range": {k: half_width(np.abs(v)) for k, v in w.items()},
         "third_pct": go.mean() * 100, "counts_mean": 2 + go.mean(), "skipped_in_two_pct": had2.mean() * 100}
    r["caught_pct"] = go[had2].mean() * 100 if had2.any() else None
    return r


def table(skip=SKIP, n=ITEMS, line=LINE, up=.5, miss_x=1., double_x=1., half=100):
    """乱数を使わない表。1回の外れの割合 p を作り、2回・3回の組を全部重ねて同じ値を出す"""
    r = rate(n); p = error_table(r * miss_x, r * double_x, half)
    for _ in range(n // 10 - 1):
        q = p * (1 - skip); q[10:] += skip * up * p[:-10]; q[:-10] += skip * (1 - up) * p[10:]; p = q
    x = np.arange(-half, half + 1); a, b = np.meshgrid(x, x, indexing="ij"); two = np.outer(p, p)
    go = np.abs(a - b) >= line; lo, hi = np.minimum(a, b), np.maximum(a, b)
    big = np.zeros(two.shape); mean = np.zeros(two.shape)      # 3つの真ん中の、5個以上の割合と外れの平均
    for c, pc in zip(x, p):
        m = np.abs(np.maximum(lo, np.minimum(hi, c))); big += pc * (m >= 5); mean += pc * m
    avg = np.abs(a + b) / 2; s3 = np.convolve(np.convolve(p, p), p); y = np.abs(np.arange(-3 * half, 3 * half + 1)) / 3
    off5 = [p[np.abs(x) >= 5].sum(), two[avg >= 5].sum(), (two * np.where(go, big, avg >= 5)).sum(), (two * big).sum(), s3[y >= 5].sum()]
    off = [(np.abs(x) * p).sum(), (two * avg).sum(), (two * np.where(go, mean, avg)).sum(), (two * mean).sum(), (y * s3).sum()]
    return {"off5_pct": dict(zip(WAYS, np.array(off5) * 100)), "mean_off": dict(zip(WAYS, off)), "third_pct": two[go].sum() * 100}


def by_voice(rng, runs, n=ITEMS, skip=SKIP):
    """別の作り：物を1つずつ進め、声に出す数を1ずつ上げる。声が10の倍数から次へ移るところで10とばすか10戻る。
    見落としや二重で声がずれると、変わり目の来る所もずれる"""
    r = rate(n); said = np.zeros(runs, int)
    for j in range(n):
        u = rng.random(runs); steps = np.where(u < r[j], 0, np.where(u < 2 * r[j], 2, 1))
        for s in (1, 2):
            move = steps >= s; turn = move & (said > 0) & (said % 10 == 0); v = rng.random(runs)
            said = said + move + np.where(turn & (v < skip / 2), 10, 0) - np.where(turn & (v >= skip / 2) & (v < skip), 10, 0)
    return said - n


main = three_counts(rng_of()); OUT["main"] = look(main); OUT["table"] = table()
T = WAYS[1]; R = WAYS[2]


def key(o):
    q = look(o)
    return {"1回だけ 5個以上": q["off5_pct"][WAYS[0]], "2回の平均 5個以上": q["off5_pct"][T], "決まり 5個以上": q["off5_pct"][R], "真ん中 5個以上": q["off5_pct"][WAYS[3]], "3回の平均 5個以上": q["off5_pct"][WAYS[4]],
            "1回だけ 外れ": q["mean_off"][WAYS[0]], "2回の平均 外れ": q["mean_off"][T], "決まり 外れ": q["mean_off"][R], "真ん中 外れ": q["mean_off"][WAYS[3]], "3回の平均 外れ": q["mean_off"][WAYS[4]], "3回目へ回る": q["third_pct"]}


OUT["remakes"] = remake_range(lambda g: key(three_counts(g)))
OUT["formula_skipped_in_two_pct"] = (1 - (1 - SKIP) ** 58) * 100
e, had = main
# 2回の平均で5個以上外れた回のうち、2回のどちらかに10とばしがあった回
bad = np.abs(e[:, :2].mean(1)) >= 5; OUT["skip_in_bad_two_pct"] = had[:, :2].any(1)[bad].mean() * 100

rows = []
def add(name, group, o, t=None):
    q = look(o); rows.append({"group": group, "setting": name, "two_mean_off5_pct": q["off5_pct"][T], "rule_off5_pct": q["off5_pct"][R], "two_mean_off": q["mean_off"][T], "rule_mean_off": q["mean_off"][R],
                              "third_count_pct": q["third_pct"], "table_two_off5_pct": t["off5_pct"][T] if t else "", "table_rule_off5_pct": t["off5_pct"][R] if t else ""})
for h in (0, .0005, .001, .002, .005, .01): add(f"{h * 100:g}%", "変わり目の割合", three_counts(rng_of(), h), table(h))
for s in (0, .25, .5, .75, 1.): add(f"{s * 100:g}%", "決まった変わり目の分（5割ずつ起きる）", three_counts(rng_of(), same=s))
for s in (.5, 1.): add(f"{s * 100:g}%", "決まった変わり目の分（毎回起きる）", three_counts(rng_of(), same=s, prone=1.))
for nm, k in (("とばすだけ", dict(up=1.)), ("まちがい平均0.1%", dict(miss_x=1/3, double_x=1/3)), ("まちがい平均0.5%", dict(miss_x=5/3, double_x=5/3)), ("見落とし0.5%・二重0.1%", dict(miss_x=5/3, double_x=1/3)), ("100個", dict(n=100))):
    add(nm, "ほかの決まり", three_counts(rng_of(), **k), table(**k))
add("1000個（6万回）", "ほかの決まり", three_counts(rng_of(), n=1000, runs=60000), table(n=1000, half=150))
write_csv(RES / "by_setting.csv", rows); OUT["by_setting"] = rows

lines = []
for l in (2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12):
    q, t = look(main, l), table(line=l)
    lines.append({"line": l, "third_count_pct": q["third_pct"], "rule_off5_pct": q["off5_pct"][R], "rule_mean_off": q["mean_off"][R], "skipped_caught_pct": q["caught_pct"], "table_third_count_pct": t["third_pct"], "table_rule_off5_pct": t["off5_pct"][R]})
write_csv(RES / "by_line.csv", lines); OUT["by_line"] = lines

# 3回目も足して、近い2つの平均を書く（間が同じなら真ん中）
s = np.sort(e, 1); g1, g2 = s[:, 1] - s[:, 0], s[:, 2] - s[:, 1]
near = np.where(g1 < g2, (s[:, 0] + s[:, 1]) / 2, np.where(g2 < g1, (s[:, 1] + s[:, 2]) / 2, s[:, 1])); _, go = written(e)
pick = np.where(go, near, (e[:, 0] + e[:, 1]) / 2)
OUT["closest_two"] = {k: {"off5_pct": (np.abs(v) >= 5).mean() * 100, "mean_off": np.abs(v).mean()} for k, v in (("3回目へ回った回だけ近い2つの平均", pick), ("いつも3回数えて近い2つの平均", near))}

g = np.random.default_rng([NO, 9]); ev = np.stack([by_voice(g, 60000) for _ in range(3)], 1); q = look((ev, np.zeros(ev.shape, bool)))
OUT["another_method_60000"] = {"off5_pct": q["off5_pct"], "off5_range": q["off5_range"], "mean_off": q["mean_off"], "third_pct": q["third_pct"]}

w, _ = written(e); edges = np.arange(0, 21)
dist = [{"off_at_least": int(a), "two_mean_pct": ((np.abs(w[T]) >= a) & (np.abs(w[T]) < a + 1)).mean() * 100, "rule_pct": ((np.abs(w[R]) >= a) & (np.abs(w[R]) < a + 1)).mean() * 100} for a in edges]
write_csv(DATA / "off_spread.csv", dist)
(RES / f"a{NO}_main.json").write_text(json.dumps(nice(OUT), ensure_ascii=False, indent=1) + "\n", encoding="utf-8")

# 図1
fig, axs = plt.subplots(1, 2, figsize=(10.5, 4.3), sharey=True); y = np.arange(5)[::-1]
for ax, k, rg, lab, nd in ((axs[0], "off5_pct", "off5_range", "5個以上外れる回（%）", 2), (axs[1], "mean_off", "mean_off_range", "外れの平均（個）", 2)):
    v = [OUT["main"][k][n] for n in WAYS]; ax.barh(y, v, color=[COLOR[n] for n in WAYS], xerr=[OUT["main"][rg][n] for n in WAYS], ecolor=INK, capsize=2, height=.62)
    for yy, x in zip(y, v): ax.text(x + max(v) * .035, yy, r1(x, nd), va="center")
    ax.set_xlim(0, max(v) * 1.18); ax.set_xlabel(lab)
axs[0].set_yticks(y, WAYS); fig.suptitle("2回の平均は、5個以上外れる回が1回だけより多い。3回目の決まりで約1%になる", fontsize=12.5); fig.tight_layout()
save(fig, f"a{NO}_five_ways.png", SOURCE + "。20万回、線は95%の幅")
# 図2
fig, ax = plt.subplots(figsize=(9.5, 4.3)); x = np.arange(3, 13); d = {r["off_at_least"]: r for r in dist}
for k, n, dx in (("two_mean_pct", T, -.2), ("rule_pct", R, .2)): ax.bar(x + dx, [d[i][k] for i in x], .38, color=COLOR[n], label=n)
ax.set_ylim(0, 5); ax.axvline(4.5, color=INK, lw=1, ls=":"); ax.text(4.6, 4.85, "ここから右が5個以上", va="top", fontsize=10)
ax.set_xticks(x, [f"{i}" for i in x]); ax.set_xlabel("書いた数の外れ（個。小数は切り捨てて入れた。0〜2個の回は描いていない）"); ax.set_ylabel("回の割合（%）"); ax.legend(frameon=False)
ax.set_title("10のずれが平均で半分になり、2回の平均は5個の所にたまる", fontsize=12.5)
save(fig, f"a{NO}_off_spread.png", SOURCE + "。20万回")
# 図3
fig, axs = plt.subplots(1, 2, figsize=(11, 4.4)); ax = axs[0]; x = [r["line"] for r in lines]
ax.plot(x, [r["table_rule_off5_pct"] for r in lines], ":", color=INK, lw=1.2, label="表の値"); ax.plot(x, [r["rule_off5_pct"] for r in lines], "o", color=ORANGE, label="数えた値")
ax.axhline(OUT["main"]["off5_pct"][T], color=LIGHT, lw=3, zorder=0); ax.text(2, OUT["main"]["off5_pct"][T] + .12, "2回の平均", fontsize=10)
ax.set_ylim(0, 7.6); ax.set_xticks(x); ax.set_xlabel("3回目へ回す差の線（個以上）"); ax.set_ylabel("5個以上外れる回（%）"); ax.set_title("線を10個にすると効き目が落ちる", fontsize=12); ax.legend(frameon=False, loc="center left")
ax = axs[1]; f = [r for r in rows if r["group"].startswith("決まった") and "5割" in r["group"]]; x = np.arange(len(f))
ax.bar(x - .2, [r["two_mean_off5_pct"] for r in f], .38, color=LIGHT, label=T); ax.bar(x + .2, [r["rule_off5_pct"] for r in f], .38, color=ORANGE, label=R)
for i, r in enumerate(f): ax.text(i - .2, r["two_mean_off5_pct"] + .1, r1(r["two_mean_off5_pct"]), ha="center", fontsize=9); ax.text(i + .2, r["rule_off5_pct"] + .1, r1(r["rule_off5_pct"]), ha="center", fontsize=9)
ax.set_xticks(x, [r["setting"] for r in f]); ax.set_ylim(0, 9); ax.set_xlabel("とばしのうち、いつも同じ変わり目で起きる分"); ax.set_title("いつも同じ所でとばすと、3回目の決まりは効きにくい", fontsize=12); ax.legend(frameon=False, loc="upper left", ncols=2, fontsize=10)
fig.tight_layout(); save(fig, f"a{NO}_line_and_same_place.png", SOURCE + "。右は、決まった変わり目で数えるたびに5割の割合で起きる置き方")
print(json.dumps(nice(OUT), ensure_ascii=False, indent=0)[1200:])
