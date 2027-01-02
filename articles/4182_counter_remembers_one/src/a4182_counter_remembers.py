"""記事4182：1回押すと0.3秒は次を押せない数取りの道具。押せない間に来た物を何個まで覚えるかで、数え漏らしがどう減るか"""
import csv, json
from common import *

NO = 4182
SOURCE = "出典：作成者が置いた架空のデータ（記事4182）。押せない時間0.3秒、1分に平均60個"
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

DEAD, PER_MIN, SPREAD, LONG, TIMES = .3, 60, .8, 600., 1000    # 押せない秒、1分の個数、組の中の間の平均（秒）、1回の秒、回数
A, B = "ばらばら", "3個ずつかたまる"


def arrivals(rng, per_min=PER_MIN, group=1, spread=SPREAD, wave=0.):
    """来る時刻。でたらめな時刻に組が来て、組の残りは始めの1個のあと平均 spread 秒の間をおいて別々に来る。
    wave を入れると、1分ごとに多い分（1+wave倍）と少ない分（1−wave倍）が交互に来る"""
    k = rng.poisson(per_min * LONG / 60 / group); t = rng.random(k) * LONG
    if wave:
        heavy = rng.random(k) < (1 + wave) / 2; t = (rng.integers(0, 5, k) * 2 + ~heavy + rng.random(k)) * 60
    if group > 1:
        t = np.concatenate([t] + [t + rng.exponential(spread, k) for _ in range(group - 1)]) if spread > 0 else np.tile(t, group)
    return np.sort(t)


def press(t, dead=DEAD, keep=0):
    """押せた数。keep：押せない間に来た物を何個まで覚えるか。free は、覚えた分も押し終えて次に押せる時刻。
    来たときの待ちが keep×dead 秒以内なら、覚える場所が空いている"""
    n, free = 0, -9.
    for x in t.tolist():
        if keep == 0:
            if x >= free: n += 1; free = x + dead
        elif max(0., free - x) <= keep * dead + 1e-12:
            n += 1; free = max(free, x) + dead
    return n


def leak(rng, keeps, runs=TIMES, dead=DEAD, **kw):
    """漏らした割合（%）。同じ来方に、覚える数ごとの道具を当てる。合わせた割合と、1回ごとの割合の平均の両方"""
    came = np.zeros(runs); got = np.zeros((runs, len(keeps)))
    for i in range(runs):
        t = arrivals(rng, **kw); came[i] = len(t); got[i] = [press(t, dead, q) for q in keeps]
    each = 100 * (1 - got / came[:, None])
    return [{"keep": q, "missed_pct": 100 * (1 - got[:, i].sum() / came.sum()), "range": half_width(each[:, i]), "mean_of_runs_pct": each[:, i].mean()} for i, q in enumerate(keeps)]


def slow_press(t, keep, dead=300):
    """別の作り：0.001秒ずつ進めて数える。t は0.001秒を1とした整数"""
    n = busy = wait = i = 0
    for now in range(int(t[-1]) + dead * (keep + 2)):
        if busy: busy -= 1
        if not busy and wait: wait -= 1; n += 1; busy = dead
        while i < len(t) and t[i] == now:
            if not busy: n += 1; busy = dead
            elif wait < keep: wait += 1
            i += 1
    return n


def grid_table(group, keep, step=60, top=18, seconds=30.):
    """乱数を使わない表。押せない0.3秒を step 等分した短い時間ごとに、（まだ来ていない組の残りの数, 次に押せるまでの時間）の
    割合を進め、落ち着いた所で漏らす割合（%）を出す。刻みを細かくすると本当の値に近づく"""
    dt = DEAD / step; lim = keep * step; p = np.zeros((top + 1, lim + step + 1)); p[0, 0] = 1.
    first = PER_MIN / 60 / group * dt; late = np.arange(top + 1) * dt / SPREAD if group > 1 else np.zeros(top + 1)

    def come(q):                                # 1個来たとき：覚える場所があれば、次に押せる時刻が0.3秒のびる
        r = np.zeros_like(q); r[:, step:] = q[:, :lim + 1]; r[:, lim + 1:] += q[:, lim + 1:]; return r
    for _ in range(int(seconds / dt)):
        a, b = first * p, late[:, None] * p; n = p - a - b
        a, b = come(a), come(b); add = group - 1
        if add: n[add:] += a[:-add]; n[-1] += a[-add:].sum(0); n[:-1] += b[1:]
        else: n += a
        n[:, 0] += n[:, 1]; n[:, 1:-1] = n[:, 2:]; n[:, -1] = 0.; p = n
    weight = first + late[:, None]
    return 100 * (weight * p)[:, lim + 1:].sum() / (weight * p).sum()


def needed(loose, tight):
    """ばらばらを1個覚えて数えた漏らしより少なくなる、いちばん小さい覚える数"""
    line = loose[1]["missed_pct"]
    return next((r["keep"] for r in tight if r["missed_pct"] < line), None)


K = [0, 1, 2, 3, 4, 5]
a, b = leak(rng_of(), K), leak(rng_of(), K, group=3)
OUT["main"] = {A: a, B: b, "needed_keep": needed(a, b)}
OUT["formula"] = {"keep0_pct": 100 * DEAD / (1 + DEAD), "keep1_pct": 100 * (1 - 1 / (np.exp(-DEAD) + DEAD))}

OUT["grid_table"] = [{"arrivals": n, "keep": q, "counted_pct": z[q]["missed_pct"], "table_step_0.01s_pct": grid_table(g, q, 30), "table_step_0.005s_pct": grid_table(g, q, 60)} for n, g, z in ((A, 1, a), (B, 3, b)) for q in range(4)]
for r in OUT["grid_table"]: r["extended_pct"] = 2 * r["table_step_0.005s_pct"] - r["table_step_0.01s_pct"]      # 刻みを0へ近づけた見込み
write_csv(RES / "grid_table.csv", OUT["grid_table"])


def key(g):
    x, y = leak(g, K[:4]), leak(g, K[:4], group=3)
    return {**{f"{n} {q}個": z[q]["missed_pct"] for n, z in ((A, x), (B, y)) for q in range(4)}, "足りる覚える数": needed(x, y)}


OUT["remakes"] = remake_range(key)

rows = []
for nm, kw in [("主な場", {})] + [(f"押せない{d}秒", dict(dead=d)) for d in (.1, .2, .5)] + [(f"1分{m}個", dict(per_min=m)) for m in (20, 120)] \
        + [("同じ瞬間に来る", dict(spread=0.))] + [(f"組の中の間{q:g}秒", dict(spread=q)) for q in (.3, 1.5, 3.)] + [(f"{q}個ずつ", dict(group=q)) for q in (2, 5, 10)] + [("1分ごとに90個と30個が交互", dict(wave=.5))]:
    kw = dict(kw); gr = kw.pop("group", 3); loose = {k: v for k, v in kw.items() if k != "spread"}
    top = 20 if gr == 10 else 8
    x, y = leak(rng_of(), [0, 1, 2], **loose), leak(rng_of(), list(range(top + 1)), group=gr, **kw)
    rows.append({"setting": nm, "scattered_keep0_pct": x[0]["missed_pct"], "scattered_keep1_pct": x[1]["missed_pct"], **{f"groups_keep{q}_pct": y[q]["missed_pct"] for q in range(6)}, "needed_keep": needed(x, y)})
write_csv(RES / "by_setting.csv", rows); OUT["by_setting"] = rows

same = []
for g in (1, 3):
    z = [np.round(arrivals(rng_of(7 + k), group=g) * 1000).astype(int) for k in range(6)]      # 来る時刻を0.001秒にそろえて両方に渡す
    for q in (0, 1, 3): same.append({"group": g, "keep": q, "came": sum(map(len, z)), "pressed": sum(press(t, 300, q) for t in z), "pressed_by_0.001s": sum(slow_press(t, q) for t in z)})
OUT["another_method"] = same; assert all(r["pressed"] == r["pressed_by_0.001s"] for r in same)
OUT["every_second_missed_pct"] = 100 * (1 - press(np.arange(0, LONG)) / LONG)
write_csv(RES / "by_keep.csv", [{"arrivals": n, **r} for n, z in ((A, a), (B, b)) for r in z])

spread = []
for s in (0., .1, .2, .3, .5, .8, 1.5, 3., 10., 30.):
    y = leak(rng_of(), [0, 1, 2, 3], group=3, spread=s); spread.append({"gap_seconds": s, **{f"keep{q}_pct": y[q]["missed_pct"] for q in range(4)}})
write_csv(DATA / "by_gap.csv", spread)

# 図3に描く20秒：始めの回を20秒ずつ切り、漏れの数が20秒の平均にいちばん近く、覚えない方が多く漏らす最初の所
def trace(t, keep):
    out, free = [], -9.
    for x in t.tolist():
        w = max(0., free - x); ok = w <= keep * DEAD + 1e-12; out.append("漏らす" if not ok else "すぐ押す" if w == 0 else "覚えて後から押す")
        if ok: free = max(free, x) + DEAD
    return np.array(out)


def window(group):
    t = arrivals(rng_of(), group=group); k = {q: trace(t, q) for q in (0, 1, 3)}; want = {0: 20 * (b if group == 3 else a)[0]["missed_pct"] / 100, 1: 20 * (b if group == 3 else a)[1]["missed_pct"] / 100}
    best = min(range(0, 30), key=lambda i: (abs(((t >= 20 * i) & (t < 20 * i + 20)).sum() - 20) + sum(abs((k[q][(t >= 20 * i) & (t < 20 * i + 20)] == "漏らす").sum() - want[q]) for q in want), i))
    z = (t >= 20 * best) & (t < 20 * best + 20); return best, t[z] - 20 * best, {q: v[z] for q, v in k.items()}


pick = {n: window(g) for n, g in ((A, 1), (B, 3))}
write_csv(DATA / "twenty_seconds.csv", [{"arrivals": n, "second": x, **{f"keep{q}": v[i] for q, v in k.items()}} for n, (_, t, k) in pick.items() for i, x in enumerate(t)])
(RES / f"a{NO}_main.json").write_text(json.dumps(nice(OUT), ensure_ascii=False, indent=1) + "\n", encoding="utf-8")

# 図1
line = a[1]["missed_pct"]
fig, axs = plt.subplots(1, 2, figsize=(10.5, 4.4), sharey=True)
for ax, n, z in ((axs[0], A, a), (axs[1], B, b)):
    ax.bar(K, [r["missed_pct"] for r in z], color=[BLUE, ORANGE] + [GRAY] * 4, width=.65)
    ax.axhline(line, color=INK, lw=1, ls=":", zorder=0)
    for r in z: ax.text(r["keep"], r["missed_pct"] + .8, r1(r["missed_pct"], 2 if r["missed_pct"] >= .01 else 3), ha="center", fontsize=10, bbox=dict(fc="white", ec="none", pad=.6)); ax.set_title(n + ("に来る" if n == A else ""), fontsize=12); ax.set_xticks(K, ["覚えない"] + [f"{q}個" for q in K[1:]]); ax.set_xlabel("押せない間に来た物を覚える数")
axs[0].set_ylabel("数え漏らし（%）"); axs[0].set_ylim(0, 41)
axs[0].text(5.4, line + 2.2, "点線：ばらばらを1個覚えて数えた値", ha="right", va="bottom", fontsize=9.5)
fig.suptitle("かたまって来る品物は、3個まで覚えてはじめて点線を下回る", fontsize=12.5); fig.tight_layout()
save(fig, f"a{NO}_by_keep.png", SOURCE + "。10分を1,000回")
# 図2
fig, ax = plt.subplots(figsize=(9, 4.4)); x = np.arange(len(spread))
for q, c, m in ((0, BLUE, "o"), (1, ORANGE, "o"), (2, GRAY, "s"), (3, GRAY, "^")): ax.plot(x, [r[f"keep{q}_pct"] for r in spread], "-", marker=m, color=c, label="覚えない" if q == 0 else f"{q}個覚える")
ax.axhline(line, color=INK, lw=1, ls=":", label="ばらばらに来る品物を1個覚えて数えた値")
ax.set_xticks(x, [f"{r['gap_seconds']:g}" for r in spread]); ax.set_ylim(0, 75); ax.set_xlabel("組の中の間の平均（秒。0は3個が同じ瞬間に来る。目盛りは等間隔ではない）"); ax.set_ylabel("数え漏らし（%）"); ax.legend(frameon=False)
ax.set_title("3個の間が短いほど、覚えても漏れが残る", fontsize=12.5); save(fig, f"a{NO}_by_gap.png", SOURCE + "。3個ずつ、10分を1,000回")
# 図3
fig, axs = plt.subplots(2, 1, figsize=(11, 4.8), sharex=True); look = {"すぐ押す": ("o", INK, "white"), "覚えて後から押す": ("o", ORANGE, ORANGE), "漏らす": ("x", BLUE, BLUE)}
for ax, (n, (i, t, k)) in zip(axs, pick.items()):
    for y, q in ((2, 0), (1, 1), (0, 3)):
        for w, (m, c, fc) in look.items():
            z = k[q] == w; ax.scatter(t[z], np.full(z.sum(), y), marker=m, s=46, color=c, facecolors=fc if m == "o" else c, label=w if y == 2 or (w == "覚えて後から押す" and y == 1) else None, zorder=3)
        ax.text(20.3, y, f"漏れ {(k[q] == '漏らす').sum()}", va="center", fontsize=10)
    ax.set_yticks([2, 1, 0], ["覚えない", "1個覚える", "3個覚える"]); ax.set_ylim(-.6, 2.6); ax.grid(axis="y", color="#e6e5e0", zorder=0); ax.set_title(f"{n}（この20秒に{len(t)}個）", fontsize=11.5, loc="left"); ax.set_xlim(-.3, 20)
h, l = axs[1].get_legend_handles_labels(); d = dict(zip(l, h)); fig.legend([d[w] for w in look], look, frameon=False, ncols=3, loc="upper right", bbox_to_anchor=(.93, 1.0), fontsize=10)
axs[1].set_xlabel("秒"); fig.tight_layout(); save(fig, f"a{NO}_twenty_seconds.png", SOURCE + "。1回目の10分を20秒ずつ切り、来た数と漏れの数が平均にいちばん近い所を描いた")
print(json.dumps(nice(OUT), ensure_ascii=False, indent=0)[1200:])
