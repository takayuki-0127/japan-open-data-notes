"""記事4154：2種類の動きを交互にする決まりに、別の動きを1つはさむと、始めの並びに戻る行はどう変わるか"""
import csv, json
import numpy as np
from common import *

r4 = lambda v: round_half_up(float(v), 4)
pct = lambda v: r4(100 * float(np.mean(v)))
g1 = lambda v, d=1: f"{round_half_up(v, d):.{d}f}"


def write_csv(path, head, rows):
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f, lineterminator="\n"); w.writerow(head); w.writerows(rows)
    with open(path, encoding="utf-8") as f:            # 読み直して、列の数がそろっているか確かめる
        assert {len(r) for r in csv.reader(f)} == {len(head)}


def dump(path, d):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(d, f, ensure_ascii=False, indent=1)


def check():
    got = rounded(field_check())
    return {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}


def name_of(m):
    """動きの名前。場所は1から数える"""
    return "と".join(f"{a + 1}・{a + 2}" for a in m)


def draw_row(ax, y, row, follow=(), x0=0, color=BLUE, size=230):
    """1つの行を、番号の入った丸で横に並べる。follow の鐘だけ色を付ける（鐘は0から数える）"""
    for i, b in enumerate(row):
        on = b in follow
        ax.scatter(x0 + i + 1, y, s=size, facecolor=color if on else "white", edgecolor=color if on else GRAY, lw=1.3, zorder=3)
        ax.text(x0 + i + 1, y, str(b + 1), ha="center", va="center", fontsize=9, color="white" if on else INK, zorder=4)


SEED = 4154
P, C, T = field()
NO = {m: i for i, m in enumerate(C)}
THREE, INNER = NO[(0, 2, 4)], NO[(1, 3)]                  # 土台の2種類：3組とも／内側の2組
EVERY = (4, 6, 12)


def others(base):
    return [j for j in sorted(range(len(C)), key=lambda j: (len(C[j]), C[j])) if j not in base]


def block(base, every, z=None):
    """土台の2種類を交互にし、every 行目だけを別の動き z に置きかえた、ひと区切り（every 行）の動き"""
    b = [base[i % 2] for i in range(every)]
    return b if z is None else b[:-1] + [z]


def first_back(seq):
    """seq をくり返して、始めの並びに初めて戻る行と、それまでに同じ並びが出なかったか"""
    x, r, seen = 0, 0, {0}
    while True:
        x = int(T[x, seq[r % len(seq)]]); r += 1
        if x == 0:
            return r, len(seen) == r
        seen.add(x)


def times_to_back(seq):
    """別の作り：ひと区切りの並びかえを場所の移り先で持ち、何回くり返すと全部の場所が元に戻るか"""
    to = list(range(BELLS))
    for m in seq:
        for a in C[m]:
            to = [a + 1 if t == a else a if t == a + 1 else t for t in to]
    now, k = to[:], 1
    while now != list(range(BELLS)):
        now = [to[t] for t in now]; k += 1
    return k


def span(base, every):
    """every 行ごとにはさんだときの、10種類の戻る行"""
    return [first_back(block(base, every, z))[0] for z in others(base)]


base = [THREE, INNER]; plain, _ = first_back(base)
table = []
for z in others(base):
    row = {"put_in": name_of(C[z])}
    for k in EVERY:
        seq = block(base, k, z); r, fresh = first_back(seq); t = times_to_back(seq)
        row |= {f"every_{k}": r, f"every_{k}_times": t, f"every_{k}_no_same_row_before": fresh, f"every_{k}_another_method": t * k}
    table.append(row)
same = all(r[f"every_{k}"] == r[f"every_{k}_another_method"] and r[f"every_{k}_no_same_row_before"] for r in table for k in EVERY)
intervals = []
for k in (2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 16, 24):
    v = span(base, k); intervals.append({"every": k, "shortest": min(v), "longest": max(v), "shorter_than_12": sum(a < plain for a in v), "stay_12": sum(a == plain for a in v), "longer_than_12": sum(a > plain for a in v)})
bases = []
for a, b in ((THREE, INNER), (INNER, THREE), (THREE, NO[(1,)]), (THREE, NO[(3,)]), (NO[(0, 2)], INNER), (NO[(2, 4)], INNER), (NO[(0, 3)], NO[(1, 4)]), (NO[(0, 4)], INNER)):
    row = {"base": f"{name_of(C[a])} → {name_of(C[b])}", "two_moves_only": first_back([a, b])[0]}
    for k in EVERY:
        v = span([a, b], k); row |= {f"every_{k}_min": min(v), f"every_{k}_max": max(v), f"every_{k}_not_longer": sum(q <= row["two_moves_only"] for q in v)}
    bases.append(row)

# はさむ動きを、毎回10種類からでたらめに選ぶ（足し進めた値と、2万回）
Z = np.array(others(base)); drawn = []
for k in EVERY:
    p = np.zeros(len(P)); p[0] = 1; back = [0.0]; gone = 0.0
    for r in range(1, 3001):
        p = p[T[:, Z]].mean(1) if r % k == 0 else p[T[:, base[(r % k - 1) % 2]]]
        gone += p[0]; p[0] = 0; back.append(gone)
    back = np.array(back); drawn.append({"every": k, "median_row": int(np.argmax(back >= .5)), "within_60_pct": r4(100 * back[60]), "within_12_pct": r4(100 * back[12])})
rng = np.random.default_rng([SEED, 1])
for d in drawn:
    k, n = d["every"], 20000; x = np.zeros(n, dtype=np.int64); f = np.full(n, 10 ** 9); al = np.arange(n); r = 0
    while len(al):                                          # 全部の回が戻るまで
        r += 1; j = Z[rng.integers(len(Z), size=len(al))] if r % k == 0 else np.full(len(al), base[(r % k - 1) % 2])
        x = T[x, j]; h = x == 0; f[al[h]] = r; al, x = al[~h], x[~h]
    d |= {"counted_median_row": r4(np.median(f)), "counted_within_60_pct": pct(f <= 60)}

lim = {f"every_{k}": [min(r[f"every_{k}"] for r in table), max(r[f"every_{k}"] for r in table)] for k in EVERY}
dump(RES / "a4154_main.json", {"field_check": check(), "two_moves_only": plain, "range": lim, "table": table, "all_30_same_by_another_method_and_no_same_row": same, "intervals": intervals, "other_bases": bases, "drawn_each_time": drawn})
write_csv(RES / "by_put_in_move.csv", ["put_in"] + [f"every_{k}" for k in EVERY] + [f"every_{k}_times" for k in EVERY], [[r["put_in"]] + [r[f"every_{k}"] for k in EVERY] + [r[f"every_{k}_times"] for k in EVERY] for r in table])
write_csv(RES / "intervals.csv", list(intervals[0]), [list(r.values()) for r in intervals])
write_csv(RES / "other_bases.csv", list(bases[0]), [list(r.values()) for r in bases])
write_csv(RES / "drawn_each_time.csv", list(drawn[0]), [list(r.values()) for r in drawn])


def rows_of(seq, n):
    x, out = 0, [0]
    for r in range(n):
        x = int(T[x, seq[r % len(seq)]]); out.append(x)
    return out


keep = NO[(0, 4)]; A, B = rows_of(base, 12), rows_of(block(base, 4, keep), 12)
write_csv(DATA / "twelve_rows.csv", ["row", "two_moves_only", "1-2_and_5-6_every_4_rows"], [[r, "・".join(str(b + 1) for b in P[a]), "・".join(str(b + 1) for b in P[b_])] for r, (a, b_) in enumerate(zip(A, B))])

# ---------------- 図 ----------------
SRC = "作成者が置いた架空の6つの鐘（2種類の動きを交互にし、決まった行ごとに別の動きへ置きかえる。全部を数え上げた値。記事4154）"
fig, axs = plt.subplots(1, 3, figsize=(10.4, 4.9), sharey=True, sharex=True, gridspec_kw={"wspace": .08}); y = np.arange(len(table))
for ax, k in zip(axs, EVERY):
    v = [r[f"every_{k}"] for r in table]
    ax.axvline(plain, color=INK, ls=":", lw=1.4); ax.hlines(y, plain, v, color=ORANGE, lw=2, zorder=1); ax.scatter(v, y, s=70, color=BLUE, zorder=3)
    for i, a in zip(y, v):
        ax.text(a + 3, i, str(a), va="center", fontsize=10)
    ax.set_xlim(0, 84); ax.set_xticks(range(0, 73, 12)); ax.set_title(f"{k}行ごとにはさむ", fontsize=11.5); ax.set_xlabel("始めの並びに戻る行")
axs[0].set_yticks(y); axs[0].set_yticklabels([r["put_in"] for r in table]); axs[0].set_ylim(9.6, -.6); axs[0].set_ylabel("はさむ動き（入れかえる場所）")
fig.suptitle("12行で戻る決まりに別の動きを1つはさむと、戻る行は動きと間隔で変わる", fontsize=13, y=1.0)
fig.text(.5, -.03, "点線は、はさまないときの12行。4行ごとに「1・2と5・6」をはさむと、12行のまま延びない", ha="center", fontsize=9.5)
save(fig, "a4154_by_move.png", SRC, y=-.08)

fig, ax = plt.subplots(figsize=(8.6, 4.3)); ks = [r for r in intervals if r["every"] <= 14]
x = [r["every"] for r in ks]
ax.vlines(x, [r["shortest"] for r in ks], [r["longest"] for r in ks], color=BLUE, lw=6, alpha=.35)
ax.scatter(x, [r["shortest"] for r in ks], color=BLUE, s=42, zorder=3); ax.scatter(x, [r["longest"] for r in ks], color=BLUE, s=42, zorder=3)
white = {"facecolor": "white", "edgecolor": "none", "pad": .8}
for a, r in zip(x, ks):
    for v in sorted({r["longest"], r["shortest"]}):
        ax.text(a + .2, v, str(v), ha="left", va="center", fontsize=9.5, bbox=white)
ax.axhline(plain, color=INK, ls=":", lw=1.4, zorder=0); ax.set_ylim(0, 82); ax.set_xticks(x); ax.set_xlabel("何行ごとに別の動きをはさむか"); ax.set_ylabel("始めの並びに戻る行")
ax.set_title("2行ごとなら短くなり、13行以上あけると12行のまま")
fig.text(.5, -.05, "帯は、はさむ動き10種類のうちの最短から最長まで。点線は、はさまないときの12行", ha="center", fontsize=9.5)
save(fig, "a4154_by_interval.png", SRC, y=-.1)

fig, ax = plt.subplots(figsize=(8.8, 6.6))
for x0, rows, seq in ((0, A, base), (8.5, B, block(base, 4, keep))):
    for r, v in enumerate(rows):
        draw_row(ax, r, P[v], (0,), x0=x0, size=190)
        if r:
            m = seq[(r - 1) % len(seq)]
            for a in C[m]:
                ax.plot([x0 + a + 1.2, x0 + a + 1.8], [r - .5, r - .5], color=ORANGE if m == keep else INK, lw=3.2 if m == keep else 1.6)
for r in range(13):
    ax.text(.25, r, f"{r}行目", ha="right", va="center", fontsize=9.5)
ax.text(3.5, -.9, "2種類を交互にするだけ", ha="center"); ax.text(12, -.9, "4行ごとに「1・2と5・6」をはさむ", ha="center")
ax.set_xlim(-1.2, 15.2); ax.set_ylim(12.6, -1.4); ax.axis("off"); ax.set_title("別の動きをはさんでも、12行で始めに戻る例", fontsize=12.5)
fig.text(.5, .08, "行の間の短い線は、入れかえた2か所（だいだいは、はさんだ動き）。青は1の鐘", ha="center", fontsize=9.5)
save(fig, "a4154_still_twelve.png", "作成者が置いた架空の6つの鐘（記事4154）", y=.05)
