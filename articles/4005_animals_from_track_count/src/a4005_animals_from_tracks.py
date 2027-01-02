"""4005 横切った跡の本数から式で匹数を見込むと、本当は10匹なのに5匹以下か20匹以上と出る晩の割合"""
NO = 4005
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


# ---- 見込み ----
KEYS = ("either", "half_or_less", "double_or_more", "none", "near_10", "estimate_mean", "tracks_per_animal")


def tally(seed, nights=N, length=LINE, animals=ANIMALS, wide_lines=1, **kw):
    """まとまりごとの（分子, 分母）と、跡の数の分かれ方。wide_lines が2以上なら、2kmの線を同じ間で並べる"""
    parts, hist = [], np.zeros(400, int)
    for w in blocks(seed, nights, animals=animals, **kw):
        t = sum(table(crossings(w, length, 0.0, k * WIDE / wide_lines), w) for k in range(wide_lines))
        c = t.sum(1); m = len(c); est = animals_from_tracks(c, length * wide_lines)
        lo, hi = est <= animals / 2, est >= 2 * animals
        parts.append([((lo | hi).sum(), m), (lo.sum(), m), (hi.sum(), m), ((c == 0).sum(), m),
                      ((abs(est - animals) <= 2).sum(), m), (est.sum(), m), (c.sum(), (t > 0).sum())])
        hist += np.bincount(c, minlength=400)
    return np.array(parts, float), hist


def values(p):
    return {k: pm(p[:, i], 1 if i > 4 else 100) for i, k in enumerate(KEYS)}


def scattered():
    """跡が1本ずつばらばらに付くと置いた計算の値（跡の平均の数は同じ）"""
    m = tracks_by_formula(); p = [np.exp(-m)]
    for k in range(1, 5): p.append(p[-1] * m / k)
    return {"half_or_less": r4(100 * (p[0] + p[1])), "double_or_more": r4(100 * (1 - sum(p))),
            "either": r4(100 * (p[0] + p[1] + 1 - sum(p))), "none": r4(100 * p[0])}


main, hist, remake, pooled = {}, {}, {}, {}
for t in TURNS:
    p, h = tally(SEED, turn=t); main[t] = values(p); hist[t] = h
    ag = [tally(s, turn=t)[0] for s in AGAIN]
    remake[t] = {k: spread([(1 if i > 4 else 100) * ratio(a[:, i])[0] for a in ag]) for i, k in enumerate(KEYS)}
    pooled[t] = values(np.concatenate(ag))

cases = [("線を2km", dict(length=2000.0)), ("線を500m", dict(length=500.0)), ("動物5匹", dict(animals=5)), ("動物20匹", dict(animals=20)),
         ("歩く長さを全員1,500m", dict(short=1500.0, long=1500.0)),
         ("向きを変える刻み10m", dict(step=10.0)), ("向きを変える刻み5m（1万晩）", dict(step=5.0, nights=N // 2))]
sett = {c: {t: values(tally(SEED, turn=t, **kw)[0]) for t in TURNS} for c, kw in cases}
zero = values(tally(SEED, turn=0.0)[0])

LONGS = [(500, 1), (1000, 1), (1250, 1), (1500, 1), (1750, 1), (2000, 1), (2000, 2), (2000, 3), (2000, 4)]


def by_length(t):
    """同じ晩の同じ道に、線の長さだけを変えて当てる"""
    out = {a: [] for a in LONGS}
    for w in blocks(SEED, N, turn=t):
        for ln, k in LONGS:
            c = sum(table(crossings(w, float(ln), 0.0, j * WIDE / k), w) for j in range(k)).sum(1)
            est = animals_from_tracks(c, ln * k); out[(ln, k)].append((((est <= 5) | (est >= 20)).sum(), len(c)))
    return [pm(out[a], 100) for a in LONGS]


by_len = [[ln * k / 1000, k, *row] for (ln, k), row in zip(LONGS, zip(*[by_length(t) for t in TURNS]))]


# ---- 書き出し ----
dump({"tracks_mean_formula": r4(tracks_by_formula()), "animals_per_track": r4(animals_from_tracks(1)),
      "main": {str(int(t)): main[t] for t in TURNS}, "remake5": {str(int(t)): remake[t] for t in TURNS},
      "remake5_together_100000": {str(int(t)): pooled[t] for t in TURNS}, "scattered_formula": scattered(),
      "settings": {c: {str(int(t)): v[t] for t in TURNS} for c, v in sett.items()}, "straight_0deg": zero,
      "line_length_either": [{"km": a[0], "lines": a[1], "10": a[2], "25": a[3], "60": a[4]} for a in by_len]})
write_csv(RES / "settings.csv", ["置き方", "向きの変わり方（度）"] + [f"{k}{s}" for k in KEYS for s in ("", "_pm")],
          [[c, int(t)] + [x for k in KEYS for x in v[t][k]] for c, v in [("主な値", main)] + list(sett.items()) for t in TURNS])
write_csv(RES / "line_length.csv", ["線の長さの合計（km）", "線の本数"] + [f"either_{int(t)}{s}" for t in TURNS for s in ("", "_pm")],
          [[a[0], a[1]] + a[2] + a[3] + a[4] for a in by_len])
write_csv(DATA / "nights_by_tracks.csv", ["跡の本数", "見込みの匹数"] + [f"晩の割合_{int(t)}度（%）" for t in TURNS],
          [[k, r4(animals_from_tracks(k))] + [r4(100 * hist[t][k] / N) for t in TURNS] for k in range(41)])


# ---- 図 ----
fig, axs = plt.subplots(1, 3, figsize=(13.2, 4.7))
for ax, t in zip(axs, TURNS):
    w = next(blocks(SEED, BLOCK, turn=t)); c = crossings(w); tab = table(c, w)
    ok = np.nonzero(tab.sum(1) == 2)[0]; night = int(ok[np.argmin(abs(w["sum"][ok].sum(1) - 15000))])
    who = int(np.argmax(tab[night])); draw_night(ax, w, night, [PURPLE if a == who else GRAY for a in range(ANIMALS)], lw=1.2)
    ax.plot([0, LINE], [0, 0], color=INK, lw=5, solid_capstyle="butt", clip_on=False, zorder=5)
    k = c["night"] == night; ax.plot(c["x"][k] % WIDE, np.zeros(k.sum()), "o", color=BROWN, ms=9, clip_on=False, zorder=6)
    ax.set_title(f"{NAME[t]}\n{night + 1}晩め：跡2本、線に付けたのは{(tab[night] > 0).sum()}匹", fontsize=11)
h = [plt.Line2D([], [], color=INK, lw=5), plt.Line2D([], [], color=BROWN, marker="o", ls="", ms=8), plt.Line2D([], [], color=PURPLE), plt.Line2D([], [], color=GRAY)]
fig.legend(h, ["人が歩く線（1km）", "線を横切った所", "線に跡を付けた1匹", "ほかの動物"], loc="upper center", bbox_to_anchor=(.5, .03), ncol=4, frameon=False, fontsize=10); fig.subplots_adjust(wspace=.3)
save(fig, "a4005_one_night.png", SRC + "。始めの500晩のうち、跡が平均（2.39本）に近い2本で、歩いた長さの合計がいちばん平均に近い晩", y=-0.06)

fig, axs = plt.subplots(3, 1, figsize=(8.6, 8.2), sharex=True, constrained_layout=True)
for ax, t in zip(axs, TURNS):
    v = 100 * hist[t] / N; k = np.arange(11); y = np.r_[v[:10], v[10:].sum()]
    out = (k <= 1) | (k >= 5)
    ax.bar(k[out], y[out], color=COL[t], label="5匹以下か20匹以上と出る晩"); ax.bar(k[~out], y[~out], color="white", edgecolor=COL[t], hatch="//", label="その間")
    for a, b in zip(k, y): ax.text(a, b + .7, t1(b), ha="center", fontsize=9)
    ax.set_ylim(0, 50); ax.set_ylabel("晩の割合（%）"); ax.set_title(f"{NAME[t]}：外れる晩は合わせて {t1(main[t]['either'][0])}%", fontsize=12, loc="left"); ax.legend(frameon=False, fontsize=9)
ax.set_xticks(k, [f"{i}本\n{t1(animals_from_tracks(i))}匹" for i in range(10)] + ["10本\n以上"]); ax.set_xlabel("線を横切った跡の数と、そこから見込む匹数（本当は10匹）")
save(fig, "a4005_estimates.png", SRC + "。2万晩ずつ")

fig, ax = plt.subplots(figsize=(8.6, 4.8))
for i, t in enumerate(TURNS):
    ax.plot([a[0] for a in by_len], [a[2 + i][0] for a in by_len], "o-", color=COL[t], label=NAME[t])
    ax.plot(1, main[t]["either"][0], "o", ms=12, mfc="none", mec=INK)
ax.axhline(10, color=INK, ls=":", lw=1); ax.text(.05, 11, "1割", ha="left", fontsize=9)
ax.set_ylim(0, 100); ax.set_xlim(0, 8.2); ax.set_xlabel("線の長さの合計（km）。4・6・8kmは、2kmの線を2・3・4本、同じ間で並べる"); ax.set_ylabel("5匹以下か20匹以上と出る晩（%）")
ax.plot([], [], "o", ms=12, mfc="none", mec=INK, ls="", label="主な場（1km）"); ax.legend(frameon=False, fontsize=10)
ax.set_title("線を延ばすと大きく外れる晩は減るが、なめらかには減らない")
save(fig, "a4005_line_length.png", SRC)
