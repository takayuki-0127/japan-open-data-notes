"""3581 本の厚さが平均の5割ばらつくと、最初に段があふれるのは何冊早まるか（棚の空き）

共通の場（場の種3573）の本に、厚さを足して数える。厚さの乱数の種は [3581, 0]。数えるのは、最初に段があふれるまで。
"""
import csv, json, time
from common import *

REMAKE = [357301, 357302, 357303, 357304, 357305]    # 場を作り直す5通りの種
KINDS = {"even": "均等な増え方", "weak": "偏りを弱く（2割の分野に35%）", "strong": "偏りを強く（2割の分野に65%）", "lump": "よく増える4分野が隣どうしに続く",
         "scatter": "よく増える所が20か所に散らばる", "change": "400冊のあと別の4分野に入れかわる", "start60": "始めの詰めを60%に"}
SRC = "出典：作成者が置いた架空の棚（乱数の種 3573）"


def write_csv(path, rows):
    with open(path, "w", encoding="utf-8", newline="") as h:
        w = csv.writer(h, lineterminator="\n"); w.writerow(rows[0].keys())
        for r in rows:
            w.writerow([f"{x:.6f}" if isinstance(x, float) else x for x in r.values()])


def dump(path, out):
    with open(path, "w", encoding="utf-8") as h:
        json.dump(out, h, ensure_ascii=False, indent=1)


def check():
    got = rounded(field_check())
    assert got == FIELD_EXPECTED
    return {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}


def places(kind="base", seed=FIELD_SEED):
    """増える本の番号の場所［棚×1,200冊］。kind で増え方の置き方を1つだけ変える"""
    order, u = draw_field(seed)
    if kind == "even":
        return u
    if kind == "lump":
        s = np.argsort(order, 1)[:, 0] % (FIELDS - HOT + 1); w = np.full(order.shape, (1 - HOT_SHARE) / (FIELDS - HOT))
        np.put_along_axis(w, s[:, None] + np.arange(HOT), HOT_SHARE / HOT, 1); return number_place(u, w)
    if kind == "scatter":
        o = np.random.default_rng([seed, 2]).random((SHELVES, 100)).argsort(1); w = np.full(o.shape, (1 - HOT_SHARE) / 80)
        np.put_along_axis(w, o[:, :20], HOT_SHARE / 20, 1); return number_place(u, w)
    if kind == "change":
        x = number_place(u, field_weight(order)); x[:, 400:] = number_place(u[:, 400:], field_weight(order, skip=HOT)); return x
    return number_place(u, field_weight(order, share={"weak": .35, "strong": .65}.get(kind, HOT_SHARE)))


def setting(kind="base", seed=FIELD_SEED):
    """番号の場所・入れる場所（800冊分）・始めの冊数"""
    start = 2400 if kind == "start60" else START; x = places(kind, seed)
    return x, insert_rank(x[:, :ADD], start), start


def extra_seed(seed):
    """場面で引く乱数の2つ目の数。場を作り直すときは 101〜105"""
    return 0 if seed == FIELD_SEED else 100 + seed - 357300


def ends(x):
    return {"p10": float(q_inv(x, .1)), "median": float(q_inv(x, .5)), "p90": float(q_inv(x, .9)), "min": float(np.min(x)), "max": float(np.max(x))}


def span(rows, key):
    v = [r[key][0] for r in rows.values()]
    return [min(v), max(v)]


def num(v, nd=1):
    return f"{round_half_up(v, nd):,.{nd}f}"


def pct(b):
    return [100 * v for v in b]


def bars(ax, x, v, width=.55, nd=1, unit="", size=10, up=None, **kw):
    """幅の線と数字を付けた棒。v は（平均・幅の下・幅の上）の列"""
    ax.bar(x, [i[0] for i in v], width, **kw)
    ax.errorbar(x, [i[0] for i in v], [[i[0] - i[1] for i in v], [i[2] - i[0] for i in v]], fmt="none", ecolor=INK, elinewidth=1, capsize=3)
    up = max(i[2] for i in v) * .02 if up is None else up
    for i, t in zip(x, v):
        ax.text(i, t[2] + up, num(t[0], nd) + unit, ha="center", va="bottom", fontsize=size)


def side_bars(ax, names, v, colors, nd=1, unit=""):
    """置き方を縦に並べた横の棒"""
    y = np.arange(len(names))[::-1]
    ax.barh(y, [i[0] for i in v], .6, color=colors)
    ax.errorbar([i[0] for i in v], y, xerr=[[i[0] - i[1] for i in v], [i[2] - i[0] for i in v]], fmt="none", ecolor=INK, elinewidth=1, capsize=2.5)
    top = max(i[2] for i in v)
    for a, t in zip(y, v):
        ax.text(t[2] + top * .015, a, num(t[0], nd) + unit, va="center", fontsize=9)
    ax.set_yticks(y); ax.set_yticklabels(names, fontsize=9.5); ax.set_xlim(0, top * 1.16)


SPREADS = (.1, .2, .3, .4, .5, .7)


def first_long(r, first, w0, w1, width=CAP):
    """厚さのある本で、最初に段があふれるのは何冊目か。w0：始めの本の厚さ［棚×冊］（番号順）、w1：増える本の厚さ。
    返り値の2つ目は、足す前から長さを超えている段のある棚"""
    R, N = r.shape; n = np.array(np.broadcast_to(first, (R, np.shape(first)[-1])), np.int64); T = n.shape[1]; rows = np.arange(R); t = np.arange(T)
    c = np.concatenate([np.zeros((R, 1)), np.cumsum(w0, 1)], 1); e = np.concatenate([np.zeros((R, 1), np.int64), np.cumsum(n, 1)], 1)
    L = np.take_along_axis(c, e[:, 1:], 1) - np.take_along_axis(c, e[:, :-1], 1); out = np.full(R, N + 1); live = np.ones(R, bool); begin = (L > width + 1e-9).any(1)
    for i in range(N):
        cum = np.cumsum(n, 1); p = r[:, i:i + 1]; a = (cum < p).sum(1); b = np.minimum((cum <= p).sum(1), T - 1)
        ok = (L + w1[:, i:i + 1] <= width + 1e-9) & (t >= a[:, None]) & (t <= b[:, None]); fit = ok.any(1)
        out[live & ~fit] = i + 1; live &= fit; k = ok.argmax(1); n[rows[live], k[live]] += 1; L[rows[live], k[live]] += w1[live, i]
        if not live.any():
            break
    return out, begin


def thick(seed, sd, start):
    """本の厚さ：平均1・標準偏差 sd の、右に長い山の形。始めの本、足す本の順に引く"""
    s = np.sqrt(np.log(1 + sd * sd)); z = np.random.default_rng([3581, extra_seed(seed)]).standard_normal((SHELVES, start + ADD)); w = np.exp(s * z - s * s / 2)
    return w[:, :start], w[:, start:]


def same_length(w0):
    """始めの本を、厚さの合計が段ごとにほぼ同じになるように分けた冊数"""
    c = np.cumsum(w0, 1)
    return np.stack([np.diff(np.r_[0, np.searchsorted(v, v[-1] * np.arange(1, TIERS) / TIERS), w0.shape[1]]) for v in c])


def naive(x, w0, w1, got, shelves=30):
    """別の作り：番号の並んだ段ごとの一覧に1冊ずつ入れ、毎回その段の厚さを足し直す"""
    same = 0
    for q in range(shelves):
        tier = [[(28 * k + j + 1) / START for j in range(28)] for k in range(TIERS)]; wide = [[float(w0[q, 28 * k + j]) for j in range(28)] for k in range(TIERS)]; ans = ADD + 1
        for i in range(ADD):
            v = x[q, i]; a = max([k for k in range(TIERS) if tier[k][0] <= v], default=0)
            can = [a] + ([a + 1] if v >= tier[a][-1] and a + 1 < TIERS else [])
            can = [k for k in can if sum(wide[k]) + w1[q, i] <= CAP + 1e-9]
            if not can:
                ans = i + 1; break
            k = can[0]; j = sum(g <= v for g in tier[k]); tier[k].insert(j, v); wide[k].insert(j, float(w1[q, i]))
        same += int(ans == got[q])
    return {"shelves": shelves, "same": same}


def scene(kind="base", seed=FIELD_SEED):
    x, r, start = setting(kind, seed); one = np.ones((SHELVES, start)), np.ones((SHELVES, ADD))
    f0, _ = first_long(r, even_start(start), *one); w0, w1 = thick(seed, .5, start); f, bg = first_long(r, even_start(start), w0, w1)
    return {"equal": mean_band(f0), "thick": mean_band(f), "earlier": mean_band(f0 - f), "ratio": ratio_band(f, f0), "begin_over_pct": 100 * float(bg.mean())}, (x, r, start, f0, f, w0, w1, one)


def main():
    t0 = time.time(); out = {"field_check": check()}; res, (x, r, start, f0, f, w0, w1, one) = scene()
    assert (f0 == first_full(put_books(r, even_start())[0])).all()      # 厚さを全部1にすると、共通の場と同じ
    out["main"] = res | {"reverse_shelves": int((f >= f0).sum()), "earlier_dist": ends(f0 - f), "first_dist_equal": ends(f0), "first_dist_thick": ends(f)}
    rows = []
    for sd in SPREADS:
        a, b = thick(FIELD_SEED, sd, start); g, bg = first_long(r, even_start(), a, b)
        rows.append(dict(spread_pct=int(round(100 * sd)), first=mean_band(g), earlier=mean_band(f0 - g), begin_over_pct=100 * float(bg.mean())))
    out["by_spread"] = rows
    fl = same_length(w0); g, bg = first_long(r, fl, w0, w1); a, _ = first_long(r, even_start(), w0, one[1]); b, _ = first_long(r, even_start(), one[0], w1)
    out["split"] = {"same_length": {"first": mean_band(g), "earlier": mean_band(f0 - g), "begin_over_pct": 100 * float(bg.mean()), "books_per_tier_min_max": [int(fl.min()), int(fl.max())]},
                    "same_length_gain": mean_band(g - f),
                    "only_start_varies": {"first": mean_band(a), "earlier": mean_band(f0 - a)}, "only_added_varies": {"first": mean_band(b), "earlier": mean_band(f0 - b)}}
    L = np.add.reduceat(w0, np.arange(0, START, 28), 1); out["start_length"] = {"mean": float(L.mean()), "p10": float(q_inv(L, .1)), "p90": float(q_inv(L, .9)), "longest_mean": float(L.max(1).mean()), "shelf1_min_max": [float(L[0].min()), float(L[0].max())]}
    out["remake"] = {str(s): scene(seed=s)[0] for s in REMAKE}; out["remake_span"] = {k: span(out["remake"], k) for k in ("equal", "thick", "earlier", "ratio")}
    out["cases"] = {k: scene(k)[0] for k in KINDS}
    out["naive"] = naive(x, w0, w1, f); dump(RES / "a3581_main.json", out)

    flat = lambda name, v: dict(name=name, equal=v["equal"][0], thick=v["thick"][0], earlier=v["earlier"][0], earlier_low=v["earlier"][1], earlier_high=v["earlier"][2], ratio=v["ratio"][0], begin_over_pct=v["begin_over_pct"])
    write_csv(RES / "cases.csv", [flat("主な置き方", out["main"])] + [flat(n, out["cases"][k]) for k, n in KINDS.items()] + [flat(f"作り直し（種 {s}）", out["remake"][str(s)]) for s in REMAKE])
    write_csv(RES / "by_spread.csv", [dict(spread_pct=q["spread_pct"], first=q["first"][0], earlier=q["earlier"][0], earlier_low=q["earlier"][1], earlier_high=q["earlier"][2], begin_over_pct=q["begin_over_pct"]) for q in rows])
    write_csv(DATA / "shelves_first_full.csv", [dict(shelf=i + 1, equal=int(f0[i]), thick50=int(f[i]), same_length=int(g[i])) for i in range(SHELVES)])
    write_csv(DATA / "shelf1_start_length.csv", [dict(tier=i + 1, length=float(v)) for i, v in enumerate(L[0])])

    # 図1：何冊目であふれるか
    fig, ax = plt.subplots(figsize=(8.2, 4.7)); v = [out["main"]["equal"], out["main"]["thick"], out["split"]["same_length"]["first"]]
    for i, kw in enumerate((dict(color=BLUE, label="厚さがそろう"), dict(color=ORANGE, label="厚さが5割ばらつく"), dict(color="white", edgecolor=ORANGE, hatch="//", label="厚さが5割ばらつく・始めを厚さの合計でそろえる"))):
        bars(ax, [i], [v[i]], nd=1, up=6, **kw)
    for i, k in ((0, "equal"), (1, "thick")):
        ax.scatter([i + .36] * 5, [q[k][0] for q in out["remake"].values()], color=GRAY, s=16, label="作り直し5通り" if i == 0 else None)
    ax.set_xticks(range(3)); ax.set_xticklabels(["そろう厚さ\n（始めは1段28冊）", "5割ばらつく\n（始めは1段28冊）", "5割ばらつく\n（始めは厚さの合計が同じ）"]); ax.set_ylim(0, 430); ax.set_ylabel("最初に段があふれるのは何冊目か（平均）")
    ax.legend(frameon=False, fontsize=9, loc="upper right"); ax.set_title("厚さが5割ばらつくと、この場では早くあふれる", fontsize=12.5)
    save(fig, "a3581_first_full.png", SRC + "。棚1,000通りの平均。細い線は幅")

    # 図2：ばらつきの大きさと早まり
    fig, ax = plt.subplots(figsize=(8.2, 4.6)); xs = [q["spread_pct"] / 10 for q in rows]; e = [q["earlier"] for q in rows]
    ax.errorbar(xs, [i[0] for i in e], [[i[0] - i[1] for i in e], [i[2] - i[0] for i in e]], color=ORANGE, ecolor=INK, elinewidth=1, capsize=3, marker="o", lw=2, label="早まった冊数（平均と幅）")
    for a, i in zip(xs, e):
        ax.text(a - .08, i[2] + 5, num(i[0], 1), ha="center", fontsize=9.5)
    ax.set_xlim(0, 7.6); ax.set_ylim(0, 215); ax.set_xticks(range(0, 8)); ax.set_xticklabels([f"{i}割" if i else "0" for i in range(8)]); ax.set_xlabel("厚さのばらつき（標準偏差÷平均）"); ax.set_ylabel("厚さのそろった本より早まる冊数")
    ax.legend(frameon=False, fontsize=9.5, loc="upper left"); ax.set_title("早まる冊数は、ばらつきの大きさで19.6冊から183.6冊まで動く", fontsize=12.5)
    assert num(e[0][0]) == "19.6" and num(e[-1][0]) == "183.6"
    save(fig, "a3581_by_spread.png", SRC + "。棚1,000通りの平均。本の厚さの種 3581")

    # 図3：棚ごとの早まり
    fig, ax = plt.subplots(figsize=(8.2, 4.4)); d = f0 - f; edge = np.arange(-160, 341, 20)
    ax.hist(d[d > 0], bins=edge + 1, color=LIGHT, edgecolor="white", label=f"早まる（{int((d > 0).sum())}通り）"); ax.hist(d[d <= 0], bins=edge + 1, color=BROWN, edgecolor="white", label=f"遅いか同じ（{int((d <= 0).sum())}通り）")
    ax.axvline(d.mean(), color=ORANGE, lw=2, label=f"平均 {num(d.mean(), 2)}冊"); ax.set_xlabel("厚さのそろった本より早まった冊数（マイナスは遅い）"); ax.set_ylabel("棚の数（1,000通りのうち）"); ax.set_ylim(0, 175)
    ax.legend(frameon=False, fontsize=9.5, loc="upper left"); ax.set_title("棚ごとに見ると、厚さがばらついても早まらない棚がある", fontsize=12.5)
    save(fig, "a3581_each_shelf.png", SRC + "。本の厚さの種 3581、ばらつき5割")

    # 図4：置き方を変える
    fig, ax = plt.subplots(figsize=(8.6, 4.4)); names = ["主な置き方"] + list(KINDS.values()); v = [out["main"]["earlier"]] + [out["cases"][k]["earlier"] for k in KINDS]
    side_bars(ax, names, v, [ORANGE] + [GRAY] * 7, unit="冊"); ax.set_xlabel("厚さが5割ばらつくと早まる冊数（平均）"); ax.set_title("どの置き方でも早まるが、冊数は増え方で変わる", fontsize=12.5)
    save(fig, "a3581_cases.png", SRC + "。棚1,000通りの平均。細い線は幅")
    print("done", round(time.time() - t0, 1), "cpu", round(time.process_time(), 1))


if __name__ == "__main__":
    main()
