"""3582 10冊足すごとに3冊を抜くと、ずらす本の合計は抜かないときの何割になるか（棚の空き）

共通の場（場の種3573）で、10冊入れるごとに棚の本から同じ確率で3冊を選んで抜く。抜く本の乱数の種は [3582, 0]。
同じ800冊を足す比べと、同じ90%まで足し続ける比べの両方を数える。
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


SAME_END = 1140          # 3割を抜きながら、抜かない棚と同じ90%まで足すときの冊数（342冊を抜いて3,598冊）
BLOCK = 60


class Row:
    """番号順の並びのどこに本があるか［棚×場所］。区切りごとの冊数も持ち、番号の小さい本の数と、k 番目の本の場所を早く数える"""

    def __init__(self, R, size):
        self.b = -(-size // BLOCK); self.on = np.zeros((R, self.b, BLOCK), bool); self.n = np.zeros((R, self.b), np.int64); self.rows = np.arange(R)
        self.tb, self.ti = np.arange(self.b), np.arange(BLOCK)

    def flip(self, p, value):
        self.on[self.rows, p // BLOCK, p % BLOCK] = value; self.n[self.rows, p // BLOCK] += 1 if value else -1

    def smaller(self, p):
        b = p // BLOCK
        return (self.n * (self.tb < b[:, None])).sum(1) + (self.on[self.rows, b] & (self.ti < (p % BLOCK)[:, None])).sum(1)

    def kth(self, k):
        c = np.cumsum(self.n, 1); b = (c <= k[:, None]).sum(1); left = k - (c[self.rows, b] - self.n[self.rows, b])
        return b * BLOCK + (np.cumsum(self.on[self.rows, b], 1) <= left[:, None]).sum(1)


def remove_run(x, start, take, seed, every=10, adds=ADD, only_added=False):
    """every 冊入れるごとに take 冊を抜く。抜く本は棚にある本（only_added なら足した本だけ）から同じ確率で選ぶ。
    返り値：ずらした数［棚×冊目］、終わりの冊数、抜いた本の通し番号（start より小さければ始めの本）［棚×抜いた本］"""
    R = len(x); x = x[:, :adds]; key = np.concatenate([np.broadcast_to(np.arange(1, start + 1) / start, (R, start)), x], 1); o = np.argsort(key, 1, kind="stable")
    pos = np.empty_like(o); np.put_along_axis(pos, o, np.broadcast_to(np.arange(o.shape[1]), o.shape), 1)
    here, added = Row(R, o.shape[1]), Row(R, o.shape[1])
    for i in range(start):
        here.flip(pos[:, i], True)
    n = np.array(np.broadcast_to(even_start(start), (R, TIERS)), np.int64); rows = np.arange(R); q = 0
    u = np.random.default_rng(seed).random((R, adds // every * take)); mv = np.zeros((R, adds), np.int32); gone = np.zeros(u.shape, np.int64)
    for i in range(adds):
        p = pos[:, start + i]; a, _, n = put_books(here.smaller(p)[:, None], n); mv[:, i] = a[:, 0]; here.flip(p, True); added.flip(p, True)
        if (i + 1) % every == 0:
            for _ in range(take):
                pool = added if only_added else here; k = np.floor(u[:, q] * pool.n.sum(1)).astype(np.int64)
                j = pool.kth(k); rk = here.smaller(j); n[rows, (np.cumsum(n, 1) <= rk[:, None]).sum(1)] -= 1
                gone[:, q] = o[rows, j]; q += 1; here.flip(j, False); own = gone[:, q - 1] >= start
                added.on[rows[own], j[own] // BLOCK, j[own] % BLOCK] = False; added.n[rows[own], j[own] // BLOCK] -= 1
    return mv, n, gone


def naive(x, u, got, shelves=5):
    """別の作り：番号の並んだ段ごとの一覧に1冊ずつ入れ、送り、10冊ごとに3冊を抜く"""
    same = []
    for q in range(shelves):
        tier = [[(28 * k + j + 1) / START for j in range(28)] for k in range(TIERS)]; count = 0; d = 0
        for i in range(ADD):
            v = x[q, i]; has = [k for k in range(TIERS) if tier[k]]; a = max([k for k in has if tier[k][0] <= v], default=has[0]); b = a
            if tier[a][-1] <= v:
                b = min([k for k in has if k > a], default=a)
            can = [k for k in range(a, b + 1) if len(tier[k]) < CAP]
            if can:
                k = can[0]; tier[k].append(v); tier[k].sort()
            else:
                room = [k for k in range(TIERS) if len(tier[k]) < CAP]; e = min([k for k in room if k > b], default=10 ** 6); f = max([k for k in room if k < a], default=-10 ** 6)
                if e - b <= a - f:                       # 後ろへ送る：b の段に入れて、あふれた最後の本を次の段の頭へ
                    tier[b].append(v); tier[b].sort()
                    for k in range(b, e):
                        tier[k + 1].insert(0, tier[k].pop()); count += 1
                else:                                    # 前へ送る：a の段に入れて、あふれた最初の本を前の段の終わりへ
                    tier[a].append(v); tier[a].sort()
                    for k in range(a, f, -1):
                        tier[k - 1].append(tier[k].pop(0)); count += 1
            if (i + 1) % 10 == 0:
                for _ in range(3):
                    k = int(np.floor(u[q, d] * sum(map(len, tier)))); d += 1; t = 0
                    while k >= len(tier[t]):
                        k -= len(tier[t]); t += 1
                    tier[t].pop(k)
        same.append([count, int(got[q])])
    return {"shelves": shelves, "same": sum(a == b for a, b in same), "naive_and_main": same}


def scene(kind="base", seed=FIELD_SEED):
    x, r, start = setting(kind, seed); sd = [3582, extra_seed(seed)]; a, _, _ = put_books(r, even_start(start)); b, n, gone = remove_run(x, start, 3, sd)
    c, m, _ = remove_run(x, start, 3, sd, adds=SAME_END); p, q, s = total_moved(a), total_moved(b), c.sum(1); assert (n.sum(1) == start + 560).all() and (m.sum(1) == start + 798).all()
    res = {"none": mean_band(p), "take3": mean_band(q), "pct": pct(ratio_band(q, p)), "first_none": mean_band(first_full(a)), "first_take3": mean_band(first_full(b)),
           "same_end": mean_band(s), "same_end_pct": pct(ratio_band(s, p)), "more_shelves": int((q >= p).sum()), "same_end_less_shelves": int((s <= p).sum())}
    return res, (x, start, a, b, c, gone, p, q, s, sd)


def main():
    t0 = time.time(); out = {"field_check": check()}; res, (x, start, a, b, c, gone, p, q, s, sd) = scene(); assert (remove_run(x, start, 0, 0)[0] == a).all()   # 1冊も抜かなければ共通の場と同じ
    out["main"] = res | {"end_books": START + 560, "same_end_books": START + 798, "per_book": [float(v.mean()) for v in (a, b, c)],
                         "first_later": mean_band(first_full(b) - first_full(a)), "none_560": mean_band(total_moved(a, 560)), "pct_vs_560": pct(ratio_band(q, total_moved(a, 560))),
                         "same_end_dist_pct": ends(100 * s[p > 0] / p[p > 0])}
    takes = {}
    for t in (1, 5):
        takes[t] = total_moved(remove_run(x, start, t, sd)[0])
    out["by_take"] = [dict(take=t, removed=80 * t, end_books=START + ADD - 80 * t, moved=mean_band(v), pct=pct(ratio_band(v, p))) for t, v in ((0, p), (1, takes[1]), (3, q), (5, takes[5]))]
    w = total_moved(remove_run(x, start, 3, sd, only_added=True)[0]); out["only_added"] = {"moved": mean_band(w), "pct": pct(ratio_band(w, p))}
    # 抜いた本が、よく増える4分野の本だったか
    order, _ = draw_field(); hot = np.zeros((SHELVES, FIELDS), bool); np.put_along_axis(hot, order[:, :HOT], True, 1)
    place = np.where(gone < START, gone / START, np.take_along_axis(x, np.maximum(gone - START, 0), 1)); fld = np.minimum((place * FIELDS).astype(int), FIELDS - 1)
    came = np.take_along_axis(hot, np.minimum((x[:, :ADD] * FIELDS).astype(int), FIELDS - 1), 1); left = np.take_along_axis(hot, fld, 1)
    out["hot_fields"] = {"added_in_hot": float(came.sum(1).mean()), "added_in_hot_pct": 100 * float(came.mean()), "removed_in_hot": float(left.sum(1).mean()), "removed_in_hot_pct": 100 * float(left.mean())}
    out["by_added"] = [dict(added=k, none=float(total_moved(a, k).mean()) if k <= ADD else None, take3=float((b if k <= ADD else c)[:, :k].sum(1).mean()), fill_none=(START + k) / 40 if k <= ADD else None, fill_take3=(START + k - k // 10 * 3) / 40) for k in list(range(100, 1101, 100)) + [SAME_END]]
    out["join_at_800"] = {"to_800": float(q.mean()), "to_1140": float(c[:, :ADD].sum(1).mean())}    # 図2と by_added で800冊の前後をつなぐ2つの計算の、800冊での値
    out["remake"] = {str(e): scene(seed=e)[0] for e in REMAKE}; out["remake_span"] = {k: span(out["remake"], k) for k in ("none", "take3", "pct", "same_end", "same_end_pct", "first_none", "first_take3")}
    out["cases"] = {k: scene(k)[0] for k in KINDS}
    out["naive"] = naive(x, np.random.default_rng(sd).random((SHELVES, 240)), q); dump(RES / "a3582_main.json", out)

    flat = lambda name, v: dict(name=name, none=v["none"][0], take3=v["take3"][0], pct=v["pct"][0], pct_low=v["pct"][1], pct_high=v["pct"][2], same_end=v["same_end"][0], same_end_pct=v["same_end_pct"][0], same_end_pct_low=v["same_end_pct"][1], same_end_pct_high=v["same_end_pct"][2],
                                more_shelves=v["more_shelves"], same_end_less_shelves=v["same_end_less_shelves"])
    write_csv(RES / "cases.csv", [flat("主な置き方", out["main"])] + [flat(n, out["cases"][k]) for k, n in KINDS.items()] + [flat(f"作り直し（種 {e}）", out["remake"][str(e)]) for e in REMAKE])
    write_csv(RES / "by_added.csv", [{k: "" if v is None else v for k, v in e.items()} for e in out["by_added"]])
    write_csv(DATA / "shelves_moved.csv", [dict(shelf=i + 1, none=int(p[i]), take3=int(q[i]), take3_same_end=int(s[i])) for i in range(SHELVES)])

    # 図1：同じ800冊なら半分、同じ90%までなら2倍
    fig, ax = plt.subplots(figsize=(8.2, 4.8)); v = [res["none"], res["take3"], res["same_end"]]
    for i, kw in enumerate((dict(color=BLUE, label="抜かない"), dict(color=ORANGE, label="10冊ごとに3冊抜く"), dict(color=BROWN, label="10冊ごとに3冊抜く・同じ90%まで足す"))):
        bars(ax, [i], [v[i]], nd=1, up=35, unit="冊", **kw)
    for i, k in enumerate(("none", "take3", "same_end")):
        ax.scatter([i + .36] * 5, [e[k][0] for e in out["remake"].values()], color=GRAY, s=16, label="作り直し5通り" if i == 0 else None)
    ax.set_xticks(range(3)); ax.set_xticklabels(["抜かない\n800冊足す（終わり90%）", "3冊抜く\n800冊足す（終わり84%）", "3冊抜く\n1,140冊足す（終わり90%）"]); ax.set_ylim(0, 1700); ax.set_ylabel("ずらす本の合計（冊、平均）")
    ax.legend(frameon=False, fontsize=9.5, loc="upper left"); ax.set_title("同じ800冊なら約5割に減るが、同じ90%まで足すと約2倍", fontsize=12.5)
    save(fig, "a3582_half_or_double.png", SRC + "。棚1,000通りの平均。細い線は幅。抜く本の種 3582")

    # 図2：足していくあいだのずらす本
    fig, ax = plt.subplots(figsize=(8.2, 4.6)); g = np.cumsum(a, 1).mean(0); h = np.cumsum(c, 1).mean(0); h[:ADD] = np.cumsum(b, 1).mean(0)    # 800冊までは主な比べと同じ引き方の値
    ax.plot(np.arange(1, ADD + 1), g, color=BLUE, lw=2, label="抜かない"); ax.plot(np.arange(1, SAME_END + 1), h, color=ORANGE, lw=2, label="10冊ごとに3冊抜く")
    ax.scatter([ADD], [g[-1]], color=BLUE, zorder=3); ax.scatter([ADD], [h[ADD - 1]], color=ORANGE, zorder=3); ax.scatter([SAME_END], [h[-1]], color=BROWN, zorder=3)
    ax.text(ADD - 15, g[-1] + 25, f"800冊・90%\n{num(g[-1])}冊", ha="right", fontsize=9.5); ax.text(ADD + 25, h[ADD - 1] - 90, f"800冊・84%\n{num(h[ADD - 1])}冊", fontsize=9.5); ax.text(SAME_END - 25, h[-1] - 30, f"1,140冊・90%\n{num(h[-1])}冊", ha="right", fontsize=9.5)
    ax.set_xlim(0, 1200); ax.set_ylim(0, 1550); ax.set_xlabel("足した本の数（冊）"); ax.set_ylabel("ずらした本の合計（冊、平均）"); ax.legend(frameon=False, fontsize=9.5, loc="upper left")
    ax.set_title("抜く棚は増え方が遅れるが、足し続ければ抜かない棚を超える", fontsize=12.5)
    save(fig, "a3582_by_added.png", SRC + "。棚1,000通りの平均。抜く本の種 3582\n抜く棚の線は、800冊までの計算と1,140冊までの計算（抜く本の乱数を別に引く）を800冊の所でつないでいる")

    # 図3：抜く冊数
    fig, ax = plt.subplots(figsize=(8.2, 4.4)); e = out["by_take"]
    bars(ax, [0], [e[0]["pct"]], unit="%", up=2, color=BLUE, label="抜かない（100%とする）"); bars(ax, [1, 2, 3], [k["pct"] for k in e[1:]], unit="%", up=2, color=ORANGE, label="抜く本を棚の全部から選ぶ"); bars(ax, [4], [out["only_added"]["pct"]], unit="%", up=2, color="white", edgecolor=ORANGE, hatch="//", label="抜く本を足した本だけから選ぶ")
    ax.set_xticks(range(5)); ax.set_xticklabels(["0冊", "1冊", "3冊", "5冊", "3冊\n（足した本だけから）"]); ax.set_xlabel("10冊足すごとに抜く冊数"); ax.set_ylabel("抜かないときを100%としたずらす本"); ax.set_ylim(0, 132); ax.set_yticks(range(0, 101, 20))
    ax.legend(frameon=False, fontsize=9.5, loc="upper right"); ax.set_title("同じ800冊を足すあいだのずらす本：抜く冊数と、選び方で変わる", fontsize=12.5)
    save(fig, "a3582_by_take.png", SRC + "。棚1,000通りの平均。細い線は幅。抜く本の種 3582", y=-.07)

    # 図4：置き方を変える
    fig, axes = plt.subplots(1, 2, figsize=(11.4, 4.4), sharey=True); names = ["主な置き方"] + list(KINDS.values())
    for ax, k, col, tt in ((axes[0], "pct", ORANGE, "同じ800冊を足す"), (axes[1], "same_end_pct", BROWN, "3冊抜くほうだけ1,140冊足す（詰めがそろう）")):
        side_bars(ax, names, [out["main"][k]] + [out["cases"][j][k] for j in KINDS], [col] + [GRAY] * 7, unit="%"); ax.axvline(100, color=BLUE, lw=1.4, ls="--", label="抜かない棚（100%）"); ax.set_title(tt, fontsize=11.5); ax.set_xlabel("抜かないときを100%としたずらす本")
        ax.set_xlim(0, 125 if k == "pct" else 480)
    axes[1].legend(frameon=False, fontsize=9, loc="upper right")
    save(fig, "a3582_cases.png", SRC + "。棚1,000通りの平均。細い線は幅。抜く本の種 3582")
    print("done", round(time.time() - t0, 1), "cpu", round(time.process_time(), 1))


if __name__ == "__main__":
    main()
