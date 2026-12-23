"""3577 空の段を10段残すとき、10段ごとに1つずつ散らすのと、棚の終わりに10段まとめるのとで、ずらす本の合計はどちらが何倍多いか（棚の空き）

2,800冊を残りの90段に入れ、空の段10段の場所だけを変える。空の段の数・ほかの段の空き・足す本は同じ。
ずらす本を、あふれた本の数と、あふれた1回に送る本の数に分けて数える。
"""
import csv, json, time
import matplotlib.ticker
from bisect import bisect_right
from common import *

REMAKE = (357301, 357302, 357303, 357304, 357305)    # 場を作り直す5通りの種
KINDS = (("均等に増える", "even"), ("偏りを弱く（35%）", "weak"), ("偏りを強く（65%）", "strong"), ("よく増える4分野が隣どうし", "lump"),
         ("よく増える所が20か所に散らばる", "scatter"), ("400冊のあと分野が入れかわる", "change"), ("始めの詰め60%", "start60"))


def places(kind="base", seed=FIELD_SEED):
    """増える本の番号の場所［棚×1,200冊］と、よく増える分野の並び。kind は確かめの置き方"""
    order, u = draw_field(seed)
    if kind == "even":
        return u, order
    if kind == "lump":                 # よく増える4つの分野が隣どうしに続く
        s = np.argsort(order, 1)[:, 0] % (FIELDS - HOT + 1); w = np.full(order.shape, (1 - HOT_SHARE) / (FIELDS - HOT))
        np.put_along_axis(w, s[:, None] + np.arange(HOT), HOT_SHARE / HOT, 1); return number_place(u, w), order
    if kind == "scatter":              # よく増える所が、1段ぶんずつ20か所に散らばる
        o = np.random.default_rng([seed, 2]).random((SHELVES, 100)).argsort(1); w = np.full(o.shape, (1 - HOT_SHARE) / 80)
        np.put_along_axis(w, o[:, :20], HOT_SHARE / 20, 1); return number_place(u, w), order
    if kind == "change":               # 400冊のあと、よく増える分野が別の4つに入れかわる
        x = number_place(u, field_weight(order)); x[:, 400:] = number_place(u[:, 400:], field_weight(order, skip=HOT)); return x, order
    share = {"base": HOT_SHARE, "start60": HOT_SHARE, "weak": .35, "strong": .65}[kind]
    return number_place(u, field_weight(order, share=share)), order


def ranks(kind="base", seed=FIELD_SEED):
    """入れる場所［棚×800冊］・始めの冊数・番号の場所・よく増える分野の並び"""
    start = 2400 if kind == "start60" else START; x, order = places(kind, seed)
    return insert_rank(x[:, :ADD], start), start, x[:, :ADD], order


def one_shelf(x, start, first, cap=CAP, side="near", level_at=None):
    """別の作り：1つの棚を、番号の並んだ段ごとの一覧で持ち、1冊ずつ入れて、あふれた端の本を実際に隣へ送る。返り値：1冊ごとのずらした本の数と、終わりの冊数"""
    keys = [(i + 1) / start for i in range(start)]; T = len(first); e = [0, *np.cumsum(first).tolist()]; tiers = [keys[e[t]:e[t + 1]] for t in range(T)]; moved = []
    for i, v in enumerate(x.tolist()):
        if level_at is not None and i == level_at:
            keys = [k for t in tiers for k in t]; m = len(keys); tiers = [keys[m * t // T:m * (t + 1) // T] for t in range(T)]
        has = [t for t in range(T) if tiers[t]]; a = max((t for t in has if tiers[t][0] <= v), default=has[0]); b = a
        if v >= tiers[a][-1]:                          # 段の終わりに来た本は、次の本のある段の頭でもよい
            b = min((t for t in has if t > a), default=T - 1)
        if tiers[a] and tiers[a][0] > v:
            a = 0
        free = [t for t in range(a, b + 1) if len(tiers[t]) < cap]
        if free:
            t = tiers[free[0]]; t.insert(bisect_right(t, v), v); moved.append(0); continue
        back = next((t for t in range(b + 1, T) if len(tiers[t]) < cap), None); front = next((t for t in range(a - 1, -1, -1) if len(tiers[t]) < cap), None)
        n = 0; to_back = back is not None and (side == "back" or front is None or back - b <= a - front); t = b if to_back else a
        tiers[t].insert(bisect_right(tiers[t], v), v)
        while len(tiers[t]) > cap:
            if to_back:
                tiers[t + 1].insert(0, tiers[t].pop()); t += 1
            else:
                tiers[t - 1].append(tiers[t].pop(0)); t -= 1
            n += 1
        moved.append(n)
    keys = [k for t in tiers for k in t]; assert keys == sorted(keys)
    return moved, [len(t) for t in tiers]


def same_as_one_shelf(rank_x, start, first, moved, n, shelves=5, **kw):
    """1〜5つ目の棚で、別の作りと、1冊ごとのずらした本の数・終わりの冊数が全部同じか"""
    return all((m == moved[q].tolist() and k == n[q].tolist()) for q in range(shelves) for m, k in [one_shelf(rank_x[q], start, np.broadcast_to(first, (len(moved), np.shape(first)[-1]))[q], **kw)])


def band(v):
    return list(mean_band(v))


def rate(a, b, k=1):
    return [k * v for v in ratio_band(a, b)]


def ends(v):
    return {"p10": float(q_inv(v, .1)), "median": float(q_inv(v, .5)), "p90": float(q_inv(v, .9)), "min": float(np.min(v)), "max": float(np.max(v))}


def span(rows):
    """作り直し5通りの、いちばん小さい値といちばん大きい値"""
    return {k: [min(r[k][0] for r in rows), max(r[k][0] for r in rows)] for k in rows[0]}


def lab(v, nd=1):
    """図の数字：四捨五入で小数 nd 桁、3桁ごとにコンマ"""
    return f"{round_half_up(v, nd):,.{nd}f}"


def flat(d):
    """平均・幅の下・幅の上を3つの列に分ける"""
    return {f"{k}{s}": x for k, v in d.items() for s, x in (zip(("", "_low", "_high"), v) if isinstance(v, list) else (("", v),))}


def write_csv(path, rows):
    with open(path, "w", encoding="utf-8", newline="") as h:
        w = csv.writer(h, lineterminator="\n"); w.writerow(rows[0].keys())
        for r in rows:
            w.writerow([f"{x:.6f}" if isinstance(x, float) else x for x in r.values()])


def dump(path, out):
    with open(path, "w", encoding="utf-8") as h:
        json.dump(out, h, ensure_ascii=False, indent=1)


def check():
    got = rounded(field_check()); assert got == FIELD_EXPECTED
    return {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}


def comma(ax, which="y"):
    """目もりの数字に3桁ごとのコンマを付ける"""
    for a in which:
        getattr(ax, a + "axis").set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:,.0f}"))


def bars(ax, xs, vals, nd=1, pad=.02, width=.6, color=BLUE, **kw):
    """幅の線と数字を付けた棒"""
    top = max(v[2] for v in vals)
    ax.bar(xs, [v[0] for v in vals], width, color=color, **kw)
    ax.errorbar(xs, [v[0] for v in vals], [[v[0] - v[1] for v in vals], [v[2] - v[0] for v in vals]], fmt="none", ecolor=INK, elinewidth=1, capsize=3)
    for x, v in zip(xs, vals):
        ax.text(x, v[2] + pad * top, lab(v[0], nd), ha="center", fontsize=9.5)


SRC = "出典：作成者が置いた架空の棚（記事3577。場の乱数の種 3573）"
EMPTY = {"spread": np.arange(9, 100, 10), "pairs": np.array([18, 19, 38, 39, 58, 59, 78, 79, 98, 99]), "two": np.r_[20:25, 70:75], "middle": np.arange(45, 55), "end": np.arange(90, 100)}
NAME = {"spread": "10段ごとに1段（散らす）", "pairs": "20段ごとに2段続き", "two": "5段続きを2か所", "middle": "真ん中に10段", "end": "棚の終わりに10段（まとめる）"}


def compare(kind="base", seed=FIELD_SEED, r=None):
    """散らす・まとめる・同じ空き（空の段なし）のずらす本"""
    rk, start, _, _ = r or ranks(kind, seed); s, f = {}, {}
    for k, e in (("spread", EMPTY["spread"]), ("end", EMPTY["end"]), ("same", ())):
        m, _, _ = put_books(rk, even_start(start, empty=e)); s[k] = total_moved(m); f[k] = first_full(m)
    d = {k: band(v) for k, v in s.items()}
    return d | {"end_over_spread": rate(s["end"], s["spread"]), "spread_over_same": rate(s["spread"], s["same"]), "first_spread": band(f["spread"]), "first_end": band(f["end"])}, s, f


def differ(kind, f):
    """最初にあふれる冊目が2つの置き方で違う棚と、違いを作った本が、どちらかの棚で空の段のある境目に来ていたか"""
    rk, start, _, _ = ranks(kind); rows = []
    for q in np.flatnonzero(f["spread"] != f["end"]):
        i = min(f["spread"][q], f["end"][q]) - 1; at = []
        for k in ("spread", "end"):
            _, _, n = put_books(rk[q:q + 1, :i], even_start(start, empty=EMPTY[k])); c = np.cumsum(n[0]); a, b = int((c < rk[q, i]).sum()), int((c <= rk[q, i]).sum()); at.append(b > a + 1)
        rows.append({"shelf": int(q + 1), "first_spread": int(f["spread"][q]), "first_end": int(f["end"][q]), "beside_empty_tier": any(at)})
    return rows


def main():
    t0 = time.time(); out = {"field_check": check()}; r = ranks(); rk, start, x, _ = r
    out["main"], s, f = compare(r=r); d = out["main"]; M = {}; tenth = np.floor(x * 10).astype(int); rows = []
    for k, e in EMPTY.items():
        m, _, n = put_books(rk, even_start(start, empty=e)); M[k] = m; t = total_moved(m)
        rows.append({"place": k, "name": NAME[k], "moved": band(t), "over_spread": rate(t, s["spread"]), "first": band(first_full(m)), "pushing_pct": 100 * float((m > 0).mean()), "per_push": float(m[m > 0].mean()), "longest": int(m.max())})
        if k == "spread":
            left = n[:, e]; out["spread_tiers"] = {"still_empty_pct": 100 * float((left == 0).mean()), "books_in_them": float(left.mean())}; same_n = n
        if k == "end":
            end_n = n; out["end_tiers"] = {"still_empty_pct": 100 * float((n[:, e] == 0).mean()), "books_in_them": float(n[:, e].mean())}
    out["places"] = rows
    out["first_same_shelves"] = int((f["spread"] == f["end"]).sum()); out["reverse_shelves"] = int((s["end"] <= s["spread"]).sum()); out["each_shelf"] = ends(s["end"] / np.maximum(s["spread"], 1))
    out["reverse_list"] = [{"shelf": int(q + 1), "spread": int(s["spread"][q]), "end": int(s["end"][q])} for q in np.flatnonzero(s["end"] <= s["spread"])]
    out["by_added"] = [{"added": k, "spread": band(total_moved(M["spread"], k)), "end": band(total_moved(M["end"], k)), "ratio": rate(total_moved(M["end"], k), total_moved(M["spread"], k))} for k in (200, 300, 400, 500, 600, 700, 800)]
    out["by_tenth"] = [{"tenth": j + 1, "books": float((tenth == j).sum() / SHELVES)} | {f"{k}_{n}": v for k in ("spread", "end") for n, v in (("moved", band(np.where(tenth == j, M[k], 0).sum(1))), ("per_push", float(M[k][(tenth == j) & (M[k] > 0)].mean())))} for j in range(10)]
    more = {}
    for k, e in (("every20", np.arange(19, 100, 20)), ("every5", np.arange(4, 100, 5))):
        m, _, _ = put_books(rk, even_start(start, empty=e)); more[k] = band(total_moved(m))
    out["number_of_empty"] = more
    out["one_by_one_equal"] = {"spread": same_as_one_shelf(x, start, even_start(start, empty=EMPTY["spread"]), M["spread"], same_n), "end": same_as_one_shelf(x, start, even_start(start, empty=EMPTY["end"]), M["end"], end_n)}
    out["remake"] = span([compare(seed=q)[0] for q in REMAKE]); cases = []; first_differ = {}
    for name, k in KINDS:
        c, a, g = compare(k); cases.append({"name": name} | c | {"reverse_shelves": int((a["end"] <= a["spread"]).sum())}); first_differ[name] = differ(k, g)
    out["cases"] = cases; out["first_differ"] = first_differ; dump(RES / "a3577_main.json", out)
    write_csv(RES / "cases.csv", [flat(c) for c in [{"name": "主な置き方"} | d | {"reverse_shelves": out["reverse_shelves"]}] + cases])
    write_csv(DATA / "by_place.csv", [flat(c) for c in rows]); write_csv(DATA / "by_added.csv", [flat(c) for c in out["by_added"]]); write_csv(DATA / "by_tenth.csv", [flat(c) for c in out["by_tenth"]])
    write_csv(DATA / "per_shelf.csv", [{"shelf": q + 1, "first_full": int(f["spread"][q]), "moved_spread": int(s["spread"][q]), "moved_end": int(s["end"][q])} for q in range(SHELVES)])

    # 図1：空の段の場所と、ずらす本
    hollow = dict(edgecolor=PURPLE, hatch="///", lw=1.8)
    fig, ax = plt.subplots(figsize=(9.2, 4.8)); v = [c["moved"] for c in rows]
    bars(ax, [0], v[:1], 0, .02 * v[4][2] / v[0][2], color=PURPLE, label="散らす"); bars(ax, [1, 2, 3], v[1:4], 0, .02 * v[4][2] / v[3][2], color="white", edgecolor=PURPLE, lw=1.8, label="間の置き方"); bars(ax, [4], v[4:], 0, color="white", label="まとめる", **hollow)
    ax.axhline(d["same"][0], color=BLUE, lw=1.6, label=f"空の段を作らず、どの段も同じ空き（参考）{lab(d['same'][0], 0)}冊"); ax.legend(frameon=False, fontsize=9.5, loc="upper left")
    ax.set_xticks(range(5)); ax.set_xticklabels(["10段ごとに1段\n（散らす）", "20段ごとに\n2段続き", "5段続きを\n2か所", "真ん中に\n10段", "棚の終わりに\n10段（まとめる）"], fontsize=9.5); ax.set_ylim(0, 3900); comma(ax); ax.set_ylabel("800冊を足すまでにずらす本（冊）")
    ax.set_title("空の段は同じ10段でも、置く場所でずらす本が大きく変わる（置いた偏りの棚）", fontsize=12); fig.tight_layout(); save(fig, "a3577_places.png", SRC + "。棚1,000通りの平均。細い線は幅")

    # 図2：番号の場所ごと
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.4)); T = out["by_tenth"]; xs = np.arange(1, 11)
    for ax, key, get, title in ((axes[0], "moved", lambda q: q[0], "その場所に来た本でずらす数の合計（冊）"), (axes[1], "per_push", lambda q: q, "あふれた1回に送る本（冊）")):
        ax.plot(xs, [get(c[f"end_{key}"]) for c in T], color=PURPLE, marker="o", mfc="white", mew=1.8, ls="--", lw=2, label="まとめる（終わりに10段）"); ax.plot(xs, [get(c[f"spread_{key}"]) for c in T], color=PURPLE, marker="o", lw=2, label="散らす（10段ごと）")
        ax.set_ylim(0); ax.set_xticks(xs); ax.set_xlabel("番号の場所（前から何割目か。10が棚の終わり）"); ax.set_title(title, fontsize=11); ax.legend(frameon=False, fontsize=9.5, loc="upper right")
    fig.suptitle("空の段を終わりにまとめると、そこから遠い本ほど遠くまで送る", fontsize=12.5); fig.tight_layout(); save(fig, "a3577_by_place.png", SRC + "。棚1,000通りの平均")

    # 図3：棚ごと
    fig, ax = plt.subplots(figsize=(6.6, 5.4)); rev = s["end"] <= s["spread"]; hi = 9000
    ax.scatter(s["spread"][~rev], s["end"][~rev], s=11, color=LIGHT, label="棚1つずつ"); ax.scatter(s["spread"][rev], s["end"][rev], s=46, marker="D", color=BROWN, label=f"まとめるほうが少ないか同じ（{int(rev.sum())}通り）", zorder=3)
    ax.plot([0, hi], [0, hi], color=INK, lw=1, ls=":", label="同じ数の線"); ax.set_xlim(0, max(s["spread"]) * 1.05); ax.set_ylim(0, 11800); comma(ax, "xy"); ax.set_xlabel("散らす棚のずらす本（冊）"); ax.set_ylabel("まとめる棚のずらす本（冊）")
    ax.set_title("まとめるほうが少ない棚も、わずかにある", fontsize=12); ax.legend(frameon=False, fontsize=9.5, loc="upper right"); fig.tight_layout(); save(fig, "a3577_each_shelf.png", SRC + "。縦と横で目もりが違う")
    print("done", round(time.time() - t0, 1), out["one_by_one_equal"], d)


if __name__ == "__main__":
    main()
