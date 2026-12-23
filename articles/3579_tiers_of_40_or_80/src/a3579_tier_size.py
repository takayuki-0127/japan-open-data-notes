"""3579 入る本の合計が同じ棚を、40冊の段100段にするのと80冊の段50段にするのとで、最初に段があふれる時期と、ずらす本の数はどれだけ違うか（棚の空き）

始めの本・足す本・空きの割合（30%）は同じにし、段の大きさだけを変える。ずらす本を、あふれた本の数と、あふれた1回に送る本の数に分けて数える。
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


SRC = "出典：作成者が置いた架空の棚（記事3579。場の乱数の種 3573）"
SIZES = ((20, 200), (40, 100), (80, 50), (160, 25))


def compare(kind="base", seed=FIELD_SEED, r=None):
    """40冊の段100段と、80冊の段50段"""
    rk, start, _, _ = r or ranks(kind, seed); s, f = {}, {}
    for c, t in ((40, 100), (80, 50)):
        m, _, _ = put_books(rk, even_start(start, t), c); s[c], f[c] = total_moved(m), first_full(m)
    return {"first40": band(f[40]), "first80": band(f[80]), "first_diff": band(f[80] - f[40]), "first_ratio": rate(f[80], f[40]), "moved40": band(s[40]), "moved80": band(s[80]), "moved_ratio": rate(s[80], s[40])}, s, f


def formula_mean(order, tiers, cap):
    """最初にあふれる冊目の平均を、段ごとの割合から計算した値。段の割合は棚ごとに出し、同じ組み合わせの棚はまとめる"""
    share = np.repeat(field_weight(order), 20, 1) / 20                      # 棚を400に分けた1つずつの割合
    share = np.sort(share.reshape(len(order), tiers, -1).sum(2).round(9), 1); kinds, times = np.unique(share, axis=0, return_counts=True)
    return float(sum(formula_first(v, cap - START // tiers) * k for v, k in zip(kinds, times)) / times.sum())


def main():
    t0 = time.time(); out = {"field_check": check()}; r = ranks(); rk, start, x, order = r
    d, s, f = compare(r=r); out["main"] = d; rows = []; keep = {}
    for c, t in SIZES:
        m, _, n = put_books(rk, even_start(start, t), c); keep[c] = (m, n)
        rows.append({"size": c, "tiers": t, "room_at_start": c - START // t, "first": band(first_full(m)), "first_formula": formula_mean(order, t, c), "moved": band(total_moved(m)), "pushing_pct": 100 * float((m > 0).mean()), "per_push": float(m[m > 0].mean()), "longest": int(m.max())})
    out["sizes"] = rows
    out["steps"] = [{"small": a["size"], "large": b["size"], "first_ratio": rate(first_full(keep[b["size"]][0]), first_full(keep[a["size"]][0])), "moved_ratio": rate(total_moved(keep[b["size"]][0]), total_moved(keep[a["size"]][0]))} for a, b in zip(rows, rows[1:])]
    out["earlier80_shelves"] = int((f[80] < f[40]).sum()); out["same_first_shelves"] = int((f[80] == f[40]).sum()); out["not_less80_shelves"] = int((s[80] >= s[40]).sum())
    out["each_shelf_first_diff"] = ends(f[80] - f[40]); out["each_shelf_moved_ratio"] = ends(s[80] / np.maximum(s[40], 1))
    out["earlier80_list"] = [{"shelf": int(q + 1), "first40": int(f[40][q]), "first80": int(f[80][q])} for q in np.flatnonzero(f[80] < f[40])]
    out["one_by_one_equal"] = {str(c): same_as_one_shelf(x, start, even_start(start, t), *keep[c], cap=c) for c, t in SIZES}
    out["remake"] = span([compare(seed=q)[0] for q in REMAKE]); cases = []
    for name, k in KINDS:
        c, a, b = compare(k); cases.append({"name": name} | c | {"earlier80_shelves": int((b[80] < b[40]).sum()), "more80_shelves": int((a[80] > a[40]).sum()), "never40_shelves": int((b[40] > ADD).sum()), "never80_shelves": int((b[80] > ADD).sum())})
    out["even_formula"] = {"first40": formula_first([1 / 100] * 100, 12), "first80": formula_first([1 / 50] * 50, 24)}    # 均等に増える棚の、計算の値
    out["cases"] = cases; dump(RES / "a3579_main.json", out)
    write_csv(RES / "cases.csv", [flat(c) for c in [{"name": "主な置き方"} | d | {"earlier80_shelves": out["earlier80_shelves"], "more80_shelves": int((s[80] > s[40]).sum()), "never40_shelves": int((f[40] > ADD).sum()), "never80_shelves": int((f[80] > ADD).sum())}] + cases]); write_csv(DATA / "by_size.csv", [flat(c) for c in rows])
    write_csv(DATA / "per_shelf.csv", [{"shelf": q + 1, "first40": int(f[40][q]), "first80": int(f[80][q]), "moved40": int(s[40][q]), "moved80": int(s[80][q])} for q in range(SHELVES)])

    # 図1：段の大きさごとの、あふれる時期とずらす本
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.5)); col = {20: GRAY, 40: BLUE, 80: ORANGE, 160: GRAY}
    for ax, key, title, top in ((axes[0], "first", "最初に段があふれる冊目", 540), (axes[1], "moved", "800冊を足すまでにずらす本（冊）", 1650)):
        for i, q in enumerate(rows):
            v = q[key]; ax.bar(i, v[0], .62, color=col[q["size"]], label={40: "40冊の段100段", 80: "80冊の段50段", 20: "ほかの大きさ（確かめ）"}.get(q["size"])); ax.errorbar([i], [v[0]], [[v[0] - v[1]], [v[2] - v[0]]], fmt="none", ecolor=INK, elinewidth=1, capsize=3); ax.text(i, v[2] + top * .015, lab(v[0]), ha="center", fontsize=9.5)
            if key == "first":
                ax.plot([i - .31, i + .31], [q["first_formula"]] * 2, color=INK, ls=":", lw=1.8, label="計算の値" if i == 0 else None)
        ax.set_ylim(0, top); comma(ax); ax.set_xticks(range(4)); ax.set_xticklabels([f"{c}冊×{t}段" for c, t in SIZES], fontsize=9.5); ax.set_title(title, fontsize=11.5); ax.legend(frameon=False, fontsize=9, loc="upper left" if key == "first" else "upper right")
    fig.suptitle("この場では、段を2倍に大きくしても、あふれる時期は2倍まで遅くならない（空きは同じ30%）", fontsize=12.5); fig.tight_layout(); save(fig, "a3579_by_size.png", SRC + "。棚1,000通りの平均。細い線は幅")

    # 図2：ずらす本の内わけ
    fig, axes = plt.subplots(1, 2, figsize=(9, 4.1)); two = [rows[1], rows[2]]
    for ax, key, title, top, u in ((axes[0], "pushing_pct", "あふれた本の割合（足した本のうち）", 32, "%"), (axes[1], "per_push", "あふれた1回に送る本", 4.4, "冊")):
        for i, q in enumerate(two):
            ax.bar(i, q[key], .55, color=col[q["size"]], label=f"{q['size']}冊の段{q['tiers']}段"); ax.text(i, q[key] + top * .015, lab(q[key], 2) + u, ha="center", fontsize=10)
        ax.set_ylim(0, top); ax.set_xticks(range(2)); ax.set_xticklabels(["40冊の段", "80冊の段"]); ax.set_ylabel("%" if u == "%" else "冊"); ax.set_title(title, fontsize=11.5); ax.legend(frameon=False, fontsize=9, loc="upper center", ncol=2)
    fig.suptitle("この場でずらす本が半分になるのは、主に1回に送る本が減るため", fontsize=12.5); fig.tight_layout(); save(fig, "a3579_breakdown.png", SRC + "。棚1,000通りの全部の本で数えた値")

    # 図3：棚ごとの、最初にあふれる冊目
    fig, ax = plt.subplots(figsize=(6.6, 5.4)); rev = f[80] < f[40]; hi = max(f[40].max(), f[80].max()) * 1.04
    ax.scatter(f[40][~rev], f[80][~rev], s=11, color=LIGHT, label="棚1つずつ"); ax.scatter(f[40][rev], f[80][rev], s=46, marker="D", color=BROWN, zorder=3, label=f"80冊の段のほうが先にあふれる（{int(rev.sum())}通り）")
    ax.plot([0, hi], [0, hi], color=INK, lw=1, ls=":", label="同じ冊目の線"); ax.set_xlim(0, hi); ax.set_ylim(0, hi); ax.set_xlabel("40冊の段で、最初にあふれる冊目"); ax.set_ylabel("80冊の段で、最初にあふれる冊目"); ax.set_title("遅くなる冊数は、棚ごとに大きく違う", fontsize=12)
    ax.legend(frameon=False, fontsize=9.5, loc="lower right"); fig.tight_layout(); save(fig, "a3579_each_shelf.png", SRC)
    print("done", round(time.time() - t0, 1), out["one_by_one_equal"], [q["first_formula"] for q in rows])


if __name__ == "__main__":
    main()
