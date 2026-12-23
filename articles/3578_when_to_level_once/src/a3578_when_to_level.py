"""3578 棚全体を1回だけ均等に並べ直す時期で、あふれてずらす本と、並べ直しで動かす本も足した合計は、いちばん少ない所がどう違うか（棚の空き）

並べ直し＝棚全体の本を、段ごとに同じ冊数へ分け直す。並べ直しで段の変わった本は、あふれてずらす本と別に数え、足した合計も必ず出す。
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


SRC = "出典：作成者が置いた架空の棚（記事3578。場の乱数の種 3573）"
THREE = (200, 400, 600); ALL = tuple(range(100, 800, 100))


def compare(kind="base", seed=FIELD_SEED, r=None, when=THREE):
    """並べ直さない棚と、when 冊の所で1回並べ直す棚。moved はあふれてずらす本、level は並べ直しで段の変わった本、sum は2つの合計"""
    rk, start, _, _ = r or ranks(kind, seed); m, _, n = put_books(rk, even_start(start)); s0 = total_moved(m); d = {"none": band(s0)}; S = {0: s0}; L = {}; keep = {0: (m, n)}
    for k in when:
        m, lv, n = put_books(rk, even_start(start), level_at=k); S[k], L[k] = total_moved(m), lv; keep[k] = (m, n)
        d |= {f"moved{k}": band(S[k]), f"pct{k}": rate(S[k], s0, 100), f"level{k}": band(lv), f"sum{k}": band(S[k] + lv), f"sum_ratio{k}": rate(S[k] + lv, s0)}
    d |= {"moved400_minus_600": band(S[400] - S[600]), "moved200_minus_600": band(S[200] - S[600])}
    if 500 in when:
        d["moved400_minus_500"] = band(S[400] - S[500])
    return d, S, L, keep


def best(d, key="moved", when=THREE):
    return min(when, key=lambda k: d[f"{key}{k}"][0])


def main():
    t0 = time.time(); out = {"field_check": check()}; r = ranks(); rk, start, x, _ = r
    d, S, L, keep = compare(r=r, when=ALL); s0 = S[0]; out["main"] = {k: v for k, v in d.items() if k[-3:] not in ("100", "300", "500", "700") or "_minus_" in k}
    out["by_time"] = [{"at": k} | {n: d[f"{n}{k}"] for n in ("moved", "pct", "level", "sum", "sum_ratio")} | {"before": float(keep[k][0][:, :k].sum(1).mean()), "after": float(keep[k][0][:, k:].sum(1).mean())} for k in ALL]
    half = compare(r=r, when=(200, 350, 400, 450, 550, 600))[0]; out["between"] = [{"at": k, "moved": half[f"moved{k}"], "sum": half[f"sum{k}"]} for k in (350, 450, 550)]    # 最少のまわりは50冊きざみでも数える
    out["best_of_three"] = best(d); out["best_of_seven"] = best(d, when=ALL); out["least_sum_of_seven"] = best(d, "sum", ALL)
    out["best_of_three_shelves"] = {str(k): int(v) for k, v in zip(THREE, np.bincount(np.stack([S[k] for k in THREE]).argmin(0), minlength=3))}
    out["best_of_three_ties"] = int(sum((np.stack([S[k] for k in THREE]) == np.stack([S[k] for k in THREE]).min(0)).sum(0) > 1))
    out["sum_less_than_none_shelves"] = {str(k): int((S[k] + L[k] < s0).sum()) for k in THREE}; out["moved_not_less_shelves"] = {str(k): int((S[k] >= s0).sum()) for k in THREE}
    out["level_share_of_books_pct"] = {str(k): 100 * d[f"level{k}"][0] / (START + k) for k in THREE}
    out["one_by_one_equal"] = {str(k): same_as_one_shelf(x, start, even_start(start), *keep[k], level_at=k) for k in THREE}
    rows = [compare(seed=q, when=(200, 400, 500, 600))[0] for q in REMAKE]; out["remake"] = span(rows); out["remake_best"] = [best(q) for q in rows]; out["remake_least_sum"] = [best(q, "sum") for q in rows]; cases = []
    for name, k in KINDS:
        c, a, lv, _ = compare(k); cases.append({"name": name} | c | {"best": best(c), "least_sum": best(c, "sum")} | {f"sum_less_shelves{q}": int((a[q] + lv[q] < a[0]).sum()) for q in THREE})
    out["cases"] = cases; dump(RES / "a3578_main.json", out)
    write_csv(RES / "cases.csv", [flat(c) for c in [{"name": "主な置き方"} | {k: v for k, v in compare(r=r)[0].items()} | {"best": best(d), "least_sum": best(d, "sum")} | {f"sum_less_shelves{q}": out["sum_less_than_none_shelves"][str(q)] for q in THREE}] + cases])
    write_csv(DATA / "by_time.csv", [flat(c) for c in out["by_time"]])
    write_csv(DATA / "per_shelf.csv", [{"shelf": q + 1, "none": int(s0[q])} | {f"{n}{k}": int(v[k][q]) for k in THREE for n, v in (("moved", S), ("level", L))} for q in range(SHELVES)])

    # 図1：あふれてずらす本だけ
    T = out["by_time"]; xs = np.arange(len(T)); names = [f"{k}冊" for k in ALL]; ref = f"並べ直さない {lab(d['none'][0], 0)}冊"
    fig, ax = plt.subplots(figsize=(9.2, 4.6)); a = [q["after"] for q in T]; b = [q["before"] for q in T]
    ax.bar(xs, a, .62, color=ORANGE, edgecolor=ORANGE, lw=1.8, label="並べ直した後にずらす本"); ax.bar(xs, b, .62, bottom=a, color="white", edgecolor=ORANGE, lw=1.8, label="並べ直す前にずらす本")
    v = [q["moved"] for q in T]; ax.errorbar(xs, [q[0] for q in v], [[q[0] - q[1] for q in v], [q[2] - q[0] for q in v]], fmt="none", ecolor=INK, elinewidth=1, capsize=3)
    for i, q in enumerate(v):
        ax.text(i, q[2] + 12, lab(q[0]), ha="center", fontsize=9.5)
    ax.axhline(d["none"][0], color=BLUE, lw=1.8, label=ref); ax.set_ylim(0, 900); ax.set_xticks(xs); ax.set_xticklabels(names); ax.set_xlabel("棚全体を1回だけ並べ直す時期（足した冊数）"); ax.set_ylabel("あふれてずらす本（冊）")
    ax.set_title("あふれてずらす本だけなら、真ん中の時期の並べ直しが少ない（並べ直しで動かす本は入れていない）", fontsize=11); ax.legend(frameon=False, fontsize=9.5, loc="upper center", ncol=3); fig.tight_layout(); save(fig, "a3578_moved_by_time.png", SRC + f"。棚1,000通りの平均。細い線は合計の幅。100冊きざみ（間の450冊の所は{lab(half['moved450'][0])}冊）")

    # 図2：並べ直しで動かす本も足す
    fig, ax = plt.subplots(figsize=(9.2, 4.6)); m = [q["moved"][0] for q in T]; lv = [q["level"][0] for q in T]; v = [q["sum"] for q in T]
    ax.bar(xs, m, .62, color=ORANGE, edgecolor=ORANGE, lw=1.8, label="あふれてずらす本"); ax.bar(xs, lv, .62, bottom=m, color="white", edgecolor=ORANGE, hatch="///", lw=1.8, label="並べ直しで段の変わる本")
    ax.errorbar(xs, [q[0] for q in v], [[q[0] - q[1] for q in v], [q[2] - q[0] for q in v]], fmt="none", ecolor=INK, elinewidth=1, capsize=3)
    for i, q in enumerate(v):
        ax.text(i, q[2] + 40, lab(q[0], 0), ha="center", fontsize=9.5)
    ax.axhline(d["none"][0], color=BLUE, lw=1.8, label=ref); ax.set_ylim(0, 3500); comma(ax); ax.set_xticks(xs); ax.set_xticklabels(names); ax.set_xlabel("棚全体を1回だけ並べ直す時期（足した冊数）"); ax.set_ylabel("動かす本の合計（冊）")
    ax.set_title("並べ直しで動かす本も足すと、この場では早い時期ほど少ない（どの時期も、並べ直さない棚よりは多い）", fontsize=11.5); ax.legend(frameon=False, fontsize=9.5, loc="upper center", ncol=3); fig.tight_layout(); save(fig, "a3578_sum_by_time.png", SRC + "。棚1,000通りの平均。細い線は幅")

    # 図3：置き方を変える
    fig, axes = plt.subplots(1, 2, figsize=(10.4, 5.0)); every = [{"name": "主な場"} | {k: v for k, v in d.items()} | {"best": best(d)}] + cases
    for ax, key, title, line in ((axes[0], "pct", "あふれてずらす本（並べ直さない棚を100とした%）", 100), (axes[1], "sum_ratio", "並べ直しで動かす本も足した合計（並べ直さない棚の何倍か）", 1)):
        marks = iter("osv^DPX*")
        for c in every:
            mk = next(marks)
            if key == "sum_ratio" and c["name"] == "均等に増える":
                continue
            col = ORANGE if c["name"] == "主な場" else (BROWN if (c["best"] != 400 if key == "pct" else not c["sum200"][0] < c["sum400"][0] < c["sum600"][0]) else GRAY)
            ax.plot(range(3), [c[f"{key}{k}"][0] for k in THREE], color=col, marker=mk, ms=7, lw=2.4 if col == ORANGE else 1.4, label=c["name"], zorder=3 if col != GRAY else 2)
        ax.axhline(line, color=BLUE, lw=1.6, label="並べ直さない棚"); ax.set_xticks(range(3)); ax.set_xticklabels([f"{k}冊" for k in THREE]); ax.set_xlabel("並べ直す時期（足した冊数）"); ax.set_title(title, fontsize=10); ax.set_xlim(-.2, 2.2)
        ax.legend(frameon=False, fontsize=8.5, loc="upper center", bbox_to_anchor=(.5, -.16), ncol=2)
    axes[0].set_ylim(0, 112); axes[1].set_ylim(0); fig.tight_layout(); save(fig, "a3578_cases.png", SRC + "。茶色は、左は最少が400冊でない棚、右は「早いほど少ない」にならない棚。均等に増える棚は、右の図では範囲の外（35〜57倍）", y=-.01)
    print("done", round(time.time() - t0, 1), out["one_by_one_equal"], out["best_of_three_shelves"], out["remake_best"])


if __name__ == "__main__":
    main()
