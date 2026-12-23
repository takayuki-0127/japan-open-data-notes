"""3580 あふれた本を右の段へだけ送るのと、左右の近いほうの空きへ送るのとで、ずらす本の合計は何割違うか（棚の空き）

右＝番号の大きい側（棚の後ろ）。右に空きが1つもないときだけ左へ送る。ずらす本を、あふれた本の数・1回に送る本の数・送った向きに分けて数える。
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


SRC = "出典：作成者が置いた架空の棚（記事3580。場の乱数の種 3573）"


def compare(kind="base", seed=FIELD_SEED, r=None):
    """近いほうへ送る near と、右へだけ送る right。more_pct は右だけのほうが何%多いか"""
    rk, start, _, _ = r or ranks(kind, seed); a, _, na = put_books(rk, even_start(start)); b, _, nb = put_books(rk, even_start(start), side="back"); x, y = total_moved(a), total_moved(b)
    q = rate(y, x); return {"near": band(x), "right": band(y), "ratio": q, "more_pct": [100 * (v - 1) for v in q], "less_pct": [100 * (1 - v) for v in rate(x, y)[:1] + rate(x, y)[:0:-1]], "gap": band(y - x)}, (a, na), (b, nb)


def left_pushes(rk, first, moved, side):
    """1冊ずつ入れ直して、左（前）の段へ送った本に印を付ける。送った数が moved と同じことも確かめる"""
    n = np.broadcast_to(first, (len(rk), TIERS)); left = np.zeros(moved.shape, bool)
    for i in range(rk.shape[1]):
        home = np.minimum((np.cumsum(n, 1) < rk[:, i:i + 1]).sum(1), TIERS - 1); m, _, k = put_books(rk[:, i:i + 1], n, side=side); assert (m[:, 0] == moved[:, i]).all()
        left[:, i] = (m[:, 0] > 0) & ((k - n).argmax(1) < home); n = k
    return left


def main():
    t0 = time.time(); out = {"field_check": check()}; r = ranks(); rk, start, xx, _ = r
    d, (a, na), (b, nb) = compare(r=r); out["main"] = d; x, y = total_moved(a), total_moved(b); first = even_start(start); side = {}
    for k, m, s in (("near", a, "near"), ("right", b, "back")):
        w = left_pushes(rk, first, m, s); p = m > 0
        side[k] = {"pushing_pct": 100 * float(p.mean()), "per_push": float(m[p].mean()), "left_pct_of_pushes": 100 * float(w.sum() / p.sum()), "per_push_left": float(m[w].mean()), "per_push_right": float(m[p & ~w].mean()), "left_moved_mean": float(np.where(w, m, 0).sum(1).mean()), "longest": int(m.max())}
    out["breakdown"] = side
    out["not_less_shelves"] = int((x >= y).sum()); out["same_shelves"] = int((x == y).sum()); out["each_shelf_ratio"] = ends(y / np.maximum(x, 1)); out["reverse_list"] = [{"shelf": int(q + 1), "near": int(x[q]), "right": int(y[q])} for q in np.flatnonzero(x >= y)]
    out["by_added"] = [{"added": k, "near": band(total_moved(a, k)), "right": band(total_moved(b, k)), "more_pct": [100 * (v - 1) for v in rate(total_moved(b, k), total_moved(a, k))]} for k in (300, 400, 500, 600, 700, 800)]
    out["one_by_one_equal"] = {"near": same_as_one_shelf(xx, start, first, a, na), "right": same_as_one_shelf(xx, start, first, b, nb, side="back")}
    out["remake"] = span([compare(seed=q)[0] for q in REMAKE]); cases = []
    for name, k in KINDS:
        c, u, v = compare(k); cases.append({"name": name} | c | {"not_less_shelves": int((total_moved(u[0]) >= total_moved(v[0])).sum())})
    out["cases"] = cases; dump(RES / "a3580_main.json", out)
    write_csv(RES / "cases.csv", [flat(c) for c in [{"name": "主な置き方"} | d | {"not_less_shelves": out["not_less_shelves"]}] + cases]); write_csv(DATA / "by_added.csv", [flat(c) for c in out["by_added"]])
    write_csv(DATA / "per_shelf.csv", [{"shelf": q + 1, "near": int(x[q]), "right": int(y[q])} for q in range(SHELVES)])

    # 図1：足した冊数ごとの合計
    fig, ax = plt.subplots(figsize=(8.6, 4.6)); t = np.arange(1, ADD + 1); A, B = a.cumsum(1).mean(0), b.cumsum(1).mean(0)
    ax.plot(t, B, color=ORANGE, lw=2.4, label="右の段へだけ送る"); ax.plot(t, A, color=BLUE, lw=2.4, label="左右の近いほうの空きへ送る")
    for k in (400, 600, 800):
        ax.text(k - 8, B[k - 1] + 28, lab(B[k - 1]), color=ORANGE, ha="right", fontsize=10); ax.text(k + 6, A[k - 1] - 62 if k > 400 else -62, lab(A[k - 1]), color=BLUE, ha="left", fontsize=10); ax.plot([k, k], [B[k - 1], A[k - 1]], "o", color=INK, ms=3.5, ls="none", zorder=3)
    ax.set_xlim(0, 890); ax.set_ylim(-95, 1280); ax.axhline(0, color=INK, lw=.8); ax.spines["bottom"].set_visible(False); comma(ax); ax.set_xlabel("足した冊数"); ax.set_ylabel("そこまでにずらした本の合計（冊）"); ax.set_title("送る向きの差は、棚が詰まってから開く（置いた偏りの棚）", fontsize=12); ax.legend(frameon=False, fontsize=10, loc="upper left")
    fig.tight_layout(); save(fig, "a3580_by_added.png", SRC + "。棚1,000通りの平均")

    # 図2：棚ごと
    fig, ax = plt.subplots(figsize=(6.6, 5.4)); rev = x >= y
    ax.scatter(x[~rev], y[~rev], s=11, color=LIGHT, label="棚1つずつ"); ax.scatter(x[rev], y[rev], s=46, marker="D", color=BROWN, zorder=3, label=f"近いほうへ送るほうが多いか同じ（{int(rev.sum())}通り）")
    hi = max(x.max(), y.max()) * 1.04; ax.plot([0, hi], [0, hi], color=INK, lw=1, ls=":", label="同じ数の線"); ax.set_xlim(0, x.max() * 1.05); ax.set_ylim(0, y.max() * 1.22); comma(ax, "xy"); ax.set_xlabel("左右の近いほうへ送る棚の、ずらす本（冊）"); ax.set_ylabel("右へだけ送る棚の、ずらす本（冊）")
    ax.set_title("近いほうへ送っても、少なくならない棚がわずかにある", fontsize=12); ax.legend(frameon=False, fontsize=9.5, loc="upper left"); fig.tight_layout(); save(fig, "a3580_each_shelf.png", SRC + "。縦と横で目もりが違う")

    # 図3：置き方を変える
    fig, ax = plt.subplots(figsize=(9, 4.7)); every = [{"name": "主な場"} | d] + cases; ys = np.arange(len(every))[::-1]
    for yy, c in zip(ys, every):
        v = c["more_pct"]; main_one = c["name"] == "主な場"; ax.plot(v[1:], [yy, yy], color=INK, lw=1.2, zorder=1); ax.plot(v[0], yy, "o", ms=9 if main_one else 7, color=ORANGE if main_one else GRAY, zorder=2, label={0: "主な場", 1: "置き方を変えた確かめ"}.get(len(every) - 1 - yy)); ax.text(105, yy, f"{lab(c['near'][0])}冊 と {lab(c['right'][0])}冊", va="center", fontsize=9.5)
    ax.text(105, len(every) - .35, "近いほう と 右だけ", fontsize=9.5, va="center"); ax.axvline(0, color=BLUE, lw=1.6); ax.text(1, -.72, "0＝近いほうへ送る棚と同じ", color=BLUE, fontsize=9, va="center")
    ax.set_yticks(ys); ax.set_yticklabels([c["name"] for c in every]); ax.set_xlim(-3, 102); ax.set_ylim(-1.05, len(every) - .1); ax.set_xlabel("右へだけ送ると、ずらす本は何%多いか"); ax.set_title("向きはどの置き方でも同じだが、もとの冊数は大きく違う", fontsize=12, pad=14); ax.legend(frameon=False, fontsize=9, loc="lower right")
    fig.tight_layout(); save(fig, "a3580_cases.png", SRC + "。棚1,000通りの平均。細い線は幅")
    print("done", round(time.time() - t0, 1), out["one_by_one_equal"], side)


if __name__ == "__main__":
    main()
