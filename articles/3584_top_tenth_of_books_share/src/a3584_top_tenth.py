"""3584 手間の多い1割の本で、ずらす本の合計の何割を占めるか（棚の空き）

共通の場（場の種3573）で、足した800冊を棚ごとにずらした数の多い順に並べる。この場面の乱数は引かない。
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
        ax.text(t[2] + top * .015, a, num(t[0], nd) + unit, va="center", fontsize=9, zorder=5, bbox=dict(facecolor="white", edgecolor="none", pad=.8))
    ax.set_yticks(y); ax.set_yticklabels(names, fontsize=9.5); ax.set_xlim(0, top * 1.16)


TOP = (1, 5, 10, 20, 30)            # 手間の多い順に、上から何%の本までか


def scene(kind="base", seed=FIELD_SEED):
    _, r, start = setting(kind, seed); m, _, _ = put_books(r, even_start(start)); c = np.sort(m, 1)[:, ::-1]; s = c.sum(1)
    return {"per_book": mean_band(m.mean(1)), "moved": mean_band(s), "zero_pct": 100 * float((m == 0).mean()), "over1_shelves": int((m.mean(1) >= 1).sum())} | {f"top{k}": pct(ratio_band(c[:, :8 * k].sum(1), s)) for k in TOP}, m, c


def by_hand(m, share):
    """別の作り：棚ごとに1冊ずつ順に並べ、上の80冊を足す"""
    a = b = 0
    for row in m.tolist():
        row = sorted(row, reverse=True); a += sum(row[:80]); b += sum(row)
    return {"top80_books": a, "all_books": b, "same": abs(100 * a / b - share) < 1e-9}


def main():
    t0 = time.time(); out = {"field_check": check()}; res, m, c = scene(); s = c.sum(1); pos = s > 0
    idx = np.argsort(-m, 1, kind="stable")[:, :80]; top = np.zeros(m.shape, bool); np.put_along_axis(top, idx, True, 1)       # 同じ数なら先に来た本を上に数える
    late = np.argsort(-m[:, ::-1], 1, kind="stable")[:, :80]; each = 100 * c[pos, :80].sum(1) / s[pos]
    out["main"] = res | {"top10_each_mean": float(c[:, :80].mean()), "rest_each_mean": float(c[:, 80:].mean()), "max_mean": float(c[:, 0].mean()), "max_all": int(c.max()), "each_shelf_pct": ends(each), "no_push_shelves": int((~pos).sum()),
                         "top10_in_last200_pct": 100 * float((idx >= 600).mean()), "top10_in_last200_pct_ties_late": 100 * float((late < 200).mean()), "last200_share_pct": 100 * float(m[:, 600:].sum() / m.sum()), "push_in_last200_pct": 100 * float((m[:, 600:] > 0).mean())}
    out["by_hundred"] = [dict(added_from=k + 1, added_to=k + 100, per_book=float(m[:, k:k + 100].mean()), share_of_moved_pct=100 * float(m[:, k:k + 100].sum() / m.sum()), share_of_top10_pct=100 * float(top[:, k:k + 100].sum() / top.sum()),
                              top10_per_book=float((m * top)[:, k:k + 100].sum() / (SHELVES * 100)), pushing_pct=100 * float((m[:, k:k + 100] > 0).mean())) for k in range(0, ADD, 100)]
    out["books_by_moved"] = [dict(moved=n, books_pct=100 * float(((m == k) if k < 10 else (m >= 10)).mean()), moved_share_pct=100 * float(m[(m == k) if k < 10 else (m >= 10)].sum() / m.sum())) for k, n in [(i, str(i)) for i in range(10)] + [(10, "10以上")]]
    out["remake"] = {str(e): scene(seed=e)[0] for e in REMAKE}; out["remake_span"] = {k: span(out["remake"], k) for k in ("per_book", "moved", "top10")}
    out["cases"] = {k: scene(k)[0] for k in KINDS}
    out["by_hand"] = by_hand(m, res["top10"][0]); assert out["by_hand"]["same"]; dump(RES / "a3584_main.json", out)

    flat = lambda name, v: dict(name=name, per_book=v["per_book"][0], per_book_low=v["per_book"][1], per_book_high=v["per_book"][2], moved=v["moved"][0], top10_pct=v["top10"][0], top10_low=v["top10"][1], top10_high=v["top10"][2], zero_pct=v["zero_pct"], over1_shelves=v["over1_shelves"])
    write_csv(RES / "cases.csv", [flat("主な置き方", out["main"])] + [flat(n, out["cases"][k]) for k, n in KINDS.items()] + [flat(f"作り直し（種 {e}）", out["remake"][str(e)]) for e in REMAKE])
    write_csv(RES / "by_hundred.csv", out["by_hundred"]); write_csv(RES / "books_by_moved.csv", out["books_by_moved"])
    write_csv(DATA / "shelves.csv", [dict(shelf=i + 1, moved=int(s[i]), top80=int(c[i, :80].sum())) for i in range(SHELVES)])
    write_csv(DATA / "shelf1_books.csv", [dict(added=i + 1, moved=int(m[0, i]), top80=int(top[0, i])) for i in range(ADD)])

    # 図1：上から何割の本が、合計の何割か
    fig, ax = plt.subplots(figsize=(8, 4.7)); v = [res[f"top{k}"] for k in TOP]
    ax.bar(range(5), [i[0] for i in v], .6, color=[LIGHT, LIGHT, BLUE, LIGHT, LIGHT], edgecolor=BLUE)
    ax.errorbar(range(5), [i[0] for i in v], [[i[0] - i[1] for i in v], [i[2] - i[0] for i in v]], fmt="none", ecolor=INK, elinewidth=1, capsize=3)
    for i, t in enumerate(v):
        ax.text(i, t[2] + 2, (num(t[0], 2) if 99.9 < t[0] < 100 else num(t[0])) + "%", ha="center", fontsize=10.5)
    from matplotlib.patches import Patch
    ax.legend(handles=[Patch(color=BLUE, label="上の1割（80冊）"), Patch(facecolor=LIGHT, edgecolor=BLUE, label="ほかの切り方")], frameon=False, fontsize=9.5, loc="upper left")
    ax.set_xticks(range(5)); ax.set_xticklabels([f"上から{k}%\n（{8 * k}冊）" for k in TOP]); ax.set_ylim(0, 122); ax.set_yticks(range(0, 101, 20)); ax.set_ylabel("ずらす本の合計に占める割合（%）"); ax.set_title("手間の多い1割の本で、ずらす本の合計の約7割", fontsize=12.5)
    save(fig, "a3584_top_share.png", SRC + "。棚1,000通り、足した本800冊ずつ。細い線は幅")

    # 図2：いつ来た本か
    fig, ax = plt.subplots(figsize=(8.4, 4.6)); h = out["by_hundred"]; t = [k["top10_per_book"] for k in h]; a = [k["per_book"] for k in h]
    ax.bar(range(8), t, .65, color=BLUE, label="上の1割の本の分"); ax.bar(range(8), np.subtract(a, t), .65, bottom=t, color="white", edgecolor=BLUE, label="残りの9割の本の分")
    for i, k in enumerate(a):
        ax.text(i, k + .05, num(k, 2), ha="center", fontsize=9.5)
    ax.axhline(res["per_book"][0], color=INK, lw=1, ls="--", label=f"800冊の平均 {num(res['per_book'][0], 2)}冊"); ax.set_xticks(range(8)); ax.set_xticklabels([f"{k['added_from']}〜\n{k['added_to']}" for k in h]); ax.set_xlabel("足した順（何冊目か）"); ax.set_ylabel("足した本1冊あたりのずらす数（冊）"); ax.set_ylim(0, 3.6)
    ax.legend(frameon=False, fontsize=9.5, loc="upper left"); ax.set_title("手間の多い1割の本は、終わりの200冊に多い", fontsize=12.5)
    save(fig, "a3584_when.png", SRC + "。棚1,000通りの平均")

    # 図3：1つ目の棚
    fig, ax = plt.subplots(figsize=(8.8, 4.2)); q = np.arange(1, ADD + 1); w = top[0] & (m[0] > 0); o = ~top[0]
    ax.vlines(q[w], 0, m[0, w], color=BLUE, lw=1.6, label=f"上の1割の80冊（合計{int(m[0, top[0]].sum())}冊）"); ax.vlines(q[o], 0, m[0, o], color=LIGHT, lw=1.6, label=f"残りの720冊（合計{int(m[0, o].sum())}冊）")
    ax.set_xlim(0, 805); ax.set_ylim(0, m[0].max() + 2); ax.set_yticks(range(0, int(m[0].max()) + 2, 2)); ax.set_xlabel("足した順（何冊目か）"); ax.set_ylabel("その1冊でずらした本（冊）"); ax.legend(frameon=False, fontsize=9.5, loc="upper left")
    ax.set_title("1つ目の棚の例：1冊もずらさない本が続き、終わりに高い線が並ぶ", fontsize=12.5)
    save(fig, "a3584_shelf1.png", SRC + "。棚1つだけの例")

    # 図4：置き方を変える
    fig, axes = plt.subplots(1, 2, figsize=(11.4, 4.4), sharey=True); names = ["主な置き方"] + list(KINDS.values()); rows = [out["main"]] + [out["cases"][k] for k in KINDS]
    side_bars(axes[0], names, [v["per_book"] for v in rows], [BLUE] + [GRAY] * 7, nd=2, unit="冊"); axes[0].axvline(1, color=INK, lw=1, ls="--", label="1冊"); axes[0].legend(frameon=False, fontsize=9.5, loc="lower right"); axes[0].set_title("足す本1冊あたりのずらす数", fontsize=12)
    side_bars(axes[1], names, [v["top10"] for v in rows], [BLUE] + [GRAY] * 7, unit="%"); axes[1].set_title("上の1割の本が占める割合", fontsize=12)
    save(fig, "a3584_cases.png", SRC + "。棚1,000通りの平均。細い線は幅")
    print("done", round(time.time() - t0, 1), "cpu", round(time.process_time(), 1))


if __name__ == "__main__":
    main()
