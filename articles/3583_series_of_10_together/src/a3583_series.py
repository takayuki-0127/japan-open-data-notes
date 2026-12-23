"""3583 10冊ずつの続き物がまとまって入ると、あふれる時期とずらす本はどう変わるか（棚の空き）

共通の場（場の種3573）の増える本の乱数の前から80個を、続き物80組の番号の場所に使う。この場面の乱数は引かない。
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


SIZES = (2, 5, 10, 20)
USE = [k for k in KINDS if k != "change"]        # 続き物は増える本の乱数の前から80個だけを使うので、途中で入れかわる置き方は使わない


def series_rank(x, start, size):
    """size 冊ずつの続き物が、1組ずつまとまって入るときの入れる場所。1組の番号の場所は1つで、2冊目からはすぐ前の巻のすぐ後ろ"""
    y = (x[:, :ADD // size, None] + np.arange(size) * 1e-10).reshape(len(x), -1)
    return insert_rank(np.minimum(y, 1 - 1e-12), start)


def naive(x, got, size=10, shelves=10):
    """別の作り：番号の並んだ段ごとの一覧に、続き物を1冊ずつ入れて送る。番号は（場所, 巻）の組で持つ"""
    same = []
    for q in range(shelves):
        tier = [[((28 * k + j + 1) / START, 0) for j in range(28)] for k in range(TIERS)]; count = 0; first = ADD + 1
        for i in range(ADD):
            v = (x[q, i // size], 1 + i % size); a = max([k for k in range(TIERS) if tier[k][0] <= v], default=0); b = a + 1 if tier[a][-1] <= v and a + 1 < TIERS else a
            can = [k for k in range(a, b + 1) if len(tier[k]) < CAP]
            if can:
                tier[can[0]].append(v); tier[can[0]].sort(); continue
            first = min(first, i + 1); room = [k for k in range(TIERS) if len(tier[k]) < CAP]; e = min([k for k in room if k > b], default=10 ** 6); f = max([k for k in room if k < a], default=-10 ** 6)
            if e - b <= a - f:
                tier[b].append(v); tier[b].sort()
                for k in range(b, e):
                    tier[k + 1].insert(0, tier[k].pop()); count += 1
            else:
                tier[a].append(v); tier[a].sort()
                for k in range(a, f, -1):
                    tier[k - 1].append(tier[k].pop(0)); count += 1
        same.append([first, count] == [int(got[0][q]), int(got[1][q])])
    return {"shelves": shelves, "same": int(sum(same))}


def formula_set(size, share=None, room=CAP - START // TIERS):
    """最初にあふれる冊目の平均を、段ごとの割合から計算した値。空き room 冊の段には組が room÷size 組まで入り、その次の組の途中であふれる。
    組が段と段の境目に来る場合は入れない。1組が空きより長いときは、1組目の room＋1 冊目"""
    share = share or [HOT_SHARE / HOT / 5] * (HOT * 5) + [(1 - HOT_SHARE) / (FIELDS - HOT) / 5] * (TIERS - HOT * 5); fit = room // size
    return float(room + 1) if fit == 0 else (formula_first(share, fit) - 1) * size + room - fit * size + 1


def scene(kind="base", seed=FIELD_SEED, sizes=(10,)):
    x, r, start = setting(kind, seed); m1, _, _ = put_books(r, even_start(start)); f1, s1 = first_full(m1), total_moved(m1); raw = {1: m1}
    res = {"first1": mean_band(f1), "moved1": mean_band(s1)}
    for z in sizes:
        m, _, _ = put_books(series_rank(x, start, z), even_start(start)); f, s = first_full(m), total_moved(m); raw[z] = m
        res |= {f"first{z}": mean_band(f), f"moved{z}": mean_band(s), f"first_ratio{z}": ratio_band(f, f1), f"moved_ratio{z}": ratio_band(s, s1), f"moved_more{z}": mean_band(s - s1)}
    return res, x, raw


def main():
    t0 = time.time(); out = {"field_check": check()}; res, x, raw = scene(sizes=SIZES); a, b = raw[1], raw[10]; f1, s1, f, s = first_full(a), total_moved(a), first_full(b), total_moved(b)
    out["main"] = {k: v for k, v in res.items() if k[-1] == "1" or k.endswith("10")} | {"later_shelves": int((f >= f1).sum()), "less_shelves": int((s <= s1).sum()), "first_set_mean": float(np.ceil(f / 10).mean()),
                    "first_dist1": ends(f1), "first_dist10": ends(f), "moved_dist1": ends(s1), "moved_dist10": ends(s), "pushing_books_pct": [100 * float((m > 0).mean()) for m in (a, b)], "per_push": [float(m.sum() / (m > 0).sum()) for m in (a, b)]}
    out["by_size"] = [dict(size=z, sets=ADD // z, first=res[f"first{z}"], moved=res[f"moved{z}"], first_ratio=res.get(f"first_ratio{z}", (1., 1., 1.)), moved_ratio=res.get(f"moved_ratio{z}", (1., 1., 1.)),
                           full_in_first_set_pct=100 * float((first_full(raw[z]) <= z).mean()), less_shelves=int((total_moved(raw[z]) <= s1).sum()) if z > 1 else None) for z in (1, *SIZES)]
    out["first_formula"] = {str(z): formula_set(z) for z in (1, *SIZES)}; out["first_formula_even10"] = formula_set(10, [1 / TIERS] * TIERS)
    out["by_added"] = [dict(added=k, moved1=float(total_moved(a, k).mean()), moved10=float(total_moved(b, k).mean())) for k in range(100, 801, 100)]
    keys = ("first1", "first10", "moved1", "moved10", "first_ratio10", "moved_ratio10")
    out["remake"] = {str(e): scene(seed=e)[0] for e in REMAKE}; out["remake_span"] = {k: span(out["remake"], k) for k in keys}
    out["cases"] = {k: scene(k)[0] for k in USE}
    out["naive"] = naive(x, (f, s)); dump(RES / "a3583_main.json", out)

    flat = lambda name, v: dict(name=name, first1=v["first1"][0], first10=v["first10"][0], **{f"first_ratio{e}": v["first_ratio10"][i] for i, e in enumerate(("", "_low", "_high"))}, moved1=v["moved1"][0], moved10=v["moved10"][0], **{f"moved_ratio{e}": v["moved_ratio10"][i] for i, e in enumerate(("", "_low", "_high"))})
    write_csv(RES / "cases.csv", [flat("主な置き方", out["main"])] + [flat(KINDS[k], out["cases"][k]) for k in USE] + [flat(f"作り直し（種 {e}）", out["remake"][str(e)]) for e in REMAKE])
    write_csv(RES / "by_size.csv", [dict(size=e["size"], sets=e["sets"], first=e["first"][0], first_ratio=e["first_ratio"][0], moved=e["moved"][0], moved_ratio=e["moved_ratio"][0], full_in_first_set_pct=e["full_in_first_set_pct"]) for e in out["by_size"]])
    write_csv(DATA / "shelves.csv", [dict(shelf=i + 1, first1=int(f1[i]), first10=int(f[i]), moved1=int(s1[i]), moved10=int(s[i])) for i in range(SHELVES)])

    # 図1：時期とずらす本
    fig, axes = plt.subplots(1, 2, figsize=(10.4, 4.7))
    for ax, k, yl, tt in ((axes[0], "first", "最初に段があふれるのは何冊目か（平均）", "あふれる時期は約3分の1に早まる"), (axes[1], "moved", "800冊を足すまでにずらす本（冊、平均）", "ずらす本は約1.5倍")):
        for i, z, col, lab in ((0, 1, BLUE, "1冊ずつ"), (1, 10, ORANGE, "10冊ずつの続き物")):
            bars(ax, [i], [out["main"][f"{k}{z}"]], color=col, label=lab, up=8 if k == "first" else 25)
            ax.scatter([i + .36] * 5, [e[f"{k}{z}"][0] for e in out["remake"].values()], color=GRAY, s=16, label="作り直し5通り" if i else None)
        ax.set_xticks([0, 1]); ax.set_xticklabels(["1冊ずつ\n（800か所）", "10冊ずつの続き物\n（80組）"]); ax.set_ylabel(yl); ax.set_title(tt, fontsize=12.5); ax.set_ylim(0, 400 if k == "first" else 1450)
    axes[0].legend(frameon=False, fontsize=9.5, loc="upper right"); fig.tight_layout(w_pad=2.5)
    save(fig, "a3583_first_and_moved.png", SRC + "。棚1,000通りの平均。細い線は幅")

    # 図2：続き物の長さ
    fig, axes = plt.subplots(1, 2, figsize=(10.4, 4.4)); e = out["by_size"]
    for ax, k, yl, top in ((axes[0], "first", "最初に段があふれるのは何冊目か（平均）", 340), (axes[1], "moved", "800冊を足すまでにずらす本（冊、平均）", 1750)):
        bars(ax, [0], [e[0][k]], color=BLUE, up=top * .015, label="1冊ずつ"); bars(ax, [1, 2, 3, 4], [g[k] for g in e[1:]], color=ORANGE, up=top * .015, label="続き物")
        ax.set_xticks(range(5)); ax.set_xticklabels(["1冊", "2冊", "5冊", "10冊", "20冊"]); ax.set_xlabel("1組の冊数（合計はどれも800冊）"); ax.set_ylabel(yl); ax.set_ylim(0, top)
    axes[0].legend(frameon=False, fontsize=9.5, loc="upper right"); axes[0].set_title("長い続き物ほど早くあふれる", fontsize=12.5); axes[1].set_title("ずらす本は多くなる", fontsize=12.5); fig.tight_layout(w_pad=2.5)
    save(fig, "a3583_by_size.png", SRC + "。棚1,000通りの平均。細い線は幅。始めの空きは1段12冊")

    # 図3：棚ごと
    fig, ax = plt.subplots(figsize=(6.6, 6)); less = s <= s1; top = 2700
    ax.scatter(s1[~less], s[~less], s=11, color=LIGHT, label=f"続き物のほうが多い（{int((~less).sum())}通り）"); ax.scatter(s1[less], s[less], s=13, color=BROWN, label=f"続き物のほうが少ないか同じ（{int(less.sum())}通り）")
    top = float(np.ceil(max(s1.max(), s.max()) / 500) * 500); ax.plot([0, top], [0, top], color=INK, lw=1, ls="--", label="同じ数の線"); ax.set_xlim(0, top); ax.set_ylim(0, top); ax.set_aspect("equal")
    ax.set_xlabel("1冊ずつのときのずらす本（冊）"); ax.set_ylabel("10冊ずつの続き物のときのずらす本（冊）"); ax.legend(frameon=False, fontsize=9, loc="lower right"); ax.set_title("棚ごとに見ると、減る棚も1割ほどある", fontsize=12.5)
    save(fig, "a3583_each_shelf.png", SRC + "。点は棚1つ、全部で1,000通り")

    # 図4：置き方を変える
    fig, axes = plt.subplots(1, 2, figsize=(11.4, 4.3), sharey=True); y = np.arange(len(USE) + 1)[::-1]; rows = [out["main"]] + [out["cases"][k] for k in USE]
    for ax, k, tt in ((axes[0], "first", "最初に段があふれる冊目"), (axes[1], "moved", "800冊を足すまでにずらす本（冊）")):
        ax.barh(y + .2, [v[f"{k}1"][0] for v in rows], .36, color=[GREEN if i == 1 else BLUE for i in range(len(rows))]); ax.barh(y - .2, [v[f"{k}10"][0] for v in rows], .36, color=ORANGE)
        top = max(max(v[f"{k}1"][0], v[f"{k}10"][0]) for v in rows)
        for a_, v in zip(y, rows):
            ax.text(v[f"{k}1"][0] + top * .012, a_ + .2, num(v[f"{k}1"][0]), va="center", fontsize=8.5); ax.text(v[f"{k}10"][0] + top * .012, a_ - .2, f"{num(v[f'{k}10'][0])}（{num(v[f'{k}_ratio10'][0], 2)}倍）", va="center", fontsize=8.5)
        ax.set_xlim(0, top * 1.24); ax.set_title(tt, fontsize=12)
    axes[0].set_yticks(y); axes[0].set_yticklabels(["主な置き方"] + [KINDS[k] for k in USE], fontsize=9.5)
    from matplotlib.patches import Patch
    axes[1].legend(handles=[Patch(color=BLUE, label="1冊ずつ"), Patch(color=GREEN, label="1冊ずつ（均等な増え方）"), Patch(color=ORANGE, label="10冊ずつの続き物")], frameon=False, fontsize=9, loc="lower right")
    save(fig, "a3583_cases.png", SRC + "。棚1,000通りの平均。倍は1冊ずつと比べた値")
    print("done", round(time.time() - t0, 1), "cpu", round(time.process_time(), 1))


if __name__ == "__main__":
    main()
