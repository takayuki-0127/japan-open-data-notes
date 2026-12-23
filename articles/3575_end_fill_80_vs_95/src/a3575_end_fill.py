"""3575 棚全体の詰めが80%で終わるのと95%で終わるのとで、足す本1冊あたりにずらす本は何冊から何冊に増えるか（棚の空き）

共通の場（場の種3573）の始め70%の棚に、1,000冊（終わりは95%）まで足し、途中の詰めごとに数える。この場面の乱数は引かない。
足し始めからの平均と、100冊ずつに分けた値の開きも数える。
"""
import bisect, csv, json, time
from common import *

REMAKE = [357301, 357302, 357303, 357304, 357305]    # 場を作り直す5通りの種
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
    """置き方ごとの、増える本の番号の場所［棚×1,200冊］と、よく増える分野の並び"""
    order, u = draw_field(seed)
    if kind == "even":                 # 均等に増える
        return u, order
    if kind == "lump":                 # よく増える4つの分野が隣どうしに続く
        s = np.argsort(order, 1)[:, 0] % (FIELDS - HOT + 1); w = np.full(order.shape, (1 - HOT_SHARE) / (FIELDS - HOT))
        np.put_along_axis(w, s[:, None] + np.arange(HOT), HOT_SHARE / HOT, 1); return number_place(u, w), order
    if kind == "scatter":              # よく増える所が、1段ぶんずつ20か所に散らばる
        o = np.random.default_rng([seed, 2]).random((SHELVES, 100)).argsort(1); w = np.full(o.shape, (1 - HOT_SHARE) / 80)
        np.put_along_axis(w, o[:, :20], HOT_SHARE / 20, 1); return number_place(u, w), order
    if kind == "change":               # 400冊のあと、よく増える分野が別の4つに入れかわる
        x = number_place(u, field_weight(order)); x[:, 400:] = number_place(u[:, 400:], field_weight(order, skip=HOT)); return x, order
    return number_place(u, field_weight(order, share={"base": HOT_SHARE, "weak": .35, "strong": .65}[kind])), order


def naive_books(x, first):
    """別の作り：1つの棚を、番号の並んだ段ごとの一覧で持ち、1冊ずつ入れて、あふれたら実際に隣の段へ手渡していく。
    返り値：1冊ごとの、段から段へ移した本の数（番号の順が崩れていないことも確かめる）"""
    start = int(np.sum(first)); key = [(i + 1) / start for i in range(start)]; tiers, q = [], 0
    for c in first:
        tiers.append(key[q:q + int(c)]); q += int(c)
    out = []
    for v in x:
        a = max([t for t, b in enumerate(tiers) if b and b[0] <= v], default=0)
        b = min([t for t, c in enumerate(tiers) if c and c[-1] > v], default=TIERS - 1)
        free = [t for t in range(a, b + 1) if len(tiers[t]) < CAP]; moves = 0
        if free:
            bisect.insort(tiers[free[0]], v)
        else:
            room = [t for t in range(TIERS) if len(tiers[t]) < CAP]
            go = min(room, key=lambda t: (t - b if t > b else a - t, t < a))
            if go > b:
                bisect.insort(tiers[b], v)
                for t in range(b, go):
                    tiers[t + 1].insert(0, tiers[t].pop()); moves += 1
            else:
                bisect.insort(tiers[a], v)
                for t in range(a, go, -1):
                    tiers[t - 1].append(tiers[t].pop(0)); moves += 1
        out.append(moves)
    flat = [k for t in tiers for k in t]; assert flat == sorted(flat)
    return out


def span(v):
    return [float(min(v)), float(max(v))]


def spread(x):
    return {"min": float(np.min(x)), "p10": float(q_inv(x, .1)), "median": float(q_inv(x, .5)), "p90": float(q_inv(x, .9)), "max": float(np.max(x))}


def tx(v, nd):
    """四捨五入して3桁ごとに区切った文字"""
    return f"{round_half_up(v, nd):,.{nd}f}"


def bars(ax, x, v, nd=1, width=.6, size=10, unit="", up=.02, **kw):
    """幅の線と数字を付けた棒。v は（値・幅の下・幅の上）の並び"""
    top = max(t[2] for t in v); ax.bar(x, [t[0] for t in v], width, **kw)
    ax.errorbar(x, [t[0] for t in v], [[t[0] - t[1] for t in v], [t[2] - t[0] for t in v]], fmt="none", ecolor=INK, elinewidth=1, capsize=3)
    for i, t in zip(x, v):
        ax.text(i, t[2] + top * up, tx(t[0], nd) + unit, ha="center", fontsize=size)


NAMES = {"base": "主な置き方", "even": "均等に増える", "weak": "偏りが弱い（35%）", "strong": "偏りが強い（65%）", "lump": "4分野が隣どうし", "scatter": "20か所に散らばる", "change": "途中で入れかわる"}


LONG = 1000                          # 足す本の数（70%から95%まで）
FILLS = (75, 80, 85, 90, 95)


def run(kind="base", seed=FIELD_SEED, start=START, books=LONG):
    x, _ = places(kind, seed); x = x[:, :books]; return x, put_books(insert_rank(x, start), even_start(start))[0]


def per_book(m, start, fill):
    """棚全体の詰めが fill % になるまでに足した本1冊あたりの、ずらす本［棚］"""
    return m[:, :fill * 40 - start].mean(1)


def main():
    t0 = time.time(); out = {"field_check": check()}; x, m = run(); a, b = per_book(m, START, 80), per_book(m, START, 95)
    out["main"] = {"to80": mean_band(a), "to95": mean_band(b), "ratio": ratio_band(b, a), "gain": mean_band(b - a), "total80": mean_band(total_moved(m, 400)), "total95": mean_band(total_moved(m, LONG))}
    out["by_fill"] = [dict(fill=f, added=f * 40 - START, per_book=mean_band(per_book(m, START, f)), total=mean_band(total_moved(m, f * 40 - START))) for f in FILLS]
    out["by_100"] = []
    for k in range(100, LONG + 1, 100):
        g = m[:, k - 100:k]; out["by_100"].append(dict(to=k, fill_from=(START + k - 100) / 40, fill_to=(START + k) / 40, per_book=mean_band(g.mean(1)), average_from_start=float(m[:, :k].mean()), overflow_pct=100 * float((g > 0).mean()), per_overflow=float(g[g > 0].mean()) if (g > 0).any() else None))
    out["last100_over_average"] = float(m[:, 900:].mean() / b.mean()); out["last100_share_pct"] = 100 * float(m[:, 900:].sum() / m.sum()); out["last200_share_pct"] = 100 * float(m[:, 800:].sum() / m.sum())
    out["shelves"] = {"to80": spread(a), "to95": spread(b), "to80_zero": int((a == 0).sum()), "to95_below_1": int((b < 1).sum())}
    out["remake"] = []
    for s in REMAKE:
        g = run(seed=s)[1]; p, q = per_book(g, START, 80), per_book(g, START, 95); out["remake"].append(dict(seed=s, to80=float(p.mean()), to95=float(q.mean()), ratio=float(q.mean() / p.mean()), last100=float(g[:, 900:].mean())))
    out["remake_span"] = {k: span([r[k] for r in out["remake"]]) for k in ("to80", "to95", "ratio", "last100")}
    out["kinds"] = []
    for k in NAMES:
        g = m if k == "base" else run(k)[1]; p, q = per_book(g, START, 80), per_book(g, START, 95)
        out["kinds"].append(dict(name=NAMES[k], to80=mean_band(p), to95=mean_band(q), last100=mean_band(g[:, 900:].mean(1))))
    g = run(start=2400, books=1200)[1]; out["start60"] = [dict(fill=f, added=f * 40 - 2400, per_book=mean_band(per_book(g, 2400, f)), last100=float(g[:, f * 40 - 2500:f * 40 - 2400].mean())) for f in (70, 75, 80, 85, 90)]
    out["start60_over_start70_at80"] = ratio_band(per_book(g, 2400, 80), a)
    out["naive"] = {"shelves": 10, "books": LONG, "same": int(sum(naive_books(x[q], even_start()) == m[q].tolist() for q in range(10)))}
    dump(RES / "a3575_main.json", out)
    write_csv(RES / "by_100_books.csv", [dict(added_to=r["to"], fill_to=r["fill_to"], per_book=r["per_book"][0], low=r["per_book"][1], high=r["per_book"][2], average_from_start=r["average_from_start"], overflow_pct=r["overflow_pct"], per_overflow=r["per_overflow"]) for r in out["by_100"]])
    write_csv(RES / "kinds.csv", [{"name": r["name"]} | {f"{c}{t}": r[c][i] for c in ("to80", "to95", "last100") for i, t in enumerate(("", "_low", "_high"))} for r in out["kinds"]])
    write_csv(DATA / "per_book_by_shelf.csv", [dict(shelf=q + 1, to80=float(a[q]), to95=float(b[q])) for q in range(SHELVES)])

    # 図1：80%で終わる・95%で終わる
    fig, ax = plt.subplots(figsize=(7.8, 4.6)); p = np.arange(len(FILLS)); v = [r["per_book"] for r in out["by_fill"]]
    bars(ax, p, v, nd=2, color=BLUE, label="足し始めからの全部の本の平均")
    for i, f in enumerate(FILLS):
        if f in (80, 95):
            ax.scatter([i + .37] * 5, [r[f"to{f}"] for r in out["remake"]], color=GRAY, s=16, label="作り直し5通り" if f == 80 else None)
    ax.set_xticks(p); ax.set_xticklabels([f"{f}%\n（{f * 40 - START:,}冊を足す）" for f in FILLS], fontsize=9.5); ax.texts[0].set_text(tx(v[0][0], 4)); ax.set_ylim(0, 2.6); ax.set_xlabel("棚全体の詰めが何%で終わるか（始めは70%）"); ax.set_ylabel("足す本1冊あたりにずらす本（冊）"); ax.legend(frameon=False, fontsize=9.5, loc="upper left")
    ax.set_title("終わりの詰めが80%から95%になると、1冊あたりにずらす本は大きく増える", fontsize=12.5); save(fig, "a3575_by_end_fill.png", SRC + "。棚1,000通りの平均。細い線は幅", y=-.08)
    # 図2：100冊ずつ
    fig, ax = plt.subplots(figsize=(8.4, 4.7)); p = np.arange(10); bars(ax, p, [r["per_book"] for r in out["by_100"]], nd=2, size=9, color=BLUE, label="その100冊だけの平均")
    ax.plot(p, [r["average_from_start"] for r in out["by_100"]], color=INK, marker="o", mfc="white", lw=1.8, label="足し始めからの平均"); ax.set_xticks(p); ax.set_xticklabels([f"{r['to'] - 99}〜\n{r['to']:,}" for r in out["by_100"]], fontsize=9.5); ax.texts[0].set_text("0"); ax.texts[1].set_text(tx(out["by_100"][1]["per_book"][0], 4))
    ax.annotate(f"{tx(out['main']['to95'][0], 2)}冊", (9, out["main"]["to95"][0]), xytext=(8.42, 2.75), fontsize=9.5, ha="right", bbox=dict(fc="white", ec="none", pad=1), arrowprops=dict(arrowstyle="-", color=INK, lw=.8))
    ax.set_xlabel("足した順（冊目）"); ax.set_ylabel("1冊あたりにずらす本（冊）"); ax.set_ylim(0, 10.6); ax.legend(frameon=False, fontsize=9.5, loc="upper left"); ax.set_title("平均2.10冊の中身：終わりの100冊だけでは1冊あたり8.96冊", fontsize=12.5)
    save(fig, "a3575_by_100_books.png", SRC + "。始め70%。棚1,000通りの平均。細い線は幅", y=-.05)
    # 図3：増え方を変える
    fig, ax = plt.subplots(figsize=(8.4, 4.7)); y = np.arange(len(out["kinds"]))[::-1]; col = [BLUE, GREEN] + [GRAY] * 5
    for i, c, r in zip(y, col, out["kinds"]):
        ax.barh(i + .19, r["to80"][0], .34, color="white", edgecolor=c, lw=1.4, hatch="///"); ax.barh(i - .19, r["to95"][0], .34, color=c); t = r["to95"]
        ax.errorbar(t[0], i - .19, xerr=[[t[0] - t[1]], [t[2] - t[0]]], fmt="none", ecolor=INK, elinewidth=1, capsize=3)
        ax.text(r["to80"][0] + .06, i + .19, tx(r["to80"][0], 4), va="center", fontsize=9); ax.text(t[2] + .06, i - .19, tx(t[0], 2 if t[0] > .1 else 4), va="center", fontsize=9)
    ax.set_yticks(y); ax.set_yticklabels([r["name"] for r in out["kinds"]]); ax.set_xlim(0, 6.6); ax.set_xlabel("足す本1冊あたりにずらす本（冊）")
    ax.legend(handles=[plt.Rectangle((0, 0), 1, 1, fc="white", ec=BLUE, hatch="///"), plt.Rectangle((0, 0), 1, 1, fc=BLUE)], labels=["80%で終わる", "95%で終わる"], frameon=False, fontsize=9.5, loc="upper right")
    ax.set_title("均等に増える棚では、95%で終わっても0.1冊に届かない", fontsize=12.5); save(fig, "a3575_kinds.png", SRC + "。始め70%。棚1,000通りの平均。細い線は幅")
    # 図4：始めの詰め
    fig, ax = plt.subplots(figsize=(7.8, 4.5)); s6, s7 = out["start60"], out["by_fill"][:4]
    ax.plot([r["fill"] for r in s7], [r["per_book"][0] for r in s7], color=BLUE, marker="o", lw=2.2, label="始め70%から足す"); ax.plot([r["fill"] for r in s6], [r["per_book"][0] for r in s6], color=BLUE, ls="--", marker="o", mfc="white", lw=1.8, label="始め60%から足す")
    for r, dy in [(r, .05) for r in s6[2:]] + [(r, -.09) for r in s7[1:]]:
        ax.text(r["fill"] + (-.3 if dy > 0 else .3), r["per_book"][0] + dy, tx(r["per_book"][0], 2), ha="right" if dy > 0 else "left", fontsize=9.5)
    ax.set_xlim(69, 92); ax.set_ylim(-.12, 1.5); ax.set_yticks([0, .5, 1, 1.5]); ax.set_xlabel("棚全体の詰めが何%で終わるか"); ax.set_ylabel("足す本1冊あたりにずらす本（冊）"); ax.legend(frameon=False, fontsize=9.5, loc="upper left")
    ax.set_title("同じ80%で終わっても、始めの詰めで1冊あたりにずらす本は違う", fontsize=12.5); save(fig, "a3575_start_60_70.png", SRC + "。棚1,000通りの平均"); print("done", round(time.time() - t0, 1), round(time.process_time(), 1))


if __name__ == "__main__":
    main()
