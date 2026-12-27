"""3936 高さ3を続ける基本の型から、つなぎの投げなしで入れる型は何%か（お手玉の投げ方）"""
import csv, json
from itertools import product
from common import *
from matplotlib.lines import Line2D
SRC = "出典：作成者が置いた架空の投げ方の場の数え上げ（乱数は使っていない。記事3936）"
r4 = lambda v: round_half_up(v, 4)
name = lambda s: "".join(map(str, s))


def write(path, head, rows):
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f, lineterminator="\n"); w.writerow(head); w.writerows(rows)
    assert len({len(r) for r in csv.reader(open(path, encoding="utf-8"))}) == 1


def strip_ok(throws, land):
    """別の作り：これから玉が落ちる拍 land から始め、投げを1つずつ書き込む。玉が来た拍だけ投げ、同じ拍に2つ落ちなければよい"""
    land = set(land)
    for i, h in enumerate(throws):
        if (i in land) != (h > 0) or (h and i + h in land):
            return False
        if h:
            land.add(i + h)
    return True


def fewest(s, top, back=False, balls=BALLS):
    """つなぎの投げを0・1・2…個と全部試し、入れる（back なら基本の型へ帰れる）いちばん少ない数・つなぎ・型の始まりを返す"""
    base = (balls,) * 12
    for k in range(5):
        for link in product(range(top + 1), repeat=k):
            for t in turns(s):
                if back:      # 型を続けたあと、t の先頭の拍で型をやめて、つなぎと基本の型へ移る
                    past = {i - 5 * len(t) + h for i, h in enumerate(t * 5) if h}
                    ok = strip_ok(link + base, {x for x in past if x >= 0})
                else:
                    ok = strip_ok(base[:6] + link + t * 5, range(balls))
                if ok:
                    return k, link, t


def look(n, balls=BALLS, top=TOP):
    """型ごとの、入るつなぎの数・帰るつなぎの数・つなぎなしで入れる始まりの数"""
    far = throws_from(basic(balls), top); T = types(n, balls, top)
    home = {st: throws_from(st, top)[basic(balls)] for st in far}
    go = [min(far[coming(t)] for t in turns(s)) for s in T]; back = [min(home[coming(t)] for t in turns(s)) for s in T]
    return T, go, back, [sum(far[coming(t)] == 0 for t in turns(s)) for s in T]


def row(n, balls=BALLS, top=TOP):
    T, go, back, starts = look(n, balls, top)
    return {"types": len(T), "no_link": go.count(0), "pct": r4(100 * go.count(0) / len(T)), "link_counts": np.bincount(go).tolist(), "link_mean": r4(float(np.mean(go))),
            "starts": n * len(T), "starts_no_link": sum(starts), "any_start_pct": r4(100 * sum(starts) / (n * len(T))),
            "back_counts": np.bincount(back).tolist(), "back_mean": r4(float(np.mean(back))), "back_differs": sum(a != b for a, b in zip(go, back)),
            "round_trip_mean": r4(float(np.mean(np.array(go) + np.array(back)))), "need_link": [name(s) for s, k in zip(T, go) if k]}


def flow(ax, throws, first, colours):
    """投げの列を弧で描く。first 投目までが基本の型"""
    for i, h in enumerate(throws):
        c = colours[i]
        if h:
            a = np.linspace(0, np.pi, 40); ax.plot(i + h / 2 - np.cos(a) * h / 2, np.sin(a) * h / 2, color=c, lw=1.7)
        ax.plot(i, 0, "o", ms=7, color=INK, mfc=INK if h else "white", zorder=3); ax.text(i, -.55, str(h), ha="center", va="center", color=c, fontweight="bold")
    ax.axvline(first - .5, color=GRAY, ls=":", lw=1.2); ax.set_yticks([]); ax.spines["left"].set_visible(False); ax.set_ylim(-.9, 3.9); ax.set_xlim(-.6, 20.5)


def main():
    got = rounded(field_check())
    out = {"field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}}
    beats = (3, 4, 5, 6)
    out["three"] = {top: {n: row(n, 3, top) for n in beats} for top in (4, 5, 6, 7)}
    out["three"][9] = {n: row(n, 3, 9) for n in (3, 4, 5)}
    out["four"] = {top: {n: row(n, 4, top) for n in beats} for top in (5, 6, 7)}
    out["old_and_new_types_top7"] = {}       # 上限5でも作れる型と、上限を7に上げて増えた型に分ける
    for n in beats:
        T, go, _, _ = look(n, 3, 7); old = set(types(n)); a = [k for s, k in zip(T, go) if s in old]; b = [k for s, k in zip(T, go) if s not in old]
        out["old_and_new_types_top7"][n] = {"old_types": len(a), "old_no_link": a.count(0), "new_types": len(b), "new_no_link": b.count(0), "new_pct": r4(100 * b.count(0) / len(b))}
    bad = {"go": 0, "back": 0, "checked": 0}  # 別の作り：つなぎの投げを全部試す
    for top, ns in ((5, (3, 4, 5)), (7, (3, 4))):
        for n in ns:
            for s, g, k, _ in zip(*look(n, 3, top)):
                bad["go"] += fewest(s, top)[0] != g; bad["back"] += fewest(s, top, True)[0] != k; bad["checked"] += 1
    out["other_way"] = bad
    link = {}
    for s in ((5, 0, 4), (5, 5, 0, 5, 0), (5, 1, 4, 5, 0)):
        a, b = fewest(s, 5), fewest(s, 5, True); link[name(s)] = {"in": name(a[1]), "start": name(a[2]), "back": name(b[1]), "leave_before": name(b[2])}
    out["links_top5"] = link
    far = throws_from(basic()); out["starts_without_link"] = {n: {name(s): [name(t) for t in turns(s) if far[coming(t)] == 0] for s in types(n)} for n in (3, 4)}
    json.dump(out, open(RES / "a3936_main.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    write(RES / "settings.csv", ["balls", "top", "beats", "types", "no_link_types", "no_link_pct", "link_throws_mean", "any_start_pct", "back_throws_mean"],
          [(b, t, n, v["types"], v["no_link"], v["pct"], v["link_mean"], v["any_start_pct"], v["back_mean"]) for b, k in ((3, "three"), (4, "four")) for t, d in out[k].items() for n, v in d.items()])
    write(DATA / "links_by_type.csv", ["top", "beats", "type", "link_throws_in", "link_throws_back", "starts_without_link"],
          [(top, n, name(s), g, k, c) for top in (5, 7) for n in beats for s, g, k, c in zip(*look(n, 3, top))])

    # 図1：つなぎなしで入れる 441 と、つなぎ1投の 504
    fig, ax = plt.subplots(2, 1, figsize=(9.4, 6.4)); fig.subplots_adjust(hspace=.5)
    L = link["504"]; k = tuple(map(int, L["in"])); t = tuple(map(int, L["start"])); a = next(x for x in turns((4, 4, 1)) if far[coming(x)] == 0)
    flow(ax[0], (3,) * 6 + a * 3, 6, [GREEN] * 6 + [BLUE] * 9); ax[0].set_title("つなぎなしで入れる：3・3・3のあと、すぐ" + "・".join(map(str, a)), fontsize=12)
    flow(ax[1], (3,) * 6 + k + t * 3, 6, [GREEN] * 6 + [PURPLE] * len(k) + [BLUE] * 9); ax[1].axvline(6 + len(k) - .5, color=GRAY, ls=":", lw=1.2)
    ax[1].set_title(f"つなぎがいる：高さ{L['in']}を1投はさんでから" + "・".join(map(str, t)), fontsize=12)
    for x in ax:
        x.set_xticks(range(0, 21)); x.set_xlabel("拍の番号")
    ax[0].legend(handles=[Line2D([], [], color=GREEN, label="基本の型（高さ3だけ）"), Line2D([], [], color=PURPLE, label="つなぎの投げ"), Line2D([], [], color=BLUE, label="入った先の型"),
                          Line2D([], [], color=INK, marker="o", mfc="white", ls="", label="投げる玉のない拍")], frameon=False, fontsize=9, loc="upper right", ncol=2)
    save(fig, "a3936_examples.png", SRC)

    # 図2：上限5と7の積み上げ
    fig, ax = plt.subplots(figsize=(9, 4.8)); lab = []; x = 0; X = []
    for top in (5, 7):
        for n in beats[:3]:
            v = out["three"][top][n]; X.append(x); lab.append(f"{n}拍")
            ax.bar(x, v["pct"], color=GREEN, width=.66, label="つなぎなしで入れる" if x == 0 else None); ax.bar(x, 100 - v["pct"], bottom=v["pct"], color=PURPLE, width=.66, label="つなぎがいる" if x == 0 else None)
            ax.text(x, v["pct"] / 2, f"{round_half_up(v['pct'], 1)}%\n{v['no_link']}／{v['types']}", ha="center", va="center", color="white", fontsize=10.5); x += 1
        x += .6
    ax.set_xticks(X); ax.set_xticklabels(lab); ax.set_ylim(0, 116); ax.set_yticks(range(0, 101, 20)); ax.set_ylabel("型の割合（%）")
    ax.text(1, -17, "高さの上限5", ha="center"); ax.text(4.6, -17, "高さの上限7", ha="center")
    ax.legend(frameon=False, loc="upper center", ncol=2); ax.set_title("基本の型から、つなぎなしで入れる型の割合（玉3個、始める拍は選ぶ）")
    save(fig, "a3936_no_link_share.png", SRC, y=-.05)

    # 図3：始める拍を選ぶとき・選ばないとき
    fig, ax = plt.subplots(1, 2, figsize=(10.2, 4.4), sharey=True); fig.subplots_adjust(wspace=.12)
    for x, top in zip(ax, (5, 7)):
        a = [out["three"][top][n]["pct"] for n in beats]; b = [out["three"][top][n]["any_start_pct"] for n in beats]
        x.plot(beats, a, "-o", color=GREEN, lw=2.3, label="いちばん入りやすい拍から"); x.plot(beats, b, "--o", color=GRAY, lw=2, label="始める拍を選ばない")
        for n, p, q in zip(beats, a, b):
            x.text(n, p + 3.5, f"{round_half_up(p, 1)}", ha="center", fontsize=10); x.text(n, q + 3.5, f"{round_half_up(q, 1)}", ha="center", fontsize=10)
        x.set_xticks(beats); x.set_xticklabels([f"{n}拍" for n in beats]); x.set_xlim(2.7, 6.3); x.set_ylim(0, 142); x.set_yticks(range(0, 101, 20)); x.set_title(f"高さの上限{top}"); x.legend(frameon=False, fontsize=9.5, loc="upper left")
    ax[0].set_ylabel("つなぎなしで入れる割合（%）")
    save(fig, "a3936_choose_start.png", SRC)
    print(json.dumps({k: v for k, v in out.items() if k != "field_check"}, ensure_ascii=False)); print("field", out["field_check"]["all_equal"])


if __name__ == "__main__":
    main()
