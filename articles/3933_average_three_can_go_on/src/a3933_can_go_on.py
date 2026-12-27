"""3933 高さ0〜5を平均3になるように並べると、続けられる並びは何%か（お手玉の投げ方）"""
import csv, json
from common import *
from matplotlib.lines import Line2D
SRC = "出典：作成者が置いた架空の投げ方の場の数え上げ（乱数は使っていない。記事3933）"
r4 = lambda v: round_half_up(v, 4)
name = lambda s: "".join(map(str, s))


def write(path, head, rows):
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f, lineterminator="\n"); w.writerow(head); w.writerows(rows)
    assert len({len(r) for r in csv.reader(open(path, encoding="utf-8"))}) == 1


def share(n, top=TOP, low=0, balls=BALLS):
    """並びの数・続けられる数・割合%。balls="int" は平均が整数なら何でも、None は平均を問わない"""
    a = all_rows(n, top, low).astype(np.int8); s = a.sum(axis=1, dtype=np.int64)
    if balls == "int":
        a = a[s % n == 0]
    elif balls is not None:
        a = a[s == n * balls]
    good = int(can_go_on(a).sum())
    return {"rows": len(a), "good": good, "pct": r4(100 * good / len(a))}


def walk(s, rounds=6):
    """別の作り：拍に沿って rounds 回くり返し、落ちる拍を1つずつ書き込む。
    同じ拍に2つ落ちれば「2つ落ちる」、それがなく高さ0の拍に玉が来れば「空の拍に来る」"""
    n = len(s); land = set()
    for i in range(n * rounds):
        h = s[i % n]
        if h and i + h in land:
            return "2つ落ちる"
        if h:
            land.add(i + h)
    return "空の拍に来る" if any(s[i % n] == 0 and i in land for i in range(n * rounds)) else "続く"


def main():
    got = rounded(field_check())
    out = {"field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}}
    beats = (3, 4, 5, 6)
    out["main"] = {n: share(n) for n in (3, 4, 5, 6, 7)}
    ways = [("上限5（主な場）", dict()), ("上限6", dict(top=6)), ("上限7", dict(top=7)), ("高さ0を使わない", dict(low=1)),
            ("玉2個（平均2）", dict(balls=2)), ("玉4個（平均4）", dict(balls=4)), ("平均が整数なら何でも", dict(balls="int")), ("平均を問わない", dict(balls=None))]
    out["ways"] = {k: {n: share(n, **v) for n in beats} for k, v in ways}
    # 続かない並びの内わけ（別の作り）、型を1票にした割合、同じ高さの組を並べかえたとき
    why, by_type, sets = {}, {}, {}
    for n in beats:
        a = all_rows(n); a = a[a.sum(axis=1) == n * BALLS]; ok = can_go_on(a); c = {"続く": 0, "2つ落ちる": 0, "空の拍に来る": 0}; bad = 0
        for s, k in zip(a.tolist(), ok):
            w = walk(tuple(s)); c[w] += 1; bad += (w == "続く") != bool(k)
        why[n] = {**c, "mismatch": bad}
        one = {max(turns(tuple(s))) for s in a.tolist() if len(set(turns(tuple(s)))) == n}
        by_type[n] = {"all": len(one), "good": len(types(n)), "pct": r4(100 * len(types(n)) / len(one))}
        g = {}
        for s, k in zip(a.tolist(), ok):
            g.setdefault(tuple(sorted(s, reverse=True)), []).append(bool(k))
        sets[n] = {"sets": len(g), "some_order_goes": sum(any(v) for v in g.values()), "every_order_goes": sum(all(v) for v in g.values()),
                   "every_order_sets": [name(s) for s, v in g.items() if all(v)]}
    out["why_not"], out["by_type"], out["same_heights"] = why, by_type, sets
    a = all_rows(3); a = a[a.sum(axis=1) == 9]
    out["rows3"] = {"good": [name(s) for s in a[can_go_on(a)].tolist()], "bad": [name(s) for s in a[~can_go_on(a)].tolist()]}
    json.dump(out, open(RES / "a3933_main.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    write(RES / "ways.csv", ["setting", "beats", "rows", "good_rows", "good_pct"],
          [(k, n, v["rows"], v["good"], v["pct"]) for k, d in out["ways"].items() for n, v in d.items()] + [("上限5（主な場）", 7, *out["main"][7].values())])
    write(RES / "why_not.csv", ["beats", "goes_on", "two_balls_same_beat", "ball_on_empty_beat"], [(n, v["続く"], v["2つ落ちる"], v["空の拍に来る"]) for n, v in why.items()])
    b = all_rows(4); b = b[b.sum(axis=1) == 12]
    write(DATA / "rows_mean3_4beats.csv", ["row", "goes_on", "what_happens"], [(name(s), int(k), walk(tuple(s))) for s, k in zip(b.tolist(), can_go_on(b))])

    # 図1：同じ3つの高さで、続く423と続かない432
    fig, ax = plt.subplots(2, 1, figsize=(8.6, 6.2)); fig.subplots_adjust(hspace=.5)
    for x, s, t in ((ax[0], (4, 2, 3), "4・2・3の順：どの拍にも1つずつ落ちて、続けられる"), (ax[1], (4, 3, 2), "4・3・2の順：同じ拍に3つ落ちて、続けられない")):
        draw_beats(x, s, 9, BLUE if s == (4, 2, 3) else GRAY); x.set_xlim(-.5, 13); x.set_title(t, fontsize=12); x.set_xticks(range(0, 13)); x.set_xlabel("拍の番号")
    ax[0].legend(handles=[Line2D([], [], color=BLUE, lw=1.6, label="玉の行き先（続く並び）"), Line2D([], [], color=GRAY, lw=1.6, label="玉の行き先（続かない並び）"),
                          Line2D([], [], color=BROWN, marker="x", ms=10, mew=3, ls="", label="同じ拍に2つ以上落ちる所")], frameon=False, fontsize=9, loc="upper right")
    ax[0].set_ylim(-.9, 4.0)
    save(fig, "a3933_same_heights_two_orders.png", SRC)

    # 図2：拍の数ごとの割合
    fig, ax = plt.subplots(figsize=(8.2, 4.5)); m = out["main"]; X = list(m)
    ax.bar(X, [m[n]["pct"] for n in X], color=BLUE, width=.58, label="続けられる並びの割合")
    for n in X:
        ax.text(n, m[n]["pct"] + 1.2, f"{round_half_up(m[n]['pct'], 1)}%\n{m[n]['good']:,}／{m[n]['rows']:,}通り", ha="center", fontsize=10)
    ax.set_xticks(X); ax.set_xticklabels([f"{n}拍" for n in X]); ax.set_ylim(0, 80); ax.set_ylabel("続けられる割合（%）"); ax.legend(frameon=False)
    ax.set_title("高さ0〜5、平均3の並びのうち、続けられる割合")
    save(fig, "a3933_share_by_beats.png", SRC)

    # 図3：置き方を変えた割合
    fig, ax = plt.subplots(figsize=(8.6, 4.8))
    style = {"上限5（主な場）": (BLUE, "-", "o"), "上限7": (ORANGE, "-", "s"), "玉4個（平均4）": (ORANGE, "--", "^"), "高さ0を使わない": (GRAY, "--", "D"), "平均を問わない": (GRAY, ":", "o")}
    for k, (c, ls, mk) in style.items():
        ax.plot(beats, [out["ways"][k][n]["pct"] for n in beats], color=c, ls=ls, marker=mk, lw=2.6 if c == BLUE else 1.7, label=k, zorder=4 if c == BLUE else 2)
    ax.set_xticks(beats); ax.set_xticklabels([f"{n}拍" for n in beats]); ax.set_ylim(0, 80); ax.set_ylabel("続けられる割合（%）")
    ax.legend(frameon=False, fontsize=10); ax.set_title("平均をそろえないと、続けられる割合は大きく下がる")
    save(fig, "a3933_settings.png", SRC)
    print(json.dumps({k: v for k, v in out.items() if k != "field_check"}, ensure_ascii=False)); print("field", out["field_check"]["all_equal"])


if __name__ == "__main__":
    main()
