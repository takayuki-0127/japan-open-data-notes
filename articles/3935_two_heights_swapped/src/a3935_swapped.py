"""3935 続けられる型の2か所の高さを入れ違えて覚えても続けられるのは何%か（お手玉の投げ方）"""
import csv, json
from itertools import combinations, permutations
from common import *
from matplotlib.lines import Line2D
SRC = "出典：作成者が置いた架空の投げ方の場の数え上げ（乱数は使っていない。記事3935）"
r4 = lambda v: round_half_up(v, 4)
name = lambda s: "".join(map(str, s))


def write(path, head, rows):
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f, lineterminator="\n"); w.writerow(head); w.writerows(rows)
    assert len({len(r) for r in csv.reader(open(path, encoding="utf-8"))}) == 1


def what_happens(s, rounds=6):
    """別の作り：拍に沿ってくり返し、落ちる拍を1つずつ書き込む"""
    n = len(s); land = set()
    for i in range(n * rounds):
        h = s[i % n]
        if h and i + h in land:
            return "2つ落ちる"
        if h:
            land.add(i + h)
    return "空の拍に来る" if any(s[i % n] == 0 and i in land for i in range(n * rounds)) else "続く"


def swaps(n, top=TOP, balls=BALLS):
    """型ごとに、高さの違う2か所を入れ違えた全部"""
    out = []
    for s in types(n, balls, top):
        for i, j in combinations(range(n), 2):
            if s[i] != s[j]:
                t = list(s); t[i], t[j] = t[j], t[i]; t = tuple(t); w = what_happens(t); k = bool(can_go_on([t])[0])
                assert (w == "続く") == k
                out.append({"type": s, "i": i, "j": j, "after": t, "diff": abs(s[i] - s[j]), "good": k, "why": w, "next": j - i in (1, n - 1),
                            "same_type": k and max(turns(t)) == s})
    return out


def summary(v, n):
    per = {}
    for r in v:
        per.setdefault(r["type"], []).append(r["good"])
    near = [r["good"] for r in v if r["next"]]; pct = lambda a: r4(100 * float(np.mean(a)))
    return {"types": len(per), "pairs": len(v), "good": sum(r["good"] for r in v), "pct": pct([r["good"] for r in v]), "pct_by_type_mean": pct([np.mean(a) for a in per.values()]),
            "types_with_some": sum(any(a) for a in per.values()), "types_with_some_pct": pct([any(a) for a in per.values()]), "next_pairs": len(near), "next_good": sum(near), "next_pct": pct(near),
            "rule_mismatch": sum(r["good"] != (r["diff"] % n == 0) for r in v), "same_type_after": sum(r["same_type"] for r in v),
            "two_balls": sum(r["why"] == "2つ落ちる" for r in v), "empty_beat": sum(r["why"] == "空の拍に来る" for r in v)}


def main():
    got = rounded(field_check())
    out = {"field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}}
    S = {(top, n): swaps(n, top) for top in (5, 6, 7) for n in (3, 4, 5, 6)}
    out["swap"] = {f"top{t}": {n: summary(S[t, n], n) for n in (3, 4, 5, 6)} for t in (5, 6, 7)}
    out["four_balls_top7"] = {n: summary(swaps(n, 7, 4), n) for n in (4, 5)}
    out["shuffle_top5"] = {}
    for n in (3, 4, 5, 6):
        v = [bool(k) for s in types(n) for k in can_go_on(np.array(sorted(set(permutations(s)))))]
        out["shuffle_top5"][n] = {"orders": len(v), "good": sum(v), "pct": r4(100 * float(np.mean(v)))}
    out["by_diff_top5"] = {n: {d: {"pairs": sum(r["diff"] == d for r in S[5, n]), "good": sum(r["diff"] == d and r["good"] for r in S[5, n])} for d in range(1, 6)} for n in (3, 4, 5)}
    out["good_list_4"] = [f"{name(r['type'])}→{name(r['after'])}" for r in S[5, 4] if r["good"]]
    json.dump(out, open(RES / "a3935_main.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    cols = list(out["swap"]["top5"][4])
    write(RES / "settings.csv", ["top", "beats"] + cols, [[t, n] + list(out["swap"][f"top{t}"][n].values()) for t in (5, 6, 7) for n in (3, 4, 5, 6)])
    write(DATA / "swaps_top5.csv", ["beats", "type", "place1", "place2", "after", "height_difference", "goes_on", "what_happens", "same_type_after"],
          [(n, name(r["type"]), r["i"] + 1, r["j"] + 1, name(r["after"]), r["diff"], int(r["good"]), r["why"], int(r["same_type"])) for n in (3, 4, 5) for r in S[5, n]])

    # 図1：5304 の0と4、5と3を入れ違えた形
    fig, ax = plt.subplots(3, 1, figsize=(8.8, 8.4)); fig.subplots_adjust(hspace=.6)
    for x, s, t, c in ((ax[0], (5, 3, 0, 4), "もとの型 5・3・0・4", BLUE), (ax[1], (5, 3, 4, 0), "0と4（差が4）を入れ違えた 5・3・4・0：続けられる", BLUE), (ax[2], (3, 5, 0, 4), "5と3（差が2）を入れ違えた 3・5・0・4：続けられない", GRAY)):
        draw_beats(x, s, 12, c); x.set_xlim(-.5, 17); x.set_ylim(-.9, 3.9 if x is ax[0] else 2.8); x.set_xticks(range(17)); x.set_title(t, fontsize=12)
    ax[2].set_xlabel("拍の番号")
    ax[0].legend(handles=[Line2D([], [], color=BLUE, lw=1.6, label="玉の行き先（続く）"), Line2D([], [], color=GRAY, lw=1.6, label="玉の行き先（続かない）"),
                          Line2D([], [], color=INK, marker="o", mfc="white", ls="", label="高さ0の拍"), Line2D([], [], color=BROWN, marker="x", ms=10, mew=3, ls="", label="同じ拍に2つ落ちる所")], frameon=False, fontsize=8.5, loc="upper right", ncol=2)
    save(fig, "a3935_examples.png", SRC)

    # 図2：高さの差ごとの組の数
    fig, ax = plt.subplots(1, 2, figsize=(10.4, 4.4)); fig.subplots_adjust(wspace=.25)
    for x, n in zip(ax, (4, 5)):
        d = out["by_diff_top5"][n]; g = [d[k]["good"] for k in d]; p = [d[k]["pairs"] - d[k]["good"] for k in d]
        x.bar(list(d), g, color=BLUE, width=.6, label="続けられる"); x.bar(list(d), p, bottom=g, color=GRAY, width=.6, label="続けられない")
        for k in d:
            x.text(k, d[k]["pairs"] + (.4 if n == 4 else 1.4), str(d[k]["pairs"]), ha="center", fontsize=10)
        x.set_xlabel("入れ違えた2つの高さの差"); x.set_ylabel("2か所の組の数"); x.set_title(f"{n}拍の型：{sum(p) + sum(g)}組のうち{sum(g)}組が続く"); x.set_ylim(0, 21 if n == 4 else 78); x.set_yticks(range(0, 21, 4) if n == 4 else range(0, 71, 10)); x.legend(frameon=False, loc="upper right", ncol=2, fontsize=10)
    save(fig, "a3935_by_difference.png", SRC)

    # 図3：上限を変えた割合
    fig, ax = plt.subplots(figsize=(8.2, 4.6)); X = np.arange(4)
    for k, (t, c, lab) in enumerate(((5, BLUE, "上限5（主な場）"), (6, GRAY, "上限6"), (7, ORANGE, "上限7"))):
        v = [out["swap"][f"top{t}"][n]["pct"] for n in (3, 4, 5, 6)]; ax.bar(X + (k - 1) * .27, v, width=.25, color=c, label=lab)
        for x, y in zip(X + (k - 1) * .27, v):
            ax.text(x, y + .7, f"{round_half_up(y, 1)}", ha="center", fontsize=9)
    ax.set_xticks(X); ax.set_xticklabels(["3拍", "4拍", "5拍", "6拍"]); ax.set_ylim(0, 54); ax.set_ylabel("続けられる組の割合（%）"); ax.legend(frameon=False)
    ax.set_title("2か所を入れ違えても続けられる割合（玉3個）")
    save(fig, "a3935_by_top.png", SRC)
    print(json.dumps({k: v for k, v in out.items() if k != "field_check"}, ensure_ascii=False)); print("field", out["field_check"]["all_equal"])


if __name__ == "__main__":
    main()
