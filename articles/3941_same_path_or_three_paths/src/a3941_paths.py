"""3941 3個の玉が全部同じ道をたどる型と、3個とも別々の道をたどる型は何%ずつか（お手玉の投げ方）"""
import csv, json
from common import *
from matplotlib.lines import Line2D
SRC = "出典：作成者が置いた架空の投げ方の場の数え上げ（乱数は使っていない。記事3941）"
r4 = lambda v: round_half_up(v, 4)
name = lambda s: "".join(map(str, s))
pct = lambda k, n: r4(100 * k / n)


def write(path, head, rows):
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f, lineterminator="\n"); w.writerow(head); w.writerows(rows)
    assert len({len(r) for r in csv.reader(open(path, encoding="utf-8"))}) == 1


def follow(s, rounds):
    """別の作り：玉に番号を付け、1拍ずつ投げる。[(投げた拍, 高さ, 玉の番号)] を返す"""
    n = len(s); at = {}; k = 0; out = []
    for i in range(-max(s) - n, 0):
        if i + s[i % n] >= 0:
            at[i + s[i % n]] = k; k += 1
    at = {t: j for j, t in enumerate(sorted(at))}       # 落ちる順に玉1・玉2・玉3
    for i in range(n * rounds):
        h = s[i % n]
        if h:
            b = at.pop(i); at[i + h] = b; out.append((i, h, b))
    return out


def paths_by_ball(s):
    """玉ごとに、投げられた「型の中の拍」を集め、集まりが同じ玉を1組と数える"""
    n = len(s); seen = {}
    for i, _, b in follow(s, 12):
        seen.setdefault(b, set()).add(i % n)
    kinds = {}
    for v in seen.values():
        kinds[frozenset(v)] = kinds.get(frozenset(v), 0) + 1
    return sorted(kinds.values(), reverse=True)


def share(rows, balls=3):
    """同じ道・いくつかに分かれる・全部別の道の数と割合"""
    k = [len(paths(s)) for s in rows]; n = len(k)
    if not n:
        return {"all": 0}
    a, c = k.count(1), k.count(balls); b = n - a - c
    return {"all": n, "one_path": a, "between": b, "all_apart": c, "one_path_pct": pct(a, n), "between_pct": pct(b, n), "all_apart_pct": pct(c, n)}


def main():
    got = rounded(field_check())
    out = {"field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}}
    T = {(b, t, n): types(n, b, t) for b, t, ns in ((3, 5, (3, 4, 5, 6, 7)), (3, 6, (3, 4, 5, 6)), (3, 7, (3, 4, 5, 6)), (3, 8, (3, 4, 5, 6)), (4, 7, (4, 5, 6))) for n in ns}
    key = lambda b, t, n: f"balls{b}_top{t}_beats{n}"
    out["by_type"] = {key(b, t, n): share(v, b) for (b, t, n), v in T.items()}
    out["by_row_top5"] = {n: share([tuple(r) for r in good_rows(n).tolist()]) for n in (3, 4, 5, 6)}
    out["no_zero_top5"] = {n: share(types(n, low=1)) for n in (4, 5, 6)}
    out["lists_top5"] = {n: {k: [name(s) for s in T[3, 5, n] if len(paths(s)) == k] for k in (1, 2, 3)} for n in (3, 4, 5, 6)}
    # 上限を1つ上げて初めて入る型（いちばん高い投げが、その上限の型）だけの内わけ
    out["added_by_top"] = {t: {n: share([s for s in T[3, t, n] if max(s) == t]) for n in (4, 5, 6)} for t in (6, 7, 8)}
    # 拍の数と同じ高さの投げは、型の中の同じ拍へ戻る。その投げがある型と、ない型に分ける
    out["own_beat_throw"] = {key(3, t, n): {"with": share([s for s in T[3, t, n] if n in s]), "without": share([s for s in T[3, t, n] if n not in s])} for t in (5, 6, 7) for n in (4, 5, 6)}
    chk = [s for (b, t, n), v in T.items() if t <= 7 for s in v]
    out["ball_by_ball_check"] = {"types": len(chk), "mismatch": sum(paths_by_ball(s) != paths(s) for s in chk)}
    json.dump(out, open(RES / "a3941_main.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    write(RES / "paths_by_top.csv", ["balls", "top_height", "beats", "types", "one_path", "between", "all_apart", "one_path_pct", "between_pct", "all_apart_pct"],
          [(b, t, n, *out["by_type"][key(b, t, n)].values()) for b, t, n in T])
    write(DATA / "types_and_paths_top5.csv", ["beats", "type", "paths", "balls_on_each_path"], [(n, name(s), len(paths(s)), "+".join(map(str, paths(s)))) for n in (3, 4, 5, 6, 7) for s in T[3, 5, n]])

    # 図1：道の3つの分かれ方（4拍。0のない型から、並べた順で始めの1つずつ）
    pick = {}
    for s in T[3, 5, 4]:
        if 0 not in s: pick.setdefault(len(paths(s)), s)
    word = {1: "3個とも同じ道", 2: "2個と1個に分かれる", 3: "3個とも別の道"}
    fig, ax = plt.subplots(3, 1, figsize=(9, 8.8)); fig.subplots_adjust(hspace=.6); a = np.linspace(0, np.pi, 40)
    for x, k in zip(ax, (1, 2, 3)):
        s = pick[k]
        for e in range(0, 13, 4): x.axvline(e - .5, color=GRAY, lw=.8, ls=":")
        for i, h, b in follow(s, 3):
            c = (BLUE, ORANGE, GREEN)[b]
            x.plot(i + h / 2 - np.cos(a) * h / 2, np.sin(a) * h / 2, color=c, lw=1.8); x.plot(i, 0, "o", ms=8, color=c, zorder=3)
            x.text(i, -.6, str(h), ha="center", va="center")
        x.set_ylim(-1, 2.9); x.set_xlim(-.6, 16.6); x.set_yticks([]); x.spines["left"].set_visible(False); x.set_xticks(range(0, 17)); x.set_xlabel("拍の番号（点線は、型の始まり）", fontsize=9)
        x.set_title(f"{'・'.join(map(str, s))} の型：{word[k]}", fontsize=12)
    fig.legend(handles=[Line2D([], [], color=c, marker="o", label=f"玉{i + 1}") for i, c in enumerate((BLUE, ORANGE, GREEN))], title="玉の色分け", frameon=False, fontsize=10, ncol=3, loc="upper center", bbox_to_anchor=(.5, 1.0))
    save(fig, "a3941_three_ways.png", SRC, .04)

    # 図2・図3：割合の積み上げ
    def bars(x, top, beats):
        for y, n in enumerate(beats):
            v = out["by_type"][key(3, top, n)]; left = 0
            for k, c in (("one_path", BLUE), ("between", LIGHT), ("all_apart", ORANGE)):
                p = v[k + "_pct"]; wide = p > 6; x.barh(y, p, left=left, color=c, height=.62); q = round_half_up(p, 1)
                x.text(left + p / 2 if wide else left + p + .8, y, f"{q}%\n{v[k]}" if wide else f"{q}%（{v[k]}）", ha="center" if wide else "left", va="center", fontsize=9.5, color="white" if wide and c != LIGHT else INK)
                left += p
        x.set_yticks(range(len(beats))); x.set_yticklabels([f"{n}拍\n（{out['by_type'][key(3, top, n)]['all']}の型）" for n in beats]); x.invert_yaxis(); x.set_xlim(0, 112); x.set_xticks(range(0, 101, 20))
    box = [plt.Rectangle((0, 0), 1, 1, color=c) for c in (BLUE, LIGHT, ORANGE)]; lab = ["3個とも同じ道", "2個と1個", "3個とも別の道"]
    fig, ax = plt.subplots(figsize=(8.8, 3.9)); bars(ax, 5, (4, 5, 6)); ax.set_xlabel("型の割合（%）。％の下とかっこの中は型の数"); ax.set_title("玉3個・高さの上限5", pad=32)
    ax.legend(box, lab, frameon=False, ncol=3, loc="lower center", bbox_to_anchor=(.5, .99), fontsize=10)
    save(fig, "a3941_top5.png", SRC, -.06)
    fig, ax = plt.subplots(2, 1, figsize=(8.8, 7)); fig.subplots_adjust(hspace=.35)
    for x, t in zip(ax, (6, 7)): bars(x, t, (4, 5, 6)); x.set_title(f"玉3個・高さの上限{t}")
    ax[1].set_xlabel("型の割合（%）。％の下とかっこの中は型の数"); fig.legend(box, lab, frameon=False, ncol=3, loc="upper center", bbox_to_anchor=(.5, .99), fontsize=10)
    save(fig, "a3941_top6_top7.png", SRC, .03)
    print(json.dumps({k: v for k, v in out.items() if k != "field_check"}, ensure_ascii=False)); print("field", out["field_check"]["all_equal"])


if __name__ == "__main__":
    main()
