"""3934 高さの上限を5から6・7に上げると、4拍と5拍の型は玉3個・4個で何種類に増えるか（お手玉の投げ方）"""
import csv, json
from itertools import permutations
from common import *
SRC = "出典：作成者が置いた架空の投げ方の場の数え上げ（乱数は使っていない。記事3934）"
name = lambda s: "".join(map(str, s))


def write(path, head, rows):
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f, lineterminator="\n"); w.writerow(head); w.writerows(rows)
    assert len({len(r) for r in csv.reader(open(path, encoding="utf-8"))}) == 1


def by_landing(n, balls):
    """別の作り：落ちる先の割り当て（余りの並べ方）を全部決めてから、n 拍ずつ高くする回数を配り、上限のない並びを全部作る"""
    def share(k, m):
        if m == 1:
            yield (k,); return
        for a in range(k + 1):
            for r in share(k - a, m - 1):
                yield (a,) + r
    out = []
    for p in permutations(range(n)):
        low = [(q - i) % n for i, q in enumerate(p)]; left = balls - sum(low) // n
        if left >= 0:
            out += [tuple(a + n * k for a, k in zip(low, ks)) for ks in share(left, n)]
    return out


def split(rows, n):
    """並びの一覧 →（型, 短い並びのくり返しの種類, くり返しの並びの数）"""
    own = {max(turns(s)) for s in rows if len(set(turns(s))) == n}; rep = [s for s in rows if len(set(turns(s))) < n]
    return own, {max(turns(s)) for s in rep}, len(rep)


def main():
    got = rounded(field_check())
    out = {"field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}}
    table, far, no_zero, bad = [], {}, {}, 0
    for b in (3, 4):
        for n in (3, 4, 5, 6):
            full = by_landing(n, b)
            assert len(full) == (b + 1) ** n - b ** n and len(split(full, n)[0]) == types_by_formula(n, b)
            for top in range(5, 10):
                rows = [s for s in full if max(s) <= top]; own, rep, k = split(rows, n)
                if n < 6 or top < 8:                      # 高さを全部並べる作りと照らす
                    bad += own != set(types(n, b, top)) or len(rows) != len(good_rows(n, b, top))
                table.append({"balls": b, "beats": n, "top": top, "rows": len(rows), "types": len(own), "repeat_rows": k, "repeat_kinds": len(rep), "types_and_repeats": len(own) + len(rep)})
            far[f"{b}-{n}"] = {top: len(split([s for s in full if max(s) <= top], n)[0]) for top in range(b + 1, b * n + 1)}
            no_zero[f"{b}-{n}"] = {top: len(split([s for s in full if max(s) <= top and min(s) > 0], n)[0]) for top in (5, 6, 7)}
    out["mismatch_two_ways"] = bad
    out["table"] = table; out["to_no_top"] = far; out["no_zero"] = no_zero
    out["formula"] = {f"{b}-{n}": types_by_formula(n, b) for b in (3, 4) for n in (3, 4, 5, 6)}
    T = {(r["balls"], r["beats"], r["top"]): r["types"] for r in table}
    out["times_5_to_7"] = {f"{b}-{n}": round_half_up(T[b, n, 7] / T[b, n, 5], 4) for b in (3, 4) for n in (4, 5)}
    out["pct_of_no_top"] = {f"{b}-{n}": {t: round_half_up(100 * T[b, n, t] / types_by_formula(n, b), 4) for t in (5, 6, 7, 9)} for b in (3, 4) for n in (4, 5)}
    # 鏡の関係：全部の高さを上限から引き、順番を逆にすると、続く型は続く型になる。順番を逆にしないと、続かないものが出る
    out["mirror_top7"] = {}
    for n in (4, 5):
        three, four = types(n, 3, 7), set(types(n, 4, 7)); low = [tuple(7 - h for h in s) for s in three]
        out["mirror_top7"][n] = {"types": len(three), "all_match_when_reversed": {max(turns(s[::-1])) for s in low} == four, "still_goes_without_reversing": int(can_go_on(low).sum())}
    lists = {f"{b}-{n}": {t: [name(s) for s in types(n, b, 7) if max(s) == t or (t == 5 and max(s) < 5)] for t in (5, 6, 7)} for b in (3, 4) for n in (4, 5)}
    json.dump(out, open(RES / "a3934_main.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    write(RES / "types_by_top.csv", list(table[0]), [list(r.values()) for r in table])
    write(DATA / "type_list_top7.csv", ["balls", "beats", "first_top", "type"], [(k[0], k[2], t, s) for k, d in lists.items() for t, v in d.items() for s in v])
    write(DATA / "types_to_no_top.csv", ["balls", "beats", "top", "types"], [(k[0], k[2], t, v) for k, d in far.items() for t, v in d.items()])

    # 図1：上限5〜9
    fig, ax = plt.subplots(1, 2, figsize=(10.4, 4.5)); fig.subplots_adjust(wspace=.25)
    for x, n in zip(ax, (4, 5)):
        for b, c in ((3, BLUE), (4, ORANGE)):
            v = [T[b, n, t] for t in range(5, 10)]; x.plot(range(5, 10), v, "-o", color=c, lw=2.2, label=f"玉{b}個", zorder=3 + (b == 3))
            for t, y in zip(range(5, 10), v):
                if t == 7 and b == 4:
                    continue
                above = (b == 3) == (t < 8)
                x.annotate(str(y), (t, y), xytext=(13, -5) if (t, b) == (5, 4) else (0, 9 if above else -17), textcoords="offset points", ha="center", color=INK if t == 7 else c, fontsize=10)
        x.set_xticks(range(5, 10)); x.set_xlabel("高さの上限"); x.set_ylabel("型の数"); x.set_ylim(0, 66 if n == 4 else 235); x.set_title(f"{n}拍の型"); x.legend(frameon=False, loc="upper left")
    save(fig, "a3934_types_by_top.png", SRC)

    # 図2：玉3個・4拍の型を、いちばん高い投げで分けて並べる
    fig, ax = plt.subplots(figsize=(9.6, 3.9)); y = 0
    for t, lab, c in ((5, "上限5で作れる", BLUE), (6, "上限6で増える", LIGHT), (7, "上限7で増える", ORANGE)):
        v = lists["3-4"][t]
        for i, s in enumerate(v):
            ax.add_patch(plt.Rectangle((i + .05, y + .1), .9, .8, color=c)); ax.text(i + .5, y + .5, s, ha="center", va="center", fontsize=11, color="white" if c != LIGHT else INK)
        ax.text(-.15, y + .5, f"{lab}\n{len(v)}種類", ha="right", va="center", fontsize=10.5); y -= 1
    ax.set_xlim(-2.2, 11.1); ax.set_ylim(-2, 1); ax.axis("off"); ax.set_title("玉3個・4拍の型 27種類（始まりをずらして重なるものは1つ）")
    save(fig, "a3934_list_4beats.png", SRC)

    # 図3：49通りの並びと11種類の型
    fig, ax = plt.subplots(figsize=(9.6, 3.9)); own, rep, _ = split([tuple(r) for r in good_rows(4).tolist()], 4)
    for i, s in enumerate(sorted(own, reverse=True) + sorted(rep, reverse=True)):
        x = i + (.6 if i >= len(own) else 0)
        for j, t in enumerate(dict.fromkeys(turns(s))):
            c = GRAY if s in rep else BLUE if j == 0 else LIGHT
            ax.add_patch(plt.Rectangle((x + .05, -j + .1), .9, .8, color=c)); ax.text(x + .5, -j + .5, name(t), ha="center", va="center", fontsize=9.5, color="white" if c == BLUE else INK)
    ax.text(5.5, 1.15, "型 11種類（1列が1つの型。濃い段が代表）", ha="center", fontsize=10.5); ax.text(13.1, 1.15, "短い並びのくり返し", ha="center", fontsize=10.5)
    ax.set_xlim(-.1, 14.9); ax.set_ylim(-3.1, 1.7); ax.axis("off"); ax.set_title("続けられる並びは49通り、型は11種類（玉3個・4拍・上限5）")
    save(fig, "a3934_rows_and_types.png", SRC)
    print(json.dumps({k: v for k, v in out.items() if k != "field_check"}, ensure_ascii=False)); print(lists["3-4"], "field", out["field_check"]["all_equal"])


if __name__ == "__main__":
    main()
