"""記事3909：12個の玉を2・3・4色から自由に選んで輪にすると何種類か。割り算の値とどれだけ違うか"""
import csv, json
from math import gcd
from common import *
SRC = "作成者が置いた架空の輪（全部の並べ方の数え上げと式。乱数なし）"
r4 = lambda v: round_half_up(v, 4)


def write(path, head, rows):
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f, lineterminator="\n"); w.writerow(head); w.writerows(rows)


def turn(v, n):
    """2ビットずつ並べた n 個の玉を1つ回す"""
    return ((v << 2) & ((1 << 2 * n) - 1)) | (v >> (2 * n - 2))


def back(v, n):
    """裏返し（逆の順に読む）"""
    out = np.zeros_like(v)
    for i in range(n):
        out |= ((v >> (2 * i)) & 3) << (2 * (n - 1 - i))
    return out


def count_all(n, block=1 << 20):
    """4色の並べ方 4**n 通りを全部作り、（使える色の数, もとと重なる向きの数, 実際に使った色の数, 同じ色の隣があるか）ごとに並びの数を足す。
    first は「2n 通りの向きの中で番号がいちばん小さい並び」の数で、1種類に1つずつ出る"""
    rows = {}; first = {}
    low = sum(1 << (2 * i) for i in range(n))
    for lo in range(0, 4 ** n, block):
        v = np.arange(lo, min(4 ** n, lo + block), dtype=np.int64)
        fix = np.zeros(len(v), np.int64); small = np.ones(len(v), bool)
        for s in (v, back(v, n)):
            for _ in range(n):
                s = turn(s, n); fix += s == v; small &= v <= s
        d = v ^ turn(v, n); touch = ((~d & (~d >> 1)) & low) != 0            # 同じ色の隣が1か所でもある
        a, b = v & low, (v >> 1) & low                                      # 玉ごとの下の桁・上の桁
        has = [((~a & ~b) & low) != 0, (a & ~b) != 0, (~a & b) != 0, (a & b) != 0]
        used = sum(h.astype(np.int64) for h in has)
        top = np.where(has[3], 4, np.where(has[2], 3, np.where(has[1], 2, 1)))
        key = top * 10000 + fix * 100 + used * 10 + touch
        for k, m in zip(*np.unique(key, return_counts=True)): rows[int(k)] = rows.get(int(k), 0) + int(m)
        for k, m in zip(*np.unique(key[small], return_counts=True)): first[int(k)] = first.get(int(k), 0) + int(m)
    part = lambda d: [(k // 10000, k // 100 % 100, k // 10 % 10, k % 10, m) for k, m in sorted(d.items())]
    return part(rows), part(first)


def split_excess(n, c):
    """式：種類の数−（並べ方÷2n）を、回す動きの分と裏返す動きの分に分ける"""
    spin = sum(c ** gcd(i, n) for i in range(1, n))
    flip = n // 2 * (c ** (n // 2) + c ** (n // 2 + 1)) if n % 2 == 0 else n * c ** ((n + 1) // 2)
    return spin / (2 * n), flip / (2 * n)


def draw(main, sizes):
    fig, ax = plt.subplots(figsize=(8, 4.4)); x = np.arange(3); w = 0.36
    a = [m["full_kinds_pct"] for m in main]; b = [m["full_rows_pct"] for m in main]
    for dx, v, col, lab in ((-w / 2, a, PURPLE, "種類で数えた割合"), (w / 2, b, ORANGE, "でたらめに作った輪の割合（玉ごとに色を同じ割合で選ぶ）")):
        ax.bar(x + dx, v, w, color=col, label=lab)
        for i, q in enumerate(v): ax.text(i + dx, q + 1.5, f"{round_half_up(q, 1):.1f}%", ha="center", fontsize=10, color=INK)
    ax.set_xticks(x, [f"{m['colours']}色\n（{m['kinds']:,}種類）" for m in main]); ax.set_ylim(0, 125); ax.set_yticks(range(0, 101, 20)); ax.set_ylabel("割合（%）")
    ax.set_title("24の向きが全部違って見える輪は、色が増えるほど多い（12個の輪）"); ax.legend(frameon=False, loc="upper left", fontsize=9.5)
    save(fig, "a3909_all_24_views.png", SRC)

    fig, ax = plt.subplots(figsize=(8, 4.6)); end = {}
    for c, mk, ls in ((2, "o", "-"), (3, "s", "--"), (4, "^", ":")):
        p = [(s["beads"], s["more_pct"]) for s in sizes if s["colours"] == c]
        ax.plot(*zip(*p), color=PURPLE, marker=mk, ls=ls, lw=1.8, label=f"{c}色")
    ax.set_yscale("log"); ax.set_xticks([6, 8, 10, 12, 14, 16, 18, 20, 22, 24]); ax.set_yticks([0.0001, 0.001, 0.01, 0.1, 1, 10, 100], ["0.0001", "0.001", "0.01", "0.1", "1", "10", "100"])
    ax.axvline(12, color=GRAY, lw=1, ls="-", zorder=0); ax.text(12.15, 130, "12個", color=INK, fontsize=10)
    ax.set_xlabel("輪の玉の数"); ax.set_ylabel("割った値より多い割合（%、10倍ごとの目盛り）"); ax.legend(frameon=False, loc="lower left")
    ax.set_title("色を自由に選ぶなら、玉や色を増やすほど割り算との差は縮む"); save(fig, "a3909_more_than_division.png", SRC)

    T = [("24の向きが全部違う", [0, 0, 1, 0, 1, 1, 0, 2, 2, 1, 2, 2]), ("12通りだけ\n（左右対称）", [0, 1, 2, 2, 1, 0, 0, 0, 1, 1, 0, 0]),
         ("6通りだけ\n（左右対称の6個を2回）", [0, 0, 1, 2, 2, 1] * 2), ("3通りだけ\n（赤赤白を4回）", [0, 0, 1] * 4), ("1通りだけ\n（1色）", [0] * 12)]
    fig, axs = plt.subplots(1, 5, figsize=(12, 3.1)); out = []
    for ax, (t, r) in zip(axs, T):
        k = len({tuple(v[0]) for v in views(np.array([r], np.int8))}); out.append((t.replace("\n", ""), "".join(NAMES[c] for c in r), k)); draw_ring(ax, r, t)
    fig.suptitle("回したり裏返したりして出てくる並びの数（場所0が真上、右回り）", y=1.08, fontsize=13)
    save(fig, "a3909_views_examples.png", SRC); return out


def main():
    fc = rounded(field_check())
    rows, first = count_all(12); out = []; hist = []; use = []
    for c in (2, 3, 4):
        R = [q for q in rows if q[0] <= c]; F = [q for q in first if q[0] <= c]; N = sum(q[4] for q in R); K = sum(q[4] for q in F)
        assert N == c ** 12 and K == kinds_formula(12, c) and sum(q[4] * q[1] for q in R) == 24 * K
        full = sum(q[4] for q in F if q[1] == 1); sp, fl = split_excess(12, c)
        NF = kinds_formula(12, c, False)
        out.append(dict(colours=c, rows=N, divided=r4(N / 24), kinds=K, formula=kinds_formula(12, c), more=r4(K - N / 24), more_pct=r4((K * 24 / N - 1) * 100),
                        more_by_spin=r4(sp), more_by_flip=r4(fl), more_by_flip_share_pct=r4(fl / (sp + fl) * 100), full_kinds=full, full_kinds_pct=r4(full / K * 100), full_rows_pct=r4(full * 24 / N * 100), full_gap_points=r4(full * 24 / N * 100 - full / K * 100),
                        kinds_flip_apart=NF, flip_apart_more_pct=r4((NF * 12 / N - 1) * 100)))
        for v in sorted({q[1] for q in F}):
            k = sum(q[4] for q in F if q[1] == v); hist.append((c, 24 // v, k, r4(k / K * 100), round_half_up(k * 24 // v / N * 100, 6)))
        same = kinds_formula_fixed((12 // c,) * c); ws = ways((12 // c,) * c)
        for name, f in (("自由に選ぶ", lambda q: True), ("どの色も1個は使う", lambda q: q[2] == c), ("同じ色を隣り合わせない", lambda q: q[3] == 0)):
            n = sum(q[4] for q in R if f(q)); k = sum(q[4] for q in F if f(q)); use.append((name, c, n, r4(n / 24), k, r4((k * 24 / n - 1) * 100)))
        use.append(("どの色も同じ個数", c, ws, r4(ws / 24), same, r4((same * 24 / ws - 1) * 100)))
    small = []
    for n in (6, 8, 10):
        _, F = count_all(n)
        for c in (2, 3, 4): k = sum(q[4] for q in F if q[0] <= c); assert k == kinds_formula(n, c); small.append([n, c, k])
    sizes = [dict(beads=n, colours=c, rows=c ** n, kinds=kinds_formula(n, c), more_pct=r4((kinds_formula(n, c) * 2 * n / c ** n - 1) * 100)) for n in (6, 8, 10, 12, 18, 24) for c in (2, 3, 4)]
    more = [dict(colours=c, kinds=kinds_formula(12, c), more_pct=r4((kinds_formula(12, c) * 24 / c ** 12 - 1) * 100)) for c in (5, 6)]
    ex = draw(out, [dict(s, more_pct=(s["kinds"] * 2 * s["beads"] - s["rows"]) / s["rows"] * 100) for s in sizes])
    use.sort(key=lambda u: ["自由に選ぶ", "どの色も1個は使う", "どの色も同じ個数", "同じ色を隣り合わせない"].index(u[0]))
    write(RES / "by_colours.csv", list(out[0]), [list(o.values()) for o in out])
    write(RES / "by_beads.csv", list(sizes[0]), [list(s.values()) for s in sizes])
    write(RES / "ways_to_use_colours.csv", ["use", "colours", "rows", "divided_by_24", "kinds", "more_pct"], use)
    write(DATA / "views_per_kind.csv", ["colours", "rows_in_one_kind", "kinds", "kinds_pct", "random_rings_pct"], hist)
    json.dump({"field_check": {"expected": FIELD_EXPECTED, "got": fc, "all_equal": fc == FIELD_EXPECTED}, "main": out, "more_colours_formula": more,
               "ways_to_use_colours": [dict(zip(("use", "colours", "rows", "divided_by_24", "kinds", "more_pct"), u)) for u in use],
               "checked_by_listing_other_beads": small, "examples": ex}, open(RES / "a3909_main.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)


if __name__ == "__main__":
    main()
