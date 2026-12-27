"""3913 くり返しの柄の輪で、色の違う2個を1回だけ入れ違えると、別の輪は何種類できるか"""
import csv, itertools, json
from common import *

NO = 3913
SRC = f"作成者が置いた架空のデータ（記事{NO}）。乱数は使わず、入れ違えを全部数えた"
MAIN = (("赤白青を4回くり返す", [0, 1, 2] * 4), ("赤白青白を3回くり返す", [0, 1, 2, 1] * 3))
OTHER = (("赤赤白白青青を2回くり返す", [0, 0, 1, 1, 2, 2] * 2), ("赤白を6回くり返す", [0, 1] * 6),
         ("赤白青黄を3回くり返す", [0, 1, 2, 3] * 3), ("赤4・白4・青4を固める", [0] * 4 + [1] * 4 + [2] * 4),
         ("24個：赤白青を8回くり返す", [0, 1, 2] * 8), ("24個：赤白青白を6回くり返す", [0, 1, 2, 1] * 6))
r4 = lambda v: round_half_up(v, 4)


def write_csv(path, head, rows):
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f, lineterminator="\n"); w.writerow(head); w.writerows(rows)


def changes(x):
    """色の違う2個の組の全部と、入れ違えた並び"""
    x = np.array(x, np.int8); n = len(x)
    p = [(i, j) for i, j in itertools.combinations(range(n), 2) if x[i] != x[j]]
    a = np.array(p); y = swap(np.tile(x, (len(p), 1)), a[:, 0], a[:, 1])
    return x, a, y


def by_text(y, flip):
    """別の書き方の数え直し：並びを文字列にして、同じ種類を集まりでまとめる"""
    out = set()
    for row in y:
        s = "".join(NAMES[c] for c in row); v = [s] + ([s[::-1]] if flip else [])
        out.add(min(t[k:] + t[:k] for t in v for k in range(len(t))))
    return len(out)


def look(x):
    x, a, y = changes(x); n = len(x); gap = np.minimum(a[:, 1] - a[:, 0], n - a[:, 1] + a[:, 0])
    k, kn = kind_key(y), kind_key(y, False); own, own_n = kind_key(x[None])[0], kind_key(x[None], False)[0]
    u, first, size = np.unique(k, return_index=True, return_counts=True); _, size_n = np.unique(kn, return_counts=True)
    near = gap == 1; b = same_next(y)
    return {"same_views": int(sum((x == v[0]).all() for v in views(x[None]))), "swaps": len(y), "kinds": len(u),
            "kinds_no_flip": len(size_n), "back_to_start": int((k == own).sum()), "back_to_start_no_flip": int((kn == own_n).sum()),
            "swaps_per_kind": sorted(map(int, size)), "swaps_per_kind_no_flip": sorted(map(int, size_n)),
            "near_swaps": int(near.sum()), "near_kinds": len(np.unique(k[near])),
            "same_next_swaps": {int(v): int((b == v).sum()) for v in np.unique(b)},
            "same_next_kinds": {int(v): len(np.unique(k[b == v])) for v in np.unique(b)},
            "text_check": by_text(y, True) == len(u) and by_text(y, False) == len(size_n)}, y[first], a[first], size, b[first], gap[first]


def every_kind():
    """4・4・4の1,493種類の全部で、48通りの入れ違えからできる別の種類の数"""
    a = all_rows(); first, size = kinds(a); x = a[first]; own = kind_key(x); col = []
    for i, j in itertools.combinations(range(12), 2):
        t = np.full(len(x), i); k = kind_key(swap(x, t, np.full(len(x), j))); k[x[:, i] == x[:, j]] = -1; col.append(k)
    m = np.sort(np.stack(col, 1), axis=1); new = (m[:, 1:] != m[:, :-1]) & (m[:, 1:] >= 0)
    back = (m == own[:, None]).sum(1); num = new.sum(1) + (m[:, 0] >= 0) - (back > 0)
    return x, size, num, back


def main():
    got = rounded(field_check()); same = got == FIELD_EXPECTED
    table, keep = {}, {}
    for nm, x in MAIN + OTHER:
        table[nm], *keep[nm] = look(x)
    x, size, num, back = every_kind(); w = size / size.sum(); views24 = 24 // size
    groups = [{"same_views": int(v), "kinds": int((views24 == v).sum()), "mean": r4(num[views24 == v].mean()),
               "low": int(num[views24 == v].min()), "high": int(num[views24 == v].max())} for v in np.unique(views24)]
    everyone = {"kinds": len(num), "low": int(num.min()), "low_kinds": int((num == num.min()).sum()), "high": int(num.max()), "high_kinds": int((num == num.max()).sum()),
                "mean_kinds": r4(num.mean()), "middle": float(q_inv(num, 0.5)), "mean_rows": r4((num * w).sum()), "low_ring": "".join(NAMES[c] for c in x[num.argmin()]),
                "back_pct_rows": r4((back / 48 * w).sum() * 100), "back_pct_kinds": r4((back / 48).mean() * 100), "kinds_with_back": int((back > 0).sum()),
                "at_least_45_pct_kinds": r4((num >= 45).mean() * 100)}
    json.dump({"no": NO, "field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": same}, "patterns": table, "every_kind": everyone, "by_same_views": groups},
              open(RES / f"a{NO}_main.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    write_csv(RES / "patterns.csv", ["もとの輪", "もとと重なる向き", "入れ違え", "別の種類", "裏返しを別と見た種類", "もとのままになる入れ違え", "となりどうしの入れ違え", "となりどうしでできる種類"],
              [[nm] + [t[k] for k in ("same_views", "swaps", "kinds", "kinds_no_flip", "back_to_start", "near_swaps", "near_kinds")] for nm, t in table.items()])
    write_csv(DATA / "kinds_after_swap.csv", ["もとの輪", "できる種類の番号", "並びの例", "入れ違えた場所1", "入れ違えた場所2", "2個の離れ", "まとまる入れ違え", "同じ色の隣"],
              [[nm, q + 1, "".join(NAMES[c] for c in y[q]), int(a[q, 0]), int(a[q, 1]), int(g[q]), int(s[q]), int(b[q])] for nm, _ in MAIN for y, a, s, b, g in [keep[nm]] for q in range(len(y))])
    write_csv(DATA / "every_kind_histogram.csv", ["できる別の種類", "もとの種類の数"], [[v, int((num == v).sum())] for v in range(num.min(), num.max() + 1)])

    # 図1：できる種類の数。裏返しを同じと見るか別と見るか
    fig, ax = plt.subplots(figsize=(8, 4.4)); p = np.arange(2)
    A = [table[nm]["kinds"] for nm, _ in MAIN]; B = [table[nm]["kinds_no_flip"] for nm, _ in MAIN]
    for v, d, c, l in ((A, -0.2, PURPLE, "裏返して重なる輪は同じ種類（主な数え方）"), (B, 0.2, GRAY, "裏返しは別の種類")):
        ax.bar(p + d, v, 0.38, color=c, label=l)
        for q, u in zip(p + d, v): ax.text(q, u + 0.25, f"{u}種類", ha="center", fontsize=11)
    ax.set_xticks(p); ax.set_xticklabels([f"{nm}輪\n（入れ違えは{table[nm]['swaps']}通り）" for nm, _ in MAIN]); ax.set_ylim(0, 20); ax.set_yticks(range(0, 21, 5)); ax.set_ylabel("できる別の輪の種類")
    ax.legend(frameon=False, loc="upper left", fontsize=10); ax.set_title("裏返しをどう数えるかで、2つの柄の大小が逆になる")
    save(fig, f"a{NO}_flip_or_not.png", SRC)

    # 図2：できる輪の全部
    fig = plt.figure(figsize=(11, 10)); up = fig.add_gridspec(2, 6, top=0.89, bottom=0.55, hspace=0.35, wspace=0.05); low = fig.add_gridspec(2, 6, top=0.42, bottom=0.08, hspace=0.35, wspace=0.05)
    axs = [fig.add_subplot(g[i, j]) for g in (up, low) for i in range(2) for j in range(6)]
    for ax in axs: ax.axis("off")
    for at, (nm, z) in zip((0, 12), MAIN):
        y, a, s, b, g = keep[nm]
        for q, k in enumerate(np.lexsort((g, b))):
            draw_ring(axs[at + q], y[k], f"{s[k]}通りから\n同じ色の隣{b[k]}か所", 0.2, tuple(a[k]))
    fig.text(0.5, 0.95, "赤白青を4回くり返す輪から：12種類", ha="center", fontsize=13); fig.text(0.5, 0.48, "赤白青白を3回くり返す輪から：8種類", ha="center", fontsize=13)
    save(fig, f"a{NO}_all_new_rings.png", SRC + "。場所0が真上、右回り。縁の太い2個が入れ違えた玉。「通り」はその種類にまとまる入れ違えの数", y=0.05)

    # 図3：4・4・4の1,493種類の全部
    fig, ax = plt.subplots(figsize=(8, 4.2)); v = np.arange(num.min(), num.max() + 1); h = [int((num == k).sum()) for k in v]
    ax.bar(v, h, color=PURPLE, width=0.8, label="赤・白・青を4個ずつ使う1,493種類")
    i = int(num.min()); ax.annotate(f"赤白青を4回くり返す輪など\n{i}種類（もとの輪は{everyone['low_kinds']}つ）", (i, h[0] + 5), (i + 1, max(h) * 0.45), fontsize=10, arrowprops=dict(arrowstyle="->", color=INK))
    ax.set_xlabel("色の違う2個を1回入れ違えてできる、別の輪の種類（48通りから）"); ax.set_ylabel("もとの輪の種類の数"); ax.set_ylim(0, max(h) * 1.18); ax.legend(frameon=False, loc="upper left")
    ax.set_title("もとと重なる向きがほかにない輪では、41〜48種類になる"); save(fig, f"a{NO}_every_kind.png", SRC)
    print(same, json.dumps(table, ensure_ascii=False), everyone, groups)


if __name__ == "__main__":
    main()
