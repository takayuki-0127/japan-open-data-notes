"""3919 2つの輪を重ねていちばんよく合う向きを探すと、同じ色が隣り合わない輪どうしと、でたらめな輪どうしとで、どちらが多く重なるか（玉の輪の並べ方）

重なり＝同じ場所の同じ色の玉の割合。回す向きと裏返しの全部（12個なら24通り）の最大を取る。12個は数え上げ、24・48個は2本ずつ引く。
"""
import csv, json
import numpy as np
from common import *

NO = 3919
SRC = "出典：作成者が置いた架空のデータ（記事3919）"
PAIRS, REMAKES = 20_000, 5


def write_csv(path, rows):
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, list(rows[0]), lineterminator="\n"); w.writeheader()
        w.writerows([{k: (round_half_up(v, 6) if isinstance(v, float) else v) for k, v in r.items()} for r in rows])


def fit(x, y, flip=True):
    """1行ずつの組で、いちばんよく合う向きの、同じ色が重なる玉の数"""
    best = np.zeros(len(x), int)
    for v in views(y, flip):
        best = np.maximum(best, (x == v).sum(1))
    return best


def long_rings(rng, times, counts):
    """数え足しの表から、同じ色が隣り合わない輪を1個ずつ同じ割合で引く"""
    from functools import lru_cache
    c, n = len(counts), sum(counts)

    @lru_cache(None)
    def g(left, last, first):
        return int(last != first) if sum(left) == 0 else sum(g(left[:k] + (left[k] - 1,) + left[k + 1:], k, first) for k in range(c) if left[k] and k != last)
    shape = tuple(v + 1 for v in counts); P = np.zeros((c, c) + shape + (c,))
    for s in range(c):
        for last in range(c):
            for left in np.ndindex(shape):
                w = g(left, last, s)
                if w and sum(left):
                    P[(s, last) + left] = np.cumsum([g(left[:k] + (left[k] - 1,) + left[k + 1:], k, s) / w if left[k] and k != last else 0 for k in range(c)])
    u = rng.random((times, n)); t = np.arange(times); s = (u[:, 0] * c).astype(int)
    left = np.tile(counts, (times, 1)); left[t, s] -= 1; last = s.copy(); out = np.zeros((times, n), np.int8); out[:, 0] = s
    for j in range(1, n):
        q = P[(s, last) + tuple(left.T)]; k = (q > (u[:, j] * q[:, -1])[:, None]).argmax(1)
        left[t, k] -= 1; last = k; out[:, j] = k
    return out


def kind_table(counts):
    """種類の代表・出やすさ・同じ色の隣の数と、種類どうしのいちばんよく合う数（裏返しも・回すだけの2向き）"""
    a = all_rows(counts); first, size = kinds(a); K = a[first]; c = len(counts)
    hot = lambda x: (x[:, :, None] == np.arange(c)).reshape(len(x), -1).astype(np.float32)
    A = hot(K); turn = []
    for s in (K, K[:, ::-1]):
        m = np.zeros((len(K), len(K)), np.float32)
        for k in range(K.shape[1]):
            np.maximum(m, A @ hot(np.roll(s, k, 1)).T, out=m)
        turn.append(m)
    return size / size.sum(), same_next(K), np.maximum(*turn), turn


def exact(w, m, g1, g2):
    """出やすさの重みを付けた、重なる玉の数の分布（0〜12個）"""
    p = np.outer(w * g1, w * g2); p /= p.sum()
    return np.bincount(m.astype(int).ravel(), p.ravel(), 13)


def pc(m, n):
    return [v * 100 for v in mean_band(m / n)]


def gap(a, b, n):
    """別々に引いた2つの組の平均の差（b−a、ポイント）と幅"""
    d = (b.mean() - a.mean()) / n * 100; e = 1.96 * np.sqrt(a.var(ddof=1) / len(a) + b.var(ddof=1) / len(b)) / n * 100
    return [float(d), float(d - e), float(d + e)]


def main():
    got = rounded(field_check()); out = {"field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}}
    num = np.arange(13); mean = lambda d: float((d * num).sum()); ring12 = []; dist = []
    for nm, cnt in (("4・4・4個（主な場）", COUNTS), ("5・4・3個", (5, 4, 3)), ("5・5・2個", (5, 5, 2)), ("6・4・2個", (6, 4, 2)), ("6・3・3個", (6, 3, 3)), ("2色6個ずつ", (6, 6))):
        w, near, m, turn = kind_table(cnt); al, g = np.ones(len(w)), (near == 0).astype(float)
        d = {"random": exact(w, m, al, al), "no_same": exact(w, m, g, g), "mixed": exact(w, m, al, g)}
        ring12.append({"counts": nm, "kinds": len(w), "no_same_kinds": int(g.sum()), **{f"{k}_pct": mean(v) / 12 * 100 for k, v in d.items()}, "gap_points": (mean(d["no_same"]) - mean(d["random"])) / 12 * 100})
        if cnt == COUNTS:
            turned = {k: (mean(exact(w, turn[0], a, b)) + mean(exact(w, turn[1], a, b))) / 24 * 100 for k, a, b in (("random", al, al), ("no_same", g, g), ("mixed", al, g))}
            out["ring_12"] = {"beads": {k: mean(v) for k, v in d.items()}, "pct": {k: mean(v) / 12 * 100 for k, v in d.items()}, "gap_points": ring12[0]["gap_points"], "turn_only_pct": turned}
            dist = [{"beads": i, **{f"{k}_pct": float(v[i] * 100) for k, v in d.items()}} for i in range(13)]
            band = [(near <= 1, "0〜1か所"), ((near >= 2) & (near <= 3), "2〜3か所"), ((near >= 4) & (near <= 5), "4〜5か所"), (near >= 6, "6か所以上")]
            out["by_same_next"] = [{"first": n1, "second": n2, "pct": mean(exact(w, m, a.astype(float), b.astype(float))) / 12 * 100} for i, (a, n1) in enumerate(band) for b, n2 in band[i:]]
            out["same_kind_group"] = [{"same_next": int(s), "rows_pct": float(w[near == s].sum() * 100), "pct": mean(exact(w, m, (near == s) * 1., (near == s) * 1.)) / 12 * 100, "against_random_pct": mean(exact(w, m, (near == s) * 1., al)) / 12 * 100} for s in np.unique(near)]
    out["counts_12"] = ring12; out["distribution_12"] = dist

    longer, keep = [], {}
    for n in (24, 48):
        cnt = (n // 3,) * 3
        for q in range(REMAKES + 1):
            r = np.random.default_rng([NO, n, q]); x, y = random_rows(r, PAIRS, cnt), random_rows(r, PAIRS, cnt); a = fit(x, y)
            r = np.random.default_rng([NO, n, q, 1]); u, v = long_rings(r, PAIRS, cnt), long_rings(r, PAIRS, cnt); b = fit(u, v); c = fit(x, v)
            row = {"beads": n, "remake": q, "random": pc(a, n), "no_same": pc(b, n), "gap_points": gap(a, b, n), "mixed": pc(c, n), "mixed_minus_random": gap(a, c, n)}
            if q == 0:
                keep[n] = (a, b); f1, f2 = (x == y).sum(1), (u == v).sum(1)
                row |= {"no_search_random": pc(f1, n), "no_search_no_same": pc(f2, n), "sd_random_beads": float(f1.std()), "sd_no_same_beads": float(f2.std()), "turn_only_random": pc(fit(x, y, False), n), "turn_only_no_same": pc(fit(u, v, False), n)}
            longer.append(row)
    out["longer"] = longer

    colours = []
    for nm, cnt in (("4色3個ずつ（12個）", (3,) * 4), ("6色2個ずつ（12個）", (2,) * 6), ("2色12個ずつ（24個）", (12, 12)), ("4色6個ずつ（24個）", (6,) * 4), ("6色4個ずつ（24個）", (4,) * 6), ("10・8・6個（24個）", (10, 8, 6))):
        n = sum(cnt); r = np.random.default_rng([NO, n, 70 + len(cnt)]); a = fit(random_rows(r, PAIRS, cnt), random_rows(r, PAIRS, cnt)); b = fit(long_rings(r, PAIRS, cnt), long_rings(r, PAIRS, cnt))
        colours.append({"counts": nm, "random": pc(a, n), "no_same": pc(b, n), "gap_points": gap(a, b, n)})
    out["colours"] = colours
    r = np.random.default_rng([NO, 24, 90]); x, y = random_rows(r, 300, (8,) * 3), long_rings(r, 300, (8,) * 3)      # 別の書き方：文字列だけで
    s = lambda z: "".join(map(str, z)); rots = lambda t: [t[k:] + t[:k] for k in range(len(t))]
    out["by_string"] = {"pairs": 300, "sum_string": sum(max(sum(p == q for p, q in zip(s(a), t)) for t in rots(s(b)) + rots(s(b)[::-1])) for a, b in zip(x, y)), "sum_array": int(fit(x, y).sum())}
    json.dump(out, open(RES / f"a{NO}_main.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    flat = lambda rows: [{**{k: v for k, v in r.items() if not isinstance(v, list)}, **{f"{k}{e}": v[i] for k, v in r.items() if isinstance(v, list) for i, e in enumerate(("", "_band_low", "_band_high"))}} for r in rows]
    write_csv(RES / "counts_12.csv", ring12); write_csv(RES / "colours.csv", flat(colours)); write_csv(RES / "by_same_next.csv", out["by_same_next"])
    write_csv(RES / "remakes.csv", flat([{k: r[k] for k in ("beads", "remake", "random", "no_same", "gap_points", "mixed", "mixed_minus_random")} for r in longer])); write_csv(DATA / "distribution_12.csv", dist)
    write_csv(DATA / "pairs.csv", [{"beads": n, "overlap": k, "random_pairs": int((keep[n][0] == k).sum()), "no_same_pairs": int((keep[n][1] == k).sum())} for n in (24, 48) for k in range(n // 3, n + 1) if (keep[n][0] == k).any() or (keep[n][1] == k).any()])

    # 図1：3つの組み合わせ
    fig, ax = plt.subplots(figsize=(8.8, 4.5)); t = np.arange(3); L = [r for r in longer if r["remake"] == 0]
    ser = [("でたらめな輪どうし", ORANGE, [out["ring_12"]["pct"]["random"]] + [r["random"][0] for r in L]), ("でたらめな輪と隣の違う輪", GRAY, [out["ring_12"]["pct"]["mixed"]] + [r["mixed"][0] for r in L]), ("隣の違う輪どうし", GREEN, [out["ring_12"]["pct"]["no_same"]] + [r["no_same"][0] for r in L])]
    for i, (lab, col, v) in enumerate(ser):
        ax.bar(t + (i - 1) * .27, v, .25, color=col, label=lab)
        for j, w in zip(t, v): ax.text(j + (i - 1) * .27, w + 1, f"{round_half_up(w, 1)}", ha="center", fontsize=9)
    ax.axhline(100 / 3, ls=":", color=INK, lw=1); ax.text(2.46, 34.8, "向きを探さない\nとき（式）", ha="left", fontsize=9)
    ax.set_xlim(-.5, 3.1); ax.set_xticks(t); ax.set_xticklabels(["12個の輪", "24個の輪", "48個の輪"]); ax.set_ylim(0, 86); ax.set_ylabel("同じ色が重なる玉の割合（%）"); ax.legend(frameon=False, loc="upper right", fontsize=9)
    ax.set_title("いちばんよく合う向きの重なりは、隣の違う輪どうしで多い"); save(fig, "a3919_three_pairs.png", SRC + "。3色を同じ個数ずつ。12個は数え上げ、24・48個は20,000組ずつの平均")

    # 図2：12個の分布
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), sharey=True); t = np.arange(4, 13)
    for ax, key, col, lab in ((axes[0], "no_same_pct", GREEN, "隣の違う輪どうし"), (axes[1], "mixed_pct", GRAY, "でたらめな輪と隣の違う輪")):
        ax.bar(t - .2, [dist[i]["random_pct"] for i in t], .38, color=ORANGE, label="でたらめな輪どうし"); ax.bar(t + .2, [dist[i][key] for i in t], .38, color=col, label=lab)
        ax.set_xticks(t); ax.set_xlabel("いちばんよく合う向きで重なる玉（個）"); ax.set_ylim(0, 54); ax.legend(frameon=False, fontsize=9.5, loc="upper right")
    axes[0].set_ylabel("組の割合（%）"); fig.suptitle("12個の輪で重なる玉の数の散らばり", y=1.0, fontsize=13); save(fig, "a3919_spread_12.png", SRC + "。出やすさの重みを付けて、種類の組の全部を数えた")

    # 図3：隣の数を分けた組み合わせ
    nm = [b[1] for b in band]; z = np.full((4, 4), np.nan)
    for r in out["by_same_next"]: i, j = nm.index(r["first"]), nm.index(r["second"]); z[i, j] = z[j, i] = r["pct"]
    fig, ax = plt.subplots(figsize=(6.2, 4.8)); im = ax.imshow(z, cmap="Greys", vmin=55, vmax=75)
    for i in range(4):
        for j in range(4): ax.text(j, i, f"{round_half_up(z[i, j], 1)}", ha="center", va="center", color="white" if z[i, j] > 66 else INK, fontsize=11)
    ax.set_xticks(range(4)); ax.set_yticks(range(4)); ax.set_xticklabels(nm); ax.set_yticklabels(nm); ax.set_xlabel("1つ目の輪の、同じ色の隣の数"); ax.set_ylabel("2つ目の輪の、同じ色の隣の数"); fig.colorbar(im, label="重なる玉の割合（%）")
    ax.set_title("12個の輪で、隣の数が大きく離れた組は重なりが少ない", fontsize=12); save(fig, "a3919_by_same_next.png", SRC + "。3色4個ずつ、数え上げ")


if __name__ == "__main__":
    main()
