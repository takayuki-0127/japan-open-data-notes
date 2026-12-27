"""記事3900：市松に塗った枠から色の違う2マスを欠いたとき、敷き方の数がもとの何%に減るかを、全部の組で数える"""
import csv, json
from common import *

NO = 3900
SRC = "出典：作成者が置いた架空の枠と板（全部の組の数え上げ）"


def wcsv(path, head, rows):
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, lineterminator="\n"); w.writerow(head)
        w.writerows([[f"{x:.6f}" if isinstance(x, float) else x for x in r] for r in rows])


def fill(h, w, holes, first=False):
    """素朴な数え方：空いたいちばん左上のマスから順に、横か縦に置いて最後まで試す。first なら初めに見つかった敷き方を返す"""
    k = np.full((h, w), 9, np.uint8)
    for y, x in holes:
        k[y, x] = EMPTY
    def go(i):
        while i < h * w and k[divmod(i, w)] != 9:
            i += 1
        if i == h * w:
            return 1
        y, x = divmod(i, w); n = 0
        for dy, dx, a, b in ((0, 1, LEFT, RIGHT), (1, 0, TOP, BOTTOM)):
            if y + dy < h and x + dx < w and k[y + dy, x + dx] == 9:
                k[y, x], k[y + dy, x + dx] = a, b; n += go(i + 1)
                if first and n:
                    return n
                k[y, x] = k[y + dy, x + dx] = 9
        return n
    n = go(0); return k if first else n


def pairs_of(h, w):
    """色の違う2マスの組の全部：場所と、残る敷き方の数と、離れ（縦と横のマスの差の合計）"""
    C = [(y, x) for y in range(h) for x in range(w)]; a = [c for c in C if sum(c) % 2 == 0]; b = [c for c in C if sum(c) % 2]
    P = [(p, q, count(h, w, [p, q]), abs(p[0] - q[0]) + abs(p[1] - q[1])) for p in a for q in b]
    return P, np.array([c for *_, c, _ in P]), np.array([d for *_, d in P])


def spread(v):
    return {"pairs": len(v), "mean": float(v.mean()), "median": float(q_inv(v, .5)), "p10": float(q_inv(v, .1)), "p90": float(q_inv(v, .9)), "min": float(v.min()), "max": float(v.max())}


def main():
    got = rounded(field_check())
    out = {"field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}, "frames": {}}; keep = {}
    for h, w in ((4, 4), (4, 6), (6, 6), (4, 9), (6, 8), (8, 8), (10, 10)):
        t = count(h, w); P, c, d = pairs_of(h, w); v = c / t * 100; m = h * w // 2; n = f"{h}x{w}"; keep[n] = (P, c, d, v)
        r = {"ways": t, **spread(v), "mean_ways": float(c.mean()), "zero_pairs": int((c == 0).sum()), "by_distance": {str(k): spread(v[d == k]) for k in np.unique(d)},
             "adjacent": float(v[d == 1].mean()), "adjacent_formula": m / (h * (w - 1) + w * (h - 1)) * 100, "distance3": float(v[d == 3].mean()), "distance5up": float(v[d >= 5].mean()) if (d >= 5).any() else None,
             "different_colour_pct": m / (2 * m - 1) * 100}
        r["any_two_mean"] = r["mean"] * r["different_colour_pct"] / 100; e = {(y, x) for y in range(h) for x in range(w) if y in (0, h - 1) or x in (0, w - 1)}
        z = np.array([(p in e) + (q in e) for p, q, *_ in P]); r["by_edge_cells"] = {str(k): spread(v[z == k]) for k in (0, 1, 2) if (z == k).any()}
        if h == w:
            k = h // 2 - 1; r["places"] = {"corner_and_next": count(h, w, [(0, 0), (0, 1)]) / t * 100, "two_corners": count(h, w, [(0, 0), (0, w - 1)]) / t * 100, "middle_side_by_side": count(h, w, [(k, k), (k, k + 1)]) / t * 100}
        out["frames"][n] = r
    # 確かめ：同じ色の組は全部0、素朴な数え方と一致、全部の敷き方の中の「そこに板がある」数と一致
    C = [(y, x) for y in range(6) for x in range(6)]; out["same_colour_nonzero_6x6"] = sum(count(6, 6, [a, b]) > 0 for i, a in enumerate(C) for b in C[i + 1:] if (sum(a) + sum(b)) % 2 == 0)
    out["same_colour_pairs_6x6"] = sum((sum(a) + sum(b)) % 2 == 0 for i, a in enumerate(C) for b in C[i + 1:])
    out["any_two_mean_6x6_counted"] = float(np.mean([count(6, 6, [a, b]) for i, a in enumerate(C) for b in C[i + 1:]]) / 6728 * 100)
    out["other_count_same"] = {n: all(fill(int(n[0]), int(n[2]), [p, q]) == c for p, q, c, _ in keep[n][0]) for n in ("4x4", "4x6")}
    out["other_count_same"]["6x6"] = all(fill(6, 6, [p, q]) == c for p, q, c, _ in keep["6x6"][0][::9]); out["other_count_pairs_6x6"] = len(keep["6x6"][0][::9])
    A = all_ways(6, 6); ok = True
    for p, q, c, d in keep["6x6"][0]:
        if d == 1:
            (y, x), (y2, _) = sorted((p, q)); ok &= int((A[:, y, x] == (LEFT if y == y2 else TOP)).sum()) == c
    out["adjacent_equals_board_there"] = bool(ok)
    json.dump(out, open(RES / f"a{NO}_main.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    F = out["frames"]; ks = ["ways", "pairs", "mean", "median", "p10", "p90", "min", "max", "mean_ways", "zero_pairs", "adjacent", "distance3", "distance5up", "any_two_mean"]
    wcsv(RES / "by_frame.csv", ["枠", "もとの敷き方", "色の違う2マスの組", "残る割合_平均_%", "真ん中_%", "10%点_%", "90%点_%", "最少_%", "最多_%", "残る敷き方の数_平均", "0通りの組", "となりどうし_平均_%", "離れ3_平均_%", "離れ5以上_平均_%", "色を見ない2マス_平均_%"],
         [[n.replace("x", "×")] + ["" if d[k] is None else d[k] for k in ks] for n, d in F.items()])
    wcsv(RES / "by_distance.csv", ["枠", "離れ", "組の数", "平均_%", "真ん中_%", "10%点_%", "90%点_%", "最少_%", "最多_%"], [[n.replace("x", "×"), int(k)] + list(s.values()) for n, d in F.items() for k, s in d["by_distance"].items()])
    wcsv(DATA / "pairs_6x6_8x8.csv", ["枠", "欠くマス1_行", "欠くマス1_列", "欠くマス2_行", "欠くマス2_列", "離れ", "残る敷き方", "もとに対する割合_%"], [[n.replace("x", "×"), p[0] + 1, p[1] + 1, q[0] + 1, q[1] + 1, d, c, c / F[n]["ways"] * 100] for n in ("6x6", "8x8") for p, q, c, d in keep[n][0]])

    # 図1：欠く場所ごとの例
    P, c, d, v = keep["6x6"]; lo = int(np.argmin(v)); fig, ax = plt.subplots(1, 4, figsize=(13, 3.9))
    ex = [([(0, 0), (0, 1)], "角とそのとなり"), ([(2, 2), (2, 3)], "真ん中のとなりどうし"), ([(0, 0), (0, 5)], "同じ辺の角2つ"), ([P[lo][0], P[lo][1]], "いちばん少ない組の1つ")]
    for a, (hole, t) in zip(ax, ex):
        k = fill(6, 6, hole, True); draw_ways(a, np.where(k == EMPTY, 9, k))
        for y, x in hole:
            a.add_patch(plt.Rectangle((x + .06, y + .06), .88, .88, fc="#dcd9d2" if (y + x) % 2 else "white", ec=PURPLE, lw=2.5, hatch="////", zorder=4))
        n = count(6, 6, hole); a.set_title(f"{t}\n{n:,}通り（{round_half_up(n / 6728 * 100, 1)}%）", fontsize=10)
    fig.tight_layout(); save(fig, f"a{NO}_examples.png", SRC + "。紫の縁＝欠いた2マス（地の白と灰は市松の2色）。敷き方の絵は、残る敷き方のうち初めに見つかった1つ。もとは6,728通り")
    # 図2：組ごとの分かれ方
    fig, ax = plt.subplots(1, 2, figsize=(11.5, 4.3)); bins = np.arange(0, 52.6, 2.5)
    for a, n in zip(ax, ("6x6", "8x8")):
        z = keep[n][3]; a.hist(z, bins=bins, weights=np.full(len(z), 100 / len(z)), color=BLUE, edgecolor="white"); m = F[n]["mean"]; a.axvline(m, color=INK, lw=1.5); a.axvline(F[n]["median"], color=INK, lw=1.2, ls=":")
        a.set(xlim=(0, 52.5), ylim=(0, 34), xlabel="もとの敷き方に対する割合（%）", ylabel="組の割合（%）"); a.set_title(f"{n.replace('x', '×')}：色の違う2マス {len(z):,}組", fontsize=12)
        a.text(m + .8, 31.5, f"実線：平均 {round_half_up(m, 1)}%", fontsize=9.5); a.text(m + .8, 29, f"点線：真ん中 {round_half_up(F[n]['median'], 1)}%", fontsize=9.5)
    fig.tight_layout(); save(fig, f"a{NO}_spread.png", SRC + "。棒の幅は2.5ポイント")
    # 図3：離れごと
    fig, ax = plt.subplots(1, 2, figsize=(11.5, 4.3), sharey=True)
    for a, n in zip(ax, ("6x6", "8x8")):
        q = F[n]["by_distance"]; k = [int(i) for i in q]; m = np.array([s["mean"] for s in q.values()]); a.bar(k, m, 1.2, color=BLUE, label="平均")
        a.vlines(k, [s["min"] for s in q.values()], [s["max"] for s in q.values()], color=INK, lw=1.3, label="最少〜最多")
        a.set_xticks(k, [f"{i}\n{s['pairs']}組\n平均{round_half_up(s['mean'], 1)}" for i, s in q.items()], fontsize=8.5); a.set(ylim=(0, 56), xlabel="2マスの離れ（縦と横のマスの差の合計）"); a.set_title(n.replace("x", "×"))
    ax[0].set_ylabel("もとの敷き方に対する割合（%）"); ax[1].legend(frameon=False, fontsize=9.5); fig.tight_layout()
    save(fig, f"a{NO}_by_distance.png", SRC + "。横軸の下の段は、組の数と平均（%）")
    out.pop("field_check"); print(json.dumps(out, ensure_ascii=False)); print("field", got == FIELD_EXPECTED)


if __name__ == "__main__":
    main()
