"""記事3279：手持ちの穴10個からその場で選ぶ組み方と、5組に分けて組む組み方の比べ"""
import csv, json, resource, time
from common import *

SRC = "出典：作成者が置いた架空の穴と軸（乱数の種 3273）"
SEEDS = [327301, 327302, 327303, 327304, 327305]
OUT = {}


def pack(t):
    """値・幅の下・幅の上を並べて残す"""
    return [float(x) for x in t]


def write_csv(path, rows):
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, list(rows[0]), lineterminator="\n"); w.writeheader()
        for x in rows:
            w.writerow({k: repr(round(v, 6)) if isinstance(v, float) else v for k, v in x.items()})


def check():
    got = rounded(field_check())
    OUT["field_check"] = {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}
    print("共通の場の確かめ", got == FIELD_EXPECTED, flush=True)


def finish(name, t0):
    with open(RES / name, "w", encoding="utf-8") as f:
        json.dump(OUT, f, ensure_ascii=False, indent=1)
    print("%.0f秒 最大%dMB" % (time.time() - t0, resource.getrusage(resource.RUSAGE_SELF).ru_maxrss // 1024))


def remake(rows):
    """作り直しの値と、いちばん小さい値・大きい値"""
    OUT["remake"] = {"runs": rows, "range": {k: [min(x[k] for x in rows), max(x[k] for x in rows)] for k in list(rows[0])[1:]}}


def say(x, nd):
    """図の中の数字（四捨五入）"""
    return "%.*f" % (nd, round_half_up(x, nd))


def even(H, A, g=MAIN, reach=REACH):
    """等しい幅の g 組に分け、同じ番号どうしで組む"""
    c = even_cuts(g, reach); return pair_up(H, A, by_cuts(H, c), by_cuts(A, c), g)


def sd(P):
    return sd_of(*[x.sum() for x in gap_sums(P)])


def left(P):
    return float(left_pct(P).mean())


def formula(g=MAIN, reach=REACH, sd_shaft=SD_SHAFT, blur=0.0, more=1.0):
    """個数がとても多いときの、すき間の散らばりと残る穴の割合（%）。
    測った値＝本当の寸法＋ぶれ（標準偏差 blur）で組に分ける。more は穴1個あたりの軸の数"""
    cuts = even_cuts(g, reach); dens = lambda z: math.exp(-z * z / 2) / math.sqrt(2 * math.pi)

    def part(s):
        S = math.hypot(s, blur); b = (s / S) ** 2; z = [-math.inf] + [x / S for x in cuts] + [math.inf]; out = []
        for lo, hi in zip(z[:-1], z[1:]):
            p = below(hi) - below(lo); d0, d1 = dens(lo), dens(hi); m = (d0 - d1) / p
            q = 1 + ((lo * d0 if d0 else 0) - (hi * d1 if d1 else 0)) / p
            out.append((p, b * S * m, b * b * S * S * (q - m * m) + s * s * (1 - b)))   # 割合・本当の寸法の平均・分散
        return np.array(out).T
    (ph, mh, vh), (pa, ma, va) = part(SD_HOLE), part(sd_shaft); w = np.minimum(ph, more * pa); m = mh - ma; mean = (w * m).sum() / w.sum()
    return {"sd": float(math.sqrt((w * (vh + va + (m - mean) ** 2)).sum() / w.sum())), "left_pct": float(100 * (ph - w).sum())}

BOX = 10


def sums(G):
    """回ごとの、数・合計・2乗の合計"""
    return np.full(len(G), G.shape[1], float), G.sum(1), (G ** 2).sum(1)


def ratio(*x):
    """手持ちから選ぶ方の散らばり÷組に分ける方の散らばり"""
    return sd_of(*x[:3]) / sd_of(*x[3:])


def looks(g):
    """すき間の大きさの見方：真ん中の値・90%の値・線の外に出る割合"""
    a = np.abs(g); return {"median": float(np.median(a)), "q90": float(np.quantile(a, .9)), "out_0.5_pct": float(100 * (a > .5).mean()), "out_1_pct": float(100 * (a > 1).mean()), "out_1.5_pct": float(100 * (a > 1.5).mean())}


def main():
    t0 = time.time(); check(); H, A = make_field(); H = np.concatenate([H, more_parts()[0]], 1); P = even(H[:, :PARTS], A); s5 = gap_sums(P); G = pick_from_box(H, A, BOX)[0]
    OUT["main"] = {"on_hand_sd": pack(boot_band(sd_of, *sums(G))), "five_sd": pack(boot_band(sd_of, *s5)), "ratio": pack(boot_band(ratio, *sums(G), *s5)), "five_left_pct": pack(mean_band(left_pct(P))), "on_hand_left_pct": 0.0,
                   "on_hand": looks(G), "five": looks(P["gap"])}
    # 真ん中の値の比：回ごとの真ん中の値の差に幅を付ける
    first = np.r_[0, np.cumsum(s5[0]).astype(int)]; o = np.argsort(P["lot"], kind="stable"); g5 = np.abs(P["gap"][o]); md = np.array([np.median(g5[first[i]:first[i + 1]]) for i in range(LOTS)])
    OUT["main"]["median_diff_per_lot"] = pack(mean_band(np.median(np.abs(G), 1) - md))
    q = np.abs(A) > 2; OUT["by_shaft"] = {"outside2_share_pct": float(100 * q.mean()), "outside2_sd": float(G[q].std()), "inside2_sd": float(G[~q].std())}
    # 手持ちの方からも、すき間の大きい順に同じ割合だけ後から除いた値
    a = np.abs(G).ravel(); cut = float(np.quantile(a, 1 - left(P) / 100)); keep = G.ravel()[a <= cut]; OUT["drop_same_share"] = {"dropped_pct": float(100 * (a > cut).mean()), "line": cut, "sd": float(keep.std()), "ratio": float(keep.std() / sd(P))}
    f = formula(); OUT["formula"] = {"five_sd": f["sd"], "five_left_pct": f["left_pct"]}
    edges = np.arange(0, 3.01, .1); hg, hp = [100 * np.histogram(np.abs(z), edges)[0] / z.size for z in (G.ravel(), P["gap"])]
    write_csv(DATA / "gap_size.csv", [{"from": float(round(edges[i], 1)), "on_hand_pct": float(hg[i]), "five_pct": float(hp[i])} for i in range(len(hg))] + [{"from": 3.0, "on_hand_pct": float(100 * (np.abs(G) >= 3).mean()), "five_pct": float(100 * (np.abs(P["gap"]) >= 3).mean())}])
    bx = np.clip(((A + 4) / .5).astype(int), 0, 15); sh = [{"shaft_from": -4 + .5 * k, "sd": float(G[bx == k].std()), "mean": float(G[bx == k].mean()), "share_pct": float(100 * (bx == k).mean())} for k in range(16)]; write_csv(DATA / "by_shaft_size.csv", sh)
    print("主", round(time.time() - t0), flush=True)
    # ---- 手持ちの数 ----
    ns = []
    for b in (2, 3, 5, 10, 20, 50, 100):
        Z = G if b == BOX else pick_from_box(H, A, b)[0]; r = boot_band(ratio, *sums(Z), *s5); ns.append({"on_hand": b, "sd": float(Z.std()), "ratio": r[0], "low": r[1], "high": r[2], "median": float(np.median(np.abs(Z))), "out_1_pct": float(100 * (np.abs(Z) > 1).mean())}); Z = None
    OUT["by_on_hand"] = ns; write_csv(RES / "by_on_hand.csv", ns); print("手持ちの数", round(time.time() - t0), flush=True)
    # ---- 置き方を変える ----
    HP = H[:, :PARTS]; cs = []

    def add(nm, z, Q):
        r = boot_band(ratio, *sums(z), *gap_sums(Q)); cs.append({"case": nm, "on_hand_sd": float(z.std()), "groups_sd": sd(Q), "ratio": r[0], "low": r[1], "high": r[2], "groups_left_pct": left(Q)})
    for g in (3, 4, 10): add("%d組と比べる" % g, G, even(HP, A, g))
    for t in (1.5, 2.5, 3, 4): add("±%gを等分した5組と比べる" % t, G, even(HP, A, 5, t))
    A1 = A / SD_SHAFT; add("軸の散らばり1.0", pick_from_box(H, A1, BOX)[0], even(HP, A1)); del A1
    OUT["cases"] = cs; write_csv(RES / "cases.csv", cs); re = []; med = [OUT["main"][k]["median"] for k in ("on_hand", "five")]
    for s in SEEDS:
        H, A = make_field(s); HP = H; H = np.concatenate([H, more_parts(s)[0]], 1); z, Q = pick_from_box(H, A, BOX)[0], even(HP, A); re.append({"seed": s, "ratio": float(z.std() / sd(Q)), "on_hand_sd": float(z.std()), "five_sd": sd(Q), "median_on_hand": float(np.median(np.abs(z))), "median_five": float(np.median(np.abs(Q["gap"])))})
    remake(re); m = OUT["main"]
    # ---- 図1：見方で逆になる ----
    fig, ax = plt.subplots(1, 3, figsize=(12, 4.5))
    for z, vals, tt, yl, nd in ((ax[0], [m["on_hand_sd"], m["five_sd"]], "すき間の散らばり", "標準偏差（目盛り）", 4), (ax[1], [[v] * 3 for v in med], "すき間の大きさの真ん中の値", "目盛り（符号なし）", 4), (ax[2], [[0, 0, 0], m["five_left_pct"]], "相手がなくて残る穴", "割合（%）", 2)):
        for i, (v, c) in enumerate(zip(vals, (GREEN, BLUE))):
            hollow = z is ax[2]; z.bar(i, v[0], .6, color="w" if hollow else c, edgecolor=c, lw=1.6)
            if v[2] > v[1]: z.errorbar(i, v[0], yerr=[[v[0] - v[1]], [v[2] - v[0]]], ecolor=INK, elinewidth=1, capsize=3)
            z.text(i, v[0] + .02 * max(u[0] for u in vals), say(v[0], nd) if v[0] else "0", ha="center")
        z.set_xticks([0, 1], ["手持ち10個\nから選ぶ", "5組に分ける"]); z.set(ylim=(0, 1.18 * max(u[0] for u in vals)), xlim=(-.6, 1.6), ylabel=yl); z.set_title(tt)
    fig.tight_layout(); save(fig, "a3279_two_views.png", SRC + "。緑は手持ち10個から選ぶ、青は−2〜+2を等分した5組。右の白抜きは残る部品（散らばりには入らない）")
    # ---- 図2：すき間の大きさの分かれ方 ----
    fig, ax = plt.subplots(figsize=(8.6, 4.9)); x = edges[:-1] + .05
    ax.step(edges, np.r_[hg, hg[-1]], where="post", color=GREEN, lw=2, label="手持ち10個から選ぶ（1,000本全部を組む）"); ax.step(edges, np.r_[hp, hp[-1]], where="post", color=BLUE, lw=2, label="5組に分ける（残った部品は入らない）")
    ax.axvline(1, color=INK, ls=":", lw=1.2); ax.text(1.04, 12, "±1の外：手持ち%s%%、5組%s%%" % (say(m["on_hand"]["out_1_pct"], 2), say(m["five"]["out_1_pct"], 2)), fontsize=10)
    ax.set(xlim=(0, 3), ylim=(0, None), xlabel="すき間の大きさ（符号なし、0.1刻み）", ylabel="組んだ対のうちの割合（%）"); ax.legend(frameon=False); ax.set_title("手持ちから選ぶと、0の近くも、大きく外れる対も多い")
    save(fig, "a3279_gap_size.png", SRC + "。3目盛りより大きい対は、図の右の外（手持ち%s%%、5組%s%%）" % (say(100 * (np.abs(G) >= 3).mean(), 2), say(100 * (np.abs(P["gap"]) >= 3).mean(), 2)))
    # ---- 図3：手持ちの数と、組の数 ----
    fig, ax = plt.subplots(figsize=(8.6, 4.9)); X = np.arange(len(ns)); v = [r["sd"] for r in ns]; ax.plot(X, v, marker="o", ms=7, lw=2, color=GREEN, label="手持ちから選ぶ")
    for i, z in enumerate(v): ax.text(i + (.2 if i in (1, 2) else 0), z + (.035 if ns[i]["on_hand"] != BOX else -.075), say(z, 3), ha="center", fontsize=10)
    for (nm, z), ls in zip((("3組", cs[0]["groups_sd"]), ("5組", sd(P)), ("10組", cs[2]["groups_sd"])), ("--", "-", ":")): ax.axhline(z, color=BLUE, ls=ls, lw=1.8, label="%sに分ける（%s）" % (nm, say(z, 3)))
    ax.set_xticks(X, ["%d個" % r["on_hand"] for r in ns]); ax.set(ylim=(0, 1.35), xlabel="手持ちの穴の数", ylabel="すき間の散らばり（目盛り）"); ax.legend(frameon=False); ax.set_title("手持ち10個の散らばりは、3組より小さく、5組より大きい")
    save(fig, "a3279_by_on_hand.png", SRC + "。組は−2〜+2の等分。組に分ける方は残る穴が3組%s%%・5組%s%%・10組%s%%" % (say(cs[0]["groups_left_pct"], 2), say(m["five_left_pct"][0], 2), say(cs[2]["groups_left_pct"], 2)))
    finish("a3279_main.json", t0)


if __name__ == "__main__":
    main()
