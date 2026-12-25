"""「0」「全部」「どの芝生でも」と書いた所を、別の乱数の芝生を足して数え直す確かめ（芝生の近道。使う記事で同じファイル）
使い方：python more_lawns.py 3610（記事の番号）。results/more_lawns.csv を書く。場の種は 360911 から、60通りずつ"""
import copy
import csv
import sys
import time
import numpy as np
from common import *

area = lambda s, q=LINE: cells(trail(s["trod"], q))


def top_share(p, n=84):
    p = np.sort(np.where(GRASS, p, 0).reshape(len(p), -1), 1)[:, ::-1]; return 100 * p[:, :n].sum(1) / p.sum(1)


def crossed(seeds, hard, **kw):
    """3609：角から角へ、草を15マス以上通る人の割合（最後の300人、芝生ごと）"""
    return np.concatenate([(simulate(seed=sd, gates=((0, 0), (30, 30)), pair_p=np.eye(15)[0], hard=hard, **kw)["grass"][:, -30:] >= 15).mean((1, 2)) for sd in seeds])


def run(no):
    S = range(360911, 360916); o = []; add = lambda name, hit: o.append((name, len(hit), int(np.sum(hit))))
    if no == 3609:
        for h, seeds in ((1.7, range(360911, 360921)), (1.75, range(360911, 360921)), (1.8, range(360911, 360921))):
            v = crossed(seeds, h); add(f"歩きにくさ{h}倍で、横切る人がいた芝生", v > 0); o.append((f"歩きにくさ{h}倍で、横切る人の割合の平均（%）", len(v), round_half_up(100 * v.mean(), 4)))
        for nm, h, kw in (("ぶれ5%・", 1.5, dict(feel=.05)), ("ぶれ25%・", 2.0, dict(feel=.25)), ("16方向・", 1.7, dict(ways=16))):
            v = crossed(S, h, **kw); add(f"{nm}歩きにくさ{h}倍で、横切る人がいた芝生", v > 0); o.append((f"{nm}歩きにくさ{h}倍で、横切る人の割合の平均（%）", len(v), round_half_up(100 * v.mean(), 4)))
    if no == 3610:
        pt = np.array([(y, x) for x, y in GATES]); broken = np.zeros(15, int); far = np.zeros(15); n = 0
        for sd in S:
            t = simulate(seed=sd)["trod"]; R = len(t); c = grass_cost(t, np.zeros((R, 1, 1))); d = easiest(c, [tuple(p) for p in pt[:5]]); b = grass_cost(t * 0, np.zeros((R, 1, 1))); e = easiest(b, [tuple(p) for p in pt[:5]]); m = trail(t) | ~GRASS; i = np.arange(R); n += R
            for j, (a, g) in enumerate(PAIRS):
                at = (np.full(R, a), pt[np.full(R, g)], pt[np.full(R, a)]); r, y, x, L, _ = walk(c, d, i, *at); L0 = walk(b, e, i, *at)[3]
                broken[j] += (np.bincount(r[~m[r, y, x]], minlength=R) > 0).sum(); far[j] = max(far[j], (L0 - L).max())
        for j, (a, g) in enumerate(PAIRS):
            nm = "ABCDEF"[a] + "ABCDEF"[g]; o.append((f"{nm} の道が、踏み跡でない草を通る芝生", n, int(broken[j]))); o.append((f"{nm} の道がいちばん大きく縮んだ芝生の縮み（m）", n, round_half_up(far[j], 4)))
    if no == 3612:
        v = np.concatenate([area(simulate(seed=sd, back=3 * BACK)) for sd in S]); add("戻る速さ3倍で、踏み跡が1マスもない芝生", v == 0); o.append(("戻る速さ3倍の、いちばん少ない芝生の踏み跡（マス）", len(v), int(v.min())))
    if no == 3618:
        for nm, kw in (("", {}), ("ぶれ5%・", dict(feel=.05))):
            a, b = (np.concatenate([area(simulate(seed=sd, stay_out=q, **kw)) for sd in S]) for q in (0, .7)); add(nm + "入らない人7割で、踏み跡が1マスもない芝生", b == 0); add(nm + "入らない人7割で、割合どおり（3割）より多く残った芝生", b > .3 * a); o.append((nm + "入らない人7割の踏み跡（全員が入るときの%）", len(b), round_half_up(100 * b.mean() / a.mean(), 4)))
    if no == 3619:
        x, y = (np.concatenate([top_share(simulate(seed=sd, grow=g)["passes"]) for sd in S]) for g in (True, False)); add("歩きやすくなる草のほうが、上の1割の受け持ちが高い芝生", x > y); o.append(("2種類の草の差がいちばん小さい芝生の差（ポイント）", len(x), round_half_up((x - y).min(), 4)))
    if no == 3620:
        def rest(sd, **kw):
            g = generators(RUNS, sd); a = simulate(seed=sd, gens=g, **kw)["trod"]
            return [100 * overlap(trail(a), trail(simulate(seed=sd, groups=150, gens=copy.deepcopy(g), trod=a * (1 - BACK) ** r, **kw)["trod"])) for r in (500, 1000)]
        for nm, kw in (("", {}), ("ぶれ5%・", dict(feel=.05))):
            x, y = (np.concatenate(v) for v in zip(*(rest(sd, **kw) for sd in S))); k = ~np.isnan(x) & ~np.isnan(y); x, y = x[k], y[k]
            if not kw:
                add("500人分のほうが1,000人分より多く重なった芝生", x > y)
            else:
                add(nm + "500人分の重なりが100%の芝生", x == 100); o.append((nm + "500人分の重なりの平均（%）", len(x), round_half_up(x.mean(), 4))); o.append((nm + "500人分の、いちばん小さい重なり（%）", len(x), round_half_up(x.min(), 4))); o.append((nm + "1,000人分の重なりの平均（%）", len(y), round_half_up(y.mean(), 4)))
    return o


if __name__ == "__main__":
    rows = run(int(sys.argv[1]))
    with open(RES / "more_lawns.csv", "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, lineterminator="\n"); w.writerow(["item", "lawns", "value"]); w.writerows(rows)
    with open(RES / "more_lawns.csv", encoding="utf-8", newline="") as f:
        assert {len(r) for r in csv.reader(f)} == {3}
    for r in rows:
        print(*r)
    print("CPU", round(time.process_time(), 1))
