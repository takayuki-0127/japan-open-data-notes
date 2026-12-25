"""0.5mのマスにした場での確かめ（芝生の近道。12本で同じファイル）
使い方：python half_cell.py 3610（記事の番号）。results/half_cell.csv を書く。芝生20通り、共通の場と同じ乱数

1mのマスを縦横2つずつに分け、62×62のマスで表す。草の広さ（841平方メートル）、ふちの舗装路の幅（1m）、人の数、行き先、感じ方（1m角ごとに同じ値）は変えない。
変わるのは、道をとれる細かさだけ。1人の踏み方は2通りで流す（どちらも幅はおよそ1m）。
  half_block：通った道のある1m角を、まるごと踏む（1mのマスの場と同じ踏み方）
  half_wide ：通った道を真ん中にして踏む（通ったマスは1、隣は半分、斜め隣は4分の1）
数えるときは1m角に戻す。踏まれた割合は4マスの平均、通った回数は、その1m角のどこかを通った人の数、長さは m。"""
import copy
import csv
import sys
import time
import numpy as np
import common as c

FINE = 62
RUNS = 20
KINDS = ("one", "half_block", "half_wide")       # one は1mのマス（共通の場のまま。芝生20通り）


def gates_half(gates):
    """出入り口は、ふちの舗装路の内側の列に置く（もとの点から縦横0.25mずれる）"""
    g = lambda v: 1 if v == 0 else FINE - 2 if v == 30 else 2 * v
    return tuple((g(x), g(y)) for x, y in gates)


def up(a):
    return a.repeat(2, -2).repeat(2, -1)


def blocks(a):
    """0.5mのマスを1m角ごとにまとめる［…×31×31×4］"""
    s = a.shape[:-2]; return np.moveaxis(a.reshape(*s, 31, 2, 31, 2), -3, -2).reshape(*s, 31, 31, 4)


def stamp(on, foot):
    """1人が踏む所と重さ。on は通ったマス［人×62×62］"""
    if foot == "half_block":
        return up(blocks(on).max(-1))
    q = np.pad(on, ((0, 0), (1, 1), (1, 1))); m = np.maximum
    side = m(m(q[:, :-2, 1:-1], q[:, 2:, 1:-1]), m(q[:, 1:-1, :-2], q[:, 1:-1, 2:])); corner = m(m(q[:, :-2, :-2], q[:, 2:, 2:]), m(q[:, :-2, 2:], q[:, 2:, :-2]))
    return m(on, m(side * .5, corner * .25))


def walk(cost, d, run, src, start, goal):
    """common.walk と同じたどり方で、だれが通った点かも返す"""
    pad = np.full((len(cost), FINE + 2, FINE + 2), 10 ** 7, np.int64); pad[:, 1:-1, 1:-1] = cost
    dp = np.full((FINE + 2, len(cost), d.shape[2], FINE + 2), c.FAR, np.int64); dp[1:-1, ..., 1:-1] = d
    who = np.arange(len(run)); r, k = start[:, 0] + 1, start[:, 1] + 1; gr, gk = goal[:, 0] + 1, goal[:, 1] + 1
    sr, sc, ln, true = c._STEP_R[:8], c._STEP_C[:8], c._LEN[:8], c._TRUE[:8] * .5; length = np.zeros(len(run)); out = [(who, r, k)]
    while len(who):
        nr, nk = r[:, None] + sr, k[:, None] + sc; w = pad[run[:, None], nr, nk] + pad[run, r, k][:, None]
        j = (dp[nr, run[:, None], src[:, None], nk] + w * ln).argmin(1); i = np.arange(len(j)); r, k = nr[i, j], nk[i, j]; length[who] += true[j]; out.append((who, r, k))
        m = (r != gr) | (k != gk); run, src, who, r, k, gr, gk = (v[m] for v in (run, src, who, r, k, gr, gk))
    who, r, k = (np.concatenate(v) for v in zip(*out)); return who, r - 1, k - 1, length


def sim(kind, runs=RUNS, groups=300, seed=c.FIELD_SEED, gens=None, gates=c.GATES, hard=c.HARD, feel=c.FEEL, tread=c.TREAD, back=c.BACK, trod=None, paved=None, fence=None, pair_p=None, stay_out=0.0, swap_first=None, grow=True):
    """common.simulate と同じ順に乱数を引く。trod は続きを歩かせるときに渡す形、trod1・passes は1m角、grass は1人が通る草の長さ（マス）"""
    if kind == "one":
        s = c.simulate(runs, groups, seed, gens, gates, hard, feel, tread, back, trod, paved, fence, pair_p, stay_out, (), swap_first, grow)
        s["trod1"] = s["trod"]; s["passes"] = np.where(c.GRASS, s["passes"], 0); return s
    g_to, g_feel = gens or c.generators(runs, seed); rim = c.rim_length(gates); src = [(y, x) for x, y in gates_half(gates)]; pt = np.array(src); pairs = np.array(c.PAIRS); N = runs * c.GROUP
    cum = np.cumsum(np.full(15, 1 / 15) if pair_p is None else pair_p); cum[-1] = 1.0; full = lambda m: None if m is None else up(np.broadcast_to(m, (runs, 31, 31)))
    paved, fence = full(paved), full(fence); grass1, side1 = c.GRASS, c.SIDE; soft = np.broadcast_to(up(grass1), (runs, FINE, FINE))
    trod = np.zeros((runs, FINE, FINE)) if trod is None else trod.copy(); passes = np.zeros((runs, 31, 31), np.int64)
    if paved is not None:
        trod[paved] = 0; soft = soft & ~paved
    if fence is not None:
        trod[fence] = 0
    length = np.zeros((runs, groups, c.GROUP)); grass = np.zeros((runs, groups, c.GROUP)); run_no = np.repeat(np.arange(runs), c.GROUP); z = np.zeros((runs, 31, 31)); stay = (1 - back) ** c.GROUP
    try:
        c.SIDE, c.GRASS = FINE, up(grass1)
        for t in range(groups):
            u = np.empty((runs, c.GROUP)); v = np.empty((runs, c.GROUP))
            for to, fl in [(g_to, g_feel)] + ([swap_first[1]] if swap_first is not None and t < swap_first[0] else []):
                for i in range(runs):
                    u[i] = to[i].random(c.GROUP); v[i] = to[i].random(c.GROUP); z[i, 1:-1, 1:-1] = fl[i].standard_normal((29, 29))
            cost = c.grass_cost(trod, up(np.clip(z, -3, 3)), hard, feel, paved, fence); p = pairs[np.searchsorted(cum, u.ravel(), side="right")]
            go = np.flatnonzero(v.ravel() >= stay_out); d = c.easiest(cost, src[:5]); L = rim[p[:, 0], p[:, 1]] if len(gates) == 6 else np.zeros(N)
            who, y, x, L[go] = walk(cost, d, run_no[go], p[go, 0], pt[p[go, 1]], pt[p[go, 0]]); who = go[who]
            on = np.zeros((N, FINE, FINE), np.float32); on[who, y, x] = 1; length[:, t] = L.reshape(runs, -1); grass[:, t] = (on * c.GRASS).sum((1, 2)).reshape(runs, -1) / 2
            passes += blocks(on).any(-1).reshape(runs, c.GROUP, 31, 31).sum(1)
            if grow:
                n = stamp(on, kind).reshape(runs, c.GROUP, FINE, FINE).sum(1); trod = np.where(soft, 1 - (1 - trod) * (1 - tread) ** n, 0.0) * stay
    finally:
        c.SIDE, c.GRASS = side1, grass1
    return {"trod": trod, "trod1": blocks(trod).mean(-1), "passes": np.where(grass1, passes, 0), "length": length, "grass": grass}


# ---- 場面ごとの値 ----
area = lambda s, q=.5: c.cells(c.trail(s["trod1"], q))
pct = lambda a, b: [100 * v for v in c.ratio_band(a, b)]
change = lambda a, b: [100 * (v - 1) for v in c.ratio_band(a, b)]
mean_len = lambda s: s["length"].mean((1, 2))
last = lambda s: s["length"][:, -30:].mean((1, 2))


def top_share(p, n=84):
    p = np.sort(p.reshape(len(p), -1), 1)[:, ::-1]; return 100 * p[:, :n].sum(1) / p.sum(1)


def easiest_pairs(kind, trod):
    """ぶれなしの、組ごとのいちばん楽な道の長さ［芝生×15組］（m）"""
    R = len(trod); a, b = np.array(c.PAIRS).T; one = kind == "one"; pt = np.array([(y, x) for x, y in (c.GATES if one else gates_half(c.GATES))]); run = np.repeat(np.arange(R), 15); a, b = np.tile(a, R), np.tile(b, R); old = c.SIDE, c.GRASS
    try:
        if not one:
            c.SIDE, c.GRASS = FINE, up(c.GRASS)
        cost = c.grass_cost(trod, np.zeros((R, 1, 1))); d = c.easiest(cost, [tuple(p) for p in pt[:5]])
        return (c.walk(cost, d, run, a, pt[b], pt[a])[3] if one else walk(cost, d, run, a, pt[b], pt[a])[3]).reshape(R, 15)
    finally:
        c.SIDE, c.GRASS = old


def scene(no, k):
    mb = lambda v: list(c.mean_band(v)); up2 = np.triu_indices(6, 1)
    if no == 3609:
        one = np.eye(15)[0]; o = []
        for h in (1.5, 1.6, 1.7, 1.75, 1.8, 2.0) + ((2.25, 2.5, 3.0) if k == "half_wide" else ()):
            kw = dict(gates=((0, 0), (30, 30)), pair_p=one, hard=h); s = sim(k, **kw); e = sim(k, groups=30, grow=False, **kw)
            o += [(f"cross_pct_hard_{h}", mb(100 * (s["grass"][:, -30:] >= 15).mean((1, 2)))), (f"bare_cross_pct_hard_{h}", mb(100 * (e["grass"] >= 15).mean((1, 2))))]
        return o
    g = c.generators(RUNS); a = sim(k, gens=g); A = area(a); o = [("trail_cells", mb(A)), ("length_last300_m", mb(last(a)))]
    more = lambda t=None, **kw: sim(k, gens=copy.deepcopy(g), trod=a["trod"] if t is None else t, **kw)
    if no == 3610:
        tot = c.straight_length()[up2].sum() if k == "one" else (c.straight_length(gates_half(c.GATES)) / 2)[up2].sum(); L = np.array([c.trail_length(m) for m in c.trail(a["trod1"])])
        o += [("trail_length_m", mb(L)), ("pct_of_lines", mb(100 * L / tot))]; e, b = easiest_pairs(k, a["trod"]), easiest_pairs(k, np.zeros_like(a["trod"][:1])); names = ["ABCDEF"[i] + "ABCDEF"[j] for i, j in c.PAIRS]
        o += [(f"shorter_{n}_m", mb(b[0, j] - e[:, j])) for j, n in enumerate(names)]
    if no == 3611:
        for n in (.5, 2, 4):
            s = sim(k, groups=int(300 * n), back=c.BACK / n); o += [(f"people_x{n}_line_{q}", list(c.ratio_band(area(s, q), area(a, q)))) for q in (.3, .5, .7)]
        s = sim(k, groups=600); o.append(("days_x2_line_0.5", list(c.ratio_band(area(s), A))))
    if no == 3612:
        for n in (2, 3):
            s = sim(k, back=c.BACK * n); o += [(f"back_x{n}_line_{q}_pct", pct(area(s, q), area(a, q))) for q in (.3, .5, .7)]
    if no == 3613:
        q = np.pad(a["passes"], ((0, 0), (1, 0), (1, 0))).cumsum(1).cumsum(2); t = q[:, 5:, 5:] - q[:, :-5, 5:] - q[:, 5:, :-5] + q[:, :-5, :-5]; t[:, [0, -1]] = -1; t[:, :, [0, -1]] = -1; f = np.zeros((RUNS, 31, 31), bool)
        for i, v in enumerate(t.reshape(RUNS, -1).argmax(1)):
            f[i, v // 27:v // 27 + 5, v % 27:v % 27 + 5] = True
        s, n = more(fence=f), more(); out = lambda v: c.cells(c.trail(v["trod1"]) & ~f)
        o += [("trail_outside_change_pct", change(out(s), out(a))), ("trail_outside_vs_nofence_pct", change(out(s), out(n))), ("length_change_pct", change(mean_len(s), mean_len(n)))]
    if no == 3614:
        s = sim(k, swap_first=(30, c.generators(RUNS, 3614))); o += [("trail_cells_other", mb(area(s))), ("overlap_pct", mb(100 * c.overlap(c.trail(a["trod1"]), c.trail(s["trod1"]))))]
    if no in (3615, 3616):
        def top(p, n):
            q = np.where(c.GRASS, p, -1).reshape(len(p), -1); j = np.argsort(-q, 1, kind="stable")[:, :n]; m = np.zeros(q.shape, bool); np.put_along_axis(m, j, True, 1); return m.reshape(p.shape)
        n = mean_len(more())
        if no == 3615:
            h = c.generators(RUNS); e = sim(k, groups=30, gens=h); p = top(e["passes"], 60); w = sim(k, groups=270, gens=h, trod=e["trod"], paved=p)
            x, y = mean_len(sim(k, gens=h, trod=w["trod"], paved=p)), mean_len(more(paved=top(a["passes"], 60)))
            o += [("at300_change_pct", change(x, n)), ("at3000_change_pct", change(y, n)), ("at3000_vs_at300_pct", change(y, x))]
        else:
            m = np.zeros((31, 31), bool); m[1:-1, 15] = m[15, 1:-1] = True; x, y = mean_len(more(paved=top(a["passes"], 57))), mean_len(more(paved=m))
            o += [("trails_change_pct", change(x, n)), ("cross_change_pct", change(y, n)), ("trails_vs_cross_pct", change(x, y))]
    if no == 3617:
        for n in ((0, 1), (0, 3), (1, 4), (2, 5)):
            p = np.full(15, .5 / 14); p[c.PAIRS.index(n)] = .5; o.append(("half_on_" + "ABCDEF"[n[0]] + "ABCDEF"[n[1]] + "_pct", pct(area(sim(k, pair_p=p)), A)))
    if no == 3618:
        o += [(f"stay_out_{q}_pct", pct(area(sim(k, stay_out=q)), A)) for q in (.3, .4, .5, .7)]
    if no == 3619:
        b = sim(k, grow=False); x, y = top_share(a["passes"]), top_share(b["passes"]); o += [("top_tenth_pct", mb(x)), ("top_tenth_still_pct", mb(y)), ("gap_points", mb(x - y))]
    if no == 3620:
        for nm, t in (("rest_500", a["trod"] * (1 - c.BACK) ** 500), ("rest_1000", a["trod"] * (1 - c.BACK) ** 1000), ("fresh", np.zeros_like(a["trod"]))):
            o.append((nm + "_overlap_pct", mb(100 * c.overlap(c.trail(a["trod1"]), c.trail(more(t, groups=150)["trod1"])))))
    return o


if __name__ == "__main__":
    no = int(sys.argv[1]); rows = []
    for k in KINDS:
        for name, v in scene(no, k):
            rows.append([k, name, RUNS] + [f"{c.round_half_up(x, 4):.4f}" for x in v]); print(*rows[-1], flush=True)
    with open(c.RES / "half_cell.csv", "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, lineterminator="\n"); w.writerow(["grid", "value", "lawns", "mean", "low", "high"]); w.writerows(rows)
    with open(c.RES / "half_cell.csv", encoding="utf-8", newline="") as f:
        assert {len(r) for r in csv.reader(f)} == {6}
    print("CPU", round(time.process_time(), 1))
