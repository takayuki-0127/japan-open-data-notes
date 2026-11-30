"""1642 すごろく盤（企画71の共通の場）：盤の置き方・状態の移り変わりの表・シミュレーション"""
import numpy as np

BACK = {13: 10, 27: 24, 38: 35, 46: 43, 55: 52}   # 3マス戻る（着いたマス→戻った先）
REST = (19, 33, 51)                               # 1回休み
LADDER = {8: 21, 30: 42}                          # 近道


def make_board(n=60, back=True, rest=True, ladder=True):
    """基本の盤（3つとも True）と、特別なマスを外した盤。move はマス→移る先"""
    move = {}
    if back:
        move.update(BACK)
    if ladder:
        move.update(LADDER)
    return {"n": n, "move": move, "rest": set(REST) if rest else set()}


def dice_pmf(ndice=1):
    """サイコロ ndice 個の合計の出方（目→割合）"""
    one = np.array([0.0] + [1 / 6] * 6)
    out = np.array([1.0])
    for _ in range(ndice):
        out = np.convolve(out, one)
    return {v: float(out[v]) for v in range(len(out)) if out[v] > 0}


def table(board, rule="exact", ndice=1, eps=1e-12):
    """状態（いるマス・次の番が休みか）の移り変わりの表で、番ごとに上がる割合と、マスごとの止まった回数の見込みを出す。
    rule：exact＝ちょうど60で上がり（越える目は動かない）、over＝60以上で上がり、bounce＝越えた分だけ戻る"""
    n, move, rest = board["n"], board["move"], board["rest"]
    pmf = list(dice_pmf(ndice).items())
    dist = np.zeros((n, 2)); dist[0, 0] = 1.0
    fin, stops = [], np.zeros(n + 1)
    while dist.sum() >= eps:
        new = np.zeros((n, 2))
        new[:, 0] += dist[:, 1]            # 休みの番：振らずに終わる
        f = 0.0
        for pos in range(n):
            m = dist[pos, 0]
            if m == 0.0:
                continue
            for d, p in pmf:
                q = m * p
                t = pos + d
                if t >= n:
                    if t == n or rule == "over":
                        f += q; continue
                    if rule == "exact":
                        new[pos, 0] += q; continue
                    t = 2 * n - t          # bounce
                stops[t] += q
                if t in move:
                    dst = move[t]; stops[dst] += q; new[dst, 0] += q
                elif t in rest:
                    new[t, 1] += q
                else:
                    new[t, 0] += q
        fin.append(f)
        dist = new
    return np.array(fin), stops


def summarize_pmf(fin):
    """番の分布から平均と分位点（累積が初めてその割合以上になる番。ちょうど50%のような値が浮動小数の誤差で届かないのを防ぐため1e-9を許す）"""
    turns = np.arange(1, len(fin) + 1)
    cdf = np.cumsum(fin)
    q = {f"p{int(p*100)}": int(turns[np.argmax(cdf >= p - 1e-9)]) for p in (0.1, 0.5, 0.9)}  # 浮動小数の誤差（1e-9）を許す
    return {"mean": float((turns * fin).sum()), **q, "table_turns": int(len(fin)),
            "unfinished_at_end": float(1 - cdf[-1])}


def quantile_int(x, p):
    s = np.sort(x)
    k = int(np.ceil(p * len(s))) - 1
    return int(s[max(k, 0)])


def simulate(board, rule, ndice, n_games, rng, max_turn=1000, track_stops=False):
    """n_games 回遊ぶ。番の数・振った回数・止まった回数（マスごと）を返す"""
    n, move, rest = board["n"], board["move"], board["rest"]
    dest = np.arange(n + 1); isrest = np.zeros(n + 1, bool)
    for a, b in move.items():
        dest[a] = b
    for r in rest:
        isrest[r] = True
    pos = np.zeros(n_games, np.int64); rflag = np.zeros(n_games, bool)
    done = np.zeros(n_games, bool); turns = np.zeros(n_games, np.int64); rolls = np.zeros(n_games, np.int64)
    stops = np.zeros((n_games, n + 1), np.int32) if track_stops else None
    for _ in range(max_turn):
        act = np.flatnonzero(~done)
        if act.size == 0:
            break
        turns[act] += 1
        r = rflag[act]
        rflag[act[r]] = False
        g = act[~r]
        d = rng.integers(1, 7, size=(ndice, g.size)).sum(axis=0)
        rolls[g] += 1
        t = pos[g] + d
        fin = (t >= n) if rule == "over" else (t == n)
        done[g[fin]] = True
        keep = ~fin
        if rule == "exact":
            keep &= t < n
        g, t = g[keep], t[keep]
        if rule == "bounce":
            t = np.where(t > n, 2 * n - t, t)
        if track_stops:
            np.add.at(stops, (g, t), 1)
        dt = dest[t]
        moved = dt != t
        if track_stops:
            np.add.at(stops, (g[moved], dt[moved]), 1)
        pos[g] = dt
        rflag[g] = isrest[t]
    return {"turns": turns, "rolls": rolls, "stops": stops, "truncated": int((~done).sum())}
