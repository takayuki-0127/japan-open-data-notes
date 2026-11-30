"""1649 「1回休み」を通ったら効くマスに替えると、休む回数は何倍になり、近道で飛び越える分はどれだけ効くか（企画71 すごろく）"""
import json, time
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from common import save, RES, DATA, BLUE, ORANGE, GRAY, INK, LIGHT, GREEN

SEED = 1649
N_GAMES = 100_000
SRC = "出典：作成者が置いた架空のすごろく盤（60マス）の状態の移り変わりの表と乱数（seed 1649）"
RESTS = (19, 33, 51)
# ---- 盤とサイコロ（企画71の共通の場。場を作る乱数は使わない） ----
BASE_BACK = (13, 27, 38, 46, 55)          # 3マス戻る（戻った先 10・24・35・43・52）
BASE_REST = (19, 33, 51)                  # 1回休み（目で着いたときだけ効く）
BASE_SHORT = {8: 21, 30: 42}              # 近道


def make_board(N=60, back=BASE_BACK, rest=BASE_REST, short=None, rest_pass=(), pass_short=False, exact=True):
    """盤の決まりを、いるマス p と目 d から (移った先, 次の番が休みか, 上がりか, 起きたことの印) の表にする"""
    short = dict(BASE_SHORT if short is None else short)
    nxt = np.zeros((N, 7), dtype=np.int64); rst = np.zeros((N, 7), dtype=bool)
    fin = np.zeros((N, 7), dtype=bool); ev = np.full((N, 7), -1, dtype=np.int64)
    for p in range(N):
        for d in range(1, 7):
            q = p + d
            if q >= N:
                if q == N or not exact:
                    fin[p, d] = True; nxt[p, d] = N
                else:
                    nxt[p, d] = p                      # 越える目は動かない
                continue
            r = False; e = -1
            for x in rest_pass:                         # 通ったら効く休み（目で動いた間だけ）
                if p < x <= q:
                    r = True; e = x
            if q in back:
                q2 = q - 3
            elif q in rest:
                q2 = q; r = True; e = q
            elif q in short:
                q2 = short[q]; e = 1000 + q             # 近道に乗った印
                if pass_short:
                    for x in rest_pass:
                        if q < x < q2:
                            r = True; e = x
            else:
                q2 = q
            nxt[p, d] = q2; rst[p, d] = r; ev[p, d] = e
    return dict(N=N, nxt=nxt, rst=rst, fin=fin, ev=ev)


def exact_dist(b, tol=1e-12, track=None):
    """状態（いるマス・次の番が休みか）の移り変わりの表で、番ごとの上がる割合を出す。
    track の印の出来事が起きる見込み（1回の遊びあたりの回数）も足し上げる"""
    N = b['N']; P = np.zeros((N, 2)); P[0, 0] = 1.0; f = []; evc = {k: 0.0 for k in (track or [])}
    while P.sum() >= tol:
        Q = np.zeros_like(P); Q[:, 0] += P[:, 1]; done = 0.0
        for d in range(1, 7):
            w = P[:, 0] / 6
            done += w[b['fin'][:, d]].sum()
            m = ~b['fin'][:, d]
            np.add.at(Q, (b['nxt'][m, d], b['rst'][m, d].astype(int)), w[m])
            for k in evc:
                evc[k] += w[b['ev'][:, d] == k].sum()
        P = Q; f.append(done)
    return np.array(f), evc


def stats(f):
    """番の分布から平均・標準偏差・分位点（累積が初めてその値以上になる番）"""
    t = np.arange(1, len(f) + 1); c = np.cumsum(f); m = float((f * t).sum())
    qs = {f"q{int(x*100)}": int(t[np.argmax(c >= x - 1e-15)]) for x in (0.1, 0.25, 0.5, 0.75, 0.9, 0.99)}
    return dict(mean=m, sd=float(np.sqrt((f * t * t).sum() - m * m)), **qs)


def simulate(b, n, rng, cap=1000, track=()):
    """1人で n 回遊ぶ。番の数・振った回数・打ち切りの数と、印の出来事の回数を返す"""
    N = b['N']; pos = np.zeros(n, dtype=np.int64); rest = np.zeros(n, dtype=bool)
    done = np.zeros(n, dtype=bool); turns = np.zeros(n, dtype=np.int64); rolls = np.zeros(n, dtype=np.int64)
    cnt = {k: np.zeros(n, dtype=np.int64) for k in track}
    for _ in range(cap):
        act = np.flatnonzero(~done)
        if act.size == 0:
            break
        turns[act] += 1
        r = rest[act]; sk = act[r]; roll = act[~r]
        rest[sk] = False                                # 休みの番は振らずに終わる
        d = rng.integers(1, 7, size=roll.size); rolls[roll] += 1
        p = pos[roll]
        for k in cnt:
            cnt[k][roll] += (b['ev'][p, d] == k)
        done[roll] = b['fin'][p, d]; rest[roll] = b['rst'][p, d]; pos[roll] = b['nxt'][p, d]
    trunc = int((~done).sum())
    return turns, rolls, trunc, cnt


def sim_stats(turns):
    s = np.sort(turns); n = len(s)
    qs = {f"q{int(x*100)}": int(s[int(np.ceil(x * n)) - 1]) for x in (0.1, 0.25, 0.5, 0.75, 0.9, 0.99)}
    return dict(mean=float(turns.mean()), sd=float(turns.std()), **qs)
# ---- ここまで ----


def exact_rest_count(b, tol=1e-12):
    """1回の遊びで休みになった回数（0〜3回）の分布（式どおり。状態＝休んだ回数・いるマス・次の番が休みか）"""
    N = b['N']; P = np.zeros((4, N, 2)); P[0, 0, 0] = 1.0; out = np.zeros(4)
    while P.sum() >= tol:
        Q = np.zeros_like(P); Q[:, :, 0] += P[:, :, 1]
        for d in range(1, 7):
            fn = b['fin'][:, d]; r = b['rst'][:, d]
            for c in range(4):
                w = P[c, :, 0] / 6
                out[c] += w[fn].sum()
                m = ~fn
                cc = np.minimum(c + r[m].astype(int), 3)
                np.add.at(Q, (cc, b['nxt'][m, d], r[m].astype(int)), w[m])
        P = Q
    return out


def variants(exact=True, back=BASE_BACK, short=None):
    sh = BASE_SHORT if short is None else short
    return {"land": make_board(back=back, short=sh, exact=exact),
            "pass": make_board(back=back, short=sh, rest=(), rest_pass=RESTS, exact=exact),
            "pass_short": make_board(back=back, short=sh, rest=(), rest_pass=RESTS, pass_short=True, exact=exact)}


def common_check():
    """共通の場の確かめの値（基本の盤 21.903番・10%点15・50%点21・90%点30、無地の盤 21.905番、越えてもよい決まり 17.533番）を自分の作りで出す"""
    out = {}
    for nm, b in (("base", make_board()), ("plain", make_board(back=(), rest=(), short={})), ("overshoot_rule", make_board(exact=False))):
        f, _ = exact_dist(b); st = stats(f)
        out[nm] = {"mean": st["mean"], "q10": st["q10"], "q50": st["q50"], "q90": st["q90"], "table_turns": len(f)}
    out["sixty_div_3_5"] = 60 / 3.5
    return out


def main():
    t0 = time.time()
    rng = np.random.default_rng(SEED)
    common = common_check()
    vn = {"land": "止まったときだけ効く（基本）", "pass": "通ったら効く", "pass_short": "通ったら効く＋近道で飛び越えても効く"}
    res = {"seed": SEED, "n_games": N_GAMES, "cap_turns": 1000}
    rows = []; cnt_rows = []
    for setting, kw in (("base", {}), ("overshoot", {"exact": False}), ("no_shortcut", {"short": {}}),
                        ("rest_only", {"short": {}, "back": ()})):
        for v, b in variants(**kw).items():
            f, evc = exact_dist(b, track=list(RESTS) + [1008, 1030])
            st = stats(f); rc = exact_rest_count(b)
            turns, rolls, trunc, cnt = simulate(b, N_GAMES, rng, track=RESTS)
            nrest = sum(cnt[x] for x in RESTS)
            row = dict(setting=setting, variant=v, exact_mean_turns=st["mean"], exact_q50=st["q50"], exact_q90=st["q90"],
                       exact_mean_rolls=st["mean"] - sum(evc[x] for x in RESTS),
                       exact_expected_rests=sum(evc[x] for x in RESTS),
                       **{f"exact_p_rest_{x}_pct": evc[x] * 100 for x in RESTS},
                       # 近道に乗る割合（休みは動きを変えないので3通りで同じ。pass_short では印が休みに上書きされるので空にする）
                       exact_p_take_8_21_pct=(evc[1008] * 100 if v != "pass_short" else None),
                       exact_p_take_30_42_pct=(evc[1030] * 100 if v != "pass_short" else None),
                       sim_mean_turns=float(turns.mean()), sim_mean_rolls=float(rolls.mean()),
                       sim_expected_rests=float(nrest.mean()),
                       **{f"sim_p_rest_{x}_pct": float((cnt[x] > 0).mean() * 100) for x in RESTS},
                       sim_max_rest_same_square=int(max(cnt[x].max() for x in RESTS)), sim_truncated=trunc)
            rows.append(row)
            for c in range(4):
                cnt_rows.append(dict(setting=setting, variant=v, rests=c, exact_pct=rc[c] * 100,
                                     sim_pct=float((nrest == c).mean() * 100)))
    tb = pd.DataFrame(rows); tb.to_csv(RES / "variants.csv", index=False)
    tc = pd.DataFrame(cnt_rows); tc.to_csv(RES / "rest_count_dist.csv", index=False)

    def g(s, v): return tb[(tb.setting == s) & (tb.variant == v)].iloc[0]
    L, Pp, Ps = g("base", "land"), g("base", "pass"), g("base", "pass_short")
    def conv(x):
        if isinstance(x, (int, np.integer)): return int(x)
        if isinstance(x, (float, np.floating)): return None if np.isnan(x) else float(x)
        return x
    res["base"] = {v: {k: conv(x) for k, x in g("base", v).items() if k not in ("setting", "variant")} for v in vn}
    res["base_summary"] = {
        "ratio_rests_pass_to_land": Pp.exact_expected_rests / L.exact_expected_rests,
        "ratio_rests_pass_short_to_land": Ps.exact_expected_rests / L.exact_expected_rests,
        "rests_lost_to_shortcuts": Ps.exact_expected_rests - Pp.exact_expected_rests,
        "rests_lost_check_p8_plus_p30": (L.exact_p_take_8_21_pct + L.exact_p_take_30_42_pct) / 100,
        "turns_increase_pass_minus_land": Pp.exact_mean_turns - L.exact_mean_turns,
        "rests_increase_pass_minus_land": Pp.exact_expected_rests - L.exact_expected_rests,
        "rolls_same_check": [L.exact_mean_rolls, Pp.exact_mean_rolls, Ps.exact_mean_rolls],
        "turns_increase_pct": (Pp.exact_mean_turns / L.exact_mean_turns - 1) * 100,
        "one_div_3_5_pct": 100 / 3.5}
    res["robust"] = {s: {"ratio_pass_to_land": float(g(s, "pass").exact_expected_rests / g(s, "land").exact_expected_rests),
                         "land_rests": float(g(s, "land").exact_expected_rests), "pass_rests": float(g(s, "pass").exact_expected_rests),
                         "pass_short_rests": float(g(s, "pass_short").exact_expected_rests),
                         "turns_land": float(g(s, "land").exact_mean_turns), "turns_pass": float(g(s, "pass").exact_mean_turns)}
                     for s in ("overshoot", "no_shortcut", "rest_only")}
    res["max_sim_truncated"] = int(tb.sim_truncated.max())
    res["sim_max_rest_same_square"] = int(tb.sim_max_rest_same_square.max())
    # 盤の表（data）
    brd = []
    for x in range(1, 60):
        kind, tgt = "", ""
        if x in BASE_BACK: kind, tgt = "3マス戻る", x - 3
        elif x in RESTS: kind = "1回休み（この記事で効き方を替える）"
        elif x in BASE_SHORT: kind, tgt = "近道", BASE_SHORT[x]
        brd.append(dict(square=x, kind=kind, target=tgt))
    pd.DataFrame(brd).to_csv(DATA / "board.csv", index=False)
    # 番の数の分布（表の値、基本の盤の3通り）
    dd = {}
    for v, b in variants().items():
        f, _ = exact_dist(b); dd[v] = f
    Lm = max(len(x) for x in dd.values())
    pd.DataFrame({"turns": np.arange(1, Lm + 1), **{f"exact_{v}": np.pad(f, (0, Lm - len(f))) for v, f in dd.items()}}).to_csv(
        DATA / "turn_dist.csv", index=False)
    res["common_check"] = common
    json.dump(res, open(RES / "a1649_main.json", "w"), ensure_ascii=False, indent=1, default=float)
    figures(tb, tc, vn)


def figures(tb, tc, vn):
    cols = {"land": GRAY, "pass": BLUE, "pass_short": ORANGE}
    # 図1：休みのマスごとの、休みになる割合
    fig, ax = plt.subplots(figsize=(8, 4.2)); w = 0.27
    for i, v in enumerate(vn):
        r = tb[(tb.setting == "base") & (tb.variant == v)].iloc[0]
        vals = [r[f"exact_p_rest_{x}_pct"] for x in RESTS]
        bars = ax.bar(np.arange(3) + (i - 1) * w, vals, w, color=cols[v], label=vn[v])
        for bb, val in zip(bars, vals):
            ax.text(bb.get_x() + bb.get_width() / 2, val + 1, f"{val:.2f}", ha="center", fontsize=8)
    ax.set_xticks(range(3)); ax.set_xticklabels([f"{x}マス目" for x in RESTS])
    ax.set_ylim(0, 125); ax.set_yticks(range(0, 101, 20)); ax.set_ylabel("1回の遊びで休みになる割合（%）")
    ax.set_title("休みのマスごとの、休みになる割合（基本の盤、表の値）")
    ax.legend(frameon=False, fontsize=9, loc="upper left", ncol=3)
    save(fig, "a1649_by_square.png", SRC)
    # 図2：1回の遊びで休んだ回数の分布
    fig, ax = plt.subplots(figsize=(8, 4.2))
    for i, v in enumerate(vn):
        d = tc[(tc.setting == "base") & (tc.variant == v)]
        ax.bar(d.rests + (i - 1) * w, d.exact_pct, w, color=cols[v], label=vn[v])
    ax.set_xticks(range(4)); ax.set_xticklabels([f"{c}回" for c in range(4)])
    ax.set_ylim(0, 100); ax.set_ylabel("遊びの割合（%）"); ax.set_xlabel("1回の遊びで休んだ回数")
    ax.set_title("1回の遊びで休んだ回数の分布（基本の盤、表の値）")
    ax.legend(frameon=False, fontsize=9, loc="upper left")
    save(fig, "a1649_count.png", SRC)
    # 図3：盤の置き方を変えたときの、休む回数の平均
    fig, ax = plt.subplots(figsize=(8, 4.2))
    st = ["base", "overshoot", "no_shortcut", "rest_only"]
    sl = ["基本の盤", "越えてもよい決まり", "近道を除いた盤", "休みのマスだけの盤"]
    for i, v in enumerate(vn):
        vals = [tb[(tb.setting == s) & (tb.variant == v)].exact_expected_rests.iloc[0] for s in st]
        ax.bar(np.arange(4) + (i - 1) * w, vals, w, color=cols[v], label=vn[v])
    ax.set_xticks(range(4)); ax.set_xticklabels(sl)
    ax.set_ylim(0, 3.6); ax.set_ylabel("1回の遊びで休む回数の平均")
    ax.set_title("盤の置き方を変えたときの、休む回数の平均（表の値）")
    ax.legend(frameon=False, fontsize=9, loc="upper left", ncol=3)
    save(fig, "a1649_settings.png", SRC)


if __name__ == "__main__":
    main()
