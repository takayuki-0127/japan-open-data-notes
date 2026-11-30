"""1647 近道を1本足す（36→57）と、手数の平均・真ん中・長引いた1割はどう動くか（企画71 すごろく）"""
import json, time
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from common import save, RES, DATA, BLUE, ORANGE, GRAY, INK, LIGHT, GREEN

SEED = 1647
N_GAMES = 100_000
SRC = "出典：作成者が置いた架空のすごろく盤（60マス）の状態の移り変わりの表と乱数（seed 1647）"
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


def exact_split(b, key, tol=1e-12):
    """印 key の出来事（36→57 の近道に乗る）が起きた遊びと起きなかった遊びに分けて、番ごとの上がる割合を出す"""
    N = b['N']; P = np.zeros((2, N, 2)); P[0, 0, 0] = 1.0; f = [[], []]
    while P.sum() >= tol:
        Q = np.zeros_like(P); Q[:, :, 0] += P[:, :, 1]; dn = [0.0, 0.0]
        for d in range(1, 7):
            fn = b['fin'][:, d]; hit = b['ev'][:, d] == key
            for u in (0, 1):
                w = P[u, :, 0] / 6
                dn[u] += w[fn].sum()
                m = ~fn
                uu = np.where(hit[m], 1, u)
                np.add.at(Q, (uu, b['nxt'][m, d], b['rst'][m, d].astype(int)), w[m])
        P = Q; f[0].append(dn[0]); f[1].append(dn[1])
    return np.array(f[0]), np.array(f[1])


def remaining(b):
    """各マス（次の番は休みでない）から上がるまでの番の数の見込み（式どおり、連立の式を解く）"""
    N = b['N']; n = 2 * N; A = np.eye(n); y = np.ones(n)
    for p in range(N):
        A[2 * p + 1, 2 * p] -= 1.0                     # 休みの番：1番使って休みなしの同じマスへ
        for d in range(1, 7):
            if not b['fin'][p, d]:
                A[2 * p, 2 * b['nxt'][p, d] + int(b['rst'][p, d])] -= 1 / 6
    return np.linalg.solve(A, y)[0::2]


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
    b0 = make_board()
    b7 = make_board(short={8: 21, 30: 42, 36: 57})
    # 盤の表（data）
    rows = []
    for x in range(1, 60):
        kind, tgt = "", ""
        if x in BASE_BACK: kind, tgt = "3マス戻る", x - 3
        elif x in BASE_REST: kind = "1回休み"
        elif x in BASE_SHORT: kind, tgt = "近道", BASE_SHORT[x]
        elif x == 36: kind, tgt = "近道（この記事で足す）", 57
        rows.append(dict(square=x, kind=kind, target=tgt))
    pd.DataFrame(rows).to_csv(DATA / "board.csv", index=False)

    res = {"seed": SEED, "n_games": N_GAMES, "cap_turns": 1000}
    dist = {}
    for name, b in (("base", b0), ("third_shortcut", b7)):
        f, _ = exact_dist(b)
        turns, rolls, trunc, _ = simulate(b, N_GAMES, rng)
        dist[name] = (f, turns)
        res[name] = {"exact": stats(f), "sim": sim_stats(turns), "sim_truncated": trunc}
    e0, e7 = res["base"]["exact"], res["third_shortcut"]["exact"]
    res["change_exact"] = {k: e7[k] - e0[k] for k in e0}
    res["change_exact_pct"] = {"mean": (e7["mean"] / e0["mean"] - 1) * 100}

    # 近道に乗った遊び・乗らなかった遊び（表の値）
    fn, fu = exact_split(b7, 1036)
    pu = fu.sum()
    _, evc = exact_dist(b7, track=[1008, 1030, 1036])
    res["split"] = {"p_used_pct": pu * 100, "p_not_used_pct": fn.sum() * 100,
                    "p_take_8_21_pct": evc[1008] * 100, "p_take_30_42_pct": evc[1030] * 100,
                    "expected_landings_36": evc[1036], "one_div_3_5_pct": 100 / 3.5,
                    "used": stats(fu / pu), "not_used": stats(fn / fn.sum())}
    # 乱数でも同じ分け方（近道を足した盤をもう100,000回）
    turns_s, _, trunc_s, cnt = simulate(b7, N_GAMES, rng, track=(1036,))
    used = cnt[1036] > 0
    res["split"]["sim"] = {"p_used_pct": float(used.mean() * 100), "used_mean": float(turns_s[used].mean()),
                           "not_used_mean": float(turns_s[~used].mean()), "sim_truncated": trunc_s}
    # 平均の縮みの分け方：乗る割合×（36から上がるまでの見込み−57から上がるまでの見込み）
    E0 = remaining(b0); E7 = remaining(b7)
    E0o = remaining(make_board(exact=False))
    res["remaining_exact"] = {"from36_base": E0[36], "from57_base": E0[57], "saved_turns_36_to_57": E0[36] - E0[57],
                              "naive_21_div_3_5": 21 / 3.5,
                              "overshoot_rule_from36": E0o[36], "overshoot_rule_from57": E0o[57],
                              "overshoot_rule_saved": E0o[36] - E0o[57],
                              "mean_drop_check": pu * (E0[36] - E0[57])}
    pd.DataFrame({"square": np.arange(60), "remaining_base": E0, "remaining_third_shortcut": E7,
                  "remaining_base_overshoot_rule": E0o}).to_csv(RES / "remaining_turns.csv", index=False)

    # 分布の表（data）
    L = max(len(dist["base"][0]), len(dist["third_shortcut"][0]))
    tt = np.arange(1, L + 1)
    def pad(a): return np.pad(a, (0, L - len(a)))
    dd = pd.DataFrame({"turns": tt, "exact_base": pad(dist["base"][0]), "exact_third_shortcut": pad(dist["third_shortcut"][0]),
                       "exact_third_used": pad(fu), "exact_third_not_used": pad(fn),
                       "sim_base_count": np.bincount(dist["base"][1], minlength=L + 1)[1:L + 1],
                       "sim_third_shortcut_count": np.bincount(dist["third_shortcut"][1], minlength=L + 1)[1:L + 1]})
    dd.to_csv(DATA / "turn_dist.csv", index=False)

    # 確かめ：3本目の近道の場所（長さ21のまま始まりを変える）と、越えてもよい決まり
    special = set(BASE_BACK) | set(BASE_REST) | set(BASE_SHORT) | {x - 3 for x in BASE_BACK} | set(BASE_SHORT.values())
    rob = []
    for s in range(1, 39):
        e = s + 21
        if s in special or e in special:
            continue
        sh = {8: 21, 30: 42, s: e}
        for rule, ex in (("ちょうど", True), ("越えてもよい", False)):
            bb = make_board(short=sh, exact=ex); bo = make_board(exact=ex)
            f, _ = exact_dist(bb); fo, _ = exact_dist(bo)
            st, so = stats(f), stats(fo)
            turns, _, trunc, _ = simulate(bb, N_GAMES, rng)
            rob.append(dict(start=s, end=e, rule=rule, mean=st["mean"], mean_change=st["mean"] - so["mean"],
                            q10_change=st["q10"] - so["q10"], q50_change=st["q50"] - so["q50"],
                            q90_change=st["q90"] - so["q90"], q99_change=st["q99"] - so["q99"],
                            sd_change=st["sd"] - so["sd"], sim_mean=float(turns.mean()), sim_truncated=trunc))
    for (s, e) in ((36, 50), (36, 45)):
        for rule, ex in (("ちょうど", True),):
            bb = make_board(short={8: 21, 30: 42, s: e}, exact=ex)
            f, _ = exact_dist(bb); st = stats(f)
            turns, _, trunc, _ = simulate(bb, N_GAMES, rng)
            rob.append(dict(start=s, end=e, rule=rule, mean=st["mean"], mean_change=st["mean"] - e0["mean"],
                            q10_change=st["q10"] - e0["q10"], q50_change=st["q50"] - e0["q50"],
                            q90_change=st["q90"] - e0["q90"], q99_change=st["q99"] - e0["q99"],
                            sd_change=st["sd"] - e0["sd"], sim_mean=float(turns.mean()), sim_truncated=trunc))
    rb = pd.DataFrame(rob); rb.to_csv(RES / "robust_shortcuts.csv", index=False)
    r21 = rb[(rb.end - rb.start == 21) & (rb.rule == "ちょうど")]
    res["robust"] = {"n_positions_len21": int(len(r21)),
                     "mean_change_range": [float(r21.mean_change.min()), float(r21.mean_change.max())],
                     "q50_change_range": [int(r21.q50_change.min()), int(r21.q50_change.max())],
                     "q90_change_range": [int(r21.q90_change.min()), int(r21.q90_change.max())],
                     "q10_change_range": [int(r21.q10_change.min()), int(r21.q10_change.max())],
                     "max_sim_truncated": int(rb.sim_truncated.max())}
    o21 = rb[(rb.end - rb.start == 21) & (rb.rule == "越えてもよい")]
    res["robust_overshoot_rule"] = {"mean_change_range": [float(o21.mean_change.min()), float(o21.mean_change.max())],
                                    "q50_change_range": [int(o21.q50_change.min()), int(o21.q50_change.max())],
                                    "q90_change_range": [int(o21.q90_change.min()), int(o21.q90_change.max())]}
    big = r21[-r21.q50_change > -r21.mean_change]
    res["robust"]["median_drop_larger_than_mean_drop"] = {"n": int(len(big)), "n_mean_drop_larger": int(len(r21) - len(big)), "shortcuts": [f"{a}->{b}" for a, b in zip(big.start, big.end)],
                                                          "mean_change_range": [float(big.mean_change.min()), float(big.mean_change.max())]}
    ro = rb[(rb.start == 36) & (rb.end == 57) & (rb.rule == "越えてもよい")].iloc[0]
    res["overshoot_rule_36_57"] = {k: (float(ro[k]) if "change" in k or k == "mean" else ro[k]) for k in
                                   ("mean", "mean_change", "q10_change", "q50_change", "q90_change", "q99_change", "sd_change")}
    res["common_check"] = common
    json.dump(res, open(RES / "a1647_main.json", "w"), ensure_ascii=False, indent=1, default=float)
    figures(dist, fu, fn, r21, res)


def figures(dist, fu, fn, r21, res):
    # 図1：手数の分布（表の値）
    fig, ax = plt.subplots(figsize=(8, 4.2))
    for name, c, lab in (("base", GRAY, "基本の盤"), ("third_shortcut", BLUE, "36→57 の近道を足した盤")):
        f = dist[name][0][:60]; ax.plot(np.arange(1, len(f) + 1), f * 100, "-o", ms=3, color=c, label=lab)
    for name, c, ls in (("base", GRAY, ":"), ("third_shortcut", BLUE, "--")):
        e = res[name]["exact"]
        ax.axvline(e["q50"], color=c, ls=ls, lw=1)
    ax.set_xlim(0, 60); ax.set_ylim(0, None)
    ax.set_xlabel("上がるまでの番の数"); ax.set_ylabel("その番で上がる割合（%）")
    ax.set_title("近道を1本足した盤と基本の盤の手数の分布（縦の線は真ん中の番）")
    ax.legend(frameon=False)
    save(fig, "a1647_dist.png", SRC)
    # 図2：近道に乗った遊びと乗らなかった遊び（積み上げ）
    fig, ax = plt.subplots(figsize=(8, 4.2))
    L = 60; t = np.arange(1, L + 1)
    a = np.pad(fn, (0, max(0, L - len(fn))))[:L] * 100; c2 = np.pad(fu, (0, max(0, L - len(fu))))[:L] * 100
    ax.bar(t, a, color=LIGHT, label=f"36→57 に乗らなかった遊び（{res['split']['p_not_used_pct']:.2f}%）")
    ax.bar(t, c2, bottom=a, color=ORANGE, label=f"36→57 に乗った遊び（{res['split']['p_used_pct']:.2f}%）")
    f0 = dist["base"][0][:L]; ax.plot(np.arange(1, len(f0) + 1), f0 * 100, color=INK, lw=1.2, label="基本の盤")
    ax.set_xlim(0, L); ax.set_ylim(0, None)
    ax.set_xlabel("上がるまでの番の数"); ax.set_ylabel("その番で上がる割合（%）")
    ax.set_title("近道を足した盤の手数を、36→57 に乗ったかどうかで分ける")
    ax.legend(frameon=False, fontsize=9)
    save(fig, "a1647_split.png", SRC)
    # 図3：長さ21の3本目の近道を置く場所ごとの変化
    fig, ax = plt.subplots(figsize=(8, 4.2))
    x = np.arange(len(r21)); w = 0.27
    ax.bar(x - w, -r21.mean_change, w, color=BLUE, label="平均の縮み")
    ax.bar(x, -r21.q50_change, w, color=GREEN, label="真ん中の番の縮み")
    ax.bar(x + w, -r21.q90_change, w, color=ORANGE, label="90%点の縮み")
    ax.set_xticks(x); ax.set_xticklabels([f"{s}→{e}" for s, e in zip(r21.start, r21.end)], rotation=60, fontsize=8)
    ax.set_ylim(0, 2.6); ax.set_ylabel("基本の盤より縮んだ番の数")
    ax.set_xlabel("足す近道（長さ21マス）")
    ax.set_title("長さ21の近道を足す場所ごとの、平均・真ん中・90%点の縮み")
    ax.legend(frameon=False, fontsize=9, ncol=3, loc="upper center")  # 棒と重ならないように（レビューで直した）
    save(fig, "a1647_positions.png", SRC, y=-0.1)


if __name__ == "__main__":
    main()
