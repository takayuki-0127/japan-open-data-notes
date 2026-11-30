"""1648 4人で遊ぶと、最初の1人が上がるまでの巡の数は1人の平均の何割か（企画71 すごろく）"""
import json, time
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from common import save, RES, DATA, BLUE, ORANGE, GRAY, INK, LIGHT, GREEN

SEED = 1648
N_GAMES = 100_000
SEC_PER_TURN = 20          # 1番にかかる時間（作成者が置いた換算。比はこの値によらない）
SRC = "出典：作成者が置いた架空のすごろく盤（60マス）の状態の移り変わりの表と乱数（seed 1648）"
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


def first_finish(f, n):
    """n 人が互いに影響せずに遊ぶとき、最初の1人が上がる巡 R と、それまでに回った番の合計 M の分布（式どおり）"""
    L = len(f); S = 1 - np.cumsum(f); S = np.clip(S, 0, 1)           # S[t-1]＝t 番では上がっていない割合
    Sprev = np.concatenate([[1.0], S[:-1]])                            # t−1 番で上がっていない割合
    surv_R = S ** n                                                    # R > t
    pR = np.concatenate([[1.0], surv_R[:-1]]) - surv_R
    mean_R = float((np.arange(1, L + 1) * pR).sum())
    mean_M = 0.0; pk = np.zeros(n)
    for k in range(1, n + 1):                                          # 巡 r の k 人目が最初に上がる
        pr = S ** (k - 1) * f * Sprev ** (n - k)
        pk[k - 1] = pr.sum()
        mean_M += float(((n * (np.arange(1, L + 1) - 1) + k) * pr).sum())
    return pR, mean_R, mean_M, pk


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
    boards = {"base": make_board(), "plain": make_board(back=(), rest=(), short={}), "overshoot": make_board(exact=False)}
    names = {"base": "基本の盤", "plain": "無地の盤", "overshoot": "越えてもよい決まりの基本の盤"}
    res = {"seed": SEED, "n_games": N_GAMES, "cap_turns": 1000, "sec_per_turn": SEC_PER_TURN}
    rows = []; dists = {}
    for bn, b in boards.items():
        f, _ = exact_dist(b); st1 = stats(f); dists[bn] = f
        sim_ns = (1, 2, 3, 4, 6, 8) if bn == "base" else (4,)
        for n in range(1, 9):
            pR, mR, mM, pk = first_finish(f, n)
            sR = stats(pR)
            row = dict(board=bn, players=n, single_mean=st1["mean"], single_sd=st1["sd"], exact_mean_rounds=mR,
                       ratio_to_single_mean=mR / st1["mean"], exact_q10=sR["q10"], exact_q50=sR["q50"], exact_q90=sR["q90"],
                       exact_mean_total_turns=mM, naive_total_turns=n * st1["mean"])
            if n in sim_ns:
                turns, _, trunc, _ = simulate(b, N_GAMES * n, rng)
                T = turns.reshape(N_GAMES, n)
                R = T.min(axis=1); K = T.argmin(axis=1) + 1                # 同じ巡なら先に振る人が先に上がる
                M = n * (R - 1) + K
                sr = sim_stats(R)
                row.update(sim_mean_rounds=float(R.mean()), sim_q10=sr["q10"], sim_q50=sr["q50"], sim_q90=sr["q90"],
                           sim_mean_total_turns=float(M.mean()), sim_truncated=trunc,
                           sim_single_mean=float(T.mean()))
                if bn == "base" and n == 4:
                    simR, simM = R, M
                    pd.DataFrame({"game": np.arange(1, N_GAMES + 1), **{f"turns_player{j+1}": T[:, j] for j in range(n)},
                                  "first_round": R, "first_player": K, "total_turns": M}).head(2000).to_csv(
                        DATA / "four_player_games_first2000.csv", index=False)
            rows.append(row)
    tb = pd.DataFrame(rows); tb.to_csv(RES / "players_boards.csv", index=False)

    b4 = tb[(tb.board == "base") & (tb.players == 4)].iloc[0]
    f = dists["base"]; st1 = stats(f)
    pR, mR, mM, pk = first_finish(f, 4)
    S = 1 - np.cumsum(f)
    # 4人の最初の1人の巡は、1人の分布の何%点に当たるか（P(R ≤ t)＝1−S(t)^4）
    q_equiv = 1 - 0.5 ** 0.25
    res["single"] = {"exact": st1, "sim_mean_all_players_of_4player_runs": float(b4.sim_single_mean)}
    res["four_players"] = {
        "exact": stats(pR), "exact_mean_rounds": mR, "ratio_to_single_mean": mR / st1["mean"],
        "sim_mean_rounds": float(b4.sim_mean_rounds), "sim_q10": int(b4.sim_q10), "sim_q50": int(b4.sim_q50), "sim_q90": int(b4.sim_q90),
        "sim_truncated": int(b4.sim_truncated),
        "median_equals_single_quantile_pct": q_equiv * 100,
        "p_first_within_single_mean_rounds_pct": float((1 - S[int(np.floor(st1['mean'])) - 1] ** 4) * 100),
        "p_first_after_single_q50_pct": float(S[st1["q50"] - 1] ** 4 * 100),
        "p_single_within_q50_of_first_pct": float(np.cumsum(f)[stats(pR)["q50"] - 1] * 100)}
    naive_turns = 4 * st1["mean"]
    res["time"] = {"naive_total_turns": naive_turns, "exact_mean_total_turns": mM, "sim_mean_total_turns": float(simM.mean()),
                   "naive_min": naive_turns * SEC_PER_TURN / 60, "exact_mean_min": mM * SEC_PER_TURN / 60,
                   "sim_mean_min": float(simM.mean()) * SEC_PER_TURN / 60,
                   "ratio_actual_to_naive": mM / naive_turns,
                   "sim_q10_min": float(np.sort(simM)[int(np.ceil(0.1 * N_GAMES)) - 1] * SEC_PER_TURN / 60),
                   "sim_q90_min": float(np.sort(simM)[int(np.ceil(0.9 * N_GAMES)) - 1] * SEC_PER_TURN / 60),
                   "sim_share_over_naive_pct": float((simM > naive_turns).mean() * 100)}
    rr = tb[tb.board != "base"]
    res["robust"] = {bn: {"single_mean": float(tb[(tb.board == bn)].single_mean.iloc[0]),
                          "single_sd": float(tb[(tb.board == bn)].single_sd.iloc[0]),
                          "mean_rounds_4": float(tb[(tb.board == bn) & (tb.players == 4)].exact_mean_rounds.iloc[0]),
                          "ratio_4": float(tb[(tb.board == bn) & (tb.players == 4)].ratio_to_single_mean.iloc[0]),
                          "ratio_range_2_8": [float(tb[(tb.board == bn) & (tb.players >= 2)].ratio_to_single_mean.min()),
                                              float(tb[(tb.board == bn) & (tb.players >= 2)].ratio_to_single_mean.max())]}
                     for bn in boards}
    res["max_sim_truncated"] = int(tb.sim_truncated.max())
    L = 70; t = np.arange(1, L + 1)
    pd.DataFrame({"turns_or_rounds": t, "exact_single": np.pad(f, (0, max(0, L - len(f))))[:L],
                  "exact_first_of_4": np.pad(pR, (0, max(0, L - len(pR))))[:L],
                  "sim_first_of_4_count": np.bincount(simR, minlength=L + 1)[1:L + 1]}).to_csv(DATA / "rounds_dist.csv", index=False)
    res["common_check"] = common
    json.dump(res, open(RES / "a1648_main.json", "w"), ensure_ascii=False, indent=1, default=float)
    figures(f, pR, st1, mR, tb, simM, naive_turns, names)


def figures(f, pR, st1, mR, tb, simM, naive_turns, names):
    # 図1：1人の手数と、4人の最初の1人の巡の分布
    fig, ax = plt.subplots(figsize=(8, 4.2))
    L = 50
    ax.plot(np.arange(1, L + 1), f[:L] * 100, "-o", ms=3, color=GRAY, label="1人で遊んだときの番の数")
    ax.plot(np.arange(1, L + 1), pR[:L] * 100, "-o", ms=3, color=BLUE, label="4人で遊んだときの、最初の1人が上がる巡")
    ax.axvline(st1["mean"], color=GRAY, ls=":", lw=1); ax.axvline(mR, color=BLUE, ls="--", lw=1)
    ax.text(st1["mean"] + 0.4, ax.get_ylim()[1] * 0.92, f"平均 {st1['mean']:.3f}", color=GRAY, fontsize=9)
    ax.text(mR + 0.4, ax.get_ylim()[1] * 0.97, f"平均 {mR:.3f}", color=BLUE, fontsize=9)
    ax.set_xlim(0, L); ax.set_ylim(0, None)
    ax.set_xlabel("番の数（4人では巡の数）"); ax.set_ylabel("その番・巡で上がる割合（%）")
    ax.set_title("1人の手数と、4人のうち最初の1人が上がる巡（基本の盤）")
    ax.legend(frameon=False, fontsize=9)
    save(fig, "a1648_rounds.png", SRC)
    # 図2：人数ごとの、最初の1人の巡の平均÷1人の平均
    fig, ax = plt.subplots(figsize=(8, 4.2))
    w = 0.27; cols = {"base": BLUE, "plain": GRAY, "overshoot": ORANGE}
    for i, bn in enumerate(("base", "plain", "overshoot")):
        d = tb[tb.board == bn]
        ax.bar(d.players + (i - 1) * w, d.ratio_to_single_mean * 100, w, color=cols[bn], label=names[bn])
    ax.set_ylim(0, 105); ax.set_xticks(range(1, 9))
    ax.set_xlabel("遊ぶ人数"); ax.set_ylabel("1人の平均の手数に対する割合（%）")
    ax.set_title("最初の1人が上がる巡の平均は、1人の平均の何%か")
    ax.legend(frameon=False, fontsize=9, loc="upper right")
    save(fig, "a1648_players.png", SRC)
    # 図3：最初の1人が上がるまでの時間（1番20秒の換算、乱数100,000回）
    fig, ax = plt.subplots(figsize=(8, 4.2))
    mins = simM * SEC_PER_TURN / 60
    bins = np.arange(0, 40.5, 1.0)
    ax.hist(mins, bins=bins, weights=np.full(len(mins), 100 / len(mins)), color=LIGHT, edgecolor="white", label="4人で遊んだときの、最初の1人が上がるまで")
    nv = naive_turns * SEC_PER_TURN / 60
    ax.axvline(nv, color=ORANGE, lw=1.5, label=f"1人の平均×4人で見込んだ時間（{nv:.1f}分）")
    ax.axvline(mins.mean(), color=BLUE, ls="--", lw=1.2, label=f"実際の平均（{mins.mean():.1f}分）")
    ax.set_xlim(0, 45); ax.set_ylim(0, 13)
    ax.set_xlabel("分（1番20秒と置いた換算）"); ax.set_ylabel("遊びの割合（%）")
    ax.set_title("最初の1人が上がるまでの時間と、1人の平均から見込んだ時間")
    ax.legend(frameon=False, fontsize=9, loc="upper right")
    save(fig, "a1648_time.png", SRC)


if __name__ == "__main__":
    main()
