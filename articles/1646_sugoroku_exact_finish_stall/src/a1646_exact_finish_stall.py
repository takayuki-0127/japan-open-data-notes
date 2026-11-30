"""1646 ちょうど60に止まらないと上がれない決まりで、手数の平均はどれだけ伸び、最後の何番が足踏みになるか（企画71 すごろく）"""
import json, time
import pandas as pd
import matplotlib.pyplot as plt
from common import DATA, FIG, RES, BLUE, ORANGE, GRAY, INK, LIGHT, GREEN, save

# ---- 盤とすごろくの決まり（企画71の共通の場。この記事の src にそのまま書く） ----
import numpy as np

BACK0 = (13, 27, 38, 46, 55)          # 3マス戻る
REST0 = (19, 33, 51)                  # 1回休み
SHORT0 = {8: 21, 30: 42}              # 近道


def make_board(back=BACK0, rest=REST0, short=SHORT0, length=60, back_n=3):
    """kind: 0 なし・1 戻る・2 休み・3 近道。dest: 戻る先・近道の先"""
    kind = np.zeros(length + 1, dtype=np.int64)
    dest = np.arange(length + 1)
    for s in back:
        kind[s] = 1; dest[s] = s - back_n
    for s in rest:
        kind[s] = 2
    for a, b in short.items():
        kind[a] = 3; dest[a] = b
    return {"kind": kind, "dest": dest, "L": length}


def one_roll(board, pos, d, rule):
    """1回の目 d の結果：('fin',) / ('stall',) / ('move', 新しいマス, 次が休みか, 止まったマスの組)"""
    L = board["L"]; t = pos + d
    if t >= L if rule == "over" else t == L:
        return ("fin",)
    if t > L and rule == "bounce":
        t = 2 * L - t                       # この記事で足した確かめの決まり：越えた分だけ戻る
    elif t > L:
        return ("stall",)
    k = board["kind"][t]
    if k == 1 or k == 3:
        return ("move", int(board["dest"][t]), 0, (t, int(board["dest"][t])))
    if k == 2:
        return ("move", t, 1, (t,))
    return ("move", t, 0, (t,))


def build_table(board, rule, hit=None):
    """状態（マス×次が休みか）の移り変わりの表。列 S＝上がり、S+1＝マス hit に止まった（hit を数えるとき）"""
    L = board["L"]; S = 2 * L
    T = np.zeros((S, S + 2)); land = np.zeros((S, L + 1)); stall = np.zeros(S)
    for pos in range(L):
        for r in (0, 1):
            i = 2 * pos + r
            if r == 1:
                T[i, 2 * pos] = 1.0
                continue
            for d in range(1, 7):
                o = one_roll(board, pos, d, rule)
                if o[0] == "fin":
                    T[i, S] += 1 / 6
                elif o[0] == "stall":
                    T[i, i] += 1 / 6; stall[i] += 1 / 6
                else:
                    _, np_, nr, landed = o
                    for q in landed:
                        land[i, q] += 1 / 6
                    if hit is not None and hit in landed:
                        T[i, S + 1] += 1 / 6
                    else:
                        T[i, 2 * np_ + nr] += 1 / 6
    return T, land, stall


def exact(board, rule="exact", tol=1e-12):
    """表の計算：手数の分布・平均・止まった回数の平均・越えて動かなかった番の平均"""
    L = board["L"]; S = 2 * L
    T, land, stall = build_table(board, rule)
    Q = T[:, :S]
    A = np.eye(S) - Q
    h = np.linalg.solve(A, np.ones(S))                 # 各状態からの残りの番の平均
    y = np.linalg.solve(A.T, np.eye(S)[0])             # 状態にいる番の数の平均
    v = np.zeros(S); v[0] = 1.0; pmf = [0.0]
    while v.sum() >= tol:
        w = v @ T; pmf.append(w[S]); v = w[:S]
    pmf = np.array(pmf)
    return {"mean": float(h[0]), "pmf": pmf, "rest_left": float(v.sum()), "h": h,
            "visits": y, "landings": y @ land, "stalls": float(y @ stall)}


def stop_share(board, q, rule="exact"):
    """1回の遊びでマス q に1回以上止まる割合（表の計算）"""
    L = board["L"]; S = 2 * L
    T, _, _ = build_table(board, rule, hit=q)
    x = np.linalg.solve(np.eye(S) - T[:, :S], T[:, S + 1])
    return float(x[0])


def qpoint(cdf_vals, values, q):
    """小さい順に並べて累積の割合が初めて q 以上になる値（補間しない）"""
    idx = int(np.argmax(cdf_vals >= q - 1e-12))
    return int(values[idx])


def pmf_quantiles(pmf, qs=(0.1, 0.5, 0.9)):
    c = np.cumsum(pmf); t = np.arange(len(pmf))
    return [qpoint(c, t, q) for q in qs]


def sample_quantiles(x, qs=(0.1, 0.5, 0.9)):
    v, cnt = np.unique(x, return_counts=True)
    c = np.cumsum(cnt) / len(x)
    return [qpoint(c, v, q) for q in qs]


def simulate(board, rng, n=100_000, rule="exact", cap=1000):
    """n 回遊ぶ。番・振った回数・越えて動かなかった番・止まったマス（1回以上）を返す"""
    L = board["L"]; kind = board["kind"]; dest = board["dest"]
    pos = np.zeros(n, dtype=np.int64); rest = np.zeros(n, dtype=bool)
    turns = np.zeros(n, dtype=np.int64); stalls = np.zeros(n, dtype=np.int64)
    done = np.zeros(n, dtype=bool); visited = np.zeros((n, L + 1), dtype=bool)
    landcnt = np.zeros(L + 1, dtype=np.int64)
    for _ in range(cap):
        act = np.flatnonzero(~done)
        if act.size == 0:
            break
        turns[act] += 1
        r = act[rest[act]]; rest[r] = False
        g = act[~np.isin(act, r)]
        d = rng.integers(1, 7, size=g.size)
        t = pos[g] + d
        fin = (t >= L) if rule == "over" else (t == L)
        if rule == "bounce":
            t = np.where(t > L, 2 * L - t, t)
        over = (t > L) & ~fin
        done[g[fin]] = True
        stalls[g[over]] += 1
        m = ~fin & ~over
        gm, tm = g[m], t[m]
        visited[gm, tm] = True; np.add.at(landcnt, tm, 1)
        k = kind[tm]
        mv = (k == 1) | (k == 3)
        visited[gm[mv], dest[tm[mv]]] = True; np.add.at(landcnt, dest[tm[mv]], 1)
        pos[gm] = np.where(mv, dest[tm], tm)
        rest[gm[k == 2]] = True
    return {"turns": turns, "stalls": stalls, "done": done, "visited": visited,
            "cut": int((~done).sum()), "landcnt": landcnt}
# ---- ここまで ----

NO = 1646
SRC = "出典：架空のすごろく盤（作成者が置いた盤と決まり。くり返しは乱数 seed 1646）"
ZONE = range(54, 60)          # 上がりの手前：1回の目で60に届くマス（54〜59）
RULES = [("exact", "ちょうど上がる"), ("over", "越えてもよい"), ("bounce", "越えた分だけ戻る")]
BOARDS = [("base", "基本の盤", dict()), ("plain", "無地の盤", dict(back=(), rest=(), short={}))]


def end_phase(board, rule):
    """表の計算：初めて「60以上になる目」が出た番のあとに続く番（足踏みの番）の分布。
    ちょうど上がる・跳ね返る決まりでだけ意味がある（越えてもよい決まりでは、その番で上がる）"""
    L = board["L"]; S = 2 * L
    T, _, _ = build_table(board, rule)
    T0 = np.zeros((S, S)); E = np.zeros((S, S)); Efin = np.zeros(S)
    for pos in range(L):
        for r in (0, 1):
            i = 2 * pos + r
            if r == 1:
                T0[i, 2 * pos] = 1.0; continue
            for d in range(1, 7):
                o = one_roll(board, pos, d, rule)
                if pos + d >= L:                       # 初めて60以上になる目：ここから先が足踏み
                    if o[0] == "fin":
                        Efin[i] += 1 / 6
                    elif o[0] == "stall":
                        E[i, i] += 1 / 6
                    else:
                        E[i, 2 * o[1] + o[2]] += 1 / 6
                else:
                    T0[i, 2 * o[1] + o[2]] += 1 / 6
    y0 = np.linalg.solve((np.eye(S) - T0).T, np.eye(S)[0])
    v = y0 @ E; p0 = float(y0 @ Efin)
    pmf = [p0]
    while v.sum() >= 1e-12:
        w = v @ T; pmf.append(w[S]); v = w[:S]
    pmf = np.array(pmf)
    return {"pmf": pmf, "p_zero": p0, "mean": float((np.arange(len(pmf)) * pmf).sum()),
            "entry_pos_dist": {int(p): float((y0 @ E).reshape(L, 2).sum(1)[p] + (y0 * Efin).reshape(L, 2).sum(1)[p])
                               for p in range(L) if (y0 @ E).reshape(L, 2).sum(1)[p] + (y0 * Efin).reshape(L, 2).sum(1)[p] > 0}}


def simulate_end(board, rng, n=100_000, rule="exact", cap=1000):
    """乱数で遊ぶ（simulate と同じ決まり）。初めて60以上になる目が出た番と、上がりの手前（54〜59）で始まった番を数える"""
    L = board["L"]; kind = board["kind"]; dest = board["dest"]
    pos = np.zeros(n, dtype=np.int64); rest = np.zeros(n, dtype=bool)
    turns = np.zeros(n, dtype=np.int64); stalls = np.zeros(n, dtype=np.int64)
    first = np.zeros(n, dtype=np.int64); zone = np.zeros(n, dtype=np.int64)
    done = np.zeros(n, dtype=bool)
    for _ in range(cap):
        act = np.flatnonzero(~done)
        if act.size == 0:
            break
        turns[act] += 1
        zone[act[(pos[act] >= ZONE[0]) & (pos[act] <= ZONE[-1])]] += 1
        isr = rest[act]; rest[act[isr]] = False
        g = act[~isr]
        d = rng.integers(1, 7, size=g.size)
        t = pos[g] + d
        reach = (t >= L) & (first[g] == 0)
        first[g[reach]] = turns[g[reach]]
        fin = (t >= L) if rule == "over" else (t == L)
        if rule == "bounce":
            t = np.where(t > L, 2 * L - t, t)
        over = (t > L) & ~fin
        done[g[fin]] = True
        stalls[g[over]] += 1
        m = ~fin & ~over
        gm, tm = g[m], t[m]
        k = kind[tm]
        mv = (k == 1) | (k == 3)
        pos[gm] = np.where(mv, dest[tm], tm)
        rest[gm[k == 2]] = True
    return {"turns": turns, "stalls": stalls, "first": first, "zone": zone, "cut": int((~done).sum())}


def main():
    t0 = time.time()
    rng = np.random.default_rng(NO)
    rows = []; pmfs = {}; extra_pmfs = {}; sims = {}
    for bkey, blabel, kw in BOARDS:
        b = make_board(**kw)
        for rkey, rlabel in RULES:
            e = exact(b, rkey)
            q = pmf_quantiles(e["pmf"])
            zone_turns = float(sum(e["visits"][2 * p] + e["visits"][2 * p + 1] for p in ZONE))
            sim = simulate_end(b, rng, rule=rkey)
            sims[(bkey, rkey)] = sim
            row = {"board": bkey, "rule": rkey, "board_label": blabel, "rule_label": rlabel,
                   "mean_exact": e["mean"], "q10": q[0], "q50": q[1], "q90": q[2],
                   "stalls_exact": e["stalls"], "zone_turns_exact": zone_turns,
                   "mean_sim": float(sim["turns"].mean()), "q_sim": " ".join(map(str, sample_quantiles(sim["turns"]))),
                   "stalls_sim": float(sim["stalls"].mean()), "zone_turns_sim": float(sim["zone"].mean()),
                   "first_reach_mean_sim": float(sim["first"].mean()), "cut_sim": sim["cut"]}
            if rkey != "over":
                ep = end_phase(b, rkey); extra_pmfs[(bkey, rkey)] = ep["pmf"]
                eq = pmf_quantiles(ep["pmf"], (0.5, 0.9))
                ex_sim = sim["turns"] - sim["first"]
                row.update({"extra_mean_exact": ep["mean"], "extra_p_zero": ep["p_zero"],
                            "extra_q50": eq[0], "extra_q90": eq[1],
                            "extra_p_ge10": float(ep["pmf"][10:].sum()),
                            "extra_mean_sim": float(ex_sim.mean()), "extra_p_zero_sim": float((ex_sim == 0).mean()),
                            "extra_q_sim_50_90": " ".join(map(str, sample_quantiles(ex_sim, (0.5, 0.9)))),
                            "entry_pos_dist": json.dumps(ep["entry_pos_dist"])})
            pmfs[(bkey, rkey)] = e["pmf"]
            rows.append(row)
    df = pd.DataFrame(rows)
    df.to_csv(RES / "by_board_rule.csv", index=False)

    # 手数の分布（基本の盤、表の計算）
    m = max(len(pmfs[("base", r)]) for r, _ in RULES)
    dist = pd.DataFrame({"turns": np.arange(m)})
    for r, _ in RULES:
        p = pmfs[("base", r)]; dist[f"p_{r}"] = np.r_[p, np.zeros(m - len(p))]
    dist = dist[dist.turns <= 80]
    dist.to_csv(RES / "turn_dist_base.csv", index=False)
    pe = extra_pmfs[("base", "exact")]
    pd.DataFrame({"extra_turns": np.arange(min(len(pe), 61)), "p": pe[:61]}).to_csv(RES / "extra_dist_base_exact.csv", index=False)

    pd.DataFrame({"square": range(61), "kind": [["なし", "3マス戻る", "1回休み", "近道"][k] for k in make_board()["kind"]],
                  "to": make_board()["dest"]}).to_csv(DATA / "board_base.csv", index=False)

    d = df.set_index(["board", "rule"])
    be, bo = d.loc[("base", "exact")], d.loc[("base", "over")]
    pe_, po_ = d.loc[("plain", "exact")], d.loc[("plain", "over")]
    sim_be = sims[("base", "exact")]
    stuck = sim_be["turns"] - sim_be["first"]
    main_res = {
        "base_exact": {"mean": be.mean_exact, "q": [int(be.q10), int(be.q50), int(be.q90)], "mean_sim": be.mean_sim, "q_sim": be.q_sim,
                       "cut_sim": int(be.cut_sim)},
        "base_over": {"mean": bo.mean_exact, "q": [int(bo.q10), int(bo.q50), int(bo.q90)], "mean_sim": bo.mean_sim, "q_sim": bo.q_sim},
        "diff_exact_minus_over": be.mean_exact - bo.mean_exact,
        "ratio_exact_over_pct": (be.mean_exact / bo.mean_exact - 1) * 100,
        "share_of_exact_mean_pct": (be.mean_exact - bo.mean_exact) / be.mean_exact * 100,
        "sixty_over_3p5": 60 / 3.5, "exact_minus_60over3p5": be.mean_exact - 60 / 3.5, "over_minus_60over3p5": bo.mean_exact - 60 / 3.5,
        "extra_mean_minus_diff": be.extra_mean_exact - (be.mean_exact - bo.mean_exact),
        "extra_mean_exact": be.extra_mean_exact, "extra_p_zero": be.extra_p_zero,
        "extra_p_nonzero": 1 - be.extra_p_zero, "extra_mean_if_nonzero": be.extra_mean_exact / (1 - be.extra_p_zero),
        "extra_q50_90": [int(be.extra_q50), int(be.extra_q90)], "extra_p_ge10": be.extra_p_ge10,
        "extra_mean_sim": be.extra_mean_sim, "extra_p_zero_sim": be.extra_p_zero_sim, "extra_q_sim_50_90": be.extra_q_sim_50_90,
        "sim_first_reach_mean": be.first_reach_mean_sim,
        "stalls_exact": be.stalls_exact, "stalls_sim": be.stalls_sim,
        "stall_share_of_extra_pct": be.stalls_exact / be.extra_mean_exact * 100,
        "zone_turns_exact": be.zone_turns_exact, "zone_turns_over": bo.zone_turns_exact,
        "zone_share_exact_pct": be.zone_turns_exact / be.mean_exact * 100,
        "zone_share_over_pct": bo.zone_turns_exact / bo.mean_exact * 100,
        "extra_p_ge5": float(pe[5:].sum()), "extra_p_ge5_sim": float((stuck >= 5).mean()),
        "extra_p_ge10_sim": float((stuck >= 10).mean()),
        "plain_diff_exact_minus_over": pe_.mean_exact - po_.mean_exact,
        "plain_extra_mean_exact": pe_.extra_mean_exact, "plain_extra_p_zero": pe_.extra_p_zero,
        "cut_sim_total": int(df.cut_sim.sum()),
        "entry_pos_dist_base_exact": json.loads(be.entry_pos_dist),
    }
    # 図1：手数の分布（基本の盤）
    fig, ax = plt.subplots(figsize=(9.5, 4.3))
    for r, lab, col in [("over", "越えてもよい（平均17.533番）", ORANGE), ("exact", "ちょうど上がる（平均21.903番）", BLUE)]:
        ax.plot(dist.turns, dist[f"p_{r}"] * 100, color=col, lw=2, label=lab)
    ax.set_xlim(0, 70); ax.set_ylim(0, None)
    ax.set_xlabel("上がるまでの手数（番）"); ax.set_ylabel("その手数で上がる割合（%）")
    ax.set_title("基本の盤の手数の分布：上がりの決まりで右へずれ、右に長くなる（表の計算）")
    ax.legend(frameon=False)
    save(fig, "a1646_turn_dist.png", SRC, y=-0.03)

    # 図2：足踏みの番の分布
    fig, ax = plt.subplots(figsize=(9.5, 4.3))
    k = np.arange(0, 41)
    ax.bar(k, pe[:41] * 100, color=[GRAY] + [BLUE] * 40, width=0.8)
    ax.set_xlabel("初めて60以上になる目が出た番のあとに続いた番（足踏みの番）")
    ax.set_ylabel("割合（%）"); ax.set_ylim(0, None)
    ax.set_title("ちょうど上がる決まりで、最後に何番足踏みするか（基本の盤、表の計算）")
    ax.text(1.0, pe[0] * 100, f"0番（その目でちょうど上がる）：{pe[0] * 100:.2f}%", fontsize=9, va="center")
    ax.text(14, pe[3] * 100, f"平均{main_res['extra_mean_exact']:.3f}番、50%点{main_res['extra_q50_90'][0]}番、90%点{main_res['extra_q50_90'][1]}番",
            fontsize=10)
    save(fig, "a1646_extra_dist.png", SRC, y=-0.03)

    # 図3：盤と決まりごとの平均
    fig, ax = plt.subplots(figsize=(9.5, 4.3))
    x = np.arange(2); w = 0.26
    for j, (r, lab) in enumerate(RULES):
        vals = [d.loc[(b, r)].mean_exact for b, _, _ in BOARDS]
        ax.bar(x + (j - 1) * w, vals, w, color=[ORANGE, BLUE, GREEN][[1, 0, 2][j]], label=lab)
        for xi, v in zip(x, vals):
            ax.text(xi + (j - 1) * w, v + 0.3, f"{v:.3f}", ha="center", fontsize=9)
    ax.axhline(60 / 3.5, color=GRAY, lw=0.8, ls="--", label="60÷3.5＝17.143番")
    ax.set_xticks(x, [lab for _, lab, _ in BOARDS]); ax.set_ylim(0, 30)
    ax.set_ylabel("手数の平均（番）"); ax.set_title("上がりの決まりと盤ごとの手数の平均（表の計算）")
    ax.legend(frameon=False, ncol=4, loc="upper center", fontsize=9)
    save(fig, "a1646_rules_boards.png", SRC, y=-0.03)

    with open(RES / "a1646_main.json", "w", encoding="utf-8") as f:
        json.dump(main_res, f, ensure_ascii=False, indent=1)
    print(df.drop(columns=["entry_pos_dist"]).round(4).to_string())
    print(json.dumps(main_res, ensure_ascii=False, indent=1))
    print("sec", round(time.time() - t0, 1))
    return df, dist, pe


if __name__ == "__main__":
    main()
