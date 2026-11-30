"""1644 「3マス戻る」を1つ足すと、手数の平均はどれだけ伸び、足す場所でどれだけ違うか（企画71 すごろく）"""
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
    if t > L:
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

NO = 1644
SRC = "出典：架空のすごろく盤（作成者が置いた盤と決まり。くり返しは乱数 seed 1644）"
SPECIAL = set(BACK0) | set(REST0) | set(SHORT0)
LANDED_TO = {s - 3 for s in BACK0} | set(SHORT0.values())
CAND = [s for s in range(4, 60) if s not in SPECIAL and s not in LANDED_TO]


def main():
    t0 = time.time()
    assert len(CAND) == 39
    rng = np.random.default_rng(NO)
    base = make_board()
    eb = exact(base); sb = simulate(base, rng)
    pd.DataFrame({"square": range(61), "kind": [["なし", "3マス戻る", "1回休み", "近道"][k] for k in base["kind"]],
                  "to": base["dest"]}).to_csv(DATA / "board_base.csv", index=False)
    h = eb["h"]
    rows = []
    for s in CAND:
        b = make_board(back=tuple(sorted(BACK0 + (s,))))
        e = exact(b); sim = simulate(b, rng)
        q = pmf_quantiles(e["pmf"])
        p_stop = stop_share(base, s)
        cost = h[2 * (s - 3)] - h[2 * s]
        rows.append({"square": s, "back_to": s - 3,
                     "mean_exact": e["mean"], "delta_exact": e["mean"] - eb["mean"],
                     "q10": q[0], "q50": q[1], "q90": q[2],
                     "mean_sim": sim["turns"].mean(), "delta_sim": sim["turns"].mean() - sb["turns"].mean(),
                     "cut_sim": sim["cut"],
                     "stop_share_base": p_stop, "stop_share_base_sim": sb["visited"][:, s].mean(),
                     "landings_base": eb["landings"][s],
                     "cost_per_landing_base": cost, "pred_first": eb["landings"][s] * cost,
                     "landings_new_back": e["landings"][s]})
    df = pd.DataFrame(rows)
    # 頑健性：越えてもよい決まり・無地の盤に足す（表の計算だけ）
    rob = {}
    for key, bk, rule in [("over_rule", dict(), "over"), ("plain_board", dict(back=(), rest=(), short={}), "exact")]:
        b0 = make_board(**bk); e0 = exact(b0, rule)
        ds, ps, preds = [], [], []
        for s in CAND:
            bb = dict(back=BACK0, rest=REST0, short=SHORT0); bb.update(bk)
            b = make_board(back=tuple(sorted(tuple(bb["back"]) + (s,))), rest=bb["rest"], short=bb["short"])
            e = exact(b, rule)
            ds.append(e["mean"] - e0["mean"]); ps.append(stop_share(b0, s, rule))
            preds.append(e0["landings"][s] * (e0["h"][2 * (s - 3)] - e0["h"][2 * s]))
        df[f"delta_{key}"] = ds; df[f"stop_share_{key}"] = ps; df[f"pred_first_{key}"] = preds
        mids = [x for c, x in zip(CAND, ds) if 14 <= c <= 50]
        rob[key] = {"base_mean": e0["mean"], "delta_min_14_50": float(min(mids)), "delta_max_14_50": float(max(mids)), "squares_below_0p05": [c for c, x in zip(CAND, ds) if x < 0.05], "delta_min": float(min(ds)), "delta_max": float(max(ds)),
                    "square_min": CAND[int(np.argmin(ds))], "square_max": CAND[int(np.argmax(ds))],
                    "delta_mean_over_39": float(np.mean(ds)), "n_negative": int(sum(d < 0 for d in ds)),
                    "corr_delta_stop_share": float(np.corrcoef(ds, ps)[0, 1]),
                    "corr_delta_pred_first": float(np.corrcoef(ds, preds)[0, 1]),
                    "stop_share_min": float(min(ps)), "stop_share_max": float(max(ps))}
    df.to_csv(RES / "by_square.csv", index=False)

    d = df["delta_exact"].to_numpy()
    mid = df[(df.square >= 14) & (df.square <= 50)]
    main_res = {
        "base": {"mean_exact": eb["mean"], "quantiles_exact_10_50_90": pmf_quantiles(eb["pmf"]),
                 "mean_sim": float(sb["turns"].mean()), "quantiles_sim_10_50_90": sample_quantiles(sb["turns"]),
                 "cut_sim": sb["cut"], "table_turns": len(eb["pmf"]) - 1, "table_left": eb["rest_left"]},
        "n_candidates": len(CAND), "candidates": CAND,
        "delta_min": float(d.min()), "square_min": int(df.square[d.argmin()]),
        "delta_max": float(d.max()), "square_max": int(df.square[d.argmax()]),
        "delta_mean_over_39": float(d.mean()), "delta_median_over_39_sorted": float(np.sort(d)[19]),
        "n_negative": int((d < 0).sum()), "negative_squares": df.square[d < 0].tolist(),
        "n_below_0p05": int((d < 0.05).sum()), "squares_below_0p05": df.square[d < 0.05].tolist(),
        "naive_share_times_steps": (1 / 3.5) * (3 / 3.5),
        "delta_sim_minus_exact_maxabs": float(np.abs(df.delta_sim - df.delta_exact).max()),
        "stop_share_min": float(df.stop_share_base.min()), "stop_share_max": float(df.stop_share_base.max()),
        "stop_share_sim_minus_exact_maxabs": float(np.abs(df.stop_share_base_sim - df.stop_share_base).max()),
        "corr_delta_stop_share": float(np.corrcoef(d, df.stop_share_base)[0, 1]),
        "corr_delta_pred_first": float(np.corrcoef(d, df.pred_first)[0, 1]),
        "pred_first_minus_exact_maxabs": float(np.abs(df.pred_first - d).max()),
        "identity_new_landings_times_cost_maxabs": float(np.abs(df.landings_new_back * df.cost_per_landing_base - d).max()),
        "corr_delta_cost_per_landing": float(np.corrcoef(d, df.cost_per_landing_base)[0, 1]),
        "landings_new_over_base_min": float((df.landings_new_back / df.landings_base).min()),
        "landings_new_over_base_max": float((df.landings_new_back / df.landings_base).max()),
        "q90_changed_squares": df.square[df.q90 != pmf_quantiles(eb["pmf"])[2]].tolist(),
        "q50_changed_squares": df.square[df.q50 != pmf_quantiles(eb["pmf"])[1]].tolist(),
        "corr_delta_stop_share_14_50": float(np.corrcoef(mid.delta_exact, mid.stop_share_base)[0, 1]),
        "cost_per_landing_min": float(df.cost_per_landing_base.min()),
        "cost_per_landing_max": float(df.cost_per_landing_base.max()),
        "plain_3_over_3p5": 3 / 3.5, "plain_stop_share_1_over_3p5": 1 / 3.5,
        "robust": rob, "run_sec": None,
    }

    # 図1：足す場所ごとの伸び
    fig, ax = plt.subplots(figsize=(10, 4.2))
    col = [ORANGE if v < 0 else BLUE for v in d]
    ax.bar(df.square, d, color=col, width=0.8)
    ax.axhline(0, color=INK, lw=0.8)
    for s in BACK0:
        ax.axvline(s, color=GRAY, lw=0.6, ls=":")
    for s in SHORT0:
        ax.axvline(s, color=GREEN, lw=0.8, ls="--")
    ax.set_xlabel("「3マス戻る」を足すマス（灰の点線＝今の戻るマス、緑の破線＝近道の入口）")
    ax.set_ylabel("手数の平均の伸び（番）")
    ax.set_title("「3マス戻る」を1つ足したときの手数の平均の伸び（表の計算、39か所）")
    ax.set_xlim(2, 61)
    save(fig, "a1644_delta_by_square.png", SRC, y=-0.04)

    # 図2：止まる割合と伸び
    fig, axs = plt.subplots(1, 2, figsize=(10.5, 4.3))
    ax = axs[0]
    ax.scatter(df.stop_share_base * 100, d, color=BLUE, s=22)
    for _, r in df[(df.delta_exact < 0) | (df.square >= 56)].iterrows():
        ax.annotate(str(int(r.square)), (r.stop_share_base * 100, r.delta_exact), fontsize=8, xytext=(3, 2), textcoords="offset points")
    ax.axhline(0, color=INK, lw=0.6)
    ax.set_xlabel("基本の盤でそのマスに止まる割合（%）"); ax.set_ylabel("手数の平均の伸び（番）")
    ax.set_title("止まる割合とはほとんど関係がない")
    ax = axs[1]
    ax.scatter(df.cost_per_landing_base, d, color=BLUE, s=22)
    ax.annotate("58・59", (0, 0), fontsize=8, xytext=(3, 6), textcoords="offset points")
    lab_off = {32: (-13, -4), 9: (3, -10)}  # ラベルの重なりを避ける（レビューで足した）
    for _, r in df[((df.cost_per_landing_base < 0.5) | (df.cost_per_landing_base > 1.2)) & (df.square < 58)].iterrows():
        ax.annotate(str(int(r.square)), (r.cost_per_landing_base, r.delta_exact), fontsize=8, xytext=lab_off.get(int(r.square), (3, 2)), textcoords="offset points")
    ax.axhline(0, color=INK, lw=0.6)
    ax.set_xlabel("1回止まったときの損（戻った先からの残りの番の平均の増え）"); ax.set_ylabel("手数の平均の伸び（番）")
    ax.set_title("1回止まったときの損でほぼ並ぶ")
    fig.tight_layout()
    save(fig, "a1644_stop_share_vs_delta.png", SRC, y=-0.03)

    # 図3：決まりを変えたとき
    fig, ax = plt.subplots(figsize=(10, 4.2))
    ax.plot(df.square, d, marker="o", ms=3.5, color=BLUE, label="基本の盤（ちょうど上がる）")
    ax.plot(df.square, df.delta_over_rule, marker="s", ms=3.5, color=ORANGE, label="基本の盤（越えてもよい）")
    ax.plot(df.square, df.delta_plain_board, marker="^", ms=3.5, color=GREEN, label="無地の盤（ちょうど上がる）")
    ax.axhline(0, color=INK, lw=0.8)
    ax.set_xlabel("「3マス戻る」を足すマス"); ax.set_ylabel("手数の平均の伸び（番）")
    ax.set_title("盤と上がりの決まりを変えたときの伸び（表の計算）")
    ax.legend(frameon=False, fontsize=9); ax.set_xlim(2, 61)
    save(fig, "a1644_robust_rules.png", SRC, y=-0.04)

    main_res.pop("run_sec")
    with open(RES / "a1644_main.json", "w", encoding="utf-8") as f:
        json.dump(main_res, f, ensure_ascii=False, indent=1)
    print(json.dumps(main_res, ensure_ascii=False, indent=1)[:4000]); print("sec", round(time.time() - t0, 1))


if __name__ == "__main__":
    main()
