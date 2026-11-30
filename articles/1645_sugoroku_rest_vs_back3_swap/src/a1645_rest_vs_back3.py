"""1645 「1回休み」と「3マス戻る」は、どちらが手数を多く伸ばし、その順は置く場所で入れかわるか（企画71 すごろく）"""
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

NO = 1645
SRC = "出典：架空のすごろく盤（作成者が置いた盤と決まり。くり返しは乱数 seed 1645）"
SPECIAL = set(BACK0) | set(REST0) | set(SHORT0)
LANDED_TO = {s - 3 for s in BACK0} | set(SHORT0.values())
CAND = [s for s in range(4, 60) if s not in SPECIAL and s not in LANDED_TO]


def boards():
    """比べる盤：基本・全部入れかえ2つ・1か所ずつ入れかえ8つ"""
    out = [("base", "基本の盤", BACK0, REST0)]
    out.append(("all_back_to_rest", "戻る5か所を全部休みに", (), tuple(sorted(BACK0 + REST0))))
    out.append(("all_rest_to_back", "休み3か所を全部戻るに", tuple(sorted(BACK0 + REST0)), ()))
    for s in BACK0:
        out.append((f"back{s}_to_rest", f"戻る{s}を休みに", tuple(x for x in BACK0 if x != s), tuple(sorted(REST0 + (s,)))))
    for s in REST0:
        out.append((f"rest{s}_to_back", f"休み{s}を戻るに", tuple(sorted(BACK0 + (s,))), tuple(x for x in REST0 if x != s)))
    return out


def main():
    t0 = time.time()
    assert len(CAND) == 39
    rng = np.random.default_rng(NO)
    rows = []; ex = {}
    for key, label, bk, rs in boards():
        b = make_board(back=bk, rest=rs)
        e = exact(b); sim = simulate(b, rng); eo = exact(b, "over")
        ex[key] = e
        q = pmf_quantiles(e["pmf"])
        rest_turns = sum(e["landings"][s] for s in rs)       # 休みの番の平均＝休みのマスに止まる回数
        back_lands = sum(e["landings"][s] for s in bk)
        rows.append({"board": key, "label": label, "back": " ".join(map(str, bk)), "rest": " ".join(map(str, rs)),
                     "mean_exact": e["mean"], "q10": q[0], "q50": q[1], "q90": q[2],
                     "sd_exact": float(np.sqrt((np.arange(len(e["pmf"])) ** 2 * e["pmf"]).sum() - e["mean"] ** 2)),
                     "mean_sim": float(sim["turns"].mean()), "q_sim": " ".join(map(str, sample_quantiles(sim["turns"]))),
                     "cut_sim": sim["cut"], "rest_turns_mean": rest_turns, "back_landings_mean": back_lands,
                     "mean_over_rule": eo["mean"]})
    df = pd.DataFrame(rows)
    base_mean = df.mean_exact[0]; base_over = df.mean_over_rule[0]
    df["delta_exact"] = df.mean_exact - base_mean
    df["delta_sim"] = df.mean_sim - df.mean_sim[0]
    df["delta_over_rule"] = df.mean_over_rule - base_over
    df.to_csv(RES / "swap_boards.csv", index=False)

    # 8か所それぞれ：その場所を空けた盤（ほかは基本のまま）に、戻る・休みのどちらかを置いて比べる
    per = []
    for s in sorted(BACK0 + REST0):
        bk0 = tuple(sorted(set(BACK0) - {s})); rs0 = tuple(sorted(set(REST0) - {s}))
        e0 = exact(make_board(back=bk0, rest=rs0))
        eb_ = exact(make_board(back=tuple(sorted(bk0 + (s,))), rest=rs0))
        er_ = exact(make_board(back=bk0, rest=tuple(sorted(rs0 + (s,)))))
        cost_back = e0["h"][2 * (s - 3)] - e0["h"][2 * s]
        per.append({"square": s, "now": "戻る" if s in BACK0 else "休み", "mean_blank": e0["mean"],
                    "mean_as_back": eb_["mean"], "mean_as_rest": er_["mean"],
                    "delta_back": eb_["mean"] - e0["mean"], "delta_rest": er_["mean"] - e0["mean"],
                    "back_minus_rest": eb_["mean"] - er_["mean"],
                    "stop_share_blank": stop_share(make_board(back=bk0, rest=rs0), s),
                    "landings_blank": e0["landings"][s], "landings_as_back": eb_["landings"][s],
                    "cost_back_per_landing": cost_back, "cost_rest_per_landing": 1.0,
                    "identity_back_err": abs(eb_["landings"][s] * cost_back - (eb_["mean"] - e0["mean"])),
                    "identity_rest_err": abs(e0["landings"][s] - (er_["mean"] - e0["mean"]))})
    per = pd.DataFrame(per)
    per.to_csv(RES / "by_special_square.csv", index=False)

    # 空いている39か所に1つ足すとき：休みと戻るの伸び（表の計算）。確かめに越えてもよい決まり・無地の盤
    sweep = []
    for rule, bkey in [("exact", "base"), ("over", "base"), ("exact", "plain")]:
        kw = dict() if bkey == "base" else dict(back=(), rest=(), short={})
        b0 = make_board(**kw); e0 = exact(b0, rule)
        bb0 = dict(back=BACK0, rest=REST0, short=SHORT0); bb0.update(kw)
        for s in CAND:
            eb_ = exact(make_board(back=tuple(sorted(tuple(bb0["back"]) + (s,))), rest=bb0["rest"], short=bb0["short"]), rule)
            er_ = exact(make_board(back=bb0["back"], rest=tuple(sorted(tuple(bb0["rest"]) + (s,))), short=bb0["short"]), rule)
            sweep.append({"rule": rule, "board": bkey, "square": s,
                          "delta_back": eb_["mean"] - e0["mean"], "delta_rest": er_["mean"] - e0["mean"],
                          "landings_rest": er_["landings"][s]})
    sw = pd.DataFrame(sweep)
    sw["rest_minus_back"] = sw.delta_rest - sw.delta_back
    sw.to_csv(RES / "add_one_sweep.csv", index=False)

    def summ(g):
        return {"n": int(len(g)), "n_rest_larger": int((g.rest_minus_back > 0).sum()),
                "squares_back_larger": g.square[g.rest_minus_back < 0].tolist(),
                "delta_rest_min": float(g.delta_rest.min()), "delta_rest_max": float(g.delta_rest.max()),
                "delta_back_min": float(g.delta_back.min()), "delta_back_max": float(g.delta_back.max()),
                "delta_rest_mean": float(g.delta_rest.mean()), "delta_back_mean": float(g.delta_back.mean()),
                "rest_identity_maxabs": float((g.delta_rest - g.landings_rest).abs().max())}
    swsum = {f"{r}_{b}": summ(g) for (r, b), g in sw.groupby(["rule", "board"], sort=False)}

    pd.DataFrame({"square": range(61), "kind": [["なし", "3マス戻る", "1回休み", "近道"][k] for k in make_board()["kind"]],
                  "to": make_board()["dest"]}).to_csv(DATA / "board_base.csv", index=False)

    d = df.set_index("board")
    main_res = {
        "base": {"mean_exact": base_mean, "quantiles_exact_10_50_90": [int(d.q10["base"]), int(d.q50["base"]), int(d.q90["base"])],
                 "mean_sim": float(d.mean_sim["base"]), "q_sim": d.q_sim["base"], "mean_over_rule": base_over},
        "all_back_to_rest": {"mean_exact": float(d.mean_exact["all_back_to_rest"]), "delta": float(d.delta_exact["all_back_to_rest"]),
                              "delta_over_rule": float(d.delta_over_rule["all_back_to_rest"])},
        "all_rest_to_back": {"mean_exact": float(d.mean_exact["all_rest_to_back"]), "delta": float(d.delta_exact["all_rest_to_back"]),
                              "delta_over_rule": float(d.delta_over_rule["all_rest_to_back"])},
        "sim_minus_exact_maxabs": float((df.mean_sim - df.mean_exact).abs().max()),
        "cut_sim_total": int(df.cut_sim.sum()),
        "per_square": {int(r.square): {"delta_back": r.delta_back, "delta_rest": r.delta_rest,
                                       "back_minus_rest": r.back_minus_rest, "cost_back_per_landing": r.cost_back_per_landing,
                                       "stop_share_blank": r.stop_share_blank, "landings_as_back": r.landings_as_back}
                       for r in per.itertuples()},
        "per_square_identity_maxabs": float(max(per.identity_back_err.max(), per.identity_rest_err.max())),
        "se_of_sim_difference_base": float(d.sd_exact["base"] * np.sqrt(2 / 100_000)),
        "n_special_back_larger": int((per.back_minus_rest > 0).sum()),
        "special_back_larger": per.square[per.back_minus_rest > 0].tolist(),
        "sweep": swsum,
    }
    # 図1：盤ごとの伸び
    fig, ax = plt.subplots(figsize=(9, 4.8))
    g = df.iloc[1:].iloc[::-1]
    ax.barh(g.label, g.delta_exact, color=[ORANGE if "休みに" in l else BLUE for l in g.label])
    ax.axvline(0, color=INK, lw=0.8)
    for y, v in enumerate(g.delta_exact):
        ax.text(v + (0.005 if v >= 0 else -0.005), y, f"{v:+.3f}", va="center", ha="left" if v >= 0 else "right", fontsize=9)
    ax.set_xlim(-0.22, 0.29)
    ax.set_xlabel("基本の盤（21.903番）からの手数の平均の差（番、表の計算）")
    ax.set_title("戻るマスと休みのマスを入れかえた盤の手数の平均")
    save(fig, "a1645_swap_boards.png", SRC, y=-0.03)

    # 図2：8か所それぞれ
    fig, ax = plt.subplots(figsize=(9, 4.3))
    x = np.arange(len(per)); w = 0.38
    ax.bar(x - w / 2, per.delta_back, w, color=BLUE, label="3マス戻るを置く")
    ax.bar(x + w / 2, per.delta_rest, w, color=ORANGE, label="1回休みを置く")
    ax.set_xticks(x, [f"{int(a)}\n（今は{b}）" for a, b in zip(per.square, per.now)], fontsize=9)
    ax.set_ylabel("そのマスを空けた盤からの伸び（番）")
    ax.set_title("同じ場所に置いたときの伸び：戻る と 休み")
    ax.legend(frameon=False); ax.set_ylim(0, None)
    save(fig, "a1645_per_square.png", SRC, y=-0.03)

    # 図3：空いている39か所に1つ足すとき（休みの伸び−戻るの伸び）
    fig, ax = plt.subplots(figsize=(10, 4.2))
    for (r, b), col, mk, lab in [(("exact", "base"), BLUE, "o", "基本の盤（ちょうど上がる）"),
                                  (("over", "base"), ORANGE, "s", "基本の盤（越えてもよい）"),
                                  (("exact", "plain"), GREEN, "^", "無地の盤（ちょうど上がる）")]:
        gg = sw[(sw.rule == r) & (sw.board == b)]
        ax.plot(gg.square, gg.rest_minus_back, marker=mk, ms=3.5, color=col, label=lab)
    ax.axhline(0, color=INK, lw=0.8)
    ax.set_xlabel("1つ足すマス（0より上＝休みのほうが伸びる、下＝戻るのほうが伸びる）")
    ax.set_ylabel("休みの伸び−戻るの伸び（番）")
    ax.set_title("空いている39か所に足すとき、どちらが伸ばすか（表の計算）")
    ax.legend(frameon=False, fontsize=9); ax.set_xlim(2, 61)
    save(fig, "a1645_add_one_sweep.png", SRC, y=-0.04)

    with open(RES / "a1645_main.json", "w", encoding="utf-8") as f:
        json.dump(main_res, f, ensure_ascii=False, indent=1)
    print(df[["board", "mean_exact", "delta_exact", "delta_sim", "q10", "q50", "q90", "sd_exact", "rest_turns_mean", "back_landings_mean", "delta_over_rule"]].round(4).to_string())
    print(per.round(4).to_string())
    print(json.dumps(swsum, ensure_ascii=False, indent=1))
    print("sec", round(time.time() - t0, 1))
    return df, per, sw


if __name__ == "__main__":
    main()
