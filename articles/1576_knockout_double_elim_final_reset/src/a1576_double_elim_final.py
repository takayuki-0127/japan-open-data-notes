"""A1576 2回負けたら終わりの方式で、決勝を1試合で決めるか、負けなしで来たチームに1敗の余裕を残すかで、
負けなしの側と1敗の側から来たチームの優勝の割合はどれだけ違い、決勝が2試合目までいく大会はどれだけ出るのか

共通の場（企画65）：架空の大人の大会の16チーム。本当の強さは平均0・標準偏差0.6の正規分布から大会ごとに引く。
1試合は強さの差 d から、強い方が 1/(1+exp(-d)) の確率で勝つ。引き分けなし。前の試合と関係なし。
2回負けたら終わりの方式：16の枠にくじでチームを置き、負けなしの側（勝者の山）と1敗の側（敗者の山）に分かれて進む。
それぞれの勝者が決勝で当たる。
決勝の決まり：A 1試合で決める／B 負けなしの側のチームが1試合目に負けたら2試合目をする（1敗の側のチームは2連勝が要る）。
A と B は決勝の前までの試合の結果を同じにして比べる。
"""
import time
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from common import save, FIG, RES, DATA, BLUE, ORANGE, GRAY, INK, LIGHT, GREEN

SEED = 1576
N_TEAM = 16
SD = 0.6
N_TOURN = 20000
SRC = "出典：架空の大人の大会16チーム（作成者が置いた強さ・勝つ確率からの乱数、seed 1576）"


def pwin(sa, sb):
    return 1.0 / (1.0 + np.exp(-(sa - sb)))


def game(rng, S, a, b, log=None, tag=""):
    sa = np.take_along_axis(S, a, 1)
    sb = np.take_along_axis(S, b, 1)
    aw = rng.random(sa.shape) < pwin(sa, sb)
    w = np.where(aw, a, b)
    l = np.where(aw, b, a)
    if log is not None:
        for j in range(a.shape[1]):
            log.append((tag, int(a[0, j]), int(b[0, j]), int(w[0, j])))
    return w, l


def pair(x):
    return x[:, 0::2], x[:, 1::2]


def drop_in(rng, lb, drop, mode):
    """敗者の山の勝ち残り lb に、勝者の山から落ちてきた drop を当てる。
    reversed：落ちてきた順を逆にして当てる（すぐの再戦を減らす置き方）、random：くじ"""
    if mode == "reversed":
        d = drop[:, ::-1]
    else:
        d = np.take_along_axis(drop, np.argsort(rng.random(drop.shape), axis=1), 1)
    return lb, d


def tournament(rng, S, mode="reversed", log=None):
    n = S.shape[0]
    slots = np.argsort(rng.random((n, N_TEAM)), axis=1)
    games = np.zeros((n, N_TEAM), dtype=np.int16)   # チームごとの試合の数（決勝の前まで）
    rows = np.arange(n)[:, None]

    def cnt(a, b):
        np.add.at(games, (np.broadcast_to(rows, a.shape), a), 1)
        np.add.at(games, (np.broadcast_to(rows, b.shape), b), 1)

    # 勝者の山
    a, b = pair(slots); cnt(a, b); w1, l1 = game(rng, S, a, b, log, "勝者の山1回戦")
    a, b = pair(w1); cnt(a, b); w2, l2 = game(rng, S, a, b, log, "勝者の山2回戦")
    a, b = pair(w2); cnt(a, b); w3, l3 = game(rng, S, a, b, log, "勝者の山準決勝")
    a, b = pair(w3); cnt(a, b); wch, l4 = game(rng, S, a, b, log, "勝者の山決勝")
    # 敗者の山
    a, b = pair(l1); cnt(a, b); x1, _ = game(rng, S, a, b, log, "敗者の山1回戦")
    a, b = drop_in(rng, x1, l2, mode); cnt(a, b); x2, _ = game(rng, S, a, b, log, "敗者の山2回戦")
    a, b = pair(x2); cnt(a, b); x3, _ = game(rng, S, a, b, log, "敗者の山3回戦")
    a, b = drop_in(rng, x3, l3, mode); cnt(a, b); x4, _ = game(rng, S, a, b, log, "敗者の山4回戦")
    a, b = pair(x4); cnt(a, b); x5, _ = game(rng, S, a, b, log, "敗者の山5回戦")
    a, b = x5, l4; cnt(a, b); lch, _ = game(rng, S, a, b, log, "敗者の山決勝")
    W = wch[:, 0]; L = lch[:, 0]
    # 決勝
    sW = S[np.arange(n), W]; sL = S[np.arange(n), L]
    pL = pwin(sL, sW)                      # 1敗の側のチームが1試合で勝つ確率
    u1 = rng.random(n); u2 = rng.random(n)
    g1_L = u1 < pL                         # 1試合目を1敗の側が勝つ
    g2_L = u2 < pL                         # 2試合目（B のときだけ使う）
    champA = np.where(g1_L, L, W)
    champB = np.where(g1_L & g2_L, L, W)
    if log is not None:
        log.append(("決勝1試合目", int(W[0]), int(L[0]), int(champA[0])))
        if g1_L[0]:
            log.append(("決勝2試合目（Bのとき）", int(W[0]), int(L[0]), int(champB[0])))
    return dict(W=W, L=L, pL=pL, g1_L=g1_L, champA=champA, champB=champB, games=games, sW=sW, sL=sL)


def summarize(S, r):
    n = S.shape[0]
    top = np.argmax(S, axis=1)
    rank_of = np.argsort(np.argsort(-S, axis=1), axis=1)
    idx = np.arange(n)
    W, L, pL, g1 = r["W"], r["L"], r["pL"], r["g1_L"]
    d = {}
    d["L_champ_A"] = round(100 * float((r["champA"] == L).mean()), 2)
    d["L_champ_B"] = round(100 * float((r["champB"] == L).mean()), 2)
    d["W_champ_A"] = round(100 - d["L_champ_A"], 2)
    d["W_champ_B"] = round(100 - d["L_champ_B"], 2)
    d["second_game_B"] = round(100 * float(g1.mean()), 2)
    d["pL_mean"] = round(100 * float(pL.mean()), 2)                 # 式どおりの A の値
    d["pL_sq_mean"] = round(100 * float((pL ** 2).mean()), 2)       # 式どおりの B の値
    d["W_stronger_share"] = round(100 * float((r["sW"] > r["sL"]).mean()), 2)
    d["strength_gap_W_minus_L"] = round(float((r["sW"] - r["sL"]).mean()), 4)
    d["top_is_W"] = round(100 * float((W == top).mean()), 2)
    d["top_is_L"] = round(100 * float((L == top).mean()), 2)
    d["top_champ_A"] = round(100 * float((r["champA"] == top).mean()), 2)
    d["top_champ_B"] = round(100 * float((r["champB"] == top).mean()), 2)
    sA = S[idx, r["champA"]]; sB = S[idx, r["champB"]]
    stronger = np.where(r["sW"] > r["sL"], W, L)
    d["stronger_finalist_wins_A"] = round(100 * float((r["champA"] == stronger).mean()), 2)
    d["stronger_finalist_wins_B"] = round(100 * float((r["champB"] == stronger).mean()), 2)
    d["champ_rank_mean_A"] = round(float(rank_of[idx, r["champA"]].mean() + 1), 3)
    d["champ_rank_mean_B"] = round(float(rank_of[idx, r["champB"]].mean() + 1), 3)
    # A で、負けなしで来たチームが1敗だけで大会を終える（決勝で1回負けて終わり）割合
    d["A_W_out_with_one_loss"] = d["L_champ_A"]
    # 1敗の側から来たチームが優勝したとき、その日の試合の数（決勝の前まで）
    gL = r["games"][idx, L]
    gW = r["games"][idx, W]
    d["games_before_final_W_mean"] = round(float(gW.mean()), 3)
    d["games_before_final_L_mean"] = round(float(gL.mean()), 3)
    d["top_champ_B_minus_A"] = round(d["top_champ_B"] - d["top_champ_A"], 2)
    d["total_games_A"] = 30
    d["total_games_B_mean"] = round(30 + float(g1.mean()), 4)
    return d


def main():
    t0 = time.time()
    rng = np.random.default_rng(SEED)
    S = rng.normal(0, SD, (N_TOURN, N_TEAM))
    log = []
    r = tournament(rng, S[:1], "reversed", log)        # 最初の大会の記録（データ用）
    r = tournament(rng, S, "reversed")
    base = summarize(S, r)
    out = {"setting": {"teams": N_TEAM, "sd": SD, "tournaments": N_TOURN, "drop_in": "reversed"}, "base": base}

    # 本当の順位ごとの優勝の割合
    rank_of = np.argsort(np.argsort(-S, axis=1), axis=1)
    idx = np.arange(N_TOURN)
    rows = []
    for k in range(N_TEAM):
        rows.append({"true_rank": k + 1,
                     "champ_A": round(100 * float((rank_of[idx, r["champA"]] == k).mean()), 2),
                     "champ_B": round(100 * float((rank_of[idx, r["champB"]] == k).mean()), 2),
                     "reach_final_W_side": round(100 * float((rank_of[idx, r["W"]] == k).mean()), 2),
                     "reach_final_L_side": round(100 * float((rank_of[idx, r["L"]] == k).mean()), 2)})
    by_rank = pd.DataFrame(rows)
    by_rank.to_csv(RES / "by_true_rank.csv", index=False)

    # 決勝の2チームの強さの差ごと
    gap = r["sW"] - r["sL"]
    bins = [-9, -0.5, 0, 0.5, 1.0, 9]
    labs = ["−0.5未満", "−0.5〜0", "0〜0.5", "0.5〜1.0", "1.0以上"]
    cat = pd.cut(gap, bins, labels=labs, right=False)
    gb = []
    for lab in labs:
        m = np.asarray(cat == lab)
        gb.append({"gap_W_minus_L": lab, "share": round(100 * float(m.mean()), 2),
                   "L_champ_A": round(100 * float((r["champA"][m] == r["L"][m]).mean()), 2),
                   "L_champ_B": round(100 * float((r["champB"][m] == r["L"][m]).mean()), 2)})
    gb = pd.DataFrame(gb)
    gb.to_csv(RES / "by_final_gap.csv", index=False)

    pd.DataFrame([{"rule": "A_one_game", "W_champ": base["W_champ_A"], "L_champ": base["L_champ_A"],
                   "top_champ": base["top_champ_A"], "stronger_finalist_wins": base["stronger_finalist_wins_A"],
                   "second_game": 0.0},
                  {"rule": "B_W_keeps_one_loss", "W_champ": base["W_champ_B"], "L_champ": base["L_champ_B"],
                   "top_champ": base["top_champ_B"], "stronger_finalist_wins": base["stronger_finalist_wins_B"],
                   "second_game": base["second_game_B"]}]).to_csv(RES / "by_rule.csv", index=False)

    # データ：最初の大会
    s0 = S[0]
    rk0 = np.argsort(np.argsort(-s0)) + 1
    pd.DataFrame([{"game": g, "team_a": a, "team_b": b, "winner": w,
                   "strength_a": round(float(s0[a]), 4), "strength_b": round(float(s0[b]), 4),
                   "true_rank_a": int(rk0[a]), "true_rank_b": int(rk0[b])} for g, a, b, w in log]
                 ).to_csv(DATA / "first_tournament_games.csv", index=False)

    # 確かめ：強さの散らばり5通り × 落ちてきたチームの当て方2通り（各5,000大会）
    grid = []
    for sd in [0.2, 0.4, 0.6, 0.8, 1.0]:
        for mode in ["reversed", "random"]:
            Sg = rng.normal(0, sd, (5000, N_TEAM))
            rg = tournament(rng, Sg, mode)
            d = summarize(Sg, rg)
            grid.append({"sd_strength": sd, "drop_in": mode, "W_champ_A": d["W_champ_A"], "W_champ_B": d["W_champ_B"],
                         "L_champ_A": d["L_champ_A"], "L_champ_B": d["L_champ_B"], "second_game_B": d["second_game_B"],
                         "top_champ_A": d["top_champ_A"], "top_champ_B": d["top_champ_B"],
                         "top_is_W": d["top_is_W"], "W_stronger_share": d["W_stronger_share"]})
    grid = pd.DataFrame(grid)
    grid["W_minus_L_A"] = (grid.W_champ_A - grid.L_champ_A).round(2)
    grid["W_minus_L_B"] = (grid.W_champ_B - grid.L_champ_B).round(2)
    grid["top_champ_B_minus_A"] = (grid.top_champ_B - grid.top_champ_A).round(2)
    grid.to_csv(RES / "grid.csv", index=False)
    out["grid"] = {"L_champ_A_min": float(grid.L_champ_A.min()), "L_champ_A_max": float(grid.L_champ_A.max()),
                   "L_champ_B_min": float(grid.L_champ_B.min()), "L_champ_B_max": float(grid.L_champ_B.max()),
                   "second_game_min": float(grid.second_game_B.min()), "second_game_max": float(grid.second_game_B.max()),
                   "top_champ_B_minus_A_min": float(grid.top_champ_B_minus_A.min()),
                   "top_champ_B_minus_A_max": float(grid.top_champ_B_minus_A.max())}

    # ---- 図 ----
    # 図1：決勝の決まりごとの、どちらの側から来たチームが優勝したか
    fig, ax = plt.subplots(figsize=(7.2, 4.2))
    x = np.arange(2)
    vW = [base["W_champ_A"], base["W_champ_B"]]
    vL = [base["L_champ_A"], base["L_champ_B"]]
    ax.bar(x - 0.19, vW, 0.38, color=BLUE, label="負けなしの側から来たチーム")
    ax.bar(x + 0.19, vL, 0.38, color=ORANGE, label="1敗の側から来たチーム")
    for xi, a, b in zip(x, vW, vL):
        ax.text(xi - 0.19, a + 1, f"{a:.2f}%", ha="center", fontsize=9)
        ax.text(xi + 0.19, b + 1, f"{b:.2f}%", ha="center", fontsize=9)
    ax.set_xticks(x, ["①決勝は1試合", "②負けなしの側に1敗の余裕\n（2試合目まで）"])
    ax.set_ylim(0, 100)
    ax.set_ylabel("優勝した割合（%）")
    ax.set_title("決勝の決まりごとの、優勝したチームが来た側")
    ax.legend(frameon=False)
    save(fig, "a1576_champ_side.png", SRC + "。2万大会、決勝の前までの結果は①と②で同じ")

    # 図2：決勝の2チームの強さの差ごとの、1敗の側の優勝の割合
    fig, ax = plt.subplots(figsize=(7.4, 4.2))
    x = np.arange(len(gb))
    ax.bar(x - 0.19, gb.L_champ_A, 0.38, color=ORANGE, label="①決勝は1試合")
    ax.bar(x + 0.19, gb.L_champ_B, 0.38, color=GRAY, label="②負けなしの側に1敗の余裕")
    for xi, a, b in zip(x, gb.L_champ_A, gb.L_champ_B):
        ax.text(xi - 0.19, a + 1, f"{a:.2f}", ha="center", fontsize=8)
        ax.text(xi + 0.19, b + 1, f"{b:.2f}", ha="center", fontsize=8)
    ax.set_xticks(x, [f"{l}\n（{s:.2f}%）" for l, s in zip(gb.gap_W_minus_L, gb.share)], fontsize=9)
    ax.set_ylim(0, 100)
    ax.set_xlabel("決勝の2チームの本当の強さの差（負けなしの側−1敗の側）。括弧は大会の割合")
    ax.set_ylabel("1敗の側から来たチームの優勝（%）")
    ax.set_title("決勝の2チームの強さの差ごとの、1敗の側から来たチームの優勝")
    ax.legend(frameon=False)
    save(fig, "a1576_by_gap.png", SRC, y=-0.04)

    # 図3：確かめ（落ちてきたチームを逆の順に当てる5通り）
    gr = grid[grid.drop_in == "reversed"]
    fig, ax = plt.subplots(figsize=(7.4, 4.2))
    x = np.arange(len(gr))
    ax.bar(x - 0.19, gr.L_champ_A, 0.38, color=ORANGE, label="①1敗の側の優勝（＝②で2試合目までいく大会）")
    ax.bar(x + 0.19, gr.L_champ_B, 0.38, color=GRAY, label="②1敗の側の優勝")
    for xi, a, b in zip(x, gr.L_champ_A, gr.L_champ_B):
        ax.text(xi - 0.19, a + 0.8, f"{a:.2f}", ha="center", fontsize=8)
        ax.text(xi + 0.19, b + 0.8, f"{b:.2f}", ha="center", fontsize=8)
    ax.set_xticks(x, [f"散らばり{v}" for v in gr.sd_strength])
    ax.set_ylim(0, 60)
    ax.set_ylabel("割合（%）")
    ax.set_title("強さの散らばりごとの、1敗の側から来たチームの優勝")
    ax.legend(frameon=False, fontsize=9)
    save(fig, "a1576_grid.png", SRC + "。各5,000大会、落ちてきたチームを逆の順に当てる置き方")

    json.dump(out, open(RES / "a1576_main.json", "w"), ensure_ascii=False, indent=1)
    print(json.dumps(out, ensure_ascii=False, indent=1))
    print(by_rank.head(4).to_string()); print(gb.to_string()); print(grid.to_string())
    print("run_sec", round(time.time() - t0, 1))


if __name__ == "__main__":
    main()
