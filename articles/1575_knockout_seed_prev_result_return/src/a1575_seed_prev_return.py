"""A1575 前の大会の成績でシードを付け続けると、早く負けてシードを外れたいちばん強いチームは、何大会でシードに戻るのか

共通の場（企画65）：架空の大人の大会の16チーム。本当の強さは平均0・標準偏差0.6の正規分布。
この場面（7）だけ、強さを大会どうしで変えない（同じ16チームが大会を続ける）。
1試合は強さの差 d から、強い方が 1/(1+exp(-d)) の確率で勝つ。引き分けなし。前の試合と関係なし。
1回負けたら終わりの方式。シードは前の大会で実際に勝ち進んだ回の順（優勝・準優勝・準決勝で負けた2チーム。
同じ回で負けたチームどうしはくじ）で1〜4位を決め、1位と2位が決勝まで、1〜4位が準決勝まで当たらない枠に置く。
残りの12チームはくじで残りの枠へ。最初の大会はシードなしのくじ。
比べ：毎回くじだけ（シードなし）／本当の強さの順にシード（実際には使えない物差し）。
"""
import time
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from common import save, FIG, RES, DATA, BLUE, ORANGE, GRAY, INK, LIGHT, GREEN

SEED = 1575
N_TEAM = 16
SD = 0.6
N_LEAGUE = 20000      # 顔ぶれ（強さの組）の数
N_TOURN = 40          # 1つの顔ぶれで続ける大会の数
WARM = 5              # 数え始める大会（0から数えて5番目＝6大会目）
EV_LAST = 20          # シードを外れた出来事を数える最後の大会
SRC = "出典：架空の大人の大会16チーム（作成者が置いた強さ・勝つ確率からの乱数、seed 1575）"

# シードの枠（1位→0、2位→15、3・4位→4か11、5〜8位→2・6・9・13）
SEED_GROUPS = [[0], [15], [4, 11], [2, 6, 9, 13]]
N_SEED_OF_GROUPS = [1, 2, 4, 8]


def play(rng, S, slots):
    """1回負けたら終わりの方式。各チームの勝ち進んだ回（0=1回戦で負け … 4=優勝）を返す"""
    n = S.shape[0]
    reach = np.zeros((n, N_TEAM), dtype=np.int8)
    cur = slots
    r = 0
    while cur.shape[1] > 1:
        a, b = cur[:, 0::2], cur[:, 1::2]
        sa = np.take_along_axis(S, a, 1)
        sb = np.take_along_axis(S, b, 1)
        p = 1.0 / (1.0 + np.exp(-(sa - sb)))
        w = np.where(rng.random(p.shape) < p, a, b)
        r += 1
        np.put_along_axis(reach, w, r, 1)
        cur = w
    return reach


def make_slots(rng, order, n_seed):
    """order：チーム番号をシードの順に並べたもの（先頭 n_seed がシード）。残りはくじ"""
    n = order.shape[0]
    groups = SEED_GROUPS[: N_SEED_OF_GROUPS.index(n_seed) + 1] if n_seed > 0 else []
    seed_slots = [np.zeros((n, 0), dtype=np.int64)]
    for g in groups:
        g = np.array(g)
        perm = np.argsort(rng.random((n, len(g))), axis=1)
        seed_slots.append(g[perm])
    seed_slots = np.concatenate(seed_slots, axis=1)
    used = set(sum(groups, []))
    rest = np.array([s for s in range(N_TEAM) if s not in used])
    # シードでないチームをくじで並べる
    others = order[:, n_seed:]
    others = np.take_along_axis(others, np.argsort(rng.random(others.shape), axis=1), 1)
    slots = np.empty((n, N_TEAM), dtype=np.int64)
    rows = np.arange(n)[:, None]
    slots[rows, seed_slots] = order[:, :n_seed]
    slots[:, rest] = others
    return slots


def order_by_reach(rng, reach):
    key = -reach.astype(float) + 0.5 * rng.random(reach.shape)
    return np.argsort(key, axis=1)


def run_chain(rng, S, method, n_seed, n_tourn):
    n = S.shape[0]
    hist = np.zeros((n_tourn, n, N_TEAM), dtype=np.int8)
    seeded = np.zeros((n_tourn, n, N_TEAM), dtype=bool)
    true_order = np.argsort(-S, axis=1)
    for t in range(n_tourn):
        if method == "draw" or t == 0 and method == "prev":
            order = np.argsort(rng.random((n, N_TEAM)), axis=1)
            k = 0
        elif method == "prev":
            order = order_by_reach(rng, hist[t - 1])
            k = n_seed
        else:  # true
            order = true_order
            k = n_seed
        slots = make_slots(rng, order, k)
        if k > 0:
            np.put_along_axis(seeded[t], order[:, :k], True, 1)
        hist[t] = play(rng, S, slots)
    return hist, seeded


def thr_of(n_seed):
    # シードに入る回：4シード→準決勝（2）以上、2シード→決勝（3）以上、8シード→準々決勝（1）以上
    return {2: 3, 4: 2, 8: 1}[n_seed]


def return_stats(hist, S, n_seed, warm=WARM, ev_last=EV_LAST):
    """いちばん強いチームが「シード圏に入った次の大会で圏外に負けた」出来事ごとに、
    シード圏に戻るまでにシードなし（圏外）で出た大会の数を数える。くじの比べでは、圏＝同じ回まで勝ち進むこと"""
    thr = thr_of(n_seed)
    top = np.argmax(S, axis=1)
    T, n, _ = hist.shape
    r_top = hist[:, np.arange(n), top]            # T × n
    inz = r_top >= thr                             # その大会でシード圏まで勝ち進んだ
    ks = []
    cens = 0
    for t in range(warm, ev_last + 1):
        ev = inz[t - 1] & ~inz[t]                 # t の大会はシードで出て、圏外で負けた
        idx = np.where(ev)[0]
        if len(idx) == 0:
            continue
        fut = inz[t + 1:, idx]                     # t+1 以降
        has = fut.any(axis=0)
        first = np.argmax(fut, axis=0) + 1        # t+1 の大会で圏に入れば 1
        ks.append(first[has])
        cens += int((~has).sum())
    ks = np.concatenate(ks)
    # 条件つきの勝ち進む割合（t≥warm）
    prev_in = inz[warm - 1:-1].ravel()
    now_in = inz[warm:].ravel()
    return ks, cens, now_in[prev_in].mean(), now_in[~prev_in].mean(), now_in.mean()


def k_summary(ks):
    return {
        "events": int(len(ks)),
        "mean": round(float(ks.mean()), 3),
        "median": float(np.median(ks)),
        "k1": round(100 * float((ks == 1).mean()), 2),
        "k2": round(100 * float((ks == 2).mean()), 2),
        "k3": round(100 * float((ks == 3).mean()), 2),
        "k4": round(100 * float((ks == 4).mean()), 2),
        "k5plus": round(100 * float((ks >= 5).mean()), 2),
        "k_le2": round(100 * float((ks <= 2).mean()), 2),
        "k_ge4": round(100 * float((ks >= 4).mean()), 2),
        "max": int(ks.max()),
    }


def main():
    t0 = time.time()
    rng = np.random.default_rng(SEED)
    S = rng.normal(0, SD, (N_LEAGUE, N_TEAM))
    out = {"setting": {"teams": N_TEAM, "sd": SD, "leagues": N_LEAGUE, "tournaments_per_league": N_TOURN,
                       "count_from_tournament": WARM + 1, "events_up_to_tournament": EV_LAST + 1, "n_seed": 4}}
    res = {}
    hists = {}
    for m in ["prev", "draw", "true"]:
        h, sd_ = run_chain(rng, S, m, 4, N_TOURN)
        hists[m] = (h, sd_)
    # いちばん強いチーム
    top = np.argmax(S, axis=1)
    rows = []
    for m in ["prev", "draw"]:
        h, _ = hists[m]
        ks, cens, p_in, p_out, p_all = return_stats(h, S, 4)
        d = k_summary(ks)
        d.update({"censored": cens, "top_reach_sf_after_in": round(100 * p_in, 2),
                  "top_reach_sf_after_out": round(100 * p_out, 2), "top_reach_sf_all": round(100 * p_all, 2)})
        res[m] = d
        rows.append({"method": m, **d})
    # 本当の強さでシード（いつもシード）
    h, _ = hists["true"]
    r_top = h[WARM:, np.arange(N_LEAGUE), top]
    res["true"] = {"top_reach_sf_all": round(100 * float((r_top >= 2).mean()), 2)}
    rows.append({"method": "true", "top_reach_sf_all": res["true"]["top_reach_sf_all"]})
    pd.DataFrame(rows).to_csv(RES / "return_by_method.csv", index=False)

    # シードを外れていた大会の割合（いちばん強いチーム、6大会目から）
    h, sdd = hists["prev"]
    seeded_top = sdd[WARM:, np.arange(N_LEAGUE), top]
    res["prev"]["top_unseeded_share"] = round(100 * float(1 - seeded_top.mean()), 2)
    hd, _ = hists["draw"]
    inz_d = hd[WARM - 1:-1, np.arange(N_LEAGUE), top] >= 2
    res["draw"]["top_would_be_unseeded_share"] = round(100 * float(1 - inz_d.mean()), 2)

    # 本当の順位ごとの、シードで出た大会の割合と準決勝まで残った割合
    rank_of = np.argsort(np.argsort(-S, axis=1), axis=1)   # 0 が本当の1位
    br = []
    for m in ["prev", "draw", "true"]:
        h, sdd = hists[m]
        sf = (h[WARM:] >= 2)
        if m == "draw":
            seeded_m = (h[WARM - 1:-1] >= 2)               # 前の大会で準決勝まで（シードを付けていたら入った）
        else:
            seeded_m = sdd[WARM:]
        for r in range(N_TEAM):
            mask = (rank_of == r)[None, :, :].repeat(sf.shape[0], 0)
            br.append({"method": m, "true_rank": r + 1,
                       "seeded_share": round(100 * float(seeded_m[mask].mean()), 2),
                       "reach_sf_share": round(100 * float(sf[mask].mean()), 2)})
    br = pd.DataFrame(br)
    br.to_csv(RES / "by_true_rank.csv", index=False)
    # シードの4チームのうち本当の上位4の数（prev）
    h, sdd = hists["prev"]
    top4 = rank_of < 4
    n_top4_in_seed = (sdd[WARM:] & top4[None]).sum(axis=2).mean()
    res["prev"]["true_top4_among_seeds"] = round(float(n_top4_in_seed), 4)
    # 下位8チーム（本当の9〜16位）がシードで出た割合
    low = rank_of >= 8
    res["prev"]["true_rank9_16_seeded_share"] = round(100 * float(sdd[WARM:][np.broadcast_to(low[None], sdd[WARM:].shape)].mean()), 2)
    # 準決勝に残った本当の上位4の数（各方式）
    for m in ["prev", "draw", "true"]:
        h, _ = hists[m]
        res[m]["true_top4_in_sf"] = round(float(((h[WARM:] >= 2) & top4[None]).sum(axis=2).mean()), 4)
        res[m]["top_champion"] = round(100 * float((h[WARM:, np.arange(N_LEAGUE), top] == 4).mean()), 2)
    # いちばん強いチームが1回シードを外れたあとにシードなしで出た大会で、準々決勝でシードのチームに当たった割合は直接は数えず、
    # 外れたときと入っていたときの準決勝まで残る割合の差で見る
    res["prev"]["gap_in_minus_out_points"] = round(res["prev"]["top_reach_sf_after_in"] - res["prev"]["top_reach_sf_after_out"], 2)
    res["ratio_mean_prev_over_draw"] = round(res["prev"]["mean"] / res["draw"]["mean"], 4)
    res["diff_mean_prev_minus_draw"] = round(res["prev"]["mean"] - res["draw"]["mean"], 3)
    out["base"] = res

    # データ：最初の顔ぶれの40大会（prev）
    h, sdd = hists["prev"]
    recs = []
    for t in range(N_TOURN):
        for j in range(N_TEAM):
            recs.append({"tournament": t + 1, "team": j, "strength": round(float(S[0, j]), 4),
                         "true_rank": int(rank_of[0, j]) + 1, "seeded": int(sdd[t, 0, j]),
                         "reached_round": int(h[t, 0, j])})
    pd.DataFrame(recs).to_csv(DATA / "first_league_40_tournaments.csv", index=False)

    # 確かめ：強さの散らばり3通り × シードの数3通り（各4,000の顔ぶれ×40大会）
    grid = []
    for sd in [0.3, 0.6, 0.9]:
        for ns in [2, 4, 8]:
            Sg = rng.normal(0, sd, (4000, N_TEAM))
            row = {"sd_strength": sd, "n_seed": ns}
            for m in ["prev", "draw"]:
                hg, _ = run_chain(rng, Sg, m, ns, N_TOURN)
                ks, cens, p_in, p_out, p_all = return_stats(hg, Sg, ns)
                row[f"{m}_mean_k"] = round(float(ks.mean()), 3)
                row[f"{m}_k1"] = round(100 * float((ks == 1).mean()), 2)
                row[f"{m}_k_ge4"] = round(100 * float((ks >= 4).mean()), 2)
                row[f"{m}_reach_after_in"] = round(100 * p_in, 2)
                row[f"{m}_reach_after_out"] = round(100 * p_out, 2)
                row[f"{m}_events"] = int(len(ks))
                row[f"{m}_censored"] = cens
            row["ratio_mean"] = round(row["prev_mean_k"] / row["draw_mean_k"], 4)
            grid.append(row)
    grid = pd.DataFrame(grid)
    grid.to_csv(RES / "grid.csv", index=False)
    out["grid"] = {"ratio_mean_min": float(grid.ratio_mean.min()), "ratio_mean_max": float(grid.ratio_mean.max()),
                   "prev_mean_k_min": float(grid.prev_mean_k.min()), "prev_mean_k_max": float(grid.prev_mean_k.max()),
                   "draw_mean_k_min": float(grid.draw_mean_k.min()), "draw_mean_k_max": float(grid.draw_mean_k.max()),
                   "cases_prev_longer": int((grid.ratio_mean > 1).sum()), "cases": int(len(grid))}

    # ---- 図 ----
    # 図1：戻るまでの大会の数の分かれ方
    fig, ax = plt.subplots(figsize=(7.4, 4.2))
    labs = ["1大会", "2大会", "3大会", "4大会", "5大会以上"]
    keys = ["k1", "k2", "k3", "k4", "k5plus"]
    x = np.arange(5)
    for i, (m, c, nm) in enumerate([("prev", ORANGE, "前の大会の成績でシード"), ("draw", GRAY, "毎回くじ（比べ）")]):
        v = [res[m][k] for k in keys]
        ax.bar(x + (i - 0.5) * 0.38, v, 0.38, color=c, label=nm)
        for xi, vi in zip(x, v):
            ax.text(xi + (i - 0.5) * 0.38, vi + 0.8, f"{vi:.2f}%", ha="center", fontsize=8)
    ax.set_xticks(x, labs)
    ax.set_ylim(0, max(res["prev"]["k1"], res["draw"]["k1"]) * 1.18)
    ax.set_ylabel("出来事の割合（%）")
    ax.set_xlabel("シード圏を外れてから、準決勝まで勝ち進むまでにシードなしで出た大会の数")
    ax.set_title("いちばん強いチームがシード圏を外れたあと、戻るまでの大会の数")
    ax.legend(frameon=False)
    save(fig, "a1575_return_dist.png", SRC + "。くじの比べでは「シード圏」は前の大会で準決勝まで勝ち進んだこと", y=-0.04)

    # 図2：本当の順位ごとのシードで出た割合
    fig, ax = plt.subplots(figsize=(7.4, 4.2))
    for m, c, nm, mk in [("prev", ORANGE, "前の大会の成績でシード", "o"), ("draw", GRAY, "毎回くじ（前の大会で準決勝まで）", "s")]:
        d = br[br.method == m]
        ax.plot(d.true_rank, d.seeded_share, marker=mk, color=c, label=nm)
    ax.set_xticks(range(1, 17))
    ax.set_ylim(0, 100)
    ax.set_xlabel("本当の強さの順位")
    ax.set_ylabel("シードで出た大会の割合（%）")
    ax.set_title("本当の順位ごとの、シード（上位4）で出た大会の割合")
    ax.legend(frameon=False)
    save(fig, "a1575_seeded_by_rank.png", SRC)

    # 図3：確かめ9通りの戻るまでの平均
    fig, ax = plt.subplots(figsize=(9.2, 4.4))
    labs = [f"散らばり{r.sd_strength}\nシード{r.n_seed}チーム" for r in grid.itertuples()]
    x = np.arange(len(grid))
    ax.bar(x - 0.19, grid.prev_mean_k, 0.38, color=ORANGE, label="前の大会の成績でシード")
    ax.bar(x + 0.19, grid.draw_mean_k, 0.38, color=GRAY, label="毎回くじ（比べ）")
    for xi, a, b in zip(x, grid.prev_mean_k, grid.draw_mean_k):
        ax.text(xi - 0.19, a + 0.03, f"{a:.3f}", ha="center", fontsize=6.5, rotation=90, va="bottom")
        ax.text(xi + 0.19, b + 0.03, f"{b:.3f}", ha="center", fontsize=6.5, rotation=90, va="bottom")
    ax.set_xticks(x, labs, fontsize=7.5)
    ax.set_ylim(0, max(grid.prev_mean_k.max(), grid.draw_mean_k.max()) * 1.25)
    ax.set_ylabel("戻るまでの大会の数（平均）")
    ax.set_title("置き方9通りでの、シード圏に戻るまでの大会の数の平均")
    ax.legend(frameon=False, fontsize=9)
    save(fig, "a1575_grid.png", SRC + "。各4,000の顔ぶれ×40大会", y=-0.06)

    json.dump(out, open(RES / "a1575_main.json", "w"), ensure_ascii=False, indent=1)
    print(json.dumps(out, ensure_ascii=False, indent=1))
    print("run_sec", round(time.time() - t0, 1))


if __name__ == "__main__":
    main()
