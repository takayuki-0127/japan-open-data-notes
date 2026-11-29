"""1580 1チームあたりの試合の数を「試合の合計×2÷チームの数」の平均で見込むと、1試合だけで終わるチームの割合と、
いちばん多く試合をするチームの試合の数はどれだけ見落とされるのか（1回負けと2回負けの方式で）
企画65の共通の場：16チーム、本当の強さは平均0・標準偏差0.6の正規、強い方が 1/(1+exp(−d)) で勝つ。くじの組み合わせ表。2万回。seed 1580
"""
import json, time
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from common import save, DATA, RES, BLUE, ORANGE, GRAY, INK, LIGHT, GREEN

SEED = 1580
REPS = 20000
N = 16
SD = 0.6
SRC = "出典：架空の大人の大会（作成者が置いた強さと勝ち負けの決まりからの乱数、seed 1580）"


def match(rng, s, a, b, games):
    """a・b はチームの番号の配列 (回, k)。2チームの試合の数を1つ足し、(勝ったチーム, 負けたチーム) を返す"""
    rows = np.arange(s.shape[0])[:, None]
    sa, sb = s[rows, a], s[rows, b]
    awin = rng.random(a.shape) < 1.0 / (1.0 + np.exp(-(sa - sb)))
    games[rows, a] += 1
    games[rows, b] += 1
    return np.where(awin, a, b), np.where(awin, b, a)


def single(rng, s):
    """1回負けたら終わりの方式。枠の順はくじ（強さを大会ごとに引くので、番号の順のままでくじと同じ）"""
    games = np.zeros(s.shape, dtype=int)
    alive = np.tile(np.arange(N), (s.shape[0], 1))
    while alive.shape[1] > 1:
        alive, _ = match(rng, s, alive[:, 0::2], alive[:, 1::2], games)
    return games, alive[:, 0], np.zeros(s.shape[0], dtype=bool)


def double(rng, s, reset=False):
    """2回負けたら終わりの方式。負けなしの側の4回と、1敗の側の6回、決勝。
    1敗の側：1回目は負けなしの側の1回戦で負けた8チームどうし、2回目はその勝者と負けなしの側の2回戦で負けた4チーム（向きを逆にして当てる）、
    3回目は勝者どうし、4回目はその勝者と負けなしの側の準決勝で負けた2チーム（逆向き）、5回目は勝者どうし、6回目はその勝者と負けなしの側の決勝で負けたチーム。
    決勝：負けなしの側の勝者と1敗の側の勝者。reset=True は、1敗の側の勝者が勝つともう1試合する（負けなしの側に1敗の余裕を残す）"""
    games = np.zeros(s.shape, dtype=int)
    w = np.tile(np.arange(N), (s.shape[0], 1))
    w, l1 = match(rng, s, w[:, 0::2], w[:, 1::2], games)        # 負けなし1回戦：8試合
    w, l2 = match(rng, s, w[:, 0::2], w[:, 1::2], games)        # 2回戦：4試合
    w, l3 = match(rng, s, w[:, 0::2], w[:, 1::2], games)        # 準決勝：2試合
    w, l4 = match(rng, s, w[:, 0::2], w[:, 1::2], games)        # 負けなしの側の決勝
    lb, _ = match(rng, s, l1[:, 0::2], l1[:, 1::2], games)      # 1敗の側1回目：4試合
    lb, _ = match(rng, s, lb, l2[:, ::-1], games)               # 2回目：4試合
    lb, _ = match(rng, s, lb[:, 0::2], lb[:, 1::2], games)      # 3回目：2試合
    lb, _ = match(rng, s, lb, l3[:, ::-1], games)               # 4回目：2試合
    lb, _ = match(rng, s, lb[:, 0::2], lb[:, 1::2], games)      # 5回目：1試合
    lb, _ = match(rng, s, lb, l4, games)                        # 6回目：1試合
    champ, _ = match(rng, s, w, lb, games)                      # 決勝
    second = np.zeros(s.shape[0], dtype=bool)
    if reset:
        second = champ[:, 0] == lb[:, 0]
        rows = np.where(second)[0]
        if len(rows):
            g2 = games[rows]
            c2, _ = match(rng, s[rows], w[rows], lb[rows], g2)
            games[rows] = g2
            champ[rows] = c2
    return games, champ[:, 0], second


def r(v, k=3):
    return round(float(v), k)


def summarize(games, s, label, second):
    reps = games.shape[0]
    total = games.sum(1) // 2
    mean_est = total * 2 / N
    mx = games.max(1)
    rank = np.argsort(np.argsort(-s, axis=1), axis=1) + 1
    dist = {int(k): r((games == k).mean() * 100, 2) for k in range(1, games.max() + 1)}
    by_rank = {int(k): r(games[rank == k].mean(), 3) for k in (1, 2, 4, 8, 16)}
    return {
        "setting": label,
        "total_games_mean": r(total.mean(), 3), "total_games_min": int(total.min()), "total_games_max": int(total.max()),
        "mean_estimate": r(mean_est.mean(), 4),
        "mean_estimate_rounded": int(round(mean_est.mean())),
        "median_games": r(np.median(games), 1),
        "teams_min_games": int(games.min()),
        "teams_min_games_pct": r((games == games.min()).mean() * 100, 2),
        "teams_1game_pct": r((games == 1).mean() * 100, 2),
        "teams_below_mean_pct": r((games < mean_est[:, None]).mean() * 100, 2),
        "teams_at_or_above_2x_mean_pct": r((games >= 2 * mean_est[:, None]).mean() * 100, 2),
        "max_games_mean": r(mx.mean(), 3), "max_games_min": int(mx.min()), "max_games_max": int(mx.max()),
        "max_over_mean_estimate": r((mx / mean_est).mean(), 3),
        "second_final_pct": r(second.mean() * 100, 2),
        "dist_pct": dist, "max_dist_pct": {int(k): r((mx == k).mean() * 100, 2) for k in range(mx.min(), mx.max() + 1)},
        "games_by_true_rank": by_rank,
    }


def main():
    t0 = time.time()
    rng = np.random.default_rng(SEED)
    out = {}
    keep = {}
    for sd in (SD, 0.0, 1.2):
        for fmt in ("single", "double", "double_reset"):
            s = rng.normal(0, sd, (REPS, N)) if sd > 0 else np.zeros((REPS, N))
            if fmt == "single":
                g, ch, sec = single(rng, s)
            else:
                g, ch, sec = double(rng, s, reset=(fmt == "double_reset"))
            key = f"{fmt}_sd{sd}"
            out[key] = summarize(g, s, key, sec)
            if sd == SD:
                keep[fmt] = (g, s)
    # 表：試合の数ごとの割合
    rows = []
    for key, v in out.items():
        for k, p in v["dist_pct"].items():
            rows.append({"setting": key, "games": k, "teams_pct": p})
    pd.DataFrame(rows).to_csv(RES / "games_dist.csv", index=False)
    rows = []
    for key, v in out.items():
        for k, p in v["max_dist_pct"].items():
            rows.append({"setting": key, "max_games": k, "tournaments_pct": p})
    pd.DataFrame(rows).to_csv(RES / "max_games_dist.csv", index=False)
    summ = pd.DataFrame([{k: v for k, v in d.items() if not isinstance(v, dict)} for d in out.values()])
    summ.to_csv(RES / "summary.csv", index=False)
    # 強さの順位ごとの平均の試合の数（基本）
    rk_rows = []
    for fmt, (g, s) in keep.items():
        rank = np.argsort(np.argsort(-s, axis=1), axis=1) + 1
        for k in range(1, N + 1):
            gg = g[rank == k]
            rk_rows.append({"format": fmt, "true_rank": k, "games_mean": r(gg.mean()),
                            "one_or_min_pct": r((gg == g.min()).mean() * 100, 2)})
    rk = pd.DataFrame(rk_rows)
    rk.to_csv(RES / "games_by_true_rank.csv", index=False)
    # data：最初の200大会の、チームごとの試合の数
    recs = []
    for fmt, (g, s) in keep.items():
        for i in range(200):
            for t in range(N):
                recs.append({"format": fmt, "tournament": i + 1, "team": t + 1, "strength": r(s[i, t], 4), "games": int(g[i, t])})
    pd.DataFrame(recs).to_csv(DATA / "first200_games.csv", index=False)

    main_js = {"seed": SEED, "reps": REPS, "teams": N, "sd": SD,
               "single_dist_matches_bracket": all(out[f"single_sd{x}"]["dist_pct"] == {1: 50.0, 2: 25.0, 3: 12.5, 4: 12.5}
                                                  for x in (SD, 0.0, 1.2)),
               "results": out}
    with open(RES / "a1580_main.json", "w", encoding="utf-8") as f:
        json.dump(main_js, f, ensure_ascii=False, indent=1, default=lambda o: o.item() if hasattr(o, "item") else str(o))

    b1, b2 = out[f"single_sd{SD}"], out[f"double_sd{SD}"]
    # 図1：試合の数ごとのチームの割合
    fig, axes = plt.subplots(1, 2, figsize=(10.2, 4.4), sharey=True)
    for ax, v, col, ttl in [(axes[0], b1, BLUE, "1回負けたら終わり（15試合）"), (axes[1], b2, ORANGE, "2回負けたら終わり（30試合）")]:
        ks = list(range(1, 9))
        vals = [v["dist_pct"].get(k, 0.0) for k in ks]
        ax.bar(ks, vals, color=col, width=0.65)
        for k, p in zip(ks, vals):
            if p > 0:
                ax.text(k, p + 0.8, f"{p:.2f}%", ha="center", fontsize=8, bbox=dict(fc="white", ec="none", pad=0.3), zorder=5)
        ax.axvline(v["mean_estimate"], color=INK, lw=1.2, ls="--")
        ax.text(v["mean_estimate"] + 0.1, 55, f"平均の見込み\n{v['mean_estimate']}試合", fontsize=9, color=INK)
        ax.set_xticks(ks); ax.set_xlabel("1チームの試合の数"); ax.set_title(ttl)
        ax.set_ylim(0, 60)
    axes[0].set_ylabel("チームの割合（%）")
    fig.tight_layout()
    save(fig, "a1580_games_dist.png", SRC + "。16チーム・くじ・2万回。2回負けの決勝は1試合")

    # 図2：大会でいちばん多く試合をしたチームの試合の数（2回負け）
    fig, ax = plt.subplots(figsize=(8.4, 4.2))
    for off, key, col, lab in [(-0.2, f"double_sd{SD}", ORANGE, "決勝は1試合"), (0.2, f"double_reset_sd{SD}", GREEN, "1敗の側が勝つともう1試合")]:
        md = out[key]["max_dist_pct"]
        ks = list(range(5, 10))
        vals = [md.get(k, 0.0) for k in ks]
        ax.bar(np.array(ks) + off, vals, width=0.38, color=col, label=lab)
        for k, p in zip(ks, vals):
            if p > 0:
                ax.text(k + off, p + 1, f"{p:.2f}%", ha="center", fontsize=8, bbox=dict(fc="white", ec="none", pad=0.3), zorder=5)
    ax.axvline(b2["mean_estimate"], color=INK, lw=1.2, ls="--")
    ax.text(b2["mean_estimate"] + 0.08, 52, f"平均の見込み\n{b2['mean_estimate']}試合", fontsize=9)
    ax.set_xlim(3, 9.7); ax.set_ylim(0, 80); ax.set_xticks(range(3, 10))
    ax.set_xlabel("大会でいちばん多く試合をしたチームの試合の数"); ax.set_ylabel("大会の割合（%）")
    ax.set_title("2回負けたら終わりの方式：いちばん多いチームの試合の数")
    ax.legend(frameon=False, loc="upper right")
    fig.tight_layout()
    save(fig, "a1580_max_games.png", SRC + "。16チーム・くじ・2万回")

    # 図3：本当の強さの順位ごとの平均の試合の数
    fig, ax = plt.subplots(figsize=(8.6, 4.3))
    for fmt, col, lab in [("single", BLUE, "1回負けたら終わり"), ("double", ORANGE, "2回負けたら終わり（決勝1試合）")]:
        d = rk[rk.format == fmt]
        ax.plot(d.true_rank, d.games_mean, "o-", color=col, lw=2, label=lab)
        ax.axhline(out[f"{fmt}_sd{SD}"]["mean_estimate"], color=col, lw=0.9, ls="--")
    ax.set_xticks(range(1, 17)); ax.set_xlabel("本当の強さの順位（1が最も強い）"); ax.set_ylabel("平均の試合の数")
    ax.set_ylim(0, 6); ax.set_title("本当の強さの順位ごとの平均の試合の数（点線は全体の平均の見込み）")
    ax.legend(frameon=False, loc="upper right")
    fig.tight_layout()
    save(fig, "a1580_games_by_rank.png", SRC + "。16チーム・くじ・2万回")

    for k, v in out.items():
        print(k, {kk: vv for kk, vv in v.items() if kk not in ("setting",)})
    print("sec", round(time.time() - t0, 1))


if __name__ == "__main__":
    main()
