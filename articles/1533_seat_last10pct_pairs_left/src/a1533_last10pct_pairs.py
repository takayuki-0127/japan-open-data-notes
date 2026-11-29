"""1533 残りの席が1割（60席）になった公演で、2人並びで買える公演は何割あり、4人並びで買える公演はどれだけ残っているのか？（架空のデータ）

架空のホール（20列×30席＝600席、各列は通路で左8・中14・右8席の3区画）。組の人数・来る組の数・席の選び方は企画62の共通の場のとおり。
売れて残りの席が120・60・30席以下になった最初の時点で、同じ列・同じ区画で隣り合って空いている並びを数える。
"""
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from common import RES, DATA, save, BLUE, ORANGE, GRAY, INK, LIGHT, GREEN
from seatsim import make_groups, simulate_choice, run_lengths, SEATS, ROWS, COLS, SECTIONS

SEED = 1533
SRC = "出典：架空のホールの指定席（作成者が置いた組の人数・来る組・席の選び方からの乱数、seed 1533）"
P_BASE, P_ROB = 10000, 1000
LINES = [120, 60, 30]
L = np.arange(COLS + 1)


def snap_rows(store, maps=None, keep=None):
    def fn(ids, e, s, sold, t):
        rl = run_lengths(e)
        back = e[:, ROWS - 2:, :].sum(axis=(1, 2))
        store.append(pd.DataFrame({
            "show": ids, "line": s, "remaining": SEATS - sold, "group_index": t + 1,
            "has_run2": rl[:, 2:].sum(1) > 0, "has_run3": rl[:, 3:].sum(1) > 0, "has_run4": rl[:, 4:].sum(1) > 0,
            "pairs_buyable": (rl * (L // 2)).sum(1), "fours_buyable": (rl * (L // 4)).sum(1),
            "longest_run": np.where(rl > 0, L[None, :], 0).max(1), "single_runs": rl[:, 1],
            "back2rows_share": np.round(back / (SEATS - sold), 4)}))
        if maps is not None and s == keep and 0 in ids:
            maps.append(e[list(ids).index(0)].copy())
    return fn


def summarize(df, n_shows):
    rows = []
    for s in LINES:
        d = df[df.line == s]
        rows.append({"line_remaining": s, "shows_reached_pct": round(len(d) / n_shows * 100, 2),
                     "remaining_mean": round(d.remaining.mean(), 2),
                     "run2_pct": round(d.has_run2.mean() * 100, 2), "run3_pct": round(d.has_run3.mean() * 100, 2),
                     "run4_pct": round(d.has_run4.mean() * 100, 2),
                     "pairs_buyable_mean": round(d.pairs_buyable.mean(), 2),
                     "pairs_by_seat_count_mean": round((d.remaining // 2).mean(), 2),
                     "fours_buyable_mean": round(d.fours_buyable.mean(), 2),
                     "fours_by_seat_count_mean": round((d.remaining // 4).mean(), 2),
                     "fours_buyable_p10": float(d.fours_buyable.quantile(0.1)),
                     "fours_buyable_p90": float(d.fours_buyable.quantile(0.9)),
                     "longest_run_mean": round(d.longest_run.mean(), 2),
                     "back2rows_share_pct": round(d.back2rows_share.mean() * 100, 2)})
    return pd.DataFrame(rows)


def main():
    rng = np.random.default_rng(SEED)
    k, coin = make_groups(rng, P_BASE)
    store, maps = [], []
    empty, sold, turned, frag, came, done = simulate_choice(k, coin, snap=LINES, snap_fn=snap_rows(store, maps, 60))
    df = pd.concat(store, ignore_index=True)
    tab = summarize(df, P_BASE)
    tab.to_csv(RES / "by_line.csv", index=False)
    base60 = tab[tab.line_remaining == 60].iloc[0]

    # data：1つ目の公演の、残りが60席以下になった時点の席
    m0 = maps[0]
    sec = np.empty(COLS, dtype=object)
    for name, (a, b) in zip(["左", "中", "右"], SECTIONS):
        sec[a:b] = name
    pd.DataFrame([{"row": r + 1, "seat": j + 1, "section": sec[j], "vacant": int(m0[r, j])}
                  for r in range(ROWS) for j in range(COLS)]).to_csv(DATA / "show1_at_60_left.csv", index=False)

    # 確かめ：席の選び方を変える（同じ来る組 1,000公演）
    rng2 = np.random.default_rng([SEED, 1])
    k2, coin2 = make_groups(rng2, P_ROB)
    ways = [("基本（全員同じ好み、中央の重み0.3）", "best", 0.3, 0.0), ("中央の重み0（列だけ）", "best", 0.0, 0.0),
            ("中央の重み1", "best", 1.0, 0.0), ("中央の重み3", "best", 3.0, 0.0),
            ("好みの振れ0.5列", "noisy", 0.3, 0.5), ("好みの振れ1列", "noisy", 0.3, 1.0),
            ("好みの振れ2列", "noisy", 0.3, 2.0), ("好みの振れ5列", "noisy", 0.3, 5.0),
            ("座れる並びからでたらめ", "random", 0.3, 0.0)]
    rob, rob_maps = [], {}
    for i, (name, rule, w, sg) in enumerate(ways):
        st, mp = [], []
        e, s_, tu, fr, ca, dn = simulate_choice(k2, coin2, w=w, rule=rule, sigma=sg, rng=np.random.default_rng([SEED, 100 + i]),
                                                 snap=LINES, snap_fn=snap_rows(st, mp, 60))
        d = pd.concat(st, ignore_index=True) if st else pd.DataFrame(columns=["line"])
        t = summarize(d, P_ROB)
        r60 = t[t.line_remaining == 60].iloc[0].to_dict()
        r30 = t[t.line_remaining == 30].iloc[0]
        r60.update({"way": name, "rule": rule, "center_weight": w, "taste_sd_rows": sg,
                    "run4_pct_at30": r30.run4_pct, "fours_buyable_mean_at30": r30.fours_buyable_mean,
                    "fill_pct_end": round(s_.mean() / SEATS * 100, 3)})
        rob.append(r60)
        if mp:
            rob_maps[name] = mp[0]
    rob = pd.DataFrame(rob)[["way", "rule", "center_weight", "taste_sd_rows", "shows_reached_pct", "remaining_mean", "run2_pct",
                             "run3_pct", "run4_pct", "pairs_buyable_mean", "fours_buyable_mean", "fours_by_seat_count_mean",
                             "longest_run_mean", "back2rows_share_pct", "run4_pct_at30", "fours_buyable_mean_at30", "fill_pct_end"]]
    rob.to_csv(RES / "robust.csv", index=False)

    main_json = {
        "seed": SEED, "shows": P_BASE, "seats": SEATS,
        "end_fill_pct": round(sold.mean() / SEATS * 100, 3),
        "end_turned_groups_mean": round(turned.sum(1).mean(), 2),
        "groups_came_mean": round(came.sum(1).mean(), 2),
        "at60": {kk: (float(v) if not isinstance(v, str) else v) for kk, v in base60.items()},
        "robust_run4_pct_range_noisy": [float(rob[rob.rule == "noisy"].run4_pct.min()), float(rob[rob.rule == "noisy"].run4_pct.max())],
        "robust_fours_buyable_range_all": [float(rob.fours_buyable_mean.min()), float(rob.fours_buyable_mean.max())],
    }
    (RES / "a1533_main.json").write_text(json.dumps(main_json, ensure_ascii=False, indent=1), encoding="utf-8")

    # 図1：残りが60席以下になった時点の席（基本と、好みの振れ2列）
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.6))
    cmap = ListedColormap(["#d9d7d0", BLUE])
    for ax, (ttl, mp) in zip(axes, [("全員同じ好み（基本）", m0), ("好みが組ごとに振れる（2列）", rob_maps["好みの振れ2列"])]):
        img = np.full((ROWS, COLS + 2), np.nan)
        img[:, 0:8] = mp[:, 0:8]; img[:, 9:23] = mp[:, 8:22]; img[:, 24:32] = mp[:, 22:30]
        ax.imshow(np.ma.masked_invalid(img), cmap=cmap, vmin=0, vmax=1, aspect="auto")
        ax.set_title(f"{ttl}：空き{int(mp.sum())}席", fontsize=11)
        ax.set_yticks([0, 4, 9, 14, 19]); ax.set_yticklabels([1, 5, 10, 15, 20])
        ax.set_xticks([3.5, 15.5, 27.5]); ax.set_xticklabels(["左8席", "中14席", "右8席"])
        ax.set_ylabel("列（上が前）")
        for sp in ax.spines.values():
            sp.set_visible(False)
    fig.suptitle("残りが60席以下になった時点の席（1公演の例。青が空き）", fontsize=13)
    fig.tight_layout()
    save(fig, "a1533_map.png", SRC)

    # 図2：買える組の数と、残りの席の数÷人数
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2))
    x = np.arange(len(LINES))
    for ax, (col, naive, ttl) in zip(axes, [("pairs_buyable_mean", "pairs_by_seat_count_mean", "2人の組"),
                                             ("fours_buyable_mean", "fours_by_seat_count_mean", "4人の組")]):
        ax.bar(x - 0.2, tab[naive], 0.4, color=LIGHT, label="残りの席÷人数（切り捨て）")
        ax.bar(x + 0.2, tab[col], 0.4, color=BLUE, label="並びで数えて買える組")
        for xi, a, b in zip(x, tab[naive], tab[col]):
            ax.text(xi - 0.2, a, f"{a:g}", ha="center", va="bottom", fontsize=9, color=INK)
            ax.text(xi + 0.2, b, f"{b:g}", ha="center", va="bottom", fontsize=9, color=INK)
        ax.set_xticks(x); ax.set_xticklabels([f"残り{s}席以下の時点" for s in LINES], fontsize=9)
        ax.set_ylim(0, tab[naive].max() * 1.15); ax.set_title(ttl)
        ax.set_ylabel("組（10,000公演の平均）")
    axes[0].legend(fontsize=9, frameon=False, loc="upper right")
    fig.suptitle("全員同じ好みのとき、あと何組が並んで買えるか", fontsize=13)
    fig.tight_layout()
    save(fig, "a1533_groups.png", SRC)

    # 図3：席の選び方を変えた確かめ（残り60席以下の時点で4人並びが残る公演）
    fig, ax = plt.subplots(figsize=(9, 4.8))
    y = np.arange(len(rob))[::-1]
    ax.barh(y, rob.run4_pct, color=[BLUE if r == "best" else ORANGE for r in rob.rule])
    for yi, v, n, rc in zip(y, rob.run4_pct, rob.fours_buyable_mean, rob.shows_reached_pct):
        extra = "" if rc >= 100 else f"。残り60席まで売れたのは{rc:g}%の公演"
        ax.text(v + 1, yi, f"{v:g}%（買える4人組 {n:g}組{extra}）", va="center", fontsize=9, color=INK)
    ax.set_yticks(y); ax.set_yticklabels(rob.way, fontsize=9)
    ax.set_xlim(0, 150); ax.set_xticks([0, 25, 50, 75, 100])
    ax.set_xlabel("4人並びが1つ以上残っていた公演の割合（%）")
    ax.set_title("席の選び方を変えると（残りが60席以下になった時点、1,000公演）")
    save(fig, "a1533_robust.png", SRC)


if __name__ == "__main__":
    main()
