"""1643 サイコロ2つの合計で進むと、止まりやすいマスと止まりにくいマスはどこにでき、1つで進むときとどれだけ差が開くか（すごろく）

企画71の共通の場：無地の60マスの盤（特別なマスなし）。サイコロ2つの合計（2〜12、36通りが同じ割合）。
2つの合計は最小の目が2なので、ちょうど上がる決まりでは59から上がれない。共通の場のとおり「越えてもよい」で数える。
比べるサイコロ1つも同じ「越えてもよい」で数える（1つの既定は「ちょうど60」だが、上がりの手前だけが変わる）。
確かめに、サイコロ3つの合計（場面で足したもの）も数える。
止まる割合＝1回の遊びでそのマスに1回以上止まった遊びの割合（無地の盤は前にしか進まないので、止まった回数の平均と同じ）。
状態の移り変わりの表（式どおり）と100,000回の遊び（seed 1643）で数える。
"""
import json
import time

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from common import DATA, RES, BLUE, ORANGE, GRAY, INK, LIGHT, GREEN, save
from a1643_board import make_board, table, summarize_pmf, simulate, dice_pmf

SEED = 1643
N_GAMES = 100_000
SRC = "出典：架空のすごろく盤（作成者が置いた無地の60マス。表は式どおり、遊びは乱数 seed 1643 で100,000回）"
WINDOWS = [(1, 12), (13, 24), (25, 36), (37, 48), (49, 59)]
ABS_TH = [1.0, 0.5, 0.1]      # ポイント
REL_TH = [0.10, 0.05, 0.01]   # 1÷平均の目 に対する割合


def r2(x):
    return float(round(float(x), 2))


def r3(x):
    return float(round(float(x), 3))


def settle(dev, th, last=59):
    """k から last までのすべてのマスで dev < th になる、いちばん小さい k（dev はマス1〜59の配列）"""
    for k in range(1, last + 1):
        if np.all(dev[k - 1:last] < th):
            return k
    return None


def main():
    t0 = time.time()
    rng = np.random.default_rng(SEED)
    board = make_board(60, False, False, False)
    sq = np.arange(1, 60)
    out = {"square": sq}
    res, win_rows, sims = {}, [], {}
    for nd in (1, 2, 3):
        mean_roll = 3.5 * nd
        lim = 1 / mean_roll
        fin, stops = table(board, "over", ndice=nd)
        u = stops[1:60]
        sim = simulate(board, "over", nd, N_GAMES, rng, track_stops=True)
        sims[nd] = sim
        st = sim["stops"][:, 1:60]
        share = (st >= 1).mean(axis=0)
        out[f"d{nd}_table_share"] = u
        out[f"d{nd}_sim_share"] = share
        out[f"d{nd}_ratio_to_limit"] = u / lim
        dev_pt = np.abs(u - lim) * 100
        rel = np.abs(u / lim - 1)
        order = np.argsort(-u, kind="stable")
        reach = u > 0
        order_low = [i for i in np.argsort(u, kind="stable") if reach[i]]
        res[nd] = {
            "mean_roll": mean_roll, "limit": lim,
            "table_mean_turns": summarize_pmf(fin)["mean"], "sim_mean_turns": float(sim["turns"].mean()),
            "sim_truncated": sim["truncated"],
            "never_stopped_squares": [int(k) for k in sq[~reach]],
            "top5": [{"square": int(sq[i]), "share": float(u[i])} for i in order[:5]],
            "bottom5_reachable": [{"square": int(sq[i]), "share": float(u[i])} for i in order_low[:5]],
            "max_minus_min_reachable_pt": float((u[reach].max() - u[reach].min()) * 100),
            "max_over_limit": float(u.max() / lim), "min_reachable_over_limit": float(u[reach].min() / lim),
            "settle_abs": {f"{t}pt": settle(dev_pt, t) for t in ABS_TH},
            "settle_rel": {f"{int(t*100)}pct_of_limit": settle(rel, t) for t in REL_TH},
            "sim_max_abs_minus_table_pt": float(np.abs(share - u).max() * 100),
            "sim_share_equals_mean_count": bool(np.array_equal(share, st.mean(axis=0))),
            "table_mean_squares_stopped": float(u.sum()),
        }
        for a, b in WINDOWS:
            w = u[a - 1:b]
            wr = w[w > 0]
            win_rows.append({"dice": nd, "from_square": a, "to_square": b, "limit_pct": lim * 100,
                             "max_pct": w.max() * 100, "max_square": int(a + np.argmax(w)),
                             "min_pct": w.min() * 100, "min_square": int(a + np.argmin(w)),
                             "min_reachable_pct": wr.min() * 100,
                             "max_minus_min_pt": (w.max() - w.min()) * 100,
                             "max_minus_min_reachable_pt": (wr.max() - wr.min()) * 100,
                             "max_over_min_reachable": wr.max() / wr.min(),
                             "spread_over_limit": (wr.max() - wr.min()) / lim})
    pd.DataFrame(out).to_csv(RES / "stop_share_by_square.csv", index=False, float_format="%.8f")
    win = pd.DataFrame(win_rows)
    win.to_csv(RES / "spread_by_window.csv", index=False, float_format="%.6f")

    d1, d2, d3 = res[1], res[2], res[3]
    w = {(r.dice, r.from_square): r for r in win.itertuples()}
    main_json = {"by_dice": {str(k): v for k, v in res.items()}, "n_games_per_dice": N_GAMES, "seed": SEED,
                 "two_dice_pmf": {str(k): v for k, v in dice_pmf(2).items()}}
    rd = {
        "d1_limit_pct": r2(d1["limit"] * 100), "d2_limit_pct": r2(d2["limit"] * 100), "d3_limit_pct": r2(d3["limit"] * 100),
        "d2_never": d2["never_stopped_squares"], "d3_never": d3["never_stopped_squares"],
        **{f"d2_top{i+1}": f'{x["square"]}:{r2(x["share"]*100)}' for i, x in enumerate(d2["top5"])},
        **{f"d2_bottom{i+1}": f'{x["square"]}:{r2(x["share"]*100)}' for i, x in enumerate(d2["bottom5_reachable"])},
        **{f"d1_top{i+1}": f'{x["square"]}:{r2(x["share"]*100)}' for i, x in enumerate(d1["top5"])},
        **{f"d1_bottom{i+1}": f'{x["square"]}:{r2(x["share"]*100)}' for i, x in enumerate(d1["bottom5_reachable"])},
        **{f"d{k}_max_over_limit": r3(res[k]["max_over_limit"]) for k in (1, 2, 3)},
        **{f"d{k}_min_over_limit": r3(res[k]["min_reachable_over_limit"]) for k in (1, 2, 3)},
        **{f"d{k}_spread_pt": r2(res[k]["max_minus_min_reachable_pt"]) for k in (1, 2, 3)},
        **{f"d{k}_settle_{t}": v for k in (1, 2, 3) for t, v in res[k]["settle_abs"].items()},
        **{f"d{k}_settle_{t}": v for k in (1, 2, 3) for t, v in res[k]["settle_rel"].items()},
        **{f"d{k}_win{a}_{b}_spread_pt": r2(w[(k, a)].max_minus_min_reachable_pt) for k in (1, 2, 3) for a, b in WINDOWS},
        **{f"d{k}_win{a}_{b}_max_over_min": r3(w[(k, a)].max_over_min_reachable) for k in (1, 2, 3) for a, b in WINDOWS},
        **{f"d{k}_win{a}_{b}_spread_over_limit_pct": r2(w[(k, a)].spread_over_limit * 100) for k in (1, 2, 3) for a, b in WINDOWS},
        **{f"d{k}_mean_turns": r3(res[k]["table_mean_turns"]) for k in (1, 2, 3)},
        **{f"d{k}_sim_max_abs_minus_table_pt": r2(res[k]["sim_max_abs_minus_table_pt"]) for k in (1, 2, 3)},
        **{f"d{k}_mean_squares_stopped": r3(res[k]["table_mean_squares_stopped"]) for k in (1, 2, 3)},
    }
    main_json["rounded"] = rd
    (RES / "a1643_main.json").write_text(json.dumps(main_json, ensure_ascii=False, indent=1), encoding="utf-8")

    s = sims[2]
    pd.DataFrame({"game": np.arange(1, N_GAMES + 1), "turns": s["turns"],
                  "squares_stopped": (s["stops"][:, 1:60] >= 1).sum(axis=1),
                  **{f"stopped_sq{k}": s["stops"][:, k] for k in (d2["top5"][0]["square"], d2["bottom5_reachable"][0]["square"])}}
                 ).to_csv(DATA / "games_plain_two_dice.csv", index=False)

    df = pd.DataFrame(out)
    # 図1：サイコロ1つと2つ
    fig, axes = plt.subplots(2, 1, figsize=(9, 6.2), sharex=True)
    for ax, nd, col in ((axes[0], 1, LIGHT), (axes[1], 2, BLUE)):
        ax.bar(df.square, df[f"d{nd}_table_share"] * 100, color=col, width=0.8, label="表の計算（式どおり）")
        ax.scatter(df.square, df[f"d{nd}_sim_share"] * 100, color=ORANGE, s=8, zorder=3, label="100,000回の遊び")
        lim = res[nd]["limit"] * 100
        ax.axhline(lim, color=INK, ls="--", lw=1)
        ax.text(59.5, lim + 0.8, f"1÷{3.5*nd:g}＝{lim:.2f}%", fontsize=9, ha="right")
        ax.set_ylim(0, 40); ax.set_ylabel("止まる割合（%）")
        ax.set_title(f"サイコロ{'1つ' if nd == 1 else '2つの合計'}", fontsize=11, loc="left")
    axes[0].legend(frameon=False, fontsize=9, loc="upper center", ncol=2)
    axes[1].set_xlabel("マス"); axes[1].set_xlim(0, 60)
    fig.suptitle("無地の盤：マスごとに止まる割合（越えてもよい決まり）", fontsize=13)
    save(fig, "a1643_share.png", SRC)

    # 図2：1÷平均の目 に対する比
    fig, ax = plt.subplots(figsize=(9, 4.2))
    for nd, col, mk in ((1, GRAY, "o"), (2, BLUE, "o"), (3, ORANGE, "^")):
        ax.plot(df.square, df[f"d{nd}_ratio_to_limit"], color=col, marker=mk, ms=3, lw=1,
                label=f"サイコロ{nd}つ（1÷{3.5*nd:g}を1とする）")
    ax.axhline(1, color=INK, ls="--", lw=0.8)
    ax.set_ylim(0, None); ax.set_xlim(0, 60)
    ax.set_xlabel("マス"); ax.set_ylabel("止まる割合÷（1÷平均の目）")
    ax.set_title("止まる割合を、行き着く値（1÷平均の目）で割った比（表の計算）")
    ax.legend(frameon=False, fontsize=9)
    save(fig, "a1643_ratio.png", SRC)

    # 図3：区間ごとの差（いちばん高い−いちばん低い、止まれるマスだけ）
    fig, ax = plt.subplots(figsize=(9, 4.2))
    x = np.arange(len(WINDOWS)); bw = 0.27
    for j, (nd, col) in enumerate(((1, LIGHT), (2, BLUE), (3, ORANGE))):
        v = win[win.dice == nd].max_minus_min_reachable_pt.values
        bars = ax.bar(x + (j - 1) * bw, v, bw, color=col, label=f"サイコロ{nd}つ")
        for rect, val in zip(bars, v):
            ax.text(rect.get_x() + rect.get_width() / 2, val + 0.2, f"{val:.2f}", ha="center", fontsize=7)
    ax.set_xticks(x); ax.set_xticklabels([f"{a}〜{b}マス" for a, b in WINDOWS])
    ax.set_ylabel("いちばん高い−いちばん低い（ポイント）"); ax.set_ylim(0, None)
    ax.set_title("区間ごとの、止まる割合のいちばん高いマスと低いマスの差（止まれるマスだけ、表の計算）")
    ax.legend(frameon=False, fontsize=9)
    save(fig, "a1643_spread.png", SRC)

    print(json.dumps(rd, ensure_ascii=False, indent=0))
    print("sec", round(time.time() - t0, 1))


if __name__ == "__main__":
    main()
