"""1642 無地の盤をサイコロ1つで進むとき、マスごとに止まる割合はどう波打ち、何マス目から同じになるか（すごろく）

企画71の共通の場：無地の60マスの盤（特別なマスなし）、サイコロ1つ。
上がりの決まりは既定の「ちょうど60」（越える目は動かない）と、比べに「越えてもよい」。
止まる割合＝1回の遊びでそのマスに1回以上止まった遊びの割合。無地の盤は前にしか進まないので、
1回の遊びで同じマスに2回止まることはなく、止まる割合と止まった回数の平均は同じになる。
状態の移り変わりの表（式どおり）と100,000回の遊び（seed 1642）で数える。
"""
import json
import time

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from common import DATA, RES, BLUE, ORANGE, GRAY, INK, LIGHT, GREEN, save
from a1642_board import make_board, table, summarize_pmf, simulate

SEED = 1642
N_GAMES = 100_000
LIMIT = 2 / 7               # 平均の目3.5の逆数
THRESH = [1.0, 0.5, 0.1, 0.01]   # ポイント
SRC = "出典：架空のすごろく盤（作成者が置いた無地の60マス。表は式どおり、遊びは乱数 seed 1642 で100,000回）"
RULE_JA = {"exact": "ちょうど60", "over": "越えてもよい"}


def r2(x):
    return float(round(float(x), 2))


def r3(x):
    return float(round(float(x), 3))


def settle_square(u, th_pt, last):
    """k から last までのすべてのマスで |u−2/7| が th_pt ポイントより小さくなる、いちばん小さい k"""
    dev = np.abs(u - LIMIT) * 100
    for k in range(1, last + 1):
        if np.all(dev[k:last + 1] < th_pt):
            return k
    return None


def main():
    t0 = time.time()
    rng = np.random.default_rng(SEED)
    board = make_board(60, False, False, False)
    sq = np.arange(1, 60)
    out = {"square": sq}
    res = {}
    sims = {}
    for rule in ("exact", "over"):
        fin, stops = table(board, rule)
        u = stops.copy()                       # u[k]＝マス k に止まる割合（表）
        sim = simulate(board, rule, 1, N_GAMES, rng, track_stops=True)
        st = sim["stops"]
        share = (st[:, 1:60] >= 1).mean(axis=0)
        cnt = st[:, 1:60].mean(axis=0)
        sims[rule] = sim
        out[f"{rule}_table_share"] = u[1:60]
        out[f"{rule}_sim_share"] = share
        out[f"{rule}_sim_mean_count"] = cnt
        out[f"{rule}_table_dev_pt"] = (u[1:60] - LIMIT) * 100
        uu = u[:60]
        last = 59 if rule == "over" else 55
        early = uu[1:21]
        # 波の山と谷（1〜20マス目）
        peaks = [int(k) for k in range(2, 20) if uu[k] > uu[k - 1] and uu[k] > uu[k + 1]]
        troughs = [int(k) for k in range(2, 20) if uu[k] < uu[k - 1] and uu[k] < uu[k + 1]]
        res[rule] = {
            "table_mean_turns": summarize_pmf(fin)["mean"],
            "max_square": int(np.argmax(uu[1:60]) + 1), "max_share": float(uu[1:60].max()),
            "max_square_1_55": int(np.argmax(uu[1:56]) + 1), "max_share_1_55": float(uu[1:56].max()),
            "min_square": int(np.argmin(uu[1:60]) + 1), "min_share": float(uu[1:60].min()),
            "peaks_1_20": peaks, "troughs_1_20": troughs,
            "peak_shares": {str(k): float(uu[k]) for k in peaks}, "trough_shares": {str(k): float(uu[k]) for k in troughs},
            "share_by_square_1_12": {str(k): float(uu[k]) for k in range(1, 13)},
            "settle_square_through": last,
            "settle_square": {f"{t}pt": settle_square(uu, t, last) for t in THRESH},
            "max_abs_dev_pt_21_to_last": float(np.abs(uu[21:last + 1] - LIMIT).max() * 100),
            "end_shares_56_59": {str(k): float(uu[k]) for k in range(56, 60)},
            "sim_max_abs_minus_table_pt": float(np.abs(share - u[1:60]).max() * 100),
            "sim_share_equals_mean_count": bool(np.array_equal(share, cnt)),
            "sim_truncated": sim["truncated"],
            "sim_mean_turns": float(sim["turns"].mean()),
            "sim_mean_squares_stopped": float((st[:, 1:60] >= 1).sum(axis=1).mean()),
            "table_mean_squares_stopped": float(u[1:60].sum()),
        }
    pd.DataFrame(out).to_csv(RES / "stop_share_by_square.csv", index=False, float_format="%.8f")

    ex, ov = res["exact"], res["over"]
    main_json = {"limit_2_over_7": LIMIT, "exact": ex, "over": ov, "n_games_per_rule": N_GAMES, "seed": SEED,
                 "same_share_1_55_both_rules": bool(np.allclose(out["exact_table_share"][:55], out["over_table_share"][:55], atol=1e-12))}
    main_json["rounded"] = {
        "limit_pct": r2(LIMIT * 100),
        "max_square_1_55": ex["max_square_1_55"], "max_pct_1_55": r2(ex["max_share_1_55"] * 100),
        "max_square_1_59": ex["max_square"], "max_pct_1_59": r2(ex["max_share"] * 100),
        "min_square": ex["min_square"], "min_pct": r2(ex["min_share"] * 100),
        **{f"sq{k}_pct": r2(v * 100) for k, v in ex["share_by_square_1_12"].items()},
        **{f"exact_end_sq{k}_pct": r2(v * 100) for k, v in ex["end_shares_56_59"].items()},
        **{f"over_end_sq{k}_pct": r2(v * 100) for k, v in ov["end_shares_56_59"].items()},
        **{f"exact_settle_{k}": v for k, v in ex["settle_square"].items()},
        **{f"over_settle_{k}": v for k, v in ov["settle_square"].items()},
        "peak_squares_1_20": ex["peaks_1_20"], "trough_squares_1_20": ex["troughs_1_20"],
        **{f"peak_sq{k}_pct": r2(v * 100) for k, v in ex["peak_shares"].items()},
        **{f"trough_sq{k}_pct": r2(v * 100) for k, v in ex["trough_shares"].items()},
        "max_abs_dev_21_to_55_pt": r3(ex["max_abs_dev_pt_21_to_last"]),
        "exact_sim_max_abs_minus_table_pt": r2(ex["sim_max_abs_minus_table_pt"]),
        "over_sim_max_abs_minus_table_pt": r2(ov["sim_max_abs_minus_table_pt"]),
        "exact_mean_squares_stopped": r3(ex["table_mean_squares_stopped"]),
        "over_mean_squares_stopped": r3(ov["table_mean_squares_stopped"]),
        "exact_mean_turns": r3(ex["table_mean_turns"]), "over_mean_turns": r3(ov["table_mean_turns"]),
    }
    (RES / "a1642_main.json").write_text(json.dumps(main_json, ensure_ascii=False, indent=1), encoding="utf-8")

    # data：遊びごとの番の数・止まったマスの数（ちょうど60）
    s = sims["exact"]
    pd.DataFrame({"game": np.arange(1, N_GAMES + 1), "turns": s["turns"], "rolls": s["rolls"],
                  "squares_stopped": (s["stops"][:, 1:60] >= 1).sum(axis=1),
                  "stopped_sq6": s["stops"][:, 6], "stopped_sq1": s["stops"][:, 1]}).to_csv(
        DATA / "games_plain_exact.csv", index=False)

    df = pd.DataFrame(out)
    # 図1：マスごとの止まる割合
    fig, ax = plt.subplots(figsize=(9, 4.2))
    ax.bar(df.square, df.exact_table_share * 100, color=BLUE, width=0.8, label="表の計算（式どおり）")
    ax.scatter(df.square, df.exact_sim_share * 100, color=ORANGE, s=9, zorder=3, label="100,000回の遊び")
    ax.axhline(LIMIT * 100, color=INK, ls="--", lw=1)
    ax.text(30, LIMIT * 100 + 1.0, f"1÷3.5＝{LIMIT*100:.2f}%", fontsize=9)
    ax.set_xlabel("マス"); ax.set_ylabel("止まる割合（%）"); ax.set_ylim(0, 56); ax.set_xlim(0, 60)
    ax.set_title("無地の盤・サイコロ1つ：マスごとに止まる割合（ちょうど60で上がる）")
    ax.legend(frameon=False, fontsize=9, loc="upper center")
    save(fig, "a1642_share.png", SRC)

    # 図2：2/7 からの離れ（対数）
    fig, ax = plt.subplots(figsize=(9, 4.2))
    for rule, col, mk in (("exact", BLUE, "o"), ("over", ORANGE, "x")):
        d = np.abs(df[f"{rule}_table_dev_pt"].values)
        d = np.where(d < 1e-9, np.nan, d)   # 表の計算の打ち切り（1e-12）より細かい値は描かない
        ax.scatter(df.square, d, color=col, s=14, marker=mk, label=f"{RULE_JA[rule]}で上がる")
    for t in (1.0, 0.1, 0.01):
        ax.axhline(t, color=GRAY, lw=0.7, ls=":")
        ax.text(0.5, t * 1.12, f"{t}ポイント", fontsize=8, color=GRAY)
    ax.set_yscale("log"); ax.set_xlim(0, 60)
    ax.set_xlabel("マス"); ax.set_ylabel("1÷3.5 からの離れ（ポイント、対数）")
    ax.set_title("止まる割合の1÷3.5からの離れ：波はマスごとに小さくなる（表の計算）")
    ax.legend(frameon=False, fontsize=9)
    save(fig, "a1642_dev.png", SRC)

    # 図3：上がりの手前
    fig, ax = plt.subplots(figsize=(8, 4.0))
    ks = np.arange(48, 60)
    w = 0.4
    ax.bar(ks - w / 2, df.exact_table_share.values[ks - 1] * 100, w, color=BLUE, label="ちょうど60で上がる（既定）")
    ax.bar(ks + w / 2, df.over_table_share.values[ks - 1] * 100, w, color=LIGHT, label="越えてもよい")
    ax.axhline(LIMIT * 100, color=INK, ls="--", lw=1)
    ax.set_xticks(ks); ax.set_xlabel("マス"); ax.set_ylabel("止まる割合（%）"); ax.set_ylim(0, None)
    ax.set_title("上がりの手前のマス：ちょうど60の決まりで止まる割合が上がる")
    ax.legend(frameon=False, fontsize=9, loc="upper left")
    save(fig, "a1642_end.png", SRC)

    print(json.dumps(main_json["rounded"], ensure_ascii=False, indent=1))
    print({k: (res[k]["peaks_1_20"], res[k]["troughs_1_20"]) for k in res})
    print("sec", round(time.time() - t0, 1))


if __name__ == "__main__":
    main()
