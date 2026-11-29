"""1536 列の数を20から40に増やして席を2倍にし、来る人も2倍にすると、売れ残る席の割合と座れずに帰る組の割合は小さくなるのか？（架空のデータ）

企画62 の共通の場（架空のホール。各列30席を左8・中14・右8の3区画、組の人数の割合1人25%・2人45%・3人10%・4人20%、
来る人の合計は平均で席の数の1.1倍、組の数はでたらめに来るときの振れ方で振れ、来る順はでたらめ。組は座れる並びのうち点の平均がいちばん高い並びを選ぶ）。
列の数だけを10・20・40に変え、来る人は席の数に比例させる。1公演を1万回。
"""
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from common import RES, DATA, save, BLUE, ORANGE, GRAY, INK, LIGHT, GREEN
from seatsim import make_groups, simulate, SEATS

SEED = 1536
SRC = "出典：架空のホールの指定席（作成者が置いた組の人数・来る人の数・席の選び方からの乱数、seed 1536）"
R = 10000
ROWS = [10, 20, 40]
RATIOS = [0.9, 1.0, 1.1, 1.3]
BASE_RATIO = 1.1


def r2(x, n=2):
    return round(float(x), n)


def one(rows, ratio, seed):
    rng = np.random.default_rng(seed)
    seats = rows * SEATS
    g, offs = make_groups(rng, R, ratio * seats)
    res = simulate(rows, g, offs)
    sold = res["sold"]; balk = res["balk"]; came = res["came"]
    unsold = seats - sold
    persons = (came * np.arange(1, 5)).sum(1); bp = (balk * np.arange(1, 5)).sum(1)
    out = {"rows": rows, "seats": seats, "demand_ratio": ratio,
           "persons_mean": r2(persons.mean(), 1), "groups_mean": r2(came.sum(1).mean(), 1),
           "unsold_pct": r2(unsold.mean() / seats * 100, 3), "unsold_seats": r2(unsold.mean(), 3),
           "unsold_pct_sd": r2(unsold.std() / seats * 100, 3),
           "unsold_pct_p90": r2(np.percentile(unsold, 90) / seats * 100, 3),
           "all_sold_share_pct": r2((unsold == 0).mean() * 100, 2),
           "persons_below_seats_share_pct": r2((persons < seats).mean() * 100, 2),
           "iso_seats": r2(res["iso"].mean(), 3),
           "balked_groups_pct": r2(balk.sum() / came.sum() * 100, 2),
           "balked_persons_pct": r2(bp.sum() / persons.sum() * 100, 2),
           "formula_persons_pct": r2(max(0.0, 1 - 1 / ratio) * 100, 2),
           "balked_groups_pct_sd": r2((balk.sum(1) / came.sum(1)).std() * 100, 2)}
    for k in range(4):
        out[f"balked_{k + 1}p_pct"] = r2(balk[:, k].sum() / came[:, k].sum() * 100, 2)
    return out, res, g, offs


def main():
    rows_out, keep = [], {}
    for i, ratio in enumerate(RATIOS):
        for j, rows in enumerate(ROWS):
            o, res, g, offs = one(rows, ratio, SEED * 100 + i * 10 + j)
            rows_out.append(o)
            if ratio == BASE_RATIO and rows in (20, 40):
                keep[rows] = (o, res, g, offs)
    grid = pd.DataFrame(rows_out)
    grid.to_csv(RES / "grid.csv", index=False)

    # 列ごとの売れ残り（基本の1.1倍、20列と40列）
    br = []
    for rows in (20, 40):
        ru = keep[rows][1]["row_unsold"].mean(0)
        for r in range(rows):
            br.append({"rows": rows, "row": r + 1, "unsold_seats": r2(ru[r], 4)})
    pd.DataFrame(br).to_csv(RES / "by_row.csv", index=False)

    # 1回分の組（40列、1回目の公演）
    o, res, g, offs = keep[40]
    a, b = offs[0], offs[1]
    pd.DataFrame({"order": np.arange(1, b - a + 1), "size": g[a:b],
                  "row": np.where(res["out_r"][a:b] >= 0, res["out_r"][a:b] + 1, -1),
                  "first_seat": np.where(res["out_j"][a:b] >= 0, res["out_j"][a:b] + 1, -1)}).to_csv(
        DATA / "groups_40rows_example.csv", index=False)

    base = {str(k): keep[k][0] for k in (20, 40)}
    last = {str(k): r2(keep[k][1]["row_unsold"][:, -1].mean(), 4) for k in (20, 40)}
    back5 = {str(k): r2(keep[k][1]["row_unsold"][:, -5:].sum(1).mean() / keep[k][1]["row_unsold"].sum(1).mean() * 100, 2)
             if keep[k][1]["row_unsold"].sum() > 0 else None for k in (20, 40)}
    main_json = {"base": base, "last_row_unsold_seats": last, "back5_rows_share_of_unsold_pct": back5,
                 "reps": R, "seed": SEED}
    (RES / "a1536_main.json").write_text(json.dumps(main_json, ensure_ascii=False, indent=1))

    # 図1：売れ残る席の割合（来る人の倍率ごと）
    fig, axs = plt.subplots(1, 4, figsize=(11, 3.6))
    for ax, ratio in zip(axs, RATIOS):
        d = grid[grid.demand_ratio == ratio]
        cols = [ORANGE if r == 20 else (BLUE if r == 40 else LIGHT) for r in d.rows]
        ax.bar([str(r) for r in d.rows], d.unsold_pct, color=cols)
        for x, v in enumerate(d.unsold_pct):
            ax.text(x, v, f"{v:.3f}", ha="center", va="bottom", fontsize=8)
        ax.set_ylim(0, max(d.unsold_pct.max() * 1.25, 0.01))
        ax.set_title(f"来る人＝席の{ratio}倍", fontsize=11)
        ax.set_xlabel("列の数（1列30席）")
    axs[0].set_ylabel("売れ残る席の割合（%）")
    fig.suptitle("売れ残る席の割合（1万回の平均）", y=1.03)
    save(fig, "a1536_unsold.png", SRC, y=-0.05)

    # 図2：座れずに帰った組の割合
    fig, axs = plt.subplots(1, 4, figsize=(11, 3.6))
    for ax, ratio in zip(axs, RATIOS):
        d = grid[grid.demand_ratio == ratio]
        cols = [ORANGE if r == 20 else (BLUE if r == 40 else LIGHT) for r in d.rows]
        ax.bar([str(r) for r in d.rows], d.balked_groups_pct, color=cols)
        for x, v in enumerate(d.balked_groups_pct):
            ax.text(x, v, f"{v:.2f}", ha="center", va="bottom", fontsize=8)
        ax.set_ylim(0, max(d.balked_groups_pct.max() * 1.25, 0.5))
        ax.set_title(f"来る人＝席の{ratio}倍", fontsize=11)
        ax.set_xlabel("列の数（1列30席）")
    axs[0].set_ylabel("座れずに帰った組の割合（%）")
    fig.suptitle("座れずに帰った組の割合（1万回の平均）", y=1.03)
    save(fig, "a1536_balked.png", SRC, y=-0.05)

    # 図3：組の人数ごとの帰った割合（1.1倍、20列と40列）
    fig, ax = plt.subplots(figsize=(6.4, 3.8))
    x = np.arange(4); w = 0.38
    for off, rows, c in ((-w / 2, 20, ORANGE), (w / 2, 40, BLUE)):
        v = [base[str(rows)][f"balked_{k}p_pct"] for k in range(1, 5)]
        ax.bar(x + off, v, w, color=c, label=f"{rows}列（{rows * 30}席）")
        for xi, vi in zip(x + off, v):
            ax.text(xi, vi, f"{vi:.2f}", ha="center", va="bottom", fontsize=8)
    ax.set_xticks(x, ["1人", "2人", "3人", "4人"]); ax.set_ylim(0, 12.5)
    ax.set_ylabel("座れずに帰った組の割合（%）"); ax.set_xlabel("組の人数")
    ax.set_title("組の人数ごとの座れずに帰った割合（来る人＝席の1.1倍）")
    ax.legend(frameon=False, fontsize=9, loc="upper left")
    save(fig, "a1536_by_size.png", SRC)
    print(grid.to_string())
    print(json.dumps(main_json, ensure_ascii=False))


if __name__ == "__main__":
    main()
