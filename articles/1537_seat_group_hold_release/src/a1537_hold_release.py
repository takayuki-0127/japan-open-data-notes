"""1537 団体のために中央の区画の前3列（42席）を押さえておき、使わなかった分を売り出しの何日前に戻すかで、戻した席のうち売れ残る割合はどれだけ違うのか？（架空のデータ）

企画62 の共通の場（架空のホール20列×30席、左8・中14・右8の3区画、組の人数の割合1人25%・2人45%・3人10%・4人20%、
来る人の合計は平均660人で組の数はでたらめに来るときの振れ方、売り出しは30日間で初日に2割・残りの8割が2〜30日に同じ割合、来る順はでたらめ）。
中の区画の1〜3列（42席）を団体のために押さえ、団体が使った席（基本は1列目の14席）を除く分を、売り出しの d 日前に戻す。
1公演を1万回。
"""
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from common import RES, DATA, save, BLUE, ORANGE, GRAY, INK, LIGHT, GREEN
from seatsim import make_groups, make_days, simulate, SEATS

SEED = 1537
SRC = "出典：架空のホールの指定席（作成者が置いた組の人数・来る人の数・売り出しの日・席の選び方からの乱数、seed 1537）"
R = 10000
ROWS, SALE_DAYS = 20, 30
HOLD_ROWS, HOLD_COLS = 3, (8, 22)  # 1〜3列、左から9〜22番目の席（中の区画）
D_LIST = [29, 20, 10, 5, 3, 2, 1]
D_ROBUST = [5, 2, 1]
BASE_RATIO, BASE_USED = 1.1, 14


def r2(x, n=2):
    return round(float(x), n)


def arrivals(ratio, seed):
    rng = np.random.default_rng(seed)
    g, offs = make_groups(rng, R, ratio * ROWS * SEATS)
    days = make_days(rng, len(g), SALE_DAYS)
    rep = np.repeat(np.arange(R), np.diff(offs))
    order = np.lexsort((np.arange(len(g)), days, rep))  # 公演ごとに売り出しの日の順（同じ日の中は来た順のまま）
    return g[order], days[order], offs, rep


def layout(used):
    init = np.zeros((ROWS, SEATS), dtype=np.int64); mask = np.zeros((ROWS, SEATS), dtype=bool)
    c0, c1 = HOLD_COLS
    init[:HOLD_ROWS, c0:c1] = 2
    ur = used // (c1 - c0)
    init[:ur, c0:c1] = 1          # 団体が使った席
    mask[ur:HOLD_ROWS, c0:c1] = True  # 戻す席
    return init, mask


def run(g, days, offs, rep, used, d):
    init, mask = layout(used)
    rel_day = SALE_DAYS + 1 - d  # この日の初めに戻す（残りの売り出しは d 日）
    rel_at = np.bincount(rep[days < rel_day], minlength=R).astype(np.int64)
    res = simulate(ROWS, g, offs, init_occ=init, release_at=rel_at, release_mask=mask)
    nret = int(mask.sum())
    sizes = np.arange(1, 5)
    after = np.bincount(rep[days >= rel_day], weights=g[days >= rel_day], minlength=R)
    came = res["came"]; balk = res["balk"]
    return {"used": used, "returned_seats": nret, "d": d,
            "released_unsold_pct": r2(res["rel_unsold"].mean() / nret * 100, 2),
            "released_unsold_seats": r2(res["rel_unsold"].mean(), 3),
            "released_any_unsold_pct": r2((res["rel_unsold"] > 0).mean() * 100, 2),
            "persons_after_release": r2(after.mean(), 2),
            "fill_pct_incl_group": r2((res["sold"].mean() + used) / (ROWS * SEATS) * 100, 3),
            "sold_to_groups": r2(res["sold"].mean(), 2),
            "balked_groups_pct": r2(balk.sum() / came.sum() * 100, 2),
            "balked_groups": r2(balk.sum(1).mean(), 3),
            "balked_could_sit_in_hold": r2(res["could"].mean(), 3)}, res


def nohold(g, offs, ratio):
    res = simulate(ROWS, g, offs)
    came = res["came"]; balk = res["balk"]
    return {"ratio": ratio, "fill_pct": r2(res["sold"].mean() / (ROWS * SEATS) * 100, 3),
            "sold_to_groups": r2(res["sold"].mean(), 2),
            "balked_groups_pct": r2(balk.sum() / came.sum() * 100, 2), "balked_groups": r2(balk.sum(1).mean(), 3)}


def main():
    g, days, offs, rep = arrivals(BASE_RATIO, SEED)
    base_rows = []
    for d in D_LIST:
        o, res = run(g, days, offs, rep, BASE_USED, d)
        o["ratio"] = BASE_RATIO; base_rows.append(o)
        if d == 2:
            a, b = offs[0], offs[1]
            pd.DataFrame({"order": np.arange(1, b - a + 1), "day": days[a:b], "size": g[a:b],
                          "row": np.where(res["out_r"][a:b] >= 0, res["out_r"][a:b] + 1, -1),
                          "first_seat": np.where(res["out_j"][a:b] >= 0, res["out_j"][a:b] + 1, -1)}).to_csv(
                DATA / "groups_example_d2.csv", index=False)
    base = pd.DataFrame(base_rows)
    base.to_csv(RES / "by_day.csv", index=False)
    nh = {str(BASE_RATIO): nohold(g, offs, BASE_RATIO)}

    rob = []
    for i, ratio in enumerate([1.0, 1.3]):
        g2, d2, o2, rp2 = arrivals(ratio, SEED * 10 + i + 1)
        nh[str(ratio)] = nohold(g2, o2, ratio)
        for d in D_ROBUST:
            o, _ = run(g2, d2, o2, rp2, BASE_USED, d); o["ratio"] = ratio; rob.append(o)
    for used in (0, 28):
        for d in D_ROBUST:
            o, _ = run(g, days, offs, rep, used, d); o["ratio"] = BASE_RATIO; rob.append(o)
    for o in base_rows:
        if o["d"] in D_ROBUST:
            rob.append(dict(o))
    rob = pd.DataFrame(rob).sort_values(["ratio", "used", "d"], ascending=[True, True, False])
    rob.to_csv(RES / "robust.csv", index=False)
    (RES / "a1537_main.json").write_text(json.dumps({"base_by_day": base_rows, "no_hold": nh, "reps": R, "seed": SEED},
                                                    ensure_ascii=False, indent=1))

    # 図1：戻した席のうち売れ残った割合
    fig, ax = plt.subplots(figsize=(6.8, 3.9))
    lab = [f"{d}日前" for d in D_LIST]
    ax.bar(lab, base.released_unsold_pct, color=[BLUE if d > 3 else ORANGE for d in D_LIST])
    for x, v in enumerate(base.released_unsold_pct):
        ax.text(x, v, f"{v:.2f}%", ha="center", va="bottom", fontsize=8.5)
    ax.set_ylim(0, 45); ax.set_ylabel("戻した28席のうち売れ残った割合（%）")
    ax.set_xlabel("押さえた席を戻した時期（30日間の売り出しの終わりから）")
    ax.set_title("戻した席のうち売れ残った割合（来る人＝席の1.1倍、1万回の平均）")
    save(fig, "a1537_unsold_by_day.png", SRC)

    # 図2：座れずに帰った組（1公演あたり）と、そのうち押さえた席が空いていれば座れた組
    fig, ax = plt.subplots(figsize=(6.8, 3.9))
    x = np.arange(len(D_LIST))
    ax.bar(x, base.balked_groups, color=LIGHT, label="座れずに帰った組")
    ax.bar(x, base.balked_could_sit_in_hold, color=ORANGE, label="そのうち、押さえた席が空いていれば座れた組")
    for xi, v, c in zip(x, base.balked_groups, base.balked_could_sit_in_hold):
        ax.text(xi, v, f"{v:.2f}", ha="center", va="bottom", fontsize=8.5)
        if c >= 3:
            ax.text(xi, c - 0.6, f"{c:.2f}", ha="center", va="top", fontsize=8, color="white")
        else:
            ax.text(xi, c + 0.3, f"{c:.2f}", ha="center", va="bottom", fontsize=8, color=ORANGE)
    ax.set_xticks(x, lab); ax.set_ylim(0, 45)
    ax.set_ylabel("1公演あたりの組の数"); ax.set_xlabel("押さえた席を戻した時期")
    ax.set_title("座れずに帰った組（来る人＝席の1.1倍、1万回の平均）")
    ax.legend(frameon=False, fontsize=8.5, loc="upper left")
    save(fig, "a1537_balked_by_day.png", SRC)

    # 図3：確かめ（来る人の倍率・団体が使った席）
    fig, ax = plt.subplots(figsize=(9.0, 4.2))
    cases = [(1.0, 14, "来る人1.0倍・戻す28席"), (1.1, 14, "1.1倍・28席（基本）"), (1.3, 14, "1.3倍・28席"),
             (1.1, 0, "1.1倍・42席"), (1.1, 28, "1.1倍・14席")]
    w = 0.16; cols = [LIGHT, BLUE, INK, GREEN, ORANGE]
    for ci, ((ratio, used, name), c) in enumerate(zip(cases, cols)):
        v = [rob[(rob.ratio == ratio) & (rob.used == used) & (rob.d == d)].released_unsold_pct.iloc[0] for d in D_ROBUST]
        xs = np.arange(len(D_ROBUST)) + (ci - 2) * w
        ax.bar(xs, v, w, color=c, label=name)
        for xi, vi in zip(xs, v):
            ax.text(xi, vi, f"{vi:.2f}", ha="center", va="bottom", fontsize=6.8)
    ax.set_xticks(np.arange(len(D_ROBUST)), [f"{d}日前" for d in D_ROBUST]); ax.set_ylim(0, 80)
    ax.set_ylabel("戻した席のうち売れ残った割合（%）"); ax.set_xlabel("押さえた席を戻した時期")
    ax.set_title("来る人の倍率と戻す席の数を変えた確かめ（1万回の平均）")
    ax.legend(frameon=False, fontsize=8, loc="upper left")
    save(fig, "a1537_robust.png", SRC)
    print(base.to_string()); print(rob.to_string()); print(nh)


if __name__ == "__main__":
    main()
