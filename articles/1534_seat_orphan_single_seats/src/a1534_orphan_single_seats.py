"""1534 客が好きな並びを選ぶと、1席だけ取り残された空き（両どなりが埋まった席・区画の端の1席）は、売り終わりに全部の席の何%で止まるのか？（架空のデータ）

架空のホール（20列×30席＝600席、各列は通路で左8・中14・右8席の3区画）。組の人数・来る組の数・席の選び方は企画62の共通の場のとおり。
「1席だけの空き」＝同じ列・同じ区画の中で、両どなりが埋まった席か区画の端にある、ほかの空きとつながっていない1席。
"""
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from common import RES, DATA, save, BLUE, ORANGE, GRAY, INK, LIGHT, GREEN
from seatsim import make_groups, simulate_choice, run_lengths, SEATS, ROWS, COLS, SECTIONS

SEED = 1534
SRC = "出典：架空のホールの指定席（作成者が置いた組の人数・来る組・席の選び方からの乱数、seed 1534）"
P_BASE, P_ROB = 10000, 1000
LINES = [480, 360, 240, 180, 120, 90, 60, 30]


def snap_store(store):
    def fn(ids, e, s, sold, t):
        rl = run_lengths(e)
        store.append(pd.DataFrame({"show": ids, "line": s, "remaining": SEATS - sold, "single_seats": rl[:, 1]}))
    return fn


def end_stats(empty, sold, turned, frag, came):
    rl = run_lengths(empty)
    single = rl[:, 1]
    unsold = SEATS - sold
    return {"fill_pct": round(sold.mean() / SEATS * 100, 3),
            "unsold_mean": round(unsold.mean(), 2),
            "single_seats_mean": round(single.mean(), 2),
            "single_pct_of_all": round(single.mean() / SEATS * 100, 3),
            "single_share_of_unsold_pct": round(single.sum() / max(unsold.sum(), 1) * 100, 2),
            "shows_no_single_pct": round((single == 0).mean() * 100, 2),
            "single_p90": round(float(np.quantile(single, 0.9)), 2),
            "single_max": int(single.max()),
            "runs2_mean": round(rl[:, 2].mean(), 3),
            "turned_groups_mean": round(turned.sum(1).mean(), 2),
            "turned_with_seats_left_mean": round(frag.sum(1).mean(), 2),
            "single_groups_came_mean": round(came[:, 1].mean(), 2)}


def by_line(df, n):
    out = []
    for s in LINES:
        d = df[df.line == s]
        out.append({"line_remaining": s, "shows_reached_pct": round(len(d) / n * 100, 2),
                    "remaining_mean": round(d.remaining.mean(), 2),
                    "single_seats_mean": round(d.single_seats.mean(), 2),
                    "single_pct_of_all": round(d.single_seats.mean() / SEATS * 100, 3),
                    "single_share_of_remaining_pct": round(d.single_seats.sum() / d.remaining.sum() * 100, 2)})
    return pd.DataFrame(out)


def main():
    rng = np.random.default_rng(SEED)
    k, coin = make_groups(rng, P_BASE)
    st = []
    empty, sold, turned, frag, came, done = simulate_choice(k, coin, snap=LINES, snap_fn=snap_store(st))
    base_end = end_stats(empty, sold, turned, frag, came)
    base_line = by_line(pd.concat(st, ignore_index=True), P_BASE)
    base_line.to_csv(RES / "by_line.csv", index=False)

    rl0 = run_lengths(empty[:1])
    sec = np.empty(COLS, dtype=object)
    for name, (a, b) in zip(["左", "中", "右"], SECTIONS):
        sec[a:b] = name
    pd.DataFrame([{"row": r + 1, "seat": j + 1, "section": sec[j], "vacant": int(empty[0, r, j])}
                  for r in range(ROWS) for j in range(COLS)]).to_csv(DATA / "show1_end.csv", index=False)

    # 確かめ：席の選び方（好みの振れ）と、来る人の多さ（同じ置き方ごとに 1,000公演）
    ways = [("基本（全員同じ好み）", "best", 0.0), ("好みの振れ0.5列", "noisy", 0.5), ("好みの振れ1列", "noisy", 1.0),
            ("好みの振れ2列", "noisy", 2.0), ("好みの振れ5列", "noisy", 5.0), ("座れる並びからでたらめ", "random", 0.0)]
    rows, lines2 = [], None
    for di, dem in enumerate([0.9, 1.0, 1.1, 1.3]):
        k2, coin2 = make_groups(np.random.default_rng([SEED, 1, di]), P_ROB, demand=dem)
        for i, (name, rule, sg) in enumerate(ways):
            if dem != 1.1 and name not in ("基本（全員同じ好み）", "好みの振れ2列"):
                continue
            st2 = []
            e, s_, tu, fr, ca, dn = simulate_choice(k2, coin2, rule=rule, sigma=sg, rng=np.random.default_rng([SEED, 100 + i, di]),
                                                     snap=LINES, snap_fn=snap_store(st2))
            r = {"demand_ratio": dem, "way": name, "rule": rule, "taste_sd_rows": sg}
            r.update(end_stats(e, s_, tu, fr, ca))
            rows.append(r)
            if dem == 1.1 and name == "好みの振れ2列":
                lines2 = by_line(pd.concat(st2, ignore_index=True), P_ROB)
    rob = pd.DataFrame(rows)
    rob.to_csv(RES / "robust.csv", index=False)
    lines2.to_csv(RES / "by_line_taste2.csv", index=False)

    peak = base_line.loc[base_line.single_seats_mean.idxmax()]
    main_json = {"seed": SEED, "shows": P_BASE, "seats": SEATS, "end": base_end,
                 "peak_line_remaining": int(peak.line_remaining), "peak_single_seats_mean": float(peak.single_seats_mean),
                 "peak_single_pct_of_all": float(peak.single_pct_of_all),
                 "taste2_peak_line_remaining": int(lines2.loc[lines2.single_seats_mean.idxmax()].line_remaining),
                 "taste2_peak_single_seats_mean": float(lines2.single_seats_mean.max()),
                 "robust_d11_single_pct_range": [float(rob[rob.demand_ratio == 1.1].single_pct_of_all.min()),
                                                 float(rob[rob.demand_ratio == 1.1].single_pct_of_all.max())]}
    (RES / "a1534_main.json").write_text(json.dumps(main_json, ensure_ascii=False, indent=1), encoding="utf-8")

    # 図1：売れていく途中の1席だけの空き
    end2 = float(rob[(rob.demand_ratio == 1.1) & (rob.way == "好みの振れ2列")].single_seats_mean.iloc[0])
    fig, ax = plt.subplots(figsize=(9, 4.6))
    xs = np.arange(len(LINES) + 1)
    v1 = list(base_line.single_seats_mean) + [base_end["single_seats_mean"]]
    v2 = list(lines2.single_seats_mean) + [end2]
    ax.plot(xs, v1, marker="o", color=BLUE, label="全員同じ好み（基本、10,000公演）")
    ax.plot(xs, v2, marker="o", color=ORANGE, label="好みが組ごとに振れる（2列、1,000公演）")
    for x_, a, b in zip(xs, v1, v2):
        ax.text(x_, a + 0.6, f"{a:g}", ha="center", fontsize=8.5, color=BLUE)
        ax.text(x_, b + 0.6, f"{b:g}", ha="center", fontsize=8.5, color=ORANGE)
    ax.set_xticks(xs); ax.set_xticklabels([f"残り{s_}" for s_ in LINES] + ["売り終わり"], fontsize=9)
    ax.set_xlabel("売れていく途中（残りの席がその数以下になった最初の時点）")
    ax.set_ylabel("1席だけの空き（席、平均）")
    ax.set_ylim(0, max(v2) * 1.25)
    ax.legend(frameon=False, fontsize=9, loc="upper left")
    ax.set_title("売れていく途中の、1席だけ取り残された空き（来る人は席の1.1倍）")
    save(fig, "a1534_progress.png", SRC)

    # 図2：売り終わりの1席だけの空き（席の選び方ごと、来る人は1.1倍）
    d = rob[rob.demand_ratio == 1.1].reset_index(drop=True)
    fig, ax = plt.subplots(figsize=(9, 4.4))
    y = np.arange(len(d))[::-1]
    ax.barh(y, d.single_pct_of_all, color=[BLUE if r == "best" else ORANGE for r in d.rule])
    for yi, v, u in zip(y, d.single_pct_of_all, d.unsold_mean):
        ax.text(v + 0.15, yi, f"{v:g}%（売れ残り {u:g}席）", va="center", fontsize=9, color=INK)
    ax.set_yticks(y); ax.set_yticklabels(d.way, fontsize=9)
    ax.set_xlim(0, d.single_pct_of_all.max() * 1.45)
    ax.set_xlabel("売り終わりの1席だけの空き（600席に対する%）")
    ax.set_title("席の選び方を変えると（来る人は席の1.1倍、1,000公演）")
    save(fig, "a1534_ways.png", SRC)

    # 図3：来る人の多さ
    fig, ax = plt.subplots(figsize=(8, 4.4))
    dems = [0.9, 1.0, 1.1, 1.3]
    x = np.arange(len(dems))
    for off, name, col in [(-0.2, "基本（全員同じ好み）", BLUE), (0.2, "好みの振れ2列", ORANGE)]:
        v = [float(rob[(rob.demand_ratio == dm) & (rob.way == name)].single_pct_of_all.iloc[0]) for dm in dems]
        ax.bar(x + off, v, 0.4, color=col, label=name)
        for xi, vv in zip(x, v):
            ax.text(xi + off, vv, f"{vv:g}", ha="center", va="bottom", fontsize=9, color=INK)
    ax.set_xticks(x); ax.set_xticklabels([f"席の{dm:g}倍" for dm in dems])
    ax.set_xlabel("来る人数の合計の平均")
    ax.set_ylabel("売り終わりの1席だけの空き（%）")
    ax.legend(frameon=False, fontsize=9)
    ax.set_title("来る人の多さを変えると（1,000公演）")
    save(fig, "a1534_demand.png", SRC)


if __name__ == "__main__":
    main()
