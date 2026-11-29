"""1541 1列30席を区切る通路の位置を変えて、区画を10席ずつ・15席ずつ・30席1つにすると、売れ残る席はどれだけ変わるか
架空のホール（企画62 の共通の場）。seed 1541"""
import json, time
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from common import save, RES, DATA, BLUE, ORANGE, GRAY, INK, LIGHT, GREEN
import a1541_hall as hall

SEED = 1541
R_MAIN = 10000
R_GRID = 1000
LAYOUTS = [((8, 14, 8), "8・14・8席（共通の場）"), ((10, 10, 10), "10席ずつ"), ((15, 15), "15席ずつ"), ((30,), "30席1つ")]
MIXES = [("基本の組（1人25%・2人45%・3人10%・4人20%）", hall.PROBS),
         ("1人の客がいない（2人60%・3人13.33%・4人26.67%）", np.array([0.0, 0.45, 0.10, 0.20]) / 0.75),
         ("2人と4人の組だけ（2人60%・4人40%）", np.array([0.0, 0.6, 0.0, 0.4]))]
SRC = "出典：架空のホール600席（作成者が置いた乱数、seed 1541）"


def run(sections, seed=SEED, R=R_MAIN, persons=hall.BASE_PERSONS, probs=hall.PROBS):
    rng = np.random.default_rng(seed)        # 区画の置き方どうしで同じ乱数（同じ客）を使う
    n, G = hall.draw_arrivals(rng, R, persons, probs)
    H = hall.Hall(R, sections)
    ar = np.arange(R)
    fail = np.zeros((R, 5))
    first4 = np.full(R, np.nan)              # 4人の組が初めて座れなかったときの、売れていた席
    for k in range(G.shape[1]):
        for g in range(1, 5):
            reps = ar[G[:, k] == g]
            if len(reps) == 0:
                continue
            has, st, _ = H.best(reps, g)
            H.take(reps[has], st[has], g)
            rf = reps[~has]
            fail[rf, g] += 1
            if g == 4 and len(rf):
                nf = rf[np.isnan(first4[rf])]
                first4[nf] = (H.free[nf] == 0).sum(1)
    unsold = (H.free == 1).sum(1)
    return dict(unsold=unsold, fail=fail, first4=first4, free=H.free)


def r4(x):
    return float(round(float(x), 4))


def summ(o):
    f = o["fail"].mean(0)
    return dict(unsold_seats=r4(o["unsold"].mean()), unsold_pct=r4(o["unsold"].mean() / 6), fill_rate_pct=r4(100 - o["unsold"].mean() / 6),
                unsold_min=int(o["unsold"].min()),
                unsold_p90=r4(np.percentile(o["unsold"], 90)),
                fail_1=r4(f[1]), fail_2=r4(f[2]), fail_3=r4(f[3]), fail_4=r4(f[4]),
                fail_persons=r4((o["fail"] * np.arange(5)).sum(1).mean()),
                sold_at_first_fail4=r4(np.nanmean(o["first4"])) if np.isfinite(o["first4"]).any() else None,
                perf_with_fail4_pct=r4(100 * np.isfinite(o["first4"]).mean()))


def main():
    t0 = time.time()
    rows = []
    maps = {}
    for mi, (mname, probs) in enumerate(MIXES):
        for sec, lname in LAYOUTS:
            R = R_MAIN if mi != 1 else R_GRID
            o = run(sec, seed=SEED + mi, R=R, probs=probs)
            if mi == 2:
                maps[sec] = o["free"][0].copy()
            rows.append(dict(mix=mname, layout=lname, sections="-".join(map(str, sec)), repeats=R, **summ(o)))
    main_tab = pd.DataFrame(rows)
    main_tab.to_csv(RES / "layouts_by_mix.csv", index=False)

    grid = []
    for mi, (mname, probs) in enumerate(MIXES):
        for di, mult in enumerate([0.9, 1.3]):
            for sec, lname in LAYOUTS:
                o = run(sec, seed=SEED + 1000 + 10 * mi + di, R=R_GRID, persons=600 * mult, probs=probs)
                s = summ(o)
                grid.append(dict(mix=mname, demand_x_seats=mult, layout=lname, unsold_seats=s["unsold_seats"], fail_persons=s["fail_persons"]))
    grid = pd.DataFrame(grid)
    grid.to_csv(RES / "grid_demand.csv", index=False)

    # 例：2人と4人の組だけの置き方の、1公演目の売り出しの終わり
    recs = []
    for sec, lname in LAYOUTS:
        fr = maps[sec]
        recs.append(pd.DataFrame(dict(layout=lname, row=np.repeat(np.arange(1, 21), 30), seat=np.tile(np.arange(1, 31), 20), empty=fr)))
    pd.concat(recs).to_csv(DATA / "example_perf_even_groups.csv", index=False)

    base = main_tab[main_tab.mix == MIXES[0][0]].set_index("layout")
    even = main_tab[main_tab.mix == MIXES[2][0]].set_index("layout")
    g_base = grid[grid["mix"] == MIXES[0][0]]
    main = dict(
        setting=dict(seats=600, rows=20, seats_per_row=30, mean_persons=660, group_share_base={"1": 0.25, "2": 0.45, "3": 0.10, "4": 0.20},
                     repeats=R_MAIN, repeats_no_single_and_grid=R_GRID, seed=SEED),
        layouts_by_mix=main_tab.to_dict(orient="records"),
        base_range=dict(unsold_min=r4(base.unsold_seats.min()), unsold_max=r4(base.unsold_seats.max()),
                        fail_persons_min=r4(base.fail_persons.min()), fail_persons_max=r4(base.fail_persons.max())),
        even_only=dict(unsold_15=r4(even.loc["15席ずつ", "unsold_seats"]), unsold_10=r4(even.loc["10席ずつ", "unsold_seats"]),
                       unsold_30=r4(even.loc["30席1つ", "unsold_seats"]), unsold_base=r4(even.loc["8・14・8席（共通の場）", "unsold_seats"]),
                       unsold_15_minus_10=r4(even.loc["15席ずつ", "unsold_seats"] - even.loc["10席ずつ", "unsold_seats"]),
                       odd_sections_15=40),
        example_perf_even_empty={lname: int(maps[sec].sum()) for sec, lname in LAYOUTS},
        grid_base_mix_range=dict(d09_min=r4(g_base[g_base.demand_x_seats == 0.9].unsold_seats.min()), d09_max=r4(g_base[g_base.demand_x_seats == 0.9].unsold_seats.max()),
                                 d13_min=r4(g_base[g_base.demand_x_seats == 1.3].unsold_seats.min()), d13_max=r4(g_base[g_base.demand_x_seats == 1.3].unsold_seats.max()),
                                 d09_spread=r4(g_base[g_base.demand_x_seats == 0.9].unsold_seats.max() - g_base[g_base.demand_x_seats == 0.9].unsold_seats.min()),
                                 d13_spread=r4(g_base[g_base.demand_x_seats == 1.3].unsold_seats.max() - g_base[g_base.demand_x_seats == 1.3].unsold_seats.min()),
                                 d11_spread=r4(base.unsold_seats.max() - base.unsold_seats.min())),
    )
    (RES / "a1541_main.json").write_text(json.dumps(main, ensure_ascii=False, indent=1), encoding="utf-8")

    # 図1：組の人数の割合ごとの、売れ残った席
    fig, ax = plt.subplots(figsize=(8.2, 4.4))
    x = np.arange(len(LAYOUTS))
    cols = [BLUE, GREEN, ORANGE]
    short = ["基本の組", "1人の客がいない", "2人と4人の組だけ"]
    w = 0.26
    for mi in range(3):
        sub = main_tab[main_tab.mix == MIXES[mi][0]]
        vals = sub.unsold_seats.values
        ax.bar(x + (mi - 1) * w, vals, w * 0.92, color=cols[mi], label=short[mi])
        for i, v in enumerate(vals):
            ax.text(x[i] + (mi - 1) * w, v + 0.6, f"{v:.2f}", ha="center", fontsize=7.8)
    ax.set_xticks(x); ax.set_xticklabels([l for _, l in LAYOUTS], fontsize=9.5)
    ax.set_ylabel("売れ残った席（600席のうち、1公演の平均）"); ax.set_ylim(0, main_tab.unsold_seats.max() * 1.15)
    ax.legend(frameon=False, loc="upper left")
    ax.set_title("区画の席の数が効くのは、1人・3人の組がいないとき")
    save(fig, "a1541_unsold_by_layout.png", SRC + "。1公演に来る人数は平均660人。基本の組と2人・4人だけは1万回、1人の客がいないは1,000回の平均")

    # 図2：2人と4人の組だけのときの、1公演目の空き席
    fig, axes = plt.subplots(1, 4, figsize=(11, 4.4))
    for ax, (sec, lname) in zip(axes, LAYOUTS):
        fr = maps[sec]
        edges = np.cumsum((0,) + sec)[1:-1]
        for i in range(600):
            r, s = divmod(i, 30)
            xx = s + int((edges <= s).sum()) * 0.8
            ax.add_patch(plt.Rectangle((xx, -r), 0.9, 0.9, facecolor=(ORANGE if fr[i] else LIGHT), edgecolor="white", lw=0.4))
        ax.set_xlim(-0.5, 32.5); ax.set_ylim(-20.2, 1.2); ax.axis("off")
        ax.set_title(f"{lname}\n空き{int(fr.sum())}席", fontsize=10)
    fig.suptitle("2人と4人の組だけが来た1公演目の、売り出しの終わり（橙＝空き席、上が前の列）", fontsize=12, y=1.03)
    save(fig, "a1541_even_groups_map.png", SRC + "。2人60%・4人40%、来る人数は平均660人")

    # 図3：来る人数を変えたとき（基本の組）
    fig, ax = plt.subplots(figsize=(8.2, 4.2))
    labels = ["0.9倍（540人）", "1.1倍（660人、共通の場）", "1.3倍（780人）"]
    for li, (sec, lname) in enumerate(LAYOUTS):
        v09 = g_base[(g_base.demand_x_seats == 0.9) & (g_base.layout == lname)].unsold_seats.values[0]
        v11 = base.loc[lname, "unsold_seats"]
        v13 = g_base[(g_base.demand_x_seats == 1.3) & (g_base.layout == lname)].unsold_seats.values[0]
        vals = [v09, v11, v13]
        xs = np.arange(3) + (li - 1.5) * 0.2
        ax.bar(xs, vals, 0.18, color=[BLUE, GREEN, ORANGE, GRAY][li], label=lname)
    for di, mult in enumerate([0.9, 1.1, 1.3]):
        if mult == 1.1:
            lo, hi = base.unsold_seats.min(), base.unsold_seats.max()
        else:
            sub = g_base[g_base.demand_x_seats == mult].unsold_seats
            lo, hi = sub.min(), sub.max()
        top = max(hi, 0)
        ax.text(di, top + 2.5, f"{lo:.3f}〜{hi:.3f}席", ha="center", fontsize=9)
    ax.set_xticks(np.arange(3)); ax.set_xticklabels(labels)
    ax.set_ylim(0, 72)
    ax.set_ylabel("売れ残った席（1公演の平均）"); ax.set_xlabel("1公演に来る人数（席の数600に対して）")
    ax.legend(frameon=False, fontsize=8.5, loc="upper right")
    ax.set_title("基本の組では、売れ残りは来る人数で決まり、区画の置き方ではほぼ動かない")
    save(fig, "a1541_demand.png", SRC + "。基本の組。0.9倍・1.3倍は1,000回、1.1倍は1万回の平均")
    print(f"done {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
