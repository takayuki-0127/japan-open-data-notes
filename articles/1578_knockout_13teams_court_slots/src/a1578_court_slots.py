"""1578 参加が16チームから13チームに減ると、試合の数は15から12に減るが、コート4面で全部が終わるまでの時間枠の数は減るのか
企画65の共通の場：1回負けたら終わりの方式。1試合は1つの時間枠、次の回は前の回が全部終わってから。13チームは16の枠に3つの1回戦のない枠。seed 1578
"""
import json, time, math
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from common import save, DATA, RES, BLUE, ORANGE, GRAY, INK, LIGHT, GREEN

SEED = 1578
REPS = 20000
COURTS = [2, 4, 8]
SWEEP_N = list(range(9, 33))
SWEEP_C = list(range(1, 9))
DUR_SD = [0.2, 0.4]
DUR_MIN = 0.5
SRC = "出典：架空の大人の大会の組み合わせ表（作成者が置いた決まり、試合の長さの振れは乱数、seed 1578）"


def bracket(n):
    """n チームの1回負けたら終わりの表。枠の数は2の累乗に切り上げ、空いた枠（1回戦のない枠）は
    1回戦の組を番号のビットを逆に並べた順に選んで散らす（16の枠で3つなら、山1・山3・山2に1つずつ）。
    返り値：回ごとの試合のリスト。試合は (回, 番号, 前の試合1, 前の試合2)。前の試合が None ならその側は最初から来ている"""
    size = 1 << math.ceil(math.log2(n))
    pairs = size // 2
    bits = int(math.log2(pairs)) if pairs > 1 else 0
    order = sorted(range(pairs), key=lambda i: int(format(i, f"0{bits}b")[::-1], 2) if bits else 0)
    byes = set(order[: size - n])
    rounds, prev = [], []
    r1 = []
    for j in range(pairs):
        r1.append(None if j in byes else (1, j, None, None))
    rounds.append([m for m in r1 if m is not None])
    prev = r1
    r = 2
    while len(prev) > 1:
        cur = []
        for j in range(len(prev) // 2):
            cur.append((r, j, prev[2 * j], prev[2 * j + 1]))
        rounds.append(cur)
        prev = cur
        r += 1
    return rounds


def games_by_round(n):
    return [len(x) for x in bracket(n)]


def slots_barrier(n, c):
    """次の回は前の回が全部終わってから（共通の場）：回ごとに ceil(試合の数÷面の数) 枠（式どおり）"""
    return sum(math.ceil(g / c) for g in games_by_round(n))


def schedule_unit(n, c, barrier=True):
    """長さ1枠の試合を、空いた面に回の早い順・番号の順に入れる。barrier=False は、
    前の回が全部終わるのを待たず、その試合の2チームがそろったら入れる（共通の場から変えた確かめ）。
    返り値：試合ごとの (回, 番号, 枠, 面) のリスト"""
    rounds = bracket(n)
    allm = [m for rr in rounds for m in rr]
    done = {}
    out = []
    t = 0
    round_end = {0: 0}
    while len(done) < len(allm):
        t += 1
        ready = []
        for m in allm:
            if m in done:
                continue
            ok = all((f is None) or (f in done and done[f] < t) for f in (m[2], m[3]))
            if barrier and m[0] > 1:
                ok = ok and all(mm in done and done[mm] < t for mm in rounds[m[0] - 2])
            if ok:
                ready.append(m)
        ready.sort(key=lambda m: (m[0], m[1]))
        for k, m in enumerate(ready[:c]):
            done[m] = t
            out.append((m[0], m[1], t, k + 1))
    return out


def sim_random(n, c, dur, barrier=True):
    """試合の長さが振れるとき（dur：試合ごとの長さ、(回数, 試合の数)）。空いた面ができたら、
    入れられる試合を回の早い順・番号の順に入れる。返り値：全部が終わるまでの時間（1枠＝平均の試合の長さ）"""
    rounds = bracket(n)
    allm = [m for rr in rounds for m in rr]
    idx = {m: i for i, m in enumerate(allm)}
    reps = dur.shape[0]
    total = np.zeros(reps)
    for rep in range(reps):
        d = dur[rep]
        fin = {}
        courts = [0.0] * c
        if barrier:
            start = 0.0
            for rr in rounds:
                courts = [start] * c
                for m in rr:
                    k = min(range(c), key=lambda i: courts[i])
                    courts[k] += d[idx[m]]
                start = max(courts)
            total[rep] = start
        else:
            left = list(allm)
            now = 0.0
            while left:
                free = [i for i in range(c) if courts[i] <= now + 1e-12]
                ready = [m for m in left if all((f is None) or (f in fin and fin[f] <= now + 1e-12) for f in (m[2], m[3]))]
                ready.sort(key=lambda m: (m[0], m[1]))
                for k, m in zip(free, ready):
                    courts[k] = now + d[idx[m]]
                    fin[m] = courts[k]
                    left.remove(m)
                nxt = [x for x in courts if x > now + 1e-12]
                if not nxt:
                    break
                now = min(nxt)
            total[rep] = max(fin.values())
    return total


def r(v, k=3):
    return round(float(v), k)


def main():
    t0 = time.time()
    rng = np.random.default_rng(SEED)
    # ① 16 と 13 の、面の数ごとの枠の数（式どおり）
    rows = []
    for n in (16, 13):
        g = games_by_round(n)
        for c in COURTS:
            s = slots_barrier(n, c)
            su = schedule_unit(n, c, barrier=False)
            s_relax = max(x[2] for x in su)
            rows.append({"teams": n, "courts": c, "games_total": sum(g), "games_by_round": "-".join(map(str, g)),
                         "slots_by_round": "-".join(str(math.ceil(x / c)) for x in g),
                         "slots_barrier": s, "court_use_pct_barrier": r(sum(g) / (s * c) * 100, 1),
                         "empty_court_slots_barrier": s * c - sum(g),
                         "slots_no_wait": s_relax, "court_use_pct_no_wait": r(sum(g) / (s_relax * c) * 100, 1),
                         "rounds": len(g)})
    main_df = pd.DataFrame(rows)
    main_df.to_csv(RES / "slots_16_vs_13.csv", index=False)

    # ② 9〜32チーム×1〜8面（式どおり、と待たない置き方）
    sw = []
    for n in SWEEP_N:
        g = games_by_round(n)
        for c in SWEEP_C:
            su = schedule_unit(n, c, barrier=False)
            sw.append({"teams": n, "courts": c, "games_total": sum(g), "round1_games": g[0], "rounds": len(g),
                       "slots_barrier": slots_barrier(n, c), "slots_no_wait": max(x[2] for x in su)})
    sweep = pd.DataFrame(sw)
    sweep.to_csv(RES / "sweep_teams_courts.csv", index=False)

    # ③ 試合の長さが振れるとき（平均1枠、標準偏差0.2・0.4の正規、0.5枠未満は0.5枠）。2万回
    rnd = []
    for sd in DUR_SD:
        dur = np.maximum(rng.normal(1.0, sd, (REPS, 15)), DUR_MIN)   # 試合の番号ごとに同じ長さを両方の人数で使う
        for c in COURTS:
            res = {}
            for n in (16, 13):
                for bar in (True, False):
                    ng = sum(games_by_round(n))
                    tot = sim_random(n, c, dur[:, :ng], barrier=bar)
                    res[(n, bar)] = tot
                    rnd.append({"dur_sd": sd, "courts": c, "teams": n, "rule": "wait_round" if bar else "no_wait",
                                "time_mean": r(tot.mean()), "time_p10": r(np.percentile(tot, 10)),
                                "time_p90": r(np.percentile(tot, 90))})
            for bar in (True, False):
                diff = res[(16, bar)] - res[(13, bar)]
                rnd.append({"dur_sd": sd, "courts": c, "teams": "16-13", "rule": "wait_round" if bar else "no_wait",
                            "time_mean": r(diff.mean()), "time_p10": r(np.percentile(diff, 10)),
                            "time_p90": r(np.percentile(diff, 90)),
                            "share_13_earlier_pct": r((diff > 1e-9).mean() * 100, 2)})
    rand_df = pd.DataFrame(rnd)
    rand_df.to_csv(RES / "random_duration.csv", index=False)

    # data：4面の割り当て表
    recs = []
    for n in (16, 13):
        for bar in (True, False):
            for (rd, j, s, k) in schedule_unit(n, 4, barrier=bar):
                recs.append({"teams": n, "rule": "wait_round" if bar else "no_wait", "round": rd, "match_no": j + 1,
                             "slot": s, "court": k})
    pd.DataFrame(recs).sort_values(["teams", "rule", "slot", "court"], ascending=[False, False, True, True]) \
        .to_csv(DATA / "court4_schedule.csv", index=False)

    # 16→13 で枠が減らない面の数、12チームで減るか
    c4 = sweep[sweep.courts == 4].set_index("teams")
    same_as_16 = [int(n) for n in SWEEP_N if n <= 16 and c4.loc[n, "slots_barrier"] == c4.loc[16, "slots_barrier"]]
    main_js = {
        "seed": SEED, "reps": REPS,
        "games_16": int(c4.loc[16, "games_total"]), "games_13": int(c4.loc[13, "games_total"]),
        "games_by_round_16": games_by_round(16), "games_by_round_13": games_by_round(13),
        "court4": {str(n): main_df[(main_df.teams == n) & (main_df.courts == 4)].iloc[0].to_dict() for n in (16, 13)},
        "teams_with_same_slots_as_16_at_4courts": same_as_16,
        "slots_12_teams_4courts": int(c4.loc[12, "slots_barrier"]),
        "games_12_teams": int(c4.loc[12, "games_total"]),
        "one_team_fewer_same_slots_pct_n10to32": None,

    }
    # 9〜32チームで、1チーム減らしても枠が減らない組の割合（面の数ごと）
    share = {}
    for c in SWEEP_C:
        s = sweep[sweep.courts == c].set_index("teams")["slots_barrier"]
        same = sum(1 for n in range(10, 33) if s[n - 1] == s[n])
        share[str(c)] = r(same / len(range(10, 33)) * 100, 1)
    main_js["one_team_fewer_same_slots_pct_n10to32"] = share
    main_js["no_wait_fewer_than_barrier_pct"] = r((sweep.slots_no_wait < sweep.slots_barrier).mean() * 100, 1)
    sub = sweep[sweep.courts.isin(COURTS)]
    main_js["no_wait_fewer_than_barrier_pct_courts_2_4_8"] = r((sub.slots_no_wait < sub.slots_barrier).mean() * 100, 1)
    main_js["sweep_cases"] = int(len(sweep))
    main_js["schedule_matches_formula_all_cases"] = bool(all(
        max(x[2] for x in schedule_unit(n, c, barrier=True)) == slots_barrier(n, c) for n in SWEEP_N for c in SWEEP_C))
    main_js["no_wait_saving_max"] = int((sweep.slots_barrier - sweep.slots_no_wait).max())

    # 図1：16 と 13 の試合の数と枠の数
    fig, axes = plt.subplots(1, 2, figsize=(9.8, 4.2))
    ax = axes[0]
    ax.bar([0, 1], [15, 12], color=[GRAY, BLUE], width=0.55)
    for x, v in zip([0, 1], [15, 12]):
        ax.text(x, v + 0.2, f"{v}試合", ha="center", fontsize=10)
    ax.set_xticks([0, 1], ["16チーム", "13チーム"]); ax.set_ylim(0, 17); ax.set_ylabel("試合の数")
    ax.set_title("試合の数")
    ax = axes[1]
    w = 0.36
    for i, c in enumerate(COURTS):
        for k, (n, col) in enumerate([(16, GRAY), (13, BLUE)]):
            v = int(main_df[(main_df.teams == n) & (main_df.courts == c)].slots_barrier.iloc[0])
            x = i + (k - 0.5) * w
            ax.bar(x, v, width=w, color=col, label=f"{n}チーム" if i == 0 else None)
            ax.text(x, v + 0.12, str(v), ha="center", fontsize=10)
    ax.set_xticks(range(3), [f"コート{c}面" for c in COURTS]); ax.set_ylim(0, 9.5)
    ax.set_ylabel("全部が終わるまでの時間枠の数"); ax.set_title("時間枠の数（次の回は前の回が終わってから）")
    ax.legend(frameon=False, loc="upper right")
    fig.tight_layout()
    save(fig, "a1578_games_vs_slots.png", SRC + "。枠の数は式どおり")

    # 図2：4面の割り当て
    fig, axes = plt.subplots(1, 2, figsize=(9.8, 3.6), sharey=True)
    colors = {1: LIGHT, 2: BLUE, 3: ORANGE, 4: GREEN, 5: GRAY}
    for ax, n in zip(axes, (16, 13)):
        sch = schedule_unit(n, 4, barrier=True)
        smax = max(x[2] for x in sch)
        for s in range(1, smax + 1):
            for k in range(1, 5):
                ax.add_patch(plt.Rectangle((s - 0.45, k - 0.4), 0.9, 0.8, fill=False, ec=GRAY, lw=0.8, ls=":"))
        for (rd, j, s, k) in sch:
            ax.add_patch(plt.Rectangle((s - 0.45, k - 0.4), 0.9, 0.8, color=colors[rd]))
            ax.text(s, k, {len(bracket(n)): "決勝", len(bracket(n)) - 1: "準決勝"}.get(rd, f"{rd}回戦"), ha="center", va="center", fontsize=8.5,
                    color="white" if rd in (2, 3, 4) else INK)
        ax.set_xlim(0.4, 5.6); ax.set_ylim(0.4, 4.6)
        ax.set_xticks(range(1, 6), [f"{s}枠目" for s in range(1, 6)]); ax.set_yticks(range(1, 5), [f"{k}面" for k in range(1, 5)])
        used = len(sch)
        ax.set_title(f"{n}チーム：{used}試合で{smax}枠（空き{smax * 4 - used}）")
        ax.invert_yaxis()
    fig.tight_layout()
    save(fig, "a1578_court4_grid.png", SRC + "。点線の枠は空いたコート")

    # 図3：チームの数と枠の数（2・4・8面）
    fig, ax = plt.subplots(figsize=(8.6, 4.4))
    for c, col in zip(COURTS, [ORANGE, BLUE, GREEN]):
        s = sweep[sweep.courts == c]
        ax.step(s.teams, s.slots_barrier, where="mid", color=col, lw=2, label=f"コート{c}面")
    ax.axvline(13, color=GRAY, lw=0.8, ls="--"); ax.axvline(16, color=GRAY, lw=0.8, ls="--")
    ax.set_xlabel("参加チームの数"); ax.set_ylabel("全部が終わるまでの時間枠の数")
    ax.set_ylim(0, 18); ax.set_xticks(range(9, 33, 1), [str(x) if x % 2 == 1 or x in (16, 32) else "" for x in range(9, 33)])
    ax.set_title("参加チームの数ごとの時間枠の数（次の回は前の回が終わってから）")
    ax.legend(frameon=False, loc="upper left")
    fig.tight_layout()
    save(fig, "a1578_slots_by_teams.png", SRC + "。式どおり。点線は13チームと16チーム")


    with open(RES / "a1578_main.json", "w", encoding="utf-8") as f:
        json.dump(main_js, f, ensure_ascii=False, indent=1, default=lambda o: o.item() if hasattr(o, "item") else str(o))
    print(json.dumps(main_js, ensure_ascii=False, default=str)[:3000])
    print(main_df.to_string()); print(rand_df.to_string())
    print("sec", round(time.time() - t0, 1))


if __name__ == "__main__":
    main()
