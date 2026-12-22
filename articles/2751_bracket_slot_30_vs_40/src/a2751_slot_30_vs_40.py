"""2751 試合を決めた時刻に呼ぶ進め方で、枠を30分にするのと40分にするのとで、前の試合が終わらず遅れて始まる試合の割合と終わる時刻はどう変わるのか？（大会の進行表）

企画163の共通の場（場の種2745、1,000大会、64人の勝ち抜き・台8つ）で、時刻を決めて呼ぶ進め方の枠を30分と40分にして、同じ長さの試合で比べる。
遅れて始まる＝始まりが呼ぶ時刻より後（1e-9分を超えて）。わけは、台の前の試合・前の2試合のどちらが呼ぶ時刻に終わっていないかで分ける。
予定の終わり＝10枠×枠の分。終わる時刻の下限＝決勝を呼ぶ時刻（9枠×枠の分）＋決勝の長さ。
確かめ：枠25・35・45・50分、休み15分、場の作り直し（seed 2751×100＋1〜5）。
"""
import json
import time
import numpy as np
import matplotlib.pyplot as plt
from common import (make_field, durations, run_ko, finish, waves, field_check, FIELD_EXPECTED, q_inv,
                    round_half_up, RES, DATA, save, BLUE, ORANGE, GRAY, INK)

NO = 2751
SRC = f"出典：作成者が置いた架空のデータ（記事{NO}）。企画163の共通の場、乱数 seed 2745"
R4 = lambda x, nd=4: round_half_up(x, nd)
EPS = 1e-9
RNAMES = ["1回戦", "2回戦", "3回戦", "4回戦", "準決勝", "決勝"]


def stats(x):
    return {"mean": R4(x.mean()), "sd": R4(x.std()), "min": R4(x.min()), "q10": R4(q_inv(x, .1)), "q50": R4(q_inv(x, .5)),
            "q90": R4(q_inv(x, .9)), "max": R4(x.max())}


def one(D, slot, rest=0.0):
    """枠 slot 分で流し、遅れて始まる試合・わけ・終わる時刻をまとめる"""
    R = run_ko(D, mode="slot", slot=slot, rest=rest)
    S, E, B, sc, st = R["start"], R["end"], R["board"][0], R["sched"], R["st"]
    late = S > sc[None, :] + EPS
    # 台の前の試合の終わり・前の2試合の終わり（＋休み）
    board_end = np.zeros_like(S); feed_end = np.zeros_like(S)
    for m in range(st["M"]):
        before = [j for j in range(st["M"]) if B[j] == B[m] and sc[j] < sc[m]]
        if before:
            board_end[:, m] = E[:, max(before, key=lambda j: sc[j])]
        a, b = st["feed"][m]
        if a >= 0:
            feed_end[:, m] = np.maximum(E[:, a], E[:, b]) + rest
    by_b, by_f = board_end > sc + EPS, feed_end > sc + EPS
    assert ((by_b | by_f) == late).all()
    f = finish(R); plan = waves() * slot; last_call = float(sc.max())
    d = {"slot": slot, "planned_end": plan, "late_pct": R4(late.mean() * 100), "late_games_per_tour": R4(late.sum(1).mean()),
         "late_min_if_late": R4((S - sc)[late].mean()), "finish": R4(f.mean()), "finish_q10": R4(q_inv(f, .1)), "finish_q90": R4(q_inv(f, .9)),
         "over_plan_tours": int((f > plan + EPS).sum()), "final_call": last_call, "final_late_tours": int(late[:, -1].sum()),
         "floor_finish": R4((last_call + D[:, 62]).mean()), "over_floor_min": R4((f - last_call - D[:, 62]).mean())}
    why = {"board_only_pct": R4((by_b & ~by_f).sum() / late.sum() * 100), "players_only_pct": R4((~by_b & by_f).sum() / late.sum() * 100),
           "both_pct": R4((by_b & by_f).sum() / late.sum() * 100)}
    rounds = [R4(late[:, ids].mean() * 100) for ids in st["rounds"]]
    waits = [[R4(late[:, [m for m in range(63) if sc[m] == s * slot]].mean() * 100)] for s in range(waves())]
    return d, why, rounds, [w[0] for w in waits], f, late


def wcsv(path, rows):
    with open(path, "w", encoding="utf-8") as f:
        ks = list(rows[0]); f.write(",".join(ks) + "\n")
        for x in rows:
            f.write(",".join(str(x[k]) for k in ks) + "\n")


def main():
    t0 = time.time()
    F = make_field(); D = durations(F)
    got = field_check(F)
    out = {"field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}}
    res = {s: one(D, s) for s in (25, 30, 35, 40, 45, 50)}
    f30, f40, l30, l40 = res[30][4], res[40][4], res[30][5], res[40][5]
    out["main"] = {f"slot{s}": {**res[s][0], "why_late": res[s][1], "late_pct_by_round": res[s][2], "late_pct_by_call": res[s][3],
                                "finish_stats": stats(res[s][4])} for s in (30, 40)}
    out["main"]["diff_40_minus_30"] = {"finish": stats(f40 - f30), "finish_earlier_with_40_tours": int((f40 < f30 - EPS).sum()),
        "late_pct_points": R4(l40.mean() * 100 - l30.mean() * 100), "late_games_per_tour": R4(l40.sum(1).mean() - l30.sum(1).mean()),
        "more_late_games_with_40_tours": int((l40.sum(1) > l30.sum(1)).sum()), "planned_end": 100}
    share = D[:, :63]
    out["main"]["games_longer_than_slot_pct"] = {str(s): R4((share > s).mean() * 100) for s in (30, 40)}
    sweep = [res[s][0] for s in sorted(res)]
    out["sweep"] = sweep
    rows = [{"case": "main", "late30_pct": out["main"]["slot30"]["late_pct"], "late40_pct": out["main"]["slot40"]["late_pct"],
             "finish30": out["main"]["slot30"]["finish"], "finish40": out["main"]["slot40"]["finish"],
             "over_plan30_tours": out["main"]["slot30"]["over_plan_tours"], "over_plan40_tours": out["main"]["slot40"]["over_plan_tours"]}]
    for nm, d, rest in [("rest15", D, 15.0)] + [(f"seed{NO * 100 + k}", durations(make_field(seed=NO * 100 + k)), 0.0) for k in range(1, 6)]:
        a, b = one(d, 30, rest)[0], one(d, 40, rest)[0]
        rows.append({"case": nm, "late30_pct": a["late_pct"], "late40_pct": b["late_pct"], "finish30": a["finish"], "finish40": b["finish"],
                     "over_plan30_tours": a["over_plan_tours"], "over_plan40_tours": b["over_plan_tours"]})
    out["robust"] = rows
    by_round = [{"round": r + 1, "slot30_late_pct": res[30][2][r], "slot40_late_pct": res[40][2][r]} for r in range(6)]

    with open(RES / f"a{NO}_main.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    wcsv(RES / "sweep_slot.csv", sweep); wcsv(RES / "by_round.csv", by_round); wcsv(RES / "robust.csv", rows)
    wcsv(DATA / "slot30_40_per_tournament.csv", [dict(tournament=t + 1, late_games30=int(l30[t].sum()), late_games40=int(l40[t].sum()),
         finish30=R4(f30[t]), finish40=R4(f40[t])) for t in range(len(D))])

    # 図1：遅れて始まる割合と終わる時刻の入れかわり
    fig, axes = plt.subplots(1, 2, figsize=(9.5, 4.2))
    for ax, v, yl, tt, u, top in [(axes[0], [res[s][0]["late_pct"] for s in (30, 40)], "遅れて始まる試合の割合（%）", "遅れは40分枠で少ない", "%", 40),
                                  (axes[1], [res[s][0]["finish"] for s in (30, 40)], "終わる時刻（分、1,000大会の平均）", "終わりは30分枠で早い", "分", 480)]:
        ax.bar([0, 1], v, color=[ORANGE, BLUE], width=.55)
        for i, z in enumerate(v):
            ax.text(i, z / 2, f"{R4(z, 2):.2f}{u}", ha="center", va="center", color="white", fontsize=11)
        ax.set_xticks([0, 1], ["枠30分", "枠40分"]); ax.set_ylim(0, top); ax.set_ylabel(yl); ax.set_title(tt)
    axes[1].hlines([300, 400], [-.35, .65], [.35, 1.35], color=INK, lw=1.3, ls="--", label="予定の終わり（10枠分）")
    axes[1].legend(frameon=False, loc="upper left", fontsize=9.5)
    fig.tight_layout(); save(fig, f"a{NO}_late_vs_finish.png", SRC)

    # 図2：回ごとの遅れて始まる割合
    fig, ax = plt.subplots(figsize=(8, 4.2)); x = np.arange(6)
    for s, c, dx in ((30, ORANGE, -.2), (40, BLUE, .2)):
        ax.bar(x + dx, res[s][2], width=.38, color=c, label=f"枠{s}分")
        for i, z in enumerate(res[s][2]):
            ax.text(i + dx, z + 1, f"{R4(z, 1):.1f}", ha="center", fontsize=9)
    ax.set_xticks(x, RNAMES); ax.set_ylim(0, 100); ax.set_ylabel("遅れて始まる試合の割合（%）")
    ax.legend(frameon=False, loc="upper left"); ax.set_title("枠30分では、後の回ほど遅れて始まる試合が増える")
    save(fig, f"a{NO}_late_by_round.png", SRC)

    # 図3：枠の長さを変えたとき
    fig, ax = plt.subplots(figsize=(8, 4.4))
    xs = [r["finish"] for r in sweep]; ys = [r["late_pct"] for r in sweep]
    ax.plot(xs, ys, "-", color=GRAY, lw=1.5, zorder=1)
    ax.scatter(xs, ys, s=60, color=[ORANGE if r["slot"] == 30 else BLUE if r["slot"] == 40 else GRAY for r in sweep], zorder=2)
    for r, a, b in zip(sweep, xs, ys):
        ax.annotate(f"枠{r['slot']}分", (a, b), (7, 6), textcoords="offset points", fontsize=10)
    ax.set_ylim(0, 80); ax.set_xlim(280, 500); ax.set_xlabel("終わる時刻（分、1,000大会の平均）"); ax.set_ylabel("遅れて始まる試合の割合（%）")
    ax.set_title("枠を長くすると遅れは減り、終わる時刻は遅くなる")
    save(fig, f"a{NO}_sweep_slot.png", SRC)
    print(json.dumps({k: v for k, v in out.items() if k in ("main",)}, ensure_ascii=False)); print(*sweep, sep="\n"); print(*rows, sep="\n")
    print(out["field_check"]["all_equal"], "sec", round(time.time() - t0, 1))


if __name__ == "__main__":
    main()
