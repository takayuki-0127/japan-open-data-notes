"""2757 三すくみ（どれも60%）で A が B に勝つ割合だけを55%に下げると、200日後にいちばん減る型はどれか（相性表）

式で出す落ち着く割合（相性表だけで決まる）・割合のくり返し（乱数なし）・シミュレーション（1,000回）の3つを分けて出す。
"""
import csv
import json
import numpy as np
import matplotlib.pyplot as plt
from common import *

NO = 2757
REPS = 1000
SRC = "出典：作成者が置いた架空のデータ（記事2757）"
R4 = lambda x: round_half_up(x, 4)
P = lambda v: [R4(a * 100) for a in np.ravel(v)]      # 割合→%（小数4桁）
COL = {"A": BLUE, "B": ORANGE, "C": GREEN}


def write_csv(path, rows):
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n"); w.writeheader(); w.writerows(rows)


def dump(out):
    json.dump(out, open(RES / f"a{NO}_main.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)


def check():
    got = field_check()
    return {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}


def abc(prefix, v):
    return {f"{prefix}_{t}": a for t, a in zip("ABC", v)}


def people_level(reps, seed):
    """別の書き方での数え直し：10,000人を1人ずつ持ち、1戦ずつ相手と勝ち負けを引く（200日目の割合を返す）"""
    rng = np.random.default_rng(seed); W = TABLE3_ADJ; out = []
    for _ in range(reps):
        t = np.repeat(np.arange(3), [3334, 3333, 3333])
        for d in range(DAYS - 1):
            x = np.bincount(t, minlength=3) / N_PLAYERS
            opp = np.searchsorted(np.cumsum(x)[:2], rng.random((N_PLAYERS, GAMES)), side="right")
            win = (rng.random((N_PLAYERS, GAMES)) < W[t[:, None], opp]).sum(1)
            w = np.bincount(t, weights=win, minlength=3) / (np.bincount(t, minlength=3) * GAMES)
            mv = rng.random(N_PLAYERS) < M_DEF
            t[mv] = np.searchsorted(np.cumsum(choice_prob(w))[:2], rng.random(int(mv.sum())), side="right")
        out.append(np.bincount(t, minlength=3) / N_PLAYERS)
    return np.array(out)


def case(label, W, m=M_DEF, seed=NO):
    S = simulate(W, m=m, reps=REPS, seed=seed); d = S["X"][:, -1]
    ch = d.mean(0) - 1 / 3; j = int(np.argmin(ch)); e = equilibrium(W)
    return {"setting": label, **abc("formula", P(e)), **abc("eq_iter", P(eq_iter(W, m=m))), **abc("sim_day200", P(d.mean(0))),
            **abc("sim_101_200", P(S["X"][:, 100:].mean((0, 1)))), "drop_type": TYPES3[j], "drop_pt": R4(-ch[j] * 100),
            "formula_drop_pt": R4((1 / 3 - e[j]) * 100), "drop_is_largest_reps": int((d.argmin(1) == j).sum())}


def main():
    fc = check()
    S = simulate(TABLE3_ADJ, reps=REPS, seed=NO); X, w = S["X"], S["w"]; d = X[:, -1]
    It = iterate(TABLE3_ADJ); ix = It["X"][0]
    main_ = {"start_pct": R4(100 / 3), "formula": P(equilibrium(TABLE3_ADJ)), "formula_change_pt": P(equilibrium(TABLE3_ADJ) - 1 / 3),
             "eq_iter": P(eq_iter(TABLE3_ADJ)), "iter_day200": P(ix[-1]), "sim_day200": P(d.mean(0)), "sim_day200_change_pt": P(d.mean(0) - 1 / 3),
             "sim_day200_q10": [P(q_inv(d[:, i], .1))[0] for i in range(3)], "sim_day200_q90": [P(q_inv(d[:, i], .9))[0] for i in range(3)],
             "C_max_day200": P(d[:, 2].max())[0], "C_least_reps": int((d.argmin(1) == 2).sum()), "sim_101_200": P(X[:, 100:].mean((0, 1))),
             "sim_day1_win": P(w[:, 0].mean(0)), "sim_101_200_win": P(w[:, 100:].mean((0, 1))),
             "iter_day1_win": P(It["w"][0, 0]),
             "first_day_C_below_A_iter": int(np.nonzero(ix[:, 2] >= ix[:, 0] - 1e-9)[0][-1] + 2), "first_day_C_below_A_sim": int(np.nonzero(X[:, 1:, 2].mean(0) >= X[:, 1:, 0].mean(0))[0][-1] + 3),
             "sim_day10": P(X[:, 9].mean(0)), "day10_A_least_reps": int((X[:, 9].argmin(1) == 0).sum()),
             "iter_low_A": {"pct": P(ix[:, 0].min())[0], "day": int(ix[:, 0].argmin() + 1)},
             "iter_high_B": {"pct": P(ix[:, 1].max())[0], "day": int(ix[:, 1].argmax() + 1)},
             "iter_low_C": {"pct": P(ix[:, 2].min())[0], "day": int(ix[:, 2].argmin() + 1)}}
    pl = people_level(20, NO * 100)
    recount = {"reps": 20, "day200": P(pl.mean(0)), "sd_C": P(pl[:, 2].std())[0]}
    rob = [case("A が B に 60→55%（主な比べ）", TABLE3_ADJ), case("変えない（どれも60%）", TABLE3_BASE),
           case("A が B に 60→57%", table3(ab=.57)), case("A が B に 60→52%", table3(ab=.52)), case("A が B に 60→65%（上げる）", table3(ab=.65)),
           case("B が C に 60→55%", table3(bc=.55)), case("C が A に 60→55%", table3(ca=.55)),
           case("1日に選び直す人 1%", TABLE3_ADJ, m=.01), case("1日に選び直す人 10%", TABLE3_ADJ, m=.10)]
    rob += [case(f"乱数の種 {NO * 100 + k}", TABLE3_ADJ, seed=NO * 100 + k) for k in range(1, 6)]
    write_csv(RES / "robust.csv", rob)
    write_csv(DATA / "daily_mean.csv", [{"day": k + 1, **abc("sim", P(X[:, k].mean(0))), **abc("iter", P(ix[k])), **abc("win", P(w[:, k].mean(0)))} for k in range(DAYS)])
    write_csv(DATA / "day200_runs.csv", [{"run": k + 1, **abc("day200", P(d[k]))} for k in range(REPS)])
    dump({"no": NO, "field_check": fc, "main": main_, "recount_people": recount, "robust": rob})

    fig, ax = plt.subplots(figsize=(8, 4.4)); x = np.arange(3)
    for k, (v, c, l) in enumerate([(main_["formula_change_pt"], GRAY, "式で出す落ち着く割合"), (P(ix[-1] - 1 / 3), LIGHT, "割合のくり返し（200日目）"),
                                   (main_["sim_day200_change_pt"], BLUE, "シミュレーション（200日目、1,000回の平均）")]):
        ax.bar(x + (k - 1) * .27, v, .25, color=c, label=l)
        for i in range(3):
            ax.text(x[i] + (k - 1) * .27, v[i] + (.4 if v[i] > 0 else -.4), f"{round_half_up(v[i], 1):+}", ha="center", va="bottom" if v[i] > 0 else "top", fontsize=9)
    ax.axhline(0, color=INK, lw=.8); ax.set_xticks(x, ["型A（Bに勝つ割合を下げた）", "型B", "型C（表は変えていない）"]); ax.set_ylim(-16, 22)
    ax.set_ylabel("33.33%からの増減（ポイント）"); ax.legend(frameon=False, fontsize=9, loc="upper right"); ax.set_title("いちばん減るのは、相性を変えていない型C", loc="left")
    save(fig, f"a{NO}_change_by_type.png", SRC)

    fig, ax = plt.subplots(figsize=(8, 4.4)); dd = np.arange(1, DAYS + 1)
    for i, t in enumerate("ABC"):
        ax.plot(dd, X[:, :, i].mean(0) * 100, color=COL[t], lw=2)
        ax.plot(dd, X[0, :, i] * 100, color=COL[t], lw=.7, alpha=.55)
        ax.text(203, X[:, -1, i].mean() * 100, f"型{t}", color=COL[t], va="center")
    ax.axhline(40, color=GRAY, ls=":", lw=1.2); ax.axhline(20, color=GRAY, ls=":", lw=1.2)
    ax.text(98, 37.7, "式：A・B 40%", color=INK, fontsize=9); ax.text(198, 16.9, "式：C 20%", color=INK, fontsize=9, ha="right")
    ax.set_xlim(1, 215); ax.set_ylim(0, 60); ax.set_xlabel("日"); ax.set_ylabel("使われる割合（%）")
    ax.set_title("太い線は1,000回の平均、細い線は1回目", loc="left"); save(fig, f"a{NO}_daily.png", SRC)

    fig, axs = plt.subplots(1, 3, figsize=(10, 3.9), sharey=True)
    for ax, k, tt in zip(axs, (0, 5, 6), ("A が B に 55%", "B が C に 55%", "C が A に 55%")):
        v = [rob[k][f"sim_day200_{t}"] for t in "ABC"]; e = [rob[k][f"formula_{t}"] for t in "ABC"]
        ax.bar(range(3), v, .6, color=[BLUE if t == rob[k]["drop_type"] else LIGHT for t in "ABC"])
        ax.plot(range(3), e, "o", color=ORANGE, ms=7)
        for i in range(3): ax.text(i, 1.2, f"{round_half_up(v[i], 1)}%", ha="center", fontsize=9, color="white" if "ABC"[i] == rob[k]["drop_type"] else INK)
        ax.axhline(100 / 3, color=GRAY, ls=":", lw=1.2); ax.set_xticks(range(3), ["型A", "型B", "型C"]); ax.set_title(tt, loc="left", fontsize=12)
    axs[0].set_ylabel("200日目の使われる割合（%）")
    fig.suptitle("減るのは、下げた組に入っていない残りの型（濃い棒）。橙の点は式の値、点線は33.33%", x=.01, ha="left", fontsize=12, y=1.02)
    save(fig, f"a{NO}_which_pair.png", SRC, y=.0)
    print(json.dumps({"m": main_, "re": recount, "rob": rob}, ensure_ascii=False)); print(fc["all_equal"])


if __name__ == "__main__":
    main()
