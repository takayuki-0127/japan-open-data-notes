"""2752 128人を4人ずつの組の総当たりで予選すると、組の6試合を台1つで流すのと台2つで流すのとで、予選の終わる時刻は何分違うのか？（大会の進行表）

企画163の共通の場（場の種2745、1,000大会）の予選：128人を4人ずつ32組、台16。同じ試合・同じ長さで、組の6試合を
台1つで続けて流すのと、台2つで2試合ずつ同時に始め2試合とも終わったら次の2試合へ進むのとを比べる。
差のわけ：台×終わる時刻＝試合の長さの合計＋組の中で長い方を待つ分＋予選の終わりを待つ分 に分ける。
確かめ：台8・32、片付け3分、長引く試合なし、場の作り直し（seed 2752×100＋1〜5）。
"""
import json
import time
import numpy as np
import matplotlib.pyplot as plt
from common import (make_field, durations, run_groups, field_check, FIELD_EXPECTED, q_inv,
                    round_half_up, RES, DATA, save, BLUE, ORANGE, GRAY, INK, LIGHT)

NO = 2752
G = 32
SRC = f"出典：作成者が置いた架空のデータ（記事{NO}）。企画163の共通の場、乱数 seed 2745"
R4 = lambda x, nd=4: round_half_up(x, nd)


def stats(x):
    return {"mean": R4(x.mean()), "sd": R4(x.std()), "min": R4(x.min()), "q10": R4(q_inv(x, .1)), "q50": R4(q_inv(x, .5)),
            "q90": R4(q_inv(x, .9)), "max": R4(x.max())}


def group_len(D):
    """組の長さ（大会×組）。台1つ＝6試合の合計、台2つ＝3回の「2試合の長い方」の合計"""
    d = D[:, :6 * G].reshape(-1, G, 3, 2)
    return d.sum((2, 3)), d.max(3).sum(2), d


def wcsv(path, rows):
    with open(path, "w", encoding="utf-8") as f:
        ks = list(rows[0]); f.write(",".join(ks) + "\n")
        for x in rows:
            f.write(",".join(str(x[k]) for k in ks) + "\n")


def row(nm, D, boards=16, turnover=0.0):
    a, _ = run_groups(D, boards=boards, per_group=1, turnover=turnover)
    b, _ = run_groups(D, boards=boards, per_group=2, turnover=turnover)
    x = b - a
    return {"case": nm, "one_board": R4(a.mean()), "two_boards": R4(b.mean()), "diff": R4(x.mean()), "diff_q10": R4(q_inv(x, .1)),
            "diff_q90": R4(q_inv(x, .9)), "two_later_tours": int((x > 1e-9).sum()), "work_over_boards": R4(D[:, :192].sum(1).mean() / boards)}


def main():
    t0 = time.time()
    F = make_field(); D = durations(F); T = len(D)
    got = field_check(F)
    out = {"field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}}
    f1, g1 = run_groups(D, per_group=1); f2, g2 = run_groups(D, per_group=2)
    L1, L2, d = group_len(D)
    x = f2 - f1
    work = D[:, :192].sum(1)
    # 台×分の内わけ（大会ごと）
    in_group = 2 * L2.sum(1) - work                 # 台2つ：組の中で、短い方の台が長い方を待つ分
    tail1, tail2 = 16 * f1 - work, 16 * f2 - work - in_group   # 予選の終わりを待つ分（受け持つ組がなくなった台）
    split = [{"way": "one_board", "games": R4(work.mean()), "wait_in_group": 0.0, "wait_for_end": R4(tail1.mean()), "total": R4(16 * f1.mean())},
             {"way": "two_boards", "games": R4(work.mean()), "wait_in_group": R4(in_group.mean()), "wait_for_end": R4(tail2.mean()), "total": R4(16 * f2.mean())}]
    # 途中の時刻までに終わった組の数
    grid = np.arange(0, 541, 10)
    done = [{"time": int(t), "one_board": R4((g1 <= t).sum(1).mean()), "two_boards": R4((g2 <= t).sum(1).mean())} for t in grid]
    out["main"] = {"one_board": stats(f1), "two_boards": stats(f2), "diff_two_minus_one": stats(x), "two_later_tours": int((x > 1e-9).sum()),
                   "two_earlier_tours": int((x < -1e-9).sum()),
                   "group_len_one": R4(L1.mean()), "group_len_two": R4(L2.mean()), "group_len_ratio_two_over_one": R4(L2.mean() / L1.mean()),
                   "group_shorter_with_two_pct": R4((L2 < L1).mean() * 100), "pair_longer_mean": R4(d.max(3).mean()), "pair_shorter_mean": R4(d.min(3).mean()),
                   "group_end_mean_one": R4(g1.mean()), "group_end_mean_two": R4(g2.mean()),
                   "first_group_end_one": R4(g1.min(1).mean()), "first_group_end_two": R4(g2.min(1).mean()),
                   "work_over_boards": R4(work.mean() / 16), "formula_work_over_boards": 192 * 25 / 16, "formula_group_len_one": 150,
                   "split_board_minutes": split, "split_check_ok": bool(tail1.min() > -1e-6 and tail2.min() > -1e-6),
                   "diff_from_wait_in_group": R4(in_group.mean() / 16), "diff_from_wait_for_end": R4((tail2 - tail1).mean() / 16)}
    rows = [row("main", D), row("boards8", D, 8), row("boards32", D, 32), row("turnover3", D, 16, 3.0), row("no_long_games", durations(F, long_p=0))]
    rows += [row(f"seed{NO * 100 + k}", durations(make_field(seed=NO * 100 + k))) for k in range(1, 6)]
    out["robust"] = rows

    with open(RES / f"a{NO}_main.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    wcsv(RES / "robust.csv", rows); wcsv(RES / "split_board_minutes.csv", split)
    wcsv(DATA / "groups_done_by_time.csv", done)
    wcsv(DATA / "finish_per_tournament.csv", [dict(tournament=t + 1, one_board=R4(f1[t]), two_boards=R4(f2[t]), diff=R4(x[t])) for t in range(T)])

    # 図1：組の長さと予選の終わる時刻
    fig, axes = plt.subplots(1, 2, figsize=(9.5, 4.2))
    for ax, v, yl, tt, top in [(axes[0], [L1.mean(), L2.mean()], "1つの組が始まってから終わるまで（分）", "1つの組は台2つの方が早く済む", 190),
                               (axes[1], [f1.mean(), f2.mean()], "予選が全部終わる時刻（分）", "予選全体は台1つの方が早く終わる", 480)]:
        ax.bar([0, 1], v, color=[BLUE, ORANGE], width=.55)
        for i, z in enumerate(v):
            ax.text(i, z + top * .015, f"{R4(z, 2):.2f}分", ha="center", fontsize=10.5)
        ax.set_xticks([0, 1], ["組に台1つ", "組に台2つ"]); ax.set_ylim(0, top); ax.set_ylabel(yl); ax.set_title(tt, fontsize=12)
    fig.tight_layout(); save(fig, f"a{NO}_group_vs_all.png", SRC + "。1,000大会の平均、台16")

    # 図2：台×分の内わけ
    fig, ax = plt.subplots(figsize=(8.6, 3.4)); left = np.zeros(2)
    for key, c, l in (("games", LIGHT, "試合"), ("wait_in_group", ORANGE, "組の中で長い方を待つ"), ("wait_for_end", GRAY, "予選の終わりを待つ")):
        v = np.array([s[key] for s in split]) / 16
        ax.barh([0, 1], v, left=left, color=c, height=.55, label=l)
        for i in (0, 1):
            if v[i] > 0: ax.text(left[i] + v[i] / 2, i, f"{R4(v[i], 2):.2f}", ha="center", va="center", fontsize=10, color=INK)
        left += v
    ax.set_yticks([0, 1], ["組に台1つ", "組に台2つ"]); ax.invert_yaxis(); ax.set_xlim(0, 420); ax.set_xlabel("台1つあたりの時間（分、1,000大会の平均）")
    ax.legend(frameon=False, ncol=3, loc="upper center", bbox_to_anchor=(.5, -.22), fontsize=10); ax.set_title("差は、組の中で長い方の試合を待つ時間から出る")
    save(fig, f"a{NO}_board_minutes.png", SRC + "。台16", y=-0.2)

    # 図3：時刻ごとの終わった組の数
    fig, ax = plt.subplots(figsize=(8, 4.2))
    ax.plot(grid, [r["one_board"] for r in done], color=BLUE, lw=2, label="組に台1つ")
    ax.plot(grid, [r["two_boards"] for r in done], color=ORANGE, lw=2, label="組に台2つ")
    ax.set_xlim(0, 500); ax.set_ylim(0, 33); ax.set_yticks(range(0, 33, 8)); ax.set_xlabel("予選の始まりからの時刻（分）"); ax.set_ylabel("終わった組の数（32組、1,000大会の平均）")
    ax.legend(frameon=False, loc="upper left"); ax.set_title("台2つは早い組が先に終わるが、最後の組は遅くなる")
    save(fig, f"a{NO}_groups_done.png", SRC + "。台16")
    print(json.dumps(out["main"], ensure_ascii=False)); print(*rows, sep="\n"); print(*done[5:45:3], sep="\n")
    print(out["field_check"]["all_equal"], "sec", round(time.time() - t0, 1))


if __name__ == "__main__":
    main()
