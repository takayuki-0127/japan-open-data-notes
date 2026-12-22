"""2746 1回戦の32試合を、台8つに初めから4試合ずつ割り当てるのと空いた台から次を始めるのとで、1回戦が終わる時刻は何分違うのか？（大会の進行表）

企画163の共通の場（場の種2745）の1,000大会。同じ試合の長さのまま、1回戦の台の割り当て方だけを変える。
場面の種は、場を作り直す確かめ（274601〜274605）にだけ使う。
"""
import csv
import json
import numpy as np
import matplotlib.pyplot as plt
from common import (make_field, durations, run_ko, finish, round_ends, field_check, FIELD_EXPECTED, LONG_P,
                    q_inv, round_half_up, RES, DATA, save, BLUE, ORANGE, GRAY, INK, LIGHT)

NO = 2746
SRC = "出典：作成者が置いた架空のデータ（記事2746）"
R4 = lambda x: round_half_up(x, 4) + 0.0
EPS = 1e-9


def stats(x):
    return {"mean": R4(x.mean()), "sd": R4(x.std()), "q10": R4(q_inv(x, .1)), "q50": R4(q_inv(x, .5)), "q90": R4(q_inv(x, .9))}


def write_csv(path, rows):
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n"); w.writeheader(); w.writerows(rows)


def pair(D, boards):
    A = run_ko(D, boards=boards); B = run_ko(D, boards=boards, static_r1=True)
    return A, B, round_ends(A)[:, 0], round_ends(B)[:, 0]


def main():
    F = make_field(); D = durations(F)
    got = field_check(F)
    A, B, g, s = pair(D, 8)
    diff = s - g
    r1 = D[:, :32]
    lb = np.maximum(r1.sum(1) / 8, r1.max(1))
    sums = np.stack([r1[:, b::8].sum(1) for b in range(8)], axis=1)       # 初めから割り当てたときの台ごとの4試合の合計
    idx = np.arange(len(D)); load = np.zeros((len(D), 8))                  # 空いた台から（別の書き方）
    for m in range(32):
        load[idx, load.argmin(1)] += r1[:, m]
    last = sums.argmax(1)
    longs = np.stack([(F["U"][:, :32] < LONG_P)[:, b::8].sum(1) for b in range(8)], axis=1)
    fdiff = finish(B) - finish(A)

    rob = []

    def add(label, DD, boards=8):
        a, b, gg, ss = pair(DD, boards); d = ss - gg
        rob.append({"setting": label, "matches_per_board": 32 // boards, "free_board": R4(gg.mean()), "fixed": R4(ss.mean()), "diff": R4(d.mean()),
                    "q10": R4(q_inv(d, .1)), "q90": R4(q_inv(d, .9)), "fixed_later_pct": R4((d > EPS).mean() * 100), "fixed_earlier_pct": R4((d < -EPS).mean() * 100),
                    "same_pct": R4((np.abs(d) <= EPS).mean() * 100), "finish_diff": R4((finish(b) - finish(a)).mean())})
    add("既定（台8つ）", D); add("台4", D, 4); add("台16", D, 16)
    add("長引く試合なし（台8つ）", durations(F, long_p=0))
    add("ばらつきなし（全試合25分）", durations(F, sigma=0, long_p=0))
    for k in range(1, 6):
        add(f"場の作り直し {NO * 100 + k}", durations(make_field(seed=NO * 100 + k)))
    write_csv(RES / "robust.csv", rob)
    write_csv(DATA / "round1_ends.csv", [{"tournament": t + 1, "free_board": R4(g[t]), "fixed": R4(s[t]), "diff": R4(diff[t]), "lower_bound": R4(lb[t])} for t in range(len(g))])
    out = {"no": NO, "field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED},
           "main": {"free_board": stats(g), "fixed": stats(s), "diff": stats(diff), "diff_min": R4(diff.min()), "diff_max": R4(diff.max()),
                    "fixed_later_pct": R4((diff > EPS).mean() * 100), "fixed_earlier_pct": R4((diff < -EPS).mean() * 100), "same_pct": R4((np.abs(diff) <= EPS).mean() * 100),
                    "lower_bound": R4(lb.mean()), "free_minus_bound": R4((g - lb).mean()), "fixed_minus_bound": R4((s - lb).mean()),
                    "board_sum4_mean": R4(sums.mean()), "board_sum4_sd": R4(sums.std()), "board_sum4_first_mean": R4(sums.min(1).mean()), "board_sum4_last_mean": R4(sums.max(1).mean()),
                    "last_board_has_long_pct": R4((longs[idx, last] > 0).mean() * 100), "any_board_has_long_pct": R4((longs > 0).mean() * 100),
                    "example_tournament": int(np.abs(diff - diff.mean()).argmin()) + 1, "tournament1": {"free_board": R4(g[0]), "fixed": R4(s[0]), "diff": R4(diff[0])},
                    "finish_free_board": R4(finish(A).mean()), "finish_fixed": R4(finish(B).mean()), "finish_diff": R4(fdiff.mean()),
                    "finish_diff_minus_r1_diff_max_abs": R4(np.abs(fdiff - diff).max())},
           "recount_max_abs_diff": {"free_board": R4(np.abs(load.max(1) - g).max()), "fixed": R4(np.abs(sums.max(1) - s).max())}, "robust": rob}
    json.dump(out, open(RES / f"a{NO}_main.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)

    ex = int(np.abs(diff - diff.mean()).argmin())                          # 図の例：差が平均にいちばん近い大会
    out_ex = ex + 1
    fig, axs = plt.subplots(2, 1, figsize=(8, 6.4), sharex=True)
    for ax, R, e, ttl in ((axs[0], B, s, "初めから4試合ずつ割り当てる"), (axs[1], A, g, "空いた台から次を始める")):
        for m in range(32):
            b = R["board"][ex, m]; st, en = R["start"][ex, m], R["end"][ex, m]
            ax.barh(b + 1, en - st, left=st, color=ORANGE if F["U"][ex, m] < LONG_P else LIGHT, edgecolor="white", height=.8)
            ax.text((st + en) / 2, b + 1, str(m + 1), ha="center", va="center", fontsize=8, color=INK)
        ax.axvline(e[ex], color=INK, lw=1.2); ax.text(e[ex] + 1.5, .55, f"{round_half_up(e[ex], 1)}分", fontsize=10, va="center")
        ax.set_yticks(range(1, 9)); ax.invert_yaxis(); ax.set_ylabel("台"); ax.set_title(ttl, loc="left", fontsize=12)
    axs[0].set_xlim(0, max(s[ex], g[ex]) * 1.12); axs[1].set_xlabel("大会の始まりからの時間（分）。数字は試合の番号、橙は長引く試合、縦線は1回戦の終わり")
    fig.suptitle(f"大会{out_ex}の1回戦（差が平均にいちばん近い大会）", x=.01, ha="left", fontsize=13); fig.tight_layout()
    save(fig, f"a{NO}_one_tournament.png", SRC)

    fig, ax = plt.subplots(figsize=(8, 4.2))
    bins = np.arange(np.floor(diff.min() / 4) * 4, diff.max() + 4, 4)
    ax.hist(diff[diff > EPS], bins=bins, color=BLUE, edgecolor="white", linewidth=.5, label=f"初めから割り当てる方が遅い（{int((diff > EPS).sum())}大会）")
    ax.hist(diff[diff < -EPS], bins=bins, color=ORANGE, edgecolor="white", linewidth=.5, label=f"初めから割り当てる方が早い（{int((diff < -EPS).sum())}大会）")
    ax.axvline(diff.mean(), color=INK, lw=1.4, ls="--", label=f"平均 {round_half_up(diff.mean(), 1)}分"); ax.set_ylim(0, ax.get_ylim()[1] * 1.3); ax.legend(frameon=False, loc="upper right")
    ax.set_xlabel("1回戦の終わりの差（初めから割り当てる−空いた台から、分）"); ax.set_ylabel("大会の数"); ax.set_title("逆に早く終わる大会もある（1,000大会）", loc="left")
    save(fig, f"a{NO}_diff_hist.png", SRC)

    fig, ax = plt.subplots(figsize=(8, 4.2))
    o = [rob[1], rob[0], rob[2]]; x = np.arange(3)
    ax.bar(x - .2, [r["free_board"] for r in o], .38, color=LIGHT, label="空いた台から"); ax.bar(x + .2, [r["fixed"] for r in o], .38, color=BLUE, label="初めから割り当てる")
    for i, r in enumerate(o):
        ax.text(i + .2, r["fixed"] + 4, f"+{round_half_up(r['diff'], 1)}分", ha="center", color=ORANGE)
    ax.set_xticks(x, ["台4（1台8試合）", "台8（1台4試合）", "台16（1台2試合）"]); ax.set_ylim(0, 265); ax.set_ylabel("1回戦の終わり（分、平均）"); ax.legend(frameon=False)
    ax.set_title("台の数を変えたときの1回戦の終わり", loc="left")
    save(fig, f"a{NO}_by_boards.png", SRC)
    print(json.dumps({k: out[k] for k in ("main", "recount_max_abs_diff", "robust")}, ensure_ascii=False, indent=0)); print(out["field_check"]["all_equal"])


if __name__ == "__main__":
    main()
