"""2745 64人の勝ち抜きを台8つで回ごとにそろえて進めると、1試合の平均25分を足して見込んだ終わる時刻より、本当は平均何分遅れるのか？（大会の進行表）

企画163の共通の場（場の種2745）の1,000大会。見込み＝波の数×25分（作りどおり）、遅れ＝終わる時刻−見込み。
場面の種は、場を作り直す確かめ（274501〜274505）にだけ使う。
"""
import csv
import json
import numpy as np
import matplotlib.pyplot as plt
from common import (make_field, durations, ko_structure, waves, run_ko, finish, round_ends, field_check, FIELD_EXPECTED,
                    q_inv, round_half_up, RES, DATA, save, BLUE, ORANGE, GRAY, INK, LIGHT)

NO = 2745
SRC = "出典：作成者が置いた架空のデータ（記事2745）"
R4 = lambda x: round_half_up(x, 4) + 0.0


def stats(x):
    return {"mean": R4(x.mean()), "sd": R4(x.std()), "q10": R4(q_inv(x, .1)), "q50": R4(q_inv(x, .5)), "q90": R4(q_inv(x, .9))}


def write_csv(path, rows):
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n"); w.writeheader(); w.writerows(rows)


def round_lengths(R):
    return np.diff(np.concatenate([np.zeros((R["end"].shape[0], 1)), round_ends(R)], axis=1), axis=1)


def recount(D, boards=8, n=64):
    """別の書き方での数え直し：回ごとに、台の空く時刻を0から並べて足し、回の長さを足し上げる"""
    total = np.zeros(len(D))
    for ids in ko_structure(n)["rounds"]:
        load = np.zeros((len(D), boards))
        for m in ids:
            load[np.arange(len(D)), load.argmin(axis=1)] += D[:, m]
        total += load.max(axis=1)
    return total


def main():
    F = make_field(); D = durations(F)
    got = field_check(F)
    R = run_ko(D); fin = finish(R); re = round_ends(R); rl = round_lengths(R)
    st = R["st"]
    nr = [len(i) for i in st["rounds"]]
    wv = [-(-k // 8) for k in nr]
    plan = waves() * 25
    delay = fin - plan
    plan_cum = np.cumsum(wv) * 25
    rows = [{"round": r + 1, "matches": nr[r], "waves": wv[r], "plan_len": wv[r] * 25, "mean_len": R4(rl[:, r].mean()),
             "delay": R4((rl[:, r] - wv[r] * 25).mean()), "delay_share_pct": R4((rl[:, r] - wv[r] * 25).mean() / delay.mean() * 100),
             "plan_end": int(plan_cum[r]), "mean_end": R4(re[:, r].mean()), "cum_delay": R4((re[:, r] - plan_cum[r]).mean())} for r in range(6)]
    write_csv(RES / "by_round.csv", rows)
    reuse = (rl[:, :2].sum(1) - 150).mean(); rest = (rl[:, 2:].sum(1) - 100).mean()

    rob = []

    def add(label, DD, boards=8, n=64):
        f = finish(run_ko(DD, boards=boards, n_players=n)); p = waves(n, boards) * 25; d = f - p
        rob.append({"setting": label, "plan": p, "finish": R4(f.mean()), "delay": R4(d.mean()), "delay_pct_of_plan": R4(d.mean() / p * 100),
                    "q10": R4(q_inv(d, .1)), "q90": R4(q_inv(d, .9)), "later_share_pct": R4((d > 1e-9).mean() * 100)})
    add("既定（64人・台8つ）", D)
    add("台4", D, boards=4); add("台16", D, boards=16)
    add("32人", D, n=32); add("128人", D, n=128)
    add("長引く試合なし", durations(F, long_p=0))
    add("ばらつきなし（全試合25分）", durations(F, sigma=0, long_p=0))
    for k in range(1, 6):
        add(f"場の作り直し {NO * 100 + k}", durations(make_field(seed=NO * 100 + k)))
    write_csv(RES / "robust.csv", rob)
    write_csv(DATA / "tournaments.csv", [{"tournament": t + 1, **{f"round{r + 1}_end": R4(re[t, r]) for r in range(6)}, "finish": R4(fin[t]), "delay": R4(delay[t])} for t in range(len(fin))])

    out = {"no": NO, "field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED},
           "main": {"plan": plan, "waves": waves(), "finish": stats(fin), "delay": stats(delay), "delay_min": R4(delay.min()), "delay_max": R4(delay.max()),
                    "later_share_pct": R4((delay > 0).mean() * 100), "later_30_share_pct": R4((delay >= 30).mean() * 100), "later_60_share_pct": R4((delay >= 60).mean() * 100),
                    "ratio_to_plan": R4(fin.mean() / plan), "delay_rounds_1_2": R4(reuse), "delay_rounds_1_2_share_pct": R4(reuse / delay.mean() * 100),
                    "delay_rounds_3_6": R4(rest), "by_round": rows},
           "recount_max_abs_diff": R4(np.abs(recount(D) - fin).max()), "robust": rob}
    json.dump(out, open(RES / f"a{NO}_main.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)

    names = ["1回戦\n(32試合)", "2回戦\n(16)", "3回戦\n(8)", "4回戦\n(4)", "準決勝\n(2)", "決勝\n(1)"]
    fig, ax = plt.subplots(figsize=(8, 4.6))
    x = np.arange(6)
    ax.bar(x - .2, plan_cum, .38, color=LIGHT, label="見込み（波の数×25分を足す）")
    ax.bar(x + .2, re.mean(0), .38, color=BLUE, label="数えた回の終わり（1,000大会の平均）")
    for i in range(6):
        ax.text(i + .2, re[:, i].mean() + 5, f"+{round_half_up((re[:, i] - plan_cum[i]).mean(), 1)}", ha="center", fontsize=10, color=ORANGE)
    ax.set_xticks(x, names); ax.set_ylabel("大会の始まりからの時刻（分）"); ax.set_ylim(0, 350)
    ax.legend(frameon=False, loc="upper left", fontsize=10)
    ax.set_title("遅れは1〜4回戦で大きく積み上がる（橙は見込みとの差、分）", loc="left")
    save(fig, f"a{NO}_cumulative.png", SRC)

    fig, ax = plt.subplots(figsize=(8, 4.2))
    ax.hist(delay, bins=np.arange(np.floor(delay.min() / 5) * 5, delay.max() + 5, 5), color=BLUE, edgecolor="white", linewidth=.5)
    ax.axvline(0, color=INK, lw=1); ax.axvline(delay.mean(), color=ORANGE, lw=2)
    top = ax.get_ylim()[1]; ax.set_ylim(0, top * 1.12)
    ax.text(delay.mean() + 2, top * 1.04, f"平均 {round_half_up(delay.mean(), 1)}分", color=ORANGE)
    ax.text(1, top * 1.04, "見込み250分", color=INK)
    ax.set_xlabel("見込みとの差（終わる時刻−250分）"); ax.set_ylabel("大会の数"); ax.set_title("見込み250分からの遅れ（1,000大会）", loc="left")
    save(fig, f"a{NO}_delay_hist.png", SRC)

    fig, ax = plt.subplots(figsize=(8, 4.2))
    rr = rob[:7][::-1]
    ax.barh([r["setting"] for r in rr], [r["delay"] for r in rr], color=[BLUE if "既定" in r["setting"] else LIGHT for r in rr])
    for i, r in enumerate(rr):
        ax.text(r["delay"] + 1, i, f"{round_half_up(r['delay'], 1)}分（見込み{r['plan']}分）", va="center", fontsize=10)
    ax.set_xlim(0, 105); ax.set_xlabel("見込み（波の数×25分）からの遅れの平均（分）"); ax.set_title("置き方を変えたときの遅れ", loc="left")
    save(fig, f"a{NO}_robust.png", SRC)
    print(json.dumps({k: out[k] for k in ("main", "recount_max_abs_diff", "robust")}, ensure_ascii=False, indent=0)); print(out["field_check"]["all_equal"])


if __name__ == "__main__":
    main()
