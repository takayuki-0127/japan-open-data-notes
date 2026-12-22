"""2747 台を8つから16に倍にすると、64人の勝ち抜きが終わる時刻は半分になるのか、何割しか縮まないのか？（大会の進行表）

企画163の共通の場（場の種2745）の1,000大会。回ごとにそろえる進め方で、台の数だけを変える。
場面の種は、場を作り直す確かめ（274701〜274705）にだけ使う。
"""
import csv
import json
import numpy as np
import matplotlib.pyplot as plt
from common import (make_field, durations, ko_structure, waves, run_ko, finish, round_ends, field_check, FIELD_EXPECTED,
                    q_inv, round_half_up, RES, DATA, save, BLUE, ORANGE, GRAY, INK, LIGHT)

NO = 2747
SRC = "出典：作成者が置いた架空のデータ（記事2747）"
R4 = lambda x: round_half_up(x, 4) + 0.0
BS = (4, 8, 16, 32)


def stats(x):
    return {"mean": R4(x.mean()), "sd": R4(x.std()), "q10": R4(q_inv(x, .1)), "q50": R4(q_inv(x, .5)), "q90": R4(q_inv(x, .9))}


def write_csv(path, rows):
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n"); w.writeheader(); w.writerows(rows)


def round_lengths(R):
    return np.diff(np.concatenate([np.zeros((R["end"].shape[0], 1)), round_ends(R)], axis=1), axis=1)


def recount(D, boards):
    """別の書き方での数え直し：回ごとに台の空く時刻を足し、いちばん遅い台を回の長さとする"""
    total = np.zeros(len(D)); i = np.arange(len(D))
    for ids in ko_structure(64)["rounds"]:
        load = np.zeros((len(D), boards))
        for m in ids:
            load[i, load.argmin(1)] += D[:, m]
        total += load.max(1)
    return total


def main():
    F = make_field(); D = durations(F)
    got = field_check(F)
    L = {b: round_lengths(run_ko(D, boards=b)) for b in BS}
    fin = {b: L[b].sum(1) for b in BS}
    f8, f16 = fin[8], fin[16]
    ratio = f16 / f8
    nr = [32, 16, 8, 4, 2, 1]
    rows = [{"round": r + 1, "matches": nr[r], **{f"waves_b{b}": -(-nr[r] // b) for b in BS}, **{f"len_b{b}": R4(L[b][:, r].mean()) for b in BS},
             "shrink_8_16": R4((L[8][:, r] - L[16][:, r]).mean()), "ratio_8_16": R4(L[16][:, r].mean() / L[8][:, r].mean())} for r in range(6)]
    write_csv(RES / "by_round.csv", rows)
    bb = [{"boards": b, "waves": waves(64, b), "plan": waves(64, b) * 25, "finish": R4(fin[b].mean()), "delay": R4(fin[b].mean() - waves(64, b) * 25),
           "ratio_to_half_boards": "" if b == 4 else R4(fin[b].mean() / fin[b // 2].mean()), "plan_ratio_to_half_boards": "" if b == 4 else R4(waves(64, b) / waves(64, b // 2))} for b in BS]
    write_csv(RES / "by_boards.csv", bb)

    rob = []

    def add(label, DD, mode="round", b0=8, b1=16):
        a = finish(run_ko(DD, boards=b0, mode=mode)); b = finish(run_ko(DD, boards=b1, mode=mode))
        rob.append({"setting": label, "boards_from": b0, "boards_to": b1, "finish_from": R4(a.mean()), "finish_to": R4(b.mean()), "diff": R4((a - b).mean()), "ratio": R4(b.mean() / a.mean()),
                    "shrink_pct": R4((1 - b.mean() / a.mean()) * 100), "half_or_less_pct": R4((b <= a / 2).mean() * 100)})
    add("既定（回ごとにそろえる）", D); add("台4→8", D, b0=4, b1=8); add("台16→32", D, b0=16, b1=32)
    add("空いた台から始める進め方", D, mode="free")
    add("長引く試合なし", durations(F, long_p=0)); add("ばらつきなし（全試合25分）", durations(F, sigma=0, long_p=0))
    for k in range(1, 6):
        add(f"場の作り直し {NO * 100 + k}", durations(make_field(seed=NO * 100 + k)))
    write_csv(RES / "robust.csv", rob)
    write_csv(DATA / "finish_by_boards.csv", [{"tournament": t + 1, **{f"b{b}": R4(fin[b][t]) for b in BS}, "ratio_16_8": R4(ratio[t])} for t in range(len(f8))])
    late8, late16 = L[8][:, 2:].sum(1), L[16][:, 2:].sum(1)
    out = {"no": NO, "field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED},
           "main": {"finish_b8": stats(f8), "finish_b16": stats(f16), "diff": stats(f8 - f16), "ratio_of_means": R4(f16.mean() / f8.mean()), "shrink_pct": R4((1 - f16.mean() / f8.mean()) * 100),
                    "ratio_per_tournament": stats(ratio), "ratio_min": R4(ratio.min()), "ratio_max": R4(ratio.max()), "half_or_less": int((ratio <= .5).sum()), "not_shorter": int((ratio >= 1).sum()),
                    "plan_b8": 250, "plan_b16": 175, "plan_ratio": R4(175 / 250), "half_of_b8": R4(f8.mean() / 2),
                    "rounds_1_2_b8": R4(L[8][:, :2].sum(1).mean()), "rounds_1_2_b16": R4(L[16][:, :2].sum(1).mean()), "rounds_1_2_ratio": R4(L[16][:, :2].sum(1).mean() / L[8][:, :2].sum(1).mean()),
                    "rounds_3_6_b8": R4(late8.mean()), "rounds_3_6_b16": R4(late16.mean()), "rounds_3_6_max_abs_diff": R4(np.abs(late8 - late16).max()),
                    "rounds_3_6_share_b8_pct": R4(late8.mean() / f8.mean() * 100), "rounds_3_6_share_b16_pct": R4(late16.mean() / f16.mean() * 100), "by_round": rows, "by_boards": bb},
           "recount_max_abs_diff": {f"b{b}": R4(np.abs(recount(D, b) - fin[b]).max()) for b in BS}, "robust": rob}
    json.dump(out, open(RES / f"a{NO}_main.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)

    fig, ax = plt.subplots(figsize=(8.4, 3.8))
    cols = ["#1f5fae", BLUE, "#c9c8c2", "#b6b5af", GRAY, "#8b8a85"]; nm = ["1回戦", "2回戦", "3回戦", "4回戦", "準決勝", "決勝"]
    for y, b in ((1, 8), (0, 16)):
        left = 0
        for r in range(6):
            w = L[b][:, r].mean(); ax.barh(y, w, left=left, color=cols[r], edgecolor="white", height=.55, zorder=2)
            ax.text(left + w / 2, y, f"{nm[r]}\n{round_half_up(w, 1)}", ha="center", va="center", fontsize=8.5, zorder=3, color="white" if r < 2 else INK); left += w
        ax.text(left + 3, y, f"{round_half_up(left, 1)}分", va="center")
    h = f8.mean() / 2; ax.axvline(h, color=ORANGE, ls="--", lw=1.4, zorder=1); ax.text(h + 2, 1.47, f"台8つの半分 {round_half_up(h, 1)}分", color=ORANGE, va="center", fontsize=10)
    ax.set_yticks([1, 0], ["台8つ", "台16"]); ax.set_ylim(-.45, 1.65); ax.set_xlim(0, 350); ax.set_xlabel("回の長さ（分、1,000大会の平均）")
    ax.set_title("縮むのは1・2回戦（青）だけで、3回戦から後（灰）は同じ", loc="left")
    save(fig, f"a{NO}_by_round.png", SRC)

    fig, ax = plt.subplots(figsize=(8, 4.3)); x = np.arange(4)
    ax.bar(x - .2, [r["plan"] for r in bb], .38, color=LIGHT, label="見込み（波の数×25分）"); ax.bar(x + .2, [r["finish"] for r in bb], .38, color=BLUE, label="数えた終わる時刻（平均）")
    for i, r in enumerate(bb):
        t = "" if i == 0 else f"\n前の{round_half_up(r['ratio_to_half_boards'], 2)}倍"
        ax.text(i + .2, r["finish"] + 6, f"{round_half_up(r['finish'], 1)}{t}", ha="center", fontsize=9.5)
    ax.set_xticks(x, [f"台{b}" for b in BS]); ax.set_ylim(0, 560); ax.set_ylabel("分"); ax.legend(frameon=False); ax.set_title("台を倍にするごとに、縮み方は小さくなる", loc="left")
    save(fig, f"a{NO}_by_boards.png", SRC)

    fig, ax = plt.subplots(figsize=(8, 4.2))
    ax.hist(ratio, bins=np.arange(.5, 1.0001, .02), color=BLUE, edgecolor="white", linewidth=.5)
    top = ax.get_ylim()[1]; ax.set_ylim(0, top * 1.14)
    for v, c, t, ha, dx in ((.5, ORANGE, "半分（0.5倍）", "left", .005), (.7, GRAY, "見込みの比0.7倍", "right", -.005), (f16.mean() / f8.mean(), INK, f"平均どうしの比{round_half_up(f16.mean() / f8.mean(), 3)}倍", "left", .005)):
        ax.axvline(v, color=c, lw=1.5, ls="--"); ax.text(v + dx, top * 1.07, t, color=c, ha=ha, fontsize=10)
    ax.set_xlim(.48, 1.0); ax.set_xlabel("大会ごとの比（台16の終わる時刻÷台8つの終わる時刻）"); ax.set_ylabel("大会の数"); ax.set_title("半分まで縮んだ大会はない（1,000大会）", loc="left")
    save(fig, f"a{NO}_ratio_hist.png", SRC)
    print(json.dumps({k: out[k] for k in ("main", "recount_max_abs_diff", "robust")}, ensure_ascii=False, indent=0)); print(out["field_check"]["all_equal"])


if __name__ == "__main__":
    main()
