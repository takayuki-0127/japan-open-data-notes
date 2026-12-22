"""2748 回ごとにそろえる進め方で、64人・台8つの大会の、台が空いて待っている時間は全部の台の時間の何%で、どの回にいちばんたまるのか？（大会の進行表）

企画163の共通の場（場の種2745）の1,000大会。空き＝台の数×回の長さ−その回の試合の長さの合計。
空きを「試合のない台の分」と「いちばん長い試合を待つ分」に分ける。場面の種は、場を作り直す確かめ（274801〜274805）にだけ使う。
"""
import csv
import json
import numpy as np
import matplotlib.pyplot as plt
from common import (make_field, durations, run_ko, finish, round_ends, idle_share, field_check, FIELD_EXPECTED,
                    round_half_up, RES, DATA, save, q_inv, BLUE, ORANGE, GRAY, INK, LIGHT)

NO = 2748
SRC = "出典：作成者が置いた架空のデータ（記事2748）"
R4 = lambda x: round_half_up(x, 4) + 0.0
NM = ["1回戦", "2回戦", "3回戦", "4回戦", "準決勝", "決勝"]


def stats(x):
    return {"mean": R4(x.mean()), "sd": R4(x.std()), "q10": R4(q_inv(x, .1)), "q50": R4(q_inv(x, .5)), "q90": R4(q_inv(x, .9))}


def write_csv(path, rows):
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n"); w.writeheader(); w.writerows(rows)


def idle_parts(D, R, boards):
    """回ごとの空き（台×分）を、試合のない台の分・いちばん長い試合を待つ分に分ける（大会×回）"""
    ln = np.diff(np.concatenate([np.zeros((len(D), 1)), round_ends(R)], axis=1), axis=1)
    n = np.array([len(i) for i in R["st"]["rounds"]])
    work = np.stack([D[:, i].sum(1) for i in R["st"]["rounds"]], axis=1)
    allidle = boards * ln - work
    nomatch = np.maximum(boards - n, 0) * ln
    return allidle, nomatch, allidle - nomatch, ln


def recount(R, boards):
    """別の書き方での数え直し：台ごとに試合と試合のすき間（と終わりまでの残り）を足す"""
    out = np.zeros(len(R["end"])); fin = finish(R)
    for t in range(len(out)):
        for b in range(boards):
            m = np.flatnonzero(R["board"][t] == b); m = m[np.argsort(R["start"][t, m])]
            s = np.append(R["start"][t, m], fin[t]); e = np.append(0.0, R["end"][t, m]); out[t] += (s - e).sum()
    return out


def share_of_argmax(x):
    a = x.argmax(1); return [R4((a == r).mean() * 100) for r in range(x.shape[1])]


def main():
    F = make_field(); D = durations(F)
    got = field_check(F)
    R = run_ko(D); fin = finish(R)
    al, no, wt, ln = idle_parts(D, R, 8)
    sh = idle_share(R, D)
    tot = al.sum(1).mean()
    rows = [{"round": r + 1, "matches": len(R["st"]["rounds"][r]), "len": R4(ln[:, r].mean()), "idle": R4(al[:, r].mean()), "idle_share_of_all_idle_pct": R4(al[:, r].mean() / tot * 100),
             "no_match": R4(no[:, r].mean()), "wait_longest": R4(wt[:, r].mean()), "no_match_share_in_round_pct": R4(no[:, r].mean() / al[:, r].mean() * 100),
             "idle_share_in_round_pct": R4(al[:, r].mean() / (8 * ln[:, r].mean()) * 100),
             "wait_share_of_all_wait_pct": R4(wt[:, r].mean() / wt.sum(1).mean() * 100)} for r in range(6)]
    a1, a2 = share_of_argmax(al), share_of_argmax(wt)
    for r in range(6):
        rows[r]["top_round_all_pct"] = a1[r]; rows[r]["top_round_wait_pct"] = a2[r]
    write_csv(RES / "by_round.csv", rows)

    rob = []

    def add(label, DD, boards=8):
        X = run_ko(DD, boards=boards); a, n, w, _ = idle_parts(DD, X, boards); s = idle_share(X, DD, boards)
        rob.append({"setting": label, "idle_share_pct": R4(s.mean() * 100), "idle_total": R4(a.sum(1).mean()), "no_match_total": R4(n.sum(1).mean()), "wait_total": R4(w.sum(1).mean()),
                    "top_round_all": NM[int(a.mean(0).argmax())], "top_round_wait": NM[int(w.mean(0).argmax())] if w.max() > 1e-6 else "なし（どの回も0）",
                    **{f"idle_r{r + 1}": R4(a[:, r].mean()) for r in range(6)}, **{f"wait_r{r + 1}": R4(w[:, r].mean()) for r in range(6)}})
    add("既定（台8つ）", D); add("台4", D, 4); add("台16", D, 16)
    add("長引く試合なし", durations(F, long_p=0)); add("ばらつきなし（全試合25分）", durations(F, sigma=0, long_p=0))
    for k in range(1, 6):
        add(f"場の作り直し {NO * 100 + k}", durations(make_field(seed=NO * 100 + k)))
    write_csv(RES / "robust.csv", rob)
    fr = run_ko(D, mode="free"); fs = idle_share(fr, D)
    write_csv(DATA / "idle_by_round.csv", [{"tournament": t + 1, "idle_share_pct": R4(sh[t] * 100), **{f"idle_r{r + 1}": R4(al[t, r]) for r in range(6)}, **{f"wait_r{r + 1}": R4(wt[t, r]) for r in range(6)}} for t in range(len(fin))])
    out = {"no": NO, "field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED},
           "main": {"idle_share_pct": stats(sh * 100), "idle_share_ratio_of_sums_pct": R4(tot / (8 * fin.mean()) * 100), "board_minutes": R4(8 * fin.mean()), "work_minutes": R4(D[:, :63].sum(1).mean()),
                    "idle_minutes": R4(tot), "no_match_minutes": R4(no.sum(1).mean()), "wait_minutes": R4(wt.sum(1).mean()),
                    "no_match_share_pct": R4(no.sum(1).mean() / tot * 100), "wait_share_pct": R4(wt.sum(1).mean() / tot * 100),
                    "top_round_all": NM[int(al.mean(0).argmax())], "top_round_wait": NM[int(wt.mean(0).argmax())], "by_round": rows,
                    "no_spread_formula_idle": 8 * 250 - 63 * 25, "no_spread_formula_share_pct": R4((1 - 63 * 25 / 2000) * 100)},
           "free_start": {"idle_share_pct": stats(fs * 100), "idle_minutes": R4((8 * finish(fr) - D[:, :63].sum(1)).mean()), "finish": R4(finish(fr).mean()), "diff_points": R4((sh.mean() - fs.mean()) * 100)},
           "recount_max_abs_diff": {"round": R4(np.abs(recount(R, 8) - al.sum(1)).max()), "free": R4(np.abs(recount(fr, 8) - (8 * finish(fr) - D[:, :63].sum(1))).max())}, "robust": rob}
    json.dump(out, open(RES / f"a{NO}_main.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)

    lab = [f"{n}\n({len(i)}試合)" for n, i in zip(NM, R["st"]["rounds"])]; x = np.arange(6)
    fig, ax = plt.subplots(figsize=(8, 4.6))
    ax.bar(x, wt.mean(0), color=ORANGE, label="いちばん長い試合を待つ分"); ax.bar(x, no.mean(0), bottom=wt.mean(0), color=LIGHT, label="試合のない台の分")
    for r in range(6):
        ax.text(r, al[:, r].mean() + 3, f"{round_half_up(al[:, r].mean(), 1)}", ha="center")
        if 8 < wt[:, r].mean() and no[:, r].mean() > 0:
            ax.text(r, wt[:, r].mean() / 2 if wt[:, r].mean() > 20 else wt[:, r].mean() + 7, f"{round_half_up(wt[:, r].mean(), 1)}", ha="center", va="center", fontsize=9)
    ax.set_xticks(x, lab); ax.set_ylim(0, 245); ax.set_ylabel("台が空いている時間（台×分、平均）"); ax.legend(frameon=False, loc="upper left")
    ax.set_title("空き全体は準決勝、試合のない台を除くと1回戦がいちばん多い", loc="left"); save(fig, f"a{NO}_idle_by_round.png", SRC)

    fig, ax = plt.subplots(figsize=(8, 4.3))
    ax.bar(x - .2, a1, .38, color=BLUE, label="空き全体で見る"); ax.bar(x + .2, a2, .38, color=ORANGE, label="試合のない台を除いて見る")
    for r in range(6):
        ax.text(r - .2, a1[r] + .7, f"{round_half_up(a1[r], 1)}", ha="center", fontsize=9); ax.text(r + .2, a2[r] + .7, f"{round_half_up(a2[r], 1)}", ha="center", fontsize=9)
    ax.set_xticks(x, lab); ax.set_ylabel("その回がいちばん多い大会の割合（%）"); ax.set_ylim(0, max(a1 + a2) * 1.25); ax.legend(frameon=False, loc="upper right")
    ax.set_title("大会ごとに見ると、いちばんたまる回は割れる（1,000大会）", loc="left"); save(fig, f"a{NO}_top_round.png", SRC)

    fig, ax = plt.subplots(figsize=(8, 3.6))
    it = [("台4・回ごとにそろえる", rob[1]["idle_share_pct"]), ("台8つ・空いた台から始める", R4(fs.mean() * 100)), ("台8つ・回ごとにそろえる", rob[0]["idle_share_pct"]), ("台16・回ごとにそろえる", rob[2]["idle_share_pct"])][::-1]
    ax.barh([i[0] for i in it], [i[1] for i in it], color=[BLUE if i[0] == "台8つ・回ごとにそろえる" else LIGHT for i in it])
    for i, v in enumerate(it):
        ax.text(v[1] + 1, i, f"{round_half_up(v[1], 1)}%", va="center")
    ax.set_xlim(0, 100); ax.set_xlabel("台が空いて待っている割合（%、大会ごとの割合の平均）"); ax.set_title("台の数と進め方を変えたときの空きの割合", loc="left"); save(fig, f"a{NO}_share_by_setting.png", SRC, y=-0.07)
    print(json.dumps({k: out[k] for k in ("main", "free_start", "recount_max_abs_diff", "robust")}, ensure_ascii=False, indent=0)); print(out["field_check"]["all_equal"])


if __name__ == "__main__":
    main()
