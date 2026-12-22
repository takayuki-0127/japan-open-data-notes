"""2749 空いた台から始める進め方でも、勝ち上がった人は相手の試合が終わるまで次を始められないので、回ごとにそろえる進め方より何分しか早まらないのか？（大会の進行表）

企画163の共通の場（場の種2745、1,000大会、64人の勝ち抜き・台8つ）で、回ごとにそろえる進め方と空いた台から始める進め方を、同じ長さの試合で比べる。
主に数えるもの：早まる分（大会ごとの差）の散らばり、早まる分がどの回の終わりでたまるか、終わる時刻を決めた試合の列（すき間なくつながる試合）の数と長さ。
下限の目安：試合の長さの合計÷8（台の分）と、1回戦から決勝までの試合の連なりでいちばん長いもの（相手を待つ分）。
確かめ：台4・16、休み15分、片付け3分、場の作り直し（seed 2749×100＋1〜5）。
"""
import json
import time
import numpy as np
import matplotlib.pyplot as plt
from common import (make_field, durations, run_ko, finish, round_ends, ko_structure, field_check, FIELD_EXPECTED, q_inv,
                    round_half_up, RES, DATA, save, BLUE, ORANGE, GRAY, INK, LIGHT)

NO = 2749
SRC = f"出典：作成者が置いた架空のデータ（記事{NO}）。企画163の共通の場、乱数 seed 2745"
R4 = lambda x, nd=4: round_half_up(x, nd)
RNAMES = ["1回戦", "2回戦", "3回戦", "4回戦", "準決勝", "決勝"]


def stats(x):
    return {"mean": R4(x.mean()), "sd": R4(x.std()), "min": R4(x.min()), "q10": R4(q_inv(x, .1)), "q25": R4(q_inv(x, .25)),
            "q50": R4(q_inv(x, .5)), "q75": R4(q_inv(x, .75)), "q90": R4(q_inv(x, .9)), "max": R4(x.max())}


def last_chain(R, mode):
    """終わる時刻を決めた試合の列：いちばん遅く終わった試合から、その始まりを決めた試合へさかのぼる。
    始まりを決めた試合＝回ごとにそろえるなら前の回のいちばん遅い試合、空いた台からなら前の2試合の遅い方。どちらでもなければ同じ台の前の試合。
    どの始まりも列の1つ前の試合の終わりと同じ時刻なので、列の長さの合計が終わる時刻になる。返り値：大会ごとの試合の番号のリスト（早い順）"""
    S, E, B, st = R["start"], R["end"], R["board"], R["st"]
    out = []
    for t in range(S.shape[0]):
        m = int(E[t].argmax()); path = [m]
        while S[t, m] > 1e-9:
            r = int(st["rnd"][m])
            if r == 0:
                cand = []
            elif mode == "round":
                cand = st["rounds"][r - 1]
            else:
                cand = [int(f) for f in st["feed"][m]]
            prev = -1
            if cand:
                c = max(cand, key=lambda i: E[t, i])
                if abs(E[t, c] - S[t, m]) < 1e-9:
                    prev = c
            if prev < 0:
                prev = int(np.where((B[t] == B[t, m]) & (np.abs(E[t] - S[t, m]) < 1e-9))[0][0])
            m = prev; path.append(m)
        out.append(path[::-1])
    return out


def wcsv(path, rows):
    with open(path, "w", encoding="utf-8") as f:
        ks = list(rows[0]); f.write(",".join(ks) + "\n")
        for x in rows:
            f.write(",".join(str(x[k]) for k in ks) + "\n")


def main():
    t0 = time.time()
    F = make_field(); D = durations(F); D63 = D[:, :63]; T = len(D)
    got = field_check(F)
    out = {"field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}}
    A, B = run_ko(D, mode="round"), run_ko(D, mode="free")
    fa, fb = finish(A), finish(B); g = fa - fb
    ea, eb = round_ends(A), round_ends(B)

    # 下限の目安
    work = D63.sum(1) / 8
    feed = ko_structure()["feed"]; path = np.zeros_like(D63)
    for m in range(63):
        a, b = feed[m]
        path[:, m] = D63[:, m] + (0 if a < 0 else np.maximum(path[:, a], path[:, b]))
    chain = path[:, 62]; bound = np.maximum(work, chain)

    # 回ごとの早まり（1e-9分より小さい計算の誤差は0とする）
    cum = ea - eb
    inc = np.diff(np.concatenate([np.zeros((T, 1)), cum], axis=1), axis=1)
    inc[np.abs(inc) < 1e-9] = 0.0
    by_round = []
    for r in range(6):
        by_round.append({"round": r + 1, "end_round_sync": R4(ea[:, r].mean()), "end_free": R4(eb[:, r].mean()), "cum_gain": R4(cum[:, r].mean()),
                         "added_gain": R4(inc[:, r].mean()), "added_share_pct": R4(inc[:, r].mean() / g.mean() * 100),
                         "added_q10": R4(q_inv(inc[:, r], .1)), "added_q90": R4(q_inv(inc[:, r], .9)),
                         "zero_tours": int((inc[:, r] == 0).sum()), "negative_tours": int((inc[:, r] < 0).sum()),
                         "largest_tours": int((inc.argmax(1) == r).sum())})

    # 終わる時刻を決めた試合の列
    ch = {}
    for nm, R, f, md in (("round_sync", A, fa, "round"), ("free", B, fb, "free")):
        P = last_chain(R, md)
        n = np.array([len(p) for p in P]); s = np.array([D63[t, p].sum() for t, p in enumerate(P)])
        ch[nm] = {"games_mean": R4(n.mean()), "game_len_mean": R4(s.sum() / n.sum()), "sum_equals_finish": bool(np.abs(s - f).max() < 1e-6),
                  "r1r2_games_mean": R4(np.mean([sum(m < 48 for m in p) for p in P])),
                  "r1r2_min_mean": R4(np.mean([D63[t, [m for m in p if m < 48]].sum() for t, p in enumerate(P)])),
                  "r3on_min_mean": R4(np.mean([D63[t, [m for m in p if m >= 48]].sum() for t, p in enumerate(P)]))}

    # 早まりの小さい大会・大きい大会
    od = np.argsort(g, kind="stable"); grp = []
    for nm, ix in (("small200", od[:200]), ("middle600", od[200:800]), ("large200", od[800:])):
        grp.append({"group": nm, "gain": R4(g[ix].mean()), "round_sync_finish": R4(fa[ix].mean()), "free_finish": R4(fb[ix].mean()),
                    "long_games": R4((F["U"][ix, :63] < 0.05).sum(1).mean())})
    out["main"] = {"round_sync": stats(fa), "free": stats(fb), "gain": stats(g), "gain_pct_of_round_sync": R4(g.mean() / fa.mean() * 100),
                   "free_later_tours": int((g < -1e-9).sum()), "gain_under10_tours": int((g < 10).sum()), "gain_over60_tours": int((g > 60).sum()),
                   "bound_work": R4(work.mean()), "bound_chain": R4(chain.mean()), "bound_max": R4(bound.mean()),
                   "free_minus_bound": stats(fb - bound), "chain_larger_tours": int((chain > work).sum()),
                   "corr_gain_finish_round_sync": R4(np.corrcoef(g, fa)[0, 1]), "by_round": by_round, "last_chain": ch, "groups": grp}

    # 確かめ
    rows = [{"case": "main", "round_sync": R4(fa.mean()), "free": R4(fb.mean()), "gain": R4(g.mean()), "gain_q10": R4(q_inv(g, .1)),
             "gain_q90": R4(q_inv(g, .9)), "free_later_tours": int((g < -1e-9).sum()), "top_round": int(np.argmax(inc.mean(0))) + 1}]
    cases = [("boards4", D, dict(boards=4)), ("boards16", D, dict(boards=16)), ("rest15", D, dict(rest=15)), ("turnover3", D, dict(turnover=3))]
    cases += [(f"seed{NO * 100 + k}", durations(make_field(seed=NO * 100 + k)), {}) for k in range(1, 6)]
    for nm, d, kw in cases:
        a, b = run_ko(d, mode="round", **kw), run_ko(d, mode="free", **kw)
        x = finish(a) - finish(b); c = (round_ends(a) - round_ends(b)).mean(0)
        rows.append({"case": nm, "round_sync": R4(finish(a).mean()), "free": R4(finish(b).mean()), "gain": R4(x.mean()), "gain_q10": R4(q_inv(x, .1)),
                     "gain_q90": R4(q_inv(x, .9)), "free_later_tours": int((x < -1e-9).sum()), "top_round": int(np.argmax(np.diff(np.concatenate([[0], c])))) + 1})
    out["robust"] = rows
    # 1578 の results（random_duration.csv、16チーム・4面・標準偏差0.2）から写した値。単位は枠（平均の試合の長さ＝1枠）
    out["cited_1578"] = {"teams16_courts4_sd02_wait_round": 5.613, "teams16_courts4_sd02_no_wait": 5.385, "difference": R4(5.613 - 5.385, 3)}

    with open(RES / f"a{NO}_main.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    wcsv(RES / "by_round.csv", by_round); wcsv(RES / "robust.csv", rows)
    wcsv(DATA / "gain_per_tournament.csv", [dict(tournament=t + 1, round_sync=R4(fa[t]), free=R4(fb[t]), gain=R4(g[t]),
         **{f"added_r{r + 1}": R4(inc[t, r]) for r in range(6)}) for t in range(T)])

    # 図1：早まる分の散らばり
    fig, ax = plt.subplots(figsize=(8, 4.2))
    ax.hist(g, bins=np.arange(0, 100, 5), color=BLUE, edgecolor="white")
    ax.axvline(g.mean(), color=ORANGE, lw=2, label=f"平均 {R4(g.mean(), 2):.2f}分")
    for q, l in ((.1, "10%点・90%点"), (.9, None)):
        ax.axvline(q_inv(g, q), color=INK, lw=1, ls="--", label=l)
    ax.set_xlim(0, 100); ax.set_xlabel("空いた台から始めると早まる分（分）"); ax.set_ylabel("大会の数（1,000大会のうち）")
    ax.legend(frameon=False); ax.set_title("早まる分は大会ごとに大きく散らばる")
    save(fig, f"a{NO}_gain_hist.png", SRC)

    # 図2：どの回で早まるか
    fig, ax = plt.subplots(figsize=(8, 4.2)); x = np.arange(6); v = inc.mean(0)
    ax.bar(x, v, color=BLUE, width=.6)
    ax.vlines(x[1:5], [q_inv(inc[:, r], .1) for r in range(1, 5)], [q_inv(inc[:, r], .9) for r in range(1, 5)], color=INK, lw=1.2,
              label="大会ごとの10%点〜90%点")
    for i in range(6):
        mid = 0 < i < 5
        ax.text(i + (.05 if mid else 0), v[i] + .5, f"{R4(v[i], 2):.2f}分" if mid else "0分", ha="left" if mid else "center", fontsize=9.5)
    ax.set_xticks(x, RNAMES); ax.set_ylim(0, 30); ax.set_ylabel("その回で新しく早まった分（分）")
    ax.legend(frameon=False); ax.set_title("早まりは2回戦でいちばんたまり、1回戦と決勝では0")
    save(fig, f"a{NO}_gain_by_round.png", SRC)

    # 図3：下限の目安と並べる
    fig, ax = plt.subplots(figsize=(8, 3.8))
    lab = ["回ごとにそろえる", "空いた台から始める", "目安：2つの大きい方", "目安：台の分（合計÷8）", "目安：相手を待つ分（連なり）"]
    val = [fa.mean(), fb.mean(), bound.mean(), work.mean(), chain.mean()]
    ax.barh(range(5), val, color=[GRAY, BLUE, ORANGE, LIGHT, LIGHT], height=.6)
    for i, z in enumerate(val):
        ax.text(z + 3, i, f"{R4(z, 2):.2f}分", va="center", fontsize=10)
    ax.set_yticks(range(5), lab); ax.invert_yaxis(); ax.set_xlim(0, 360); ax.set_xlabel("分（1,000大会の平均）")
    ax.set_title("空いた台から始めても、下限の目安には届かない")
    save(fig, f"a{NO}_bounds.png", SRC, y=-0.05)
    print(json.dumps(out["main"], ensure_ascii=False)); print(*rows, sep="\n")
    print(out["field_check"]["all_equal"], "sec", round(time.time() - t0, 1))


if __name__ == "__main__":
    main()
