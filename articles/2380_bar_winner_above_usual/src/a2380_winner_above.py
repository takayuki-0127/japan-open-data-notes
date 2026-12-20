"""2380 24人の大会で優勝した人の記録は、その人のふだん越えられる高さより平均何cm高いのか？（跳ぶ高さ）

企画132の共通の場（場の種2373）の大会1,000回×24人の乱数を使う。
「ふだん越えられる高さ」＝その人の1,000回の記録の平均（記録なしを除く）。
「優勝した人」＝順位1の人（同じ順位の1位が2人以上なら全員を数える）。
数える量＝（優勝した大会の記録 − その人の記録の平均）の平均。本当の力 b との差も並べる。
確かめの跳ぶ人12人・24人・48人は、場面の種2380で場を作り直す（make_field(seed=2380, n=…)）。
"""
import json
import time
import numpy as np
import matplotlib.pyplot as plt
from common import (make_field, simulate, heights, ranks, field_check, q_inv, FIELD_EXPECTED,
                    RES, DATA, save, BLUE, ORANGE, GRAY, GREEN, INK, LIGHT)

SRC = "出典：作成者が置いた架空のデータ（記事2380。架空の跳ぶ競技、共通の場の乱数 seed 2373）"


def jname(i):
    return f"J{int(i) + 1:02d}"


def summ(x):
    x = np.asarray(x, dtype=float)
    return {"mean": float(x.mean()), "q10": float(q_inv(x, 0.1)), "q50": float(q_inv(x, 0.5)), "q90": float(q_inv(x, 0.9))}


def winner_excess(b, d, e, hs=None):
    r = simulate(b, d, e, hs=hs)
    rk = ranks(r)
    avg = np.nanmean(r["rec"], axis=0)                 # その人の1,000回の記録の平均（記録なしを除く）
    win = (rk == 1) & ~np.isnan(r["rec"])
    mm, jj = np.nonzero(win)
    exc = r["rec"][mm, jj] - avg[jj]
    exb = r["rec"][mm, jj] - b[jj]
    n_first = (rk == 1).sum(axis=1)
    return {"r": r, "rk": rk, "avg": avg, "mm": mm, "jj": jj, "exc": exc, "exb": exb, "n_first": n_first,
            "summary": {"n_jumpers": len(b), "winner_minus_own_mean": float(exc.mean()),
                        "winner_minus_b": float(exb.mean()),
                        "all_rec_minus_b": float(np.nanmean(r["rec"] - b)),
                        "winners_counted": int(len(exc)),
                        "meets_with_tied_first": int((n_first >= 2).sum()),
                        "share_winner_above_own_mean": float((exc > 0).mean()),
                        "mean_winner_rec": float(r["rec"][mm, jj].mean())}}


def main():
    t0 = time.time()
    got = field_check()
    out = {"field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}}
    b, d, e = make_field()

    # ---- 主な数え：共通の場のまま ----
    w = winner_excess(b, d, e)
    m = dict(w["summary"])
    m["winner_minus_own_mean_dist"] = summ(w["exc"])
    # 所有者の記録の平均どうしの差（全員の記録 − その人の平均 の平均は作りどおり0）
    r, rk, avg = w["r"], w["rk"], w["avg"]
    m["all_minus_own_mean"] = float(np.nanmean(r["rec"] - avg))
    m["tied_first_sizes"] = {str(k): int((w["n_first"] == k).sum()) for k in sorted(set(w["n_first"].tolist()))}
    # 人ごと
    byj = []
    for i in np.argsort(-b):
        sel = w["jj"] == i
        byj.append({"jumper": jname(i), "b": float(b[i]), "own_mean": float(avg[i]),
                    "own_mean_minus_b": float(avg[i] - b[i]), "wins": int(sel.sum()),
                    "excess_when_win": float(w["exc"][sel].mean()) if sel.any() else float("nan"),
                    "rec_when_win": float(r["rec"][w["mm"][sel], i].mean()) if sel.any() else float("nan")})
    m["by_jumper"] = byj
    # J21 だけが1位の大会と、J21 が1位でない大会
    j21 = int(np.argmax(b))
    sole_j21 = (rk[:, j21] == 1) & (w["n_first"] == 1)
    not_j21 = rk[:, j21] != 1
    in_sole = sole_j21[w["mm"]]; in_not = not_j21[w["mm"]]
    m["split"] = {"meets_j21_sole": int(sole_j21.sum()), "excess_j21_sole": float(w["exc"][in_sole].mean()),
                  "meets_j21_not_first": int(not_j21.sum()), "winners_in_j21_not_first": int(in_not.sum()),
                  "excess_j21_not_first": float(w["exc"][in_not].mean()),
                  "meets_j21_tied_first": int(((rk[:, j21] == 1) & (w["n_first"] >= 2)).sum()),
                  "excess_j21_tied_first_all_winners": float(w["exc"][((rk[:, j21] == 1) & (w["n_first"] >= 2))[w["mm"]]].mean())}
    out["main"] = m
    print("main", round(time.time() - t0, 1))

    # ---- 確かめ：刻み2・5cm、跳ぶ人12・24・48人（場面の種2380で作り直す） ----
    rob = []
    for name, kw in [("刻み3cm（共通の場）", None), ("刻み2cm", dict(hs=heights(180, 2))), ("刻み5cm", dict(hs=heights(180, 5)))]:
        s = m if kw is None else winner_excess(b, d, e, **kw)["summary"]
        rob.append({"variant": name, **{k: s[k] for k in ("n_jumpers", "winner_minus_own_mean", "winner_minus_b",
                                                           "all_rec_minus_b", "winners_counted", "meets_with_tied_first",
                                                           "share_winner_above_own_mean")}})
    for n in (12, 24, 48):
        bb, dd, ee = make_field(seed=2380, n=n)
        s = winner_excess(bb, dd, ee)["summary"]
        srt = np.sort(bb)[::-1]
        rob.append({"variant": f"{n}人（種2380で作り直し）", **{k: s[k] for k in ("n_jumpers", "winner_minus_own_mean", "winner_minus_b",
                                                                              "all_rec_minus_b", "winners_counted",
                                                                              "meets_with_tied_first", "share_winner_above_own_mean")},
                    "b_top1": float(srt[0]), "b_gap_top1_top2": float(srt[0] - srt[1])})
        del bb, dd, ee
    for x in rob:
        x.setdefault("b_top1", float(np.sort(b)[::-1][0])); x.setdefault("b_gap_top1_top2", float(np.sort(b)[::-1][0] - np.sort(b)[::-1][1]))
    out["robust"] = rob
    print("robust", round(time.time() - t0, 1))

    # ---- 書き出し ----
    with open(RES / "a2380_main.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)

    def wcsv(path, rows):
        with open(path, "w", encoding="utf-8") as f:
            ks = list(rows[0].keys()); f.write(",".join(ks) + "\n")
            for x in rows:
                f.write(",".join(f"{x[k]:.6f}" if isinstance(x[k], float) else str(x[k]) for k in ks) + "\n")
    wcsv(RES / "robust.csv", rob)
    wcsv(RES / "by_jumper.csv", byj)
    with open(DATA / "winners.csv", "w", encoding="utf-8") as f:
        f.write("meet,jumper,rec,own_mean,excess,rec_minus_b\n")
        for k in range(len(w["exc"])):
            i = w["jj"][k]
            f.write(f"{w['mm'][k] + 1},{jname(i)},{r['rec'][w['mm'][k], i]:.0f},{avg[i]:.6f},{w['exc'][k]:.6f},{w['exb'][k]:.6f}\n")

    # ---- 図1：優勝した大会の記録 − その人の記録の平均 ----
    exc = w["exc"]
    fig, ax = plt.subplots(figsize=(8, 4.2))
    bins = np.arange(np.floor(exc.min()) - 0.5, np.ceil(exc.max()) + 1.5, 1.0)
    ax.hist(exc, bins=bins, color=BLUE, alpha=0.9)
    ax.axvline(0, color=GRAY, lw=1)
    ax.axvline(exc.mean(), color=ORANGE, lw=1.6)
    ax.set_ylim(0, ax.get_ylim()[1] * 1.12)
    ax.text(exc.mean() + 0.3, ax.get_ylim()[1] * 0.92, f"平均 +{exc.mean():.3f}cm", color=ORANGE, fontsize=9.5)
    ax.set_xlabel("優勝した大会の記録 − その人の1,000回の記録の平均（cm）")
    ax.set_ylabel(f"優勝として数えた人の数（{len(exc):,}）")
    ax.set_title("優勝した大会の記録は、その人のふだんより高い")
    save(fig, "a2380_winner_excess_hist.png", SRC + "。1位が2人以上の大会は全員を数えた")

    # ---- 図2：人ごとの優勝の数と、そのときのふだんとの差 ----
    wj = [x for x in byj if x["wins"] > 0]
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.3))
    x = np.arange(len(wj))
    ax = axes[0]
    ax.bar(x, [v["wins"] for v in wj], color=BLUE, width=0.6)
    for xi, v in zip(x, wj):
        ax.text(xi, v["wins"] + 10, f"{v['wins']}", ha="center", fontsize=8)
    ax.set_xticks(x); ax.set_xticklabels([v["jumper"] for v in wj], fontsize=8, rotation=90)
    ax.set_ylabel("1位になった大会の数（1,000回のうち）"); ax.set_ylim(0, max(v["wins"] for v in wj) * 1.12)
    ax.set_title("1位の大会の数（力の強い順）", fontsize=12)
    ax = axes[1]
    ax.bar(x, [v["excess_when_win"] for v in wj], color=[BLUE if v["wins"] >= 30 else LIGHT for v in wj], width=0.6)
    ax.axhline(0, color=INK, lw=0.8)
    ax.set_xticks(x); ax.set_xticklabels([v["jumper"] for v in wj], fontsize=8, rotation=90)
    ax.set_ylabel("1位の大会の記録 − その人の平均（cm）")
    ax.set_title("1位の大会での、ふだんとの差", fontsize=12)
    save(fig, "a2380_by_jumper.png", SRC + "。右の薄い色は1位の大会が30未満の人")

    # ---- 図3：確かめ ----
    fig, ax = plt.subplots(figsize=(8.8, 4.3))
    x = np.arange(len(rob))
    ax.bar(x - 0.2, [v["winner_minus_own_mean"] for v in rob], width=0.4, color=BLUE, label="その人の記録の平均との差")
    ax.bar(x + 0.2, [v["winner_minus_b"] for v in rob], width=0.4, color=GRAY, label="本当の力 b との差")
    for xi, v in zip(x, rob):
        ax.text(xi - 0.2, v["winner_minus_own_mean"] + 0.05, f"+{v['winner_minus_own_mean']:.2f}", ha="center", fontsize=8)
    ax.axhline(0, color=INK, lw=0.8)
    ax.set_xticks(x); ax.set_xticklabels([v["variant"].replace("（種2380で作り直し）", "\n種2380の場").replace("（共通の場）", "\n共通の場") for v in rob], fontsize=8.5)
    ax.set_ylabel("優勝した大会の記録との差（cm）")
    ax.legend(frameon=False, fontsize=9, loc="lower left")
    ax.set_title("刻みと跳ぶ人の数を変えた確かめ")
    save(fig, "a2380_checks.png", SRC + "。12・24・48人は場面の種2380で力を引き直した場")
    print("done", round(time.time() - t0, 1))


if __name__ == "__main__":
    main()
