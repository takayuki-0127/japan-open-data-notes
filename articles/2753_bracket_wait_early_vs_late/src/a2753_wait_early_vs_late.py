"""2753 勝ち抜きで同じ人が次の試合に呼ばれるまでの待ちは、1回戦で早く終わった人と遅く終わった人とで平均何分違うのか？（大会の進行表）

企画163の共通の場（場の種2745、64人・台8つ・1,000大会）。1回戦の試合 j の勝った人の待ち＝2回戦の試合（32＋j÷2 の切り捨て）の
始まり−試合 j の終わり。大会ごとに1回戦の32試合を終わった順に並べ、早い8試合と遅い8試合の待ちの平均を比べる。
待ちは「相手の試合が終わるまで」と「2人がそろってから始まるまで」に分ける（足すと待ちに等しい）。
確かめ：空いた台から始める進め方、台4・16・32、全試合25分、場の作り直し（seed 2753×100＋1〜5）。
"""
import csv
import json
import time
import numpy as np
import matplotlib.pyplot as plt
from common import (make_field, durations, run_ko, field_check, FIELD_EXPECTED, q_inv, round_half_up,
                    RES, DATA, save, BLUE, ORANGE, GRAY, GREEN, INK, LIGHT)

NO = 2753
SRC = f"出典：作成者が置いた架空のデータ（記事{NO}）。共通の場の乱数 seed 2745、1,000大会"
R = lambda x, nd=4: round_half_up(x, nd)
MODE_JA = {"round": "回ごとにそろえる", "free": "空いた台から始める"}


def stats(x):
    return {"mean": R(x.mean()), "q10": R(q_inv(x, .1)), "q50": R(q_inv(x, .5)), "q90": R(q_inv(x, .9))}


def waits(D, mode="round", boards=8):
    r = run_ko(D, mode=mode, boards=boards)
    e = r["end"][:, :32]
    j = np.arange(32)
    s2 = r["start"][:, 32 + j // 2]          # 次の試合（2回戦）の始まり
    both = np.maximum(e, e[:, j ^ 1])        # 2人がそろう時刻（相手の試合は j^1）
    order = np.argsort(e, axis=1, kind="stable")   # 終わった順（同じなら試合の番号順）
    return {"end": e, "start2": s2, "wait": s2 - e, "opp": both - e, "after": s2 - both, "order": order}


def pick(x, order, a, b):
    return np.take_along_axis(x, order[:, a:b], 1)


def summary(w):
    o = w["order"]
    d = pick(w["wait"], o, 0, 8).mean(1) - pick(w["wait"], o, 24, 32).mean(1)
    out = {"wait_all": R(w["wait"].mean()),
           "early8": R(pick(w["wait"], o, 0, 8).mean()), "late8": R(pick(w["wait"], o, 24, 32).mean()), "diff": R(d.mean()),
           "diff_by_tour": stats(d), "late_longer_tours": int((d < 0).sum()),
           "first16": R(pick(w["wait"], o, 0, 16).mean()), "last16": R(pick(w["wait"], o, 16, 32).mean()),
           "half_diff": R(pick(w["wait"], o, 0, 16).mean() - pick(w["wait"], o, 16, 32).mean()),
           "corr_end_wait": R(np.corrcoef(w["end"].ravel(), w["wait"].ravel())[0, 1])}
    for k in ("end", "start2", "opp", "after"):
        out[f"{k}_early8"] = R(pick(w[k], o, 0, 8).mean()); out[f"{k}_late8"] = R(pick(w[k], o, 24, 32).mean())
    out["end_gap"] = R(pick(w["end"], o, 24, 32).mean() - pick(w["end"], o, 0, 8).mean())
    out["start2_gap"] = R(pick(w["start2"], o, 24, 32).mean() - pick(w["start2"], o, 0, 8).mean())
    out["opp_share_all_pct"] = R(100 * w["opp"].mean() / w["wait"].mean())
    out["early8_from_match1_8_pct"] = R(100 * (o[:, :8] < 8).mean())
    assert np.allclose(w["opp"] + w["after"], w["wait"])
    return out, d


def write_csv(path, rows):
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)


def main():
    t0 = time.time()
    got = field_check()
    out = {"field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}}
    D = durations(make_field())
    W = {m: waits(D, m) for m in MODE_JA}
    main_, diffs = {}, {}
    for m in MODE_JA:
        main_[m], diffs[m] = summary(W[m])
    flat = np.full((1, 63), 25.0)
    main_["all25"] = {m: {k: summary(waits(flat, m))[0][k] for k in ("wait_all", "early8", "late8", "diff")} for m in MODE_JA}
    out["main"] = main_

    rob = []
    def add(case, mode, s):
        rob.append({"case": case, "mode": MODE_JA[mode], **{k: s[k] for k in ("wait_all", "early8", "late8", "diff", "corr_end_wait", "opp_share_all_pct", "late_longer_tours")}})
    for m in MODE_JA:
        add("主な置き方（台8つ）", m, main_[m])
    for b in (4, 16, 32):
        for m in MODE_JA:
            add(f"台{b}", m, summary(waits(D, m, b))[0])
    for k in range(1, 6):
        D2 = durations(make_field(seed=NO * 100 + k))
        for m in MODE_JA:
            add(f"場の作り直し seed {NO * 100 + k}", m, summary(waits(D2, m))[0])
    out["robust"] = rob

    # 終わった順（1〜32番目）ごとの平均
    by = []
    for i in range(32):
        d = {"finish_order": i + 1}
        for m in MODE_JA:
            w = W[m]
            for k in ("end", "wait", "opp", "after"):
                d[f"{k}_{m}"] = R(pick(w[k], w["order"], i, i + 1).mean())
        by.append(d)
    with open(RES / f"a{NO}_main.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    write_csv(RES / "robust.csv", rob)
    write_csv(RES / "by_finish_order.csv", by)
    write_csv(DATA / "diff_per_tour.csv", [{"tour": t + 1, "diff_round": R(diffs["round"][t]), "diff_free": R(diffs["free"][t])} for t in range(len(D))])
    figs(main_, by, diffs)
    print(json.dumps(out["main"], ensure_ascii=False, indent=0))
    for r in rob: print(r)
    print("all_equal", out["field_check"]["all_equal"], "sec", round(time.time() - t0, 1))


def figs(m, by, diffs):
    # 図1：早い8人と遅い8人の待ち（内わけ）
    fig, ax = plt.subplots(figsize=(8.2, 4.6))
    xs = [0, 1, 2.6, 3.6]
    labs, opp, aft = [], [], []
    for k in ("round", "free"):
        for g, ja in (("early8", "早い8人"), ("late8", "遅い8人")):
            labs.append(ja); opp.append(m[k][f"opp_{g}"]); aft.append(m[k][f"after_{g}"])
    ax.bar(xs, opp, color=ORANGE, width=0.7, label="相手の試合が終わるまで")
    ax.bar(xs, aft, bottom=opp, color=LIGHT, width=0.7, label="2人がそろってから始まるまで")
    for x, a, b in zip(xs, opp, aft):
        ax.text(x, a + b + 1.5, f"{a + b:.1f}分", ha="center", fontsize=10)
        ax.text(x, a + b / 2, f"{b:.1f}", ha="center", va="center", fontsize=8.5)
        if a > 6: ax.text(x, a / 2, f"{a:.1f}", ha="center", va="center", fontsize=8.5, color="white")
    ax.set_xticks(xs, labs)
    for x, k in ((0.5, "round"), (3.1, "free")):
        ax.text(x, -0.16, f"{MODE_JA[k]}進め方（差 {m[k]['diff']:.1f}分）", ha="center", va="top", fontsize=10, transform=ax.get_xaxis_transform())
    ax.set_ylabel("次の試合が始まるまでの待ち（分）"); ax.set_ylim(0, 118)
    ax.legend(frameon=False, fontsize=9, loc="upper right")
    ax.set_title("1回戦で早く終わった人ほど、次の試合まで長く待つ")
    save(fig, f"a{NO}_early_late.png", SRC, y=-0.08)

    # 図2：終わった順と待ち
    fig, ax = plt.subplots(figsize=(8.2, 4.4))
    x = [d["finish_order"] for d in by]
    ax.axvspan(0.5, 8.5, color=LIGHT, alpha=.35, lw=0); ax.axvspan(24.5, 32.5, color=GRAY, alpha=.25, lw=0)
    ax.plot(x, [d["wait_round"] for d in by], "o-", color=BLUE, ms=4, label="回ごとにそろえる進め方")
    ax.plot(x, [d["wait_free"] for d in by], "s-", color=ORANGE, ms=4, label="空いた台から始める進め方")
    ax.text(4.5, 4, "早い8人", ha="center", fontsize=9); ax.text(28.5, 4, "遅い8人", ha="center", fontsize=9)
    ax.set_xlim(0.5, 32.5); ax.set_ylim(0, 125); ax.set_xticks([1, 8, 16, 24, 32])
    ax.set_xlabel("1回戦の32試合を終わった順に並べた順番"); ax.set_ylabel("待ちの平均（分）")
    ax.legend(frameon=False, fontsize=9); ax.set_title("終わった順ごとの、次の試合までの待ち")
    save(fig, f"a{NO}_by_order.png", SRC)

    # 図3：大会ごとの差
    fig, ax = plt.subplots(figsize=(8.2, 4.2))
    lo = np.floor(min(d.min() for d in diffs.values()) / 5) * 5; hi = np.ceil(max(d.max() for d in diffs.values()) / 5) * 5
    bins = np.arange(lo, hi + 2.5, 2.5)
    ax.hist(diffs["round"], bins=bins, color=BLUE, alpha=.65, label="回ごとにそろえる進め方")
    ax.hist(diffs["free"], bins=bins, color=ORANGE, alpha=.6, label="空いた台から始める進め方")
    ax.axvline(50, color=INK, ls="--", lw=1); ax.text(50.6, ax.get_ylim()[1] * 1.03, "全試合25分なら50分", fontsize=8.5, va="bottom", ha="center")
    ax.set_xlabel("早い8人の待ち − 遅い8人の待ち（分、大会ごと）"); ax.set_ylabel("大会の数（1,000のうち）")
    ax.legend(frameon=False, fontsize=9, loc="upper left"); ax.set_title("大会ごとに見た待ちの差", pad=22)
    save(fig, f"a{NO}_diff_hist.png", SRC)


if __name__ == "__main__":
    main()
