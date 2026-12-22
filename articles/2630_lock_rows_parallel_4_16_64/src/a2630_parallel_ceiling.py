"""2630 1件ずつのロックにして同時に進める処理の数を4・16・64と増やすと、よく触る上位1%のデータの取り合いで、
1秒に終わる件数はどこから伸びなくなるのか？（ロックの待ち）

企画153の共通の場（場の種2625）。閉じた形（同時に C 件を進め、1件終わるとすぐ次を始める）、60秒、触るデータ1件、
1件ずつのロック。処理は make_field(1000, 600) の1件目から順に使う（来る時刻は使わない）。
同時に1・2・4・8・16・32・64件。比べる式：いちばんよく触る1件は1秒に 1000÷2ms＝500件しか通せないので、
全体の天井は 500÷(いちばん上の1件の割合)。ロックがなければ 同時の数×500件/秒。
確かめに、偏りの強さ s＝0.7・1.1、触るデータ2件（番号の順）、上位1%（100件）の取り合いの内わけ。
"""
import json
import time
import numpy as np
import matplotlib.pyplot as plt
from common import (make_field, locksets, sim_locks, popularity, field_check, FIELD_EXPECTED, HOLD_MEAN,
                    round_half_up, RES, DATA, save, BLUE, ORANGE, GRAY, GREEN, INK, LIGHT)

NO = 2630
SRC = f"出典：作成者が置いた架空のデータ（記事{NO}）。企画153の共通の場（乱数 seed 2625）"
T_END = 60_000.0
CS = (1, 2, 4, 8, 16, 32, 64)


def run(F, L, C):
    r = sim_locks(F["S"], L, C=C, T_end=T_END, deadlock=False)
    assert np.isnan(r["start"][-1]), "処理が足りない（場の件数を増やす）"
    done = ~np.isnan(r["end"])
    rk = F["rank"][:, 0]
    top1 = done & (rk == 0)
    top100 = done & (rk < 100)
    rest = done & (rk >= 100)
    w = r["waited"]
    o = {"C": C, "tput": r["n_done"] / 60.0, "no_lock": C * 1000 / HOLD_MEAN,
         "share_of_no_lock_pct": r["n_done"] / 60.0 / (C * 1000 / HOLD_MEAN) * 100,
         "waited_pct": float(w[done].mean() * 100), "wait_mean": float(r["wait"][done].mean()),
         "top1_busy_pct": float(F["S"][top1].sum() / T_END * 100),
         "top1_tx_pct": float(top1.sum() / done.sum() * 100),
         "top100_tx_pct": float(top100.sum() / done.sum() * 100),
         "top1_waited_pct": float(w[top1].mean() * 100) if top1.any() else 0.0,
         "top100_waited_pct": float(w[top100].mean() * 100),
         "rest_waited_pct": float(w[rest].mean() * 100),
         "waiters_top1_share_pct": float((w & top1).sum() / max(1, (w & done).sum()) * 100),
         "waiters_top100_share_pct": float((w & top100).sum() / max(1, (w & done).sum()) * 100),
         "waittime_top1_share_pct": float(r["wait"][top1].sum() / max(1e-12, r["wait"][done].sum()) * 100)}
    return o


def main():
    t0 = time.time()
    got = field_check()
    out = {"field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}}
    print("field_check", got == FIELD_EXPECTED, round(time.time() - t0, 1), flush=True)
    P = popularity()
    ceiling = 1000 / HOLD_MEAN / P[0]

    F = make_field(1000, 600)
    L1 = locksets(F["item"], 1)
    rows = []
    for C in CS:
        rows.append(run(F, L1, C))
        print("C", C, round(time.time() - t0, 1), flush=True)
    for r in rows:
        r["share_of_ceiling_pct"] = r["tput"] / ceiling * 100
    for a, b in zip(rows[:-1], rows[1:]):
        b["gain_from_prev_pct"] = (b["tput"] / a["tput"] - 1) * 100
    rows[0]["gain_from_prev_pct"] = None
    # 触るデータ2件（番号の順）
    L2 = locksets(F["item"], 2, "sorted")
    k2 = []
    for C in (4, 16, 32, 64):
        r = sim_locks(F["S"], L2, C=C, T_end=T_END, deadlock=False)
        assert np.isnan(r["start"][-1])
        k2.append({"C": C, "tput": r["n_done"] / 60.0})
        print("K2", C, round(time.time() - t0, 1), flush=True)
    del F, L1, L2
    # 偏りの強さを変える
    skew = []
    for s in (0.7, 1.1):
        G = make_field(1000, 600 if s > 0.9 else 2400, s=s)     # s＝0.7 は1秒1万件を超えるので、処理を240万件ほど作る
        Ps = popularity(s)
        cs = 1000 / HOLD_MEAN / Ps[0]
        Lg = locksets(G["item"], 1)
        for C in (8, 16, 32, 64):
            r = run(G, Lg, C)
            skew.append({"s": s, "C": C, "tput": r["tput"], "ceiling_formula": cs, "top1_share_pct": Ps[0] * 100,
                         "share_of_ceiling_pct": r["tput"] / cs * 100, "top1_busy_pct": r["top1_busy_pct"],
                         "no_lock": r["no_lock"]})
            print("skew", s, C, round(time.time() - t0, 1), flush=True)
        del G, Lg

    out["main"] = {"ceiling_formula": ceiling, "top1_share_pct": P[0] * 100, "top100_share_pct": P[:100].sum() * 100,
                   "top1_ceiling_from_top100": 1000 / HOLD_MEAN / P[:100].sum(),
                   "tput": {str(r["C"]): r["tput"] for r in rows},
                   "share_of_no_lock_16_pct": rows[CS.index(16)]["share_of_no_lock_pct"],
                   "gain_32_to_64_pct": rows[CS.index(64)]["gain_from_prev_pct"],
                   "gain_16_to_32_pct": rows[CS.index(32)]["gain_from_prev_pct"]}
    out["by_C"] = rows
    out["k2_sorted"] = k2
    out["skew"] = skew

    def wcsv(path, rws):
        with open(path, "w", encoding="utf-8") as f:
            ks = list(rws[0].keys()); f.write(",".join(ks) + "\n")
            for x in rws:
                f.write(",".join(f"{x[k]:.6f}" if isinstance(x[k], float) else ("" if x[k] is None else str(x[k])) for k in ks) + "\n")
    wcsv(RES / "by_C.csv", rows)
    wcsv(RES / "skew.csv", skew)
    wcsv(DATA / "tput_by_C.csv", [{"C": r["C"], "tput": r["tput"], "no_lock": r["no_lock"], "ceiling_formula": ceiling,
                                     "top1_busy_pct": r["top1_busy_pct"]} for r in rows])
    with open(RES / f"a{NO}_main.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)

    r4 = lambda v: round_half_up(v, 4)
    x = np.arange(len(CS))
    # ---- 図1：同時の数と1秒に終わる件数 ----
    fig, ax = plt.subplots(figsize=(8, 4.8))
    ax.plot(x, [r["no_lock"] for r in rows], color=GRAY, ls="--", marker=".", label="ロックがないとき（同時の数×500件）")
    ax.axhline(ceiling, color=ORANGE, lw=1.2, ls=":")
    ax.text(-0.1, ceiling * 1.06, f"式の天井 {r4(ceiling):,}件/秒\n（500÷いちばん上の1件の割合{r4(P[0] * 100)}%）",
            color=ORANGE, fontsize=8.5, va="bottom")
    ax.plot(x, [r["tput"] for r in rows], color=BLUE, marker="o", lw=2, label="1件ずつのロック（数えた値）")
    for i, r in enumerate(rows):
        ax.annotate(f"{r4(r['tput']):,}", (i, r["tput"]), textcoords="offset points", xytext=(0, -12), ha="center",
                    va="top", fontsize=7.5, color=BLUE)
    ax.set_yscale("log")
    ax.set_ylim(200, 60000)
    ax.set_xticks(x); ax.set_xticklabels([str(c) for c in CS])
    ax.set_xlabel("同時に進める処理の数")
    ax.set_ylabel("1秒に終わる件数（対数の目盛り）")
    ax.set_title("同時の数を増やしても、32件から先はほとんど伸びない")
    ax.legend(fontsize=8.5, loc="upper left", frameon=False, bbox_to_anchor=(0, 0.9))
    save(fig, f"a{NO}_tput_by_C.png", SRC + "。閉じた形、60秒、触るデータ1件")

    # ---- 図2：いちばん上の1件のロックが使われている割合と、待った件の内わけ ----
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.3))
    ax = axes[0]
    v = [r["top1_busy_pct"] for r in rows]
    ax.bar(x, v, color=BLUE, width=0.6)
    for i, vv in enumerate(v):
        ax.text(i, vv + 1.5, f"{round_half_up(vv, 1)}", ha="center", fontsize=8)
    ax.set_ylim(0, 115); ax.set_xticks(x); ax.set_xticklabels([str(c) for c in CS])
    ax.set_xlabel("同時に進める処理の数"); ax.set_ylabel("%")
    ax.set_title("いちばん上の1件のロックが\n使われている割合", fontsize=11.5)
    ax = axes[1]
    hasw = [r["waited_pct"] > 0 for r in rows]
    v1 = [r["waiters_top1_share_pct"] if h else 0.0 for r, h in zip(rows, hasw)]
    v2 = [r["waiters_top100_share_pct"] - r["waiters_top1_share_pct"] if h else 0.0 for r, h in zip(rows, hasw)]
    v3 = [100 - r["waiters_top100_share_pct"] if h else 0.0 for r, h in zip(rows, hasw)]
    for i, h in enumerate(hasw):
        if not h:
            ax.text(i, 3, "待った件\nなし", ha="center", va="bottom", fontsize=8)
    ax.bar(x, v1, color=ORANGE, width=0.6, label="いちばん上の1件を触った件")
    ax.bar(x, v2, bottom=v1, color=LIGHT, width=0.6, label="上位2〜100件目を触った件")
    ax.bar(x, v3, bottom=np.array(v1) + np.array(v2), color=GRAY, width=0.6, label="それ以外")
    ax.set_ylim(0, 135); ax.set_yticks([0, 20, 40, 60, 80, 100])
    ax.set_xticks(x); ax.set_xticklabels([str(c) for c in CS])
    ax.set_xlabel("同時に進める処理の数"); ax.set_ylabel("待った件に占める割合（%）")
    ax.set_title("待った件の内わけ", fontsize=11.5)
    ax.legend(fontsize=8, loc="upper center", ncol=2, frameon=False)
    save(fig, f"a{NO}_top1_busy.png", SRC + "。閉じた形、60秒、触るデータ1件")

    # ---- 図3：偏りの強さを変える ----
    fig, ax = plt.subplots(figsize=(8, 4.6))
    xs = np.arange(4)
    groups = [(0.7, GREEN), (0.9, BLUE), (1.1, ORANGE)]
    for s, col in groups:
        if s == 0.9:
            vals = [r["tput"] for r in rows if r["C"] in (8, 16, 32, 64)]
            cs = ceiling
        else:
            vals = [r["tput"] for r in skew if r["s"] == s]
            cs = [r["ceiling_formula"] for r in skew if r["s"] == s][0]
        ax.plot(xs, vals, marker="o", color=col, lw=2, label=f"偏り s＝{s}（式の天井 {r4(cs):,}件/秒）")
        if cs < 40000:
            ax.axhline(cs, color=col, ls=":", lw=1)
    ax.plot(xs, [c * 1000 / HOLD_MEAN for c in (8, 16, 32, 64)], color=GRAY, ls="--", marker=".", label="ロックがないとき")
    ax.set_yscale("log"); ax.set_ylim(1000, 60000)
    ax.set_xticks(xs); ax.set_xticklabels(["8", "16", "32", "64"])
    ax.set_xlabel("同時に進める処理の数"); ax.set_ylabel("1秒に終わる件数（対数の目盛り）")
    ax.set_title("偏りが強いほど、天井は低く早く来る")
    ax.legend(fontsize=8.5, loc="lower right", frameon=False)
    save(fig, f"a{NO}_skew.png", SRC + "。偏りの強さを変えた場は make_field(1000, 2400, s=0.7)・make_field(1000, 600, s=1.1)")
    print("done", round(time.time() - t0, 1))


if __name__ == "__main__":
    main()
