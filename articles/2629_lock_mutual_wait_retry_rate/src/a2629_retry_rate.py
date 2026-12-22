"""2629 互いに待ち合ったら片方をやり直す決まりでは、やり直した件の分だけロックを持つ時間が増え、
1秒あたりに終わる件数は何%下がるのか？（ロックの待ち）

企画153の共通の場（場の種2625）。閉じた形（同時に C 件を進め、1件終わるとすぐ次を始める）、60秒、触るデータ2件。
処理は make_field(1000, 600) の1件目から順に使う（来る時刻は使わない）。
取る順を3通り比べる：引いた順（ばらばら。互いに待ち合ったら取りにいった側をやり直す）、
番号の小さい順にそろえる（待ち合いなし）、番号の大きい順にそろえる（待ち合いなし。確かめ）。
主な値は同時16件。確かめに同時8・32・64件、やり直すまでに1ms あける置き方、場を作り直す置き方（種 2629×100＋k）。
"""
import json
import time
import numpy as np
import matplotlib.pyplot as plt
from common import (make_field, locksets, lock_count, sim_locks, rank_to_item, field_check, FIELD_EXPECTED,
                    round_half_up, RES, DATA, save, BLUE, ORANGE, GRAY, GREEN, INK, LIGHT)

NO = 2629
SRC = f"出典：作成者が置いた架空のデータ（記事{NO}）。企画153の共通の場（乱数 seed 2625）"
T_END = 60_000.0
CS = (8, 16, 32, 64)
C_MAIN = 16


def desc(L):
    """番号の大きい順にそろえた表（−1 は右に寄せたまま）"""
    a = np.sort(L, axis=1)[:, ::-1].copy()       # −1 は左端の小さい値なので、逆にすると右端に来る
    return a


def run(S, L, C, deadlock=True, retry_delay=0.0):
    r = sim_locks(S, L, C=C, T_end=T_END, deadlock=deadlock, retry_delay=retry_delay)
    assert np.isnan(r["start"][-1]), "処理が足りない"
    done = ~np.isnan(r["end"])
    started = ~np.isnan(r["start"])
    return {"n_done": int(r["n_done"]), "tput": r["n_done"] / 60.0, "deadlocks": int(r["deadlocks"]),
            "aborted_tx_pct": float((r["aborts"][done] > 0).mean() * 100),
            "lost_share_pct": float(r["lost"].sum() / (C * T_END) * 100),
            "waited_pct": float(r["waited"][done].mean() * 100),
            "wait_mean": float(r["wait"][done].mean()),
            "n_started": int(started.sum())}


def first_share(L, top_item):
    """ロックを2つ取る件のうち、その番号のデータを1つ目に取る割合（%）"""
    two = lock_count(L) == 2
    has = two & (L == top_item).any(axis=1)
    return float((L[has, 0] == top_item).mean() * 100), int(has.sum())


def orders(F):
    Ld = locksets(F["item"], 2, "drawn")
    La = locksets(F["item"], 2, "sorted")
    return Ld, La, desc(La)


def main():
    t0 = time.time()
    got = field_check()
    out = {"field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}}
    print("field_check", got == FIELD_EXPECTED, round(time.time() - t0, 1), flush=True)

    F = make_field(1000, 600)
    S = F["S"]
    Ld, La, Lr = orders(F)
    r2i = rank_to_item()
    rows = []
    for C in CS:
        d = run(S, Ld, C)
        a = run(S, La, C, deadlock=False)
        r = run(S, Lr, C, deadlock=False)
        rows.append({"C": C, "tput_drawn": d["tput"], "tput_sorted_asc": a["tput"], "tput_sorted_desc": r["tput"],
                     "drop_pct_drawn_vs_asc": (1 - d["n_done"] / a["n_done"]) * 100,
                     "drop_pct_desc_vs_asc": (1 - r["n_done"] / a["n_done"]) * 100,
                     "drop_pct_drawn_vs_desc": (1 - d["n_done"] / r["n_done"]) * 100,
                     "deadlocks": d["deadlocks"], "aborted_tx_pct": d["aborted_tx_pct"],
                     "lost_share_pct": d["lost_share_pct"],
                     "waited_pct_drawn": d["waited_pct"], "waited_pct_asc": a["waited_pct"], "waited_pct_desc": r["waited_pct"],
                     "wait_mean_drawn": d["wait_mean"], "wait_mean_asc": a["wait_mean"], "wait_mean_desc": r["wait_mean"],
                     "tput_no_lock": C * 1000 / float(S.mean())})
        print("C", C, round(time.time() - t0, 1), flush=True)
    main_row = [x for x in rows if x["C"] == C_MAIN][0]

    # やり直すまでに1ms あける（引いた順）
    delay = []
    for C in (C_MAIN, 64):
        d = run(S, Ld, C, retry_delay=1.0)
        base = [x for x in rows if x["C"] == C][0]
        delay.append({"C": C, "tput_drawn_delay1": d["tput"], "deadlocks": d["deadlocks"],
                      "aborted_tx_pct": d["aborted_tx_pct"], "lost_share_pct": d["lost_share_pct"],
                      "drop_pct_vs_asc": (1 - d["tput"] / base["tput_sorted_asc"]) * 100,
                      "tput_drawn_delay0": base["tput_drawn"]})
        print("delay", C, round(time.time() - t0, 1), flush=True)

    # よく触る上位2件を1つ目に取る割合（場の60万件ほどのうち、2件を触る件）
    first = {}
    for nm, L in (("drawn", Ld), ("sorted_asc", La), ("sorted_desc", Lr)):
        f1, n1 = first_share(L, int(r2i[0]))
        f2, n2 = first_share(L, int(r2i[1]))
        first[nm] = {"top1_first_pct": f1, "top1_n": n1, "top2_first_pct": f2, "top2_n": n2}
    lc = lock_count(Ld)

    # 場を作り直す（同時16件）
    reb = []
    for k in range(1, 6):
        G = make_field(1000, 600, seed=NO * 100 + k)
        gd, ga, gr = orders(G)
        top = rank_to_item(seed=NO * 100 + k)
        d = run(G["S"], gd, C_MAIN); a = run(G["S"], ga, C_MAIN, deadlock=False); r = run(G["S"], gr, C_MAIN, deadlock=False)
        reb.append({"seed": NO * 100 + k, "top1_item": int(top[0]), "top2_item": int(top[1]),
                    "tput_drawn": d["tput"], "tput_sorted_asc": a["tput"], "tput_sorted_desc": r["tput"],
                    "drop_pct_drawn_vs_asc": (1 - d["n_done"] / a["n_done"]) * 100,
                    "drop_pct_drawn_vs_desc": (1 - d["n_done"] / r["n_done"]) * 100,
                    "deadlocks": d["deadlocks"], "lost_share_pct": d["lost_share_pct"],
                    "top1_first_pct_asc": first_share(ga, int(top[0]))[0],
                    "top1_first_pct_desc": first_share(gr, int(top[0]))[0]})
        print("rebuild", k, round(time.time() - t0, 1), flush=True)
        del G, gd, ga, gr

    out["main"] = {"C": C_MAIN, "n_field": int(len(S)), "locks_mean": float(lc.mean()),
                   "two_lock_pct": float((lc == 2).mean() * 100),
                   "top1_item": int(r2i[0]), "top2_item": int(r2i[1]),
                   **{k: v for k, v in main_row.items() if k != "C"},
                   "lost_share_over_drop": main_row["lost_share_pct"] / main_row["drop_pct_drawn_vs_asc"]}
    out["by_C"] = rows
    out["retry_delay_1ms"] = delay
    out["first_share"] = first
    out["rebuild_C16"] = reb
    out["run_sec_compute"] = None

    # ---- 書き出し ----
    def wcsv(path, rws):
        with open(path, "w", encoding="utf-8") as f:
            ks = list(rws[0].keys()); f.write(",".join(ks) + "\n")
            for x in rws:
                f.write(",".join(f"{x[k]:.6f}" if isinstance(x[k], float) else str(x[k]) for k in ks) + "\n")
    wcsv(RES / "by_C.csv", rows)
    wcsv(RES / "rebuild_C16.csv", reb)
    wcsv(DATA / "tput_by_order.csv", [{"C": x["C"], "drawn": x["tput_drawn"], "sorted_asc": x["tput_sorted_asc"],
                                        "sorted_desc": x["tput_sorted_desc"], "drop_pct": x["drop_pct_drawn_vs_asc"],
                                        "lost_share_pct": x["lost_share_pct"]} for x in rows])
    out.pop("run_sec_compute")
    with open(RES / f"a{NO}_main.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)

    r4 = lambda v: round_half_up(v, 4)
    # ---- 図1：同時の数ごとの1秒に終わる件数（取る順3通り） ----
    fig, ax = plt.subplots(figsize=(8, 4.6))
    x = np.arange(len(CS))
    for key, lab, col, mk in (("tput_sorted_asc", "番号の小さい順にそろえる（待ち合いなし）", BLUE, "o"),
                              ("tput_drawn", "引いた順（待ち合ったらやり直す）", ORANGE, "s"),
                              ("tput_sorted_desc", "番号の大きい順にそろえる（待ち合いなし）", GRAY, "^")):
        v = [r[key] for r in rows]
        ax.plot(x, v, marker=mk, color=col, label=lab, lw=2)
    txt = "1秒に終わる件数\n" + "\n".join(
        f"同時{r['C']}件：小さい順 {r4(r['tput_sorted_asc']):,}／引いた順 {r4(r['tput_drawn']):,}／大きい順 {r4(r['tput_sorted_desc']):,}"
        for r in rows)
    ax.text(0.02, 0.99, txt, transform=ax.transAxes, fontsize=7.8, va="top", ha="left", color=INK, linespacing=1.5)
    ax.set_xticks(x); ax.set_xticklabels([f"同時{c}件" for c in CS])
    ax.set_ylim(0, 8000)
    ax.set_ylabel("1秒に終わる件数")
    ax.set_title("取る順ごとの1秒に終わる件数（触るデータ2件、60秒）")
    ax.legend(fontsize=9, loc="lower right", frameon=False)
    save(fig, f"a{NO}_tput_by_order.png", SRC + "。閉じた形、make_field(1000, 600) の処理を順に使う")

    # ---- 図2：下がり方と、やり直しで失った時間の割合 ----
    fig, ax = plt.subplots(figsize=(8, 4.6))
    w = 0.27
    v1 = [r["drop_pct_drawn_vs_asc"] for r in rows]
    v2 = [r["lost_share_pct"] for r in rows]
    v3 = [r["drop_pct_desc_vs_asc"] for r in rows]
    for off, v, col, lab in ((-w, v1, ORANGE, "引いた順の下がり（小さい順にそろえた順と比べて）"),
                             (0, v2, GREEN, "やり直しで失った時間（同時の件数×60秒に占める割合）"),
                             (w, v3, GRAY, "大きい順にそろえた順の下がり（同上。やり直しなし）")):
        ax.bar(x + off, v, w, color=col, label=lab)
        for i, vv in enumerate(v):
            ax.text(i + off, vv + 0.6, f"{r4(vv)}", ha="center", fontsize=7.5)
    ax.set_xticks(x); ax.set_xticklabels([f"同時{c}件" for c in CS])
    ax.set_ylim(0, max(v1 + v3) * 1.3)
    ax.set_ylabel("%")
    ax.set_title("1秒に終わる件数の下がり（%）と、やり直しで失った時間（%）")
    ax.legend(fontsize=8.5, loc="upper left", frameon=False)
    save(fig, f"a{NO}_drop_vs_lost.png", SRC + "。閉じた形、60秒")

    # ---- 図3：場を作り直したときの、引いた順に比べた2つのそろえ方 ----
    fig, ax = plt.subplots(figsize=(8.5, 4.6))
    lab = ["場の種2625"] + [f"種{r['seed']}" for r in reb]
    asc = [main_row["tput_sorted_asc"] / main_row["tput_drawn"] * 100 - 100] + [r["tput_sorted_asc"] / r["tput_drawn"] * 100 - 100 for r in reb]
    dsc = [main_row["tput_sorted_desc"] / main_row["tput_drawn"] * 100 - 100] + [r["tput_sorted_desc"] / r["tput_drawn"] * 100 - 100 for r in reb]
    tops = [int(r2i[0])] + [r["top1_item"] for r in reb]
    fsh = [first["sorted_asc"]["top1_first_pct"]] + [r["top1_first_pct_asc"] for r in reb]
    xx = np.arange(len(lab))
    ax.bar(xx - 0.2, asc, 0.4, color=BLUE, label="番号の小さい順にそろえる")
    ax.bar(xx + 0.2, dsc, 0.4, color=GRAY, label="番号の大きい順にそろえる")
    ax.axhline(0, color=INK, lw=0.8)
    lo, hi = min(asc + dsc), max(asc + dsc)
    for i in range(len(lab)):
        ax.text(i, hi + (hi - lo) * 0.08, f"番号{tops[i]}\n先に取る{round_half_up(fsh[i], 1)}%", ha="center",
                fontsize=7.5, va="bottom")
    ax.text(len(lab) - 0.5, hi + (hi - lo) * 0.42, "上の数字：いちばんよく触るデータの番号と、\n小さい順にそろえたときにそれを1つ目に取る割合",
            ha="right", fontsize=7.5, color=GRAY, va="bottom")
    ax.set_ylim(lo - (hi - lo) * 0.1, hi + (hi - lo) * 0.62)
    ax.set_xticks(xx); ax.set_xticklabels(lab, fontsize=8.5)
    ax.set_ylabel("引いた順と比べた差（%）")
    ax.set_title("場を作り直すと、どちらの向きが有利かも変わる（同時16件）")
    ax.legend(fontsize=8.5, loc="upper left", frameon=False)
    save(fig, f"a{NO}_rebuild.png", SRC + "。場の作り直しは make_field(1000, 600, seed=2629×100＋k)")
    print("done", round(time.time() - t0, 1))


if __name__ == "__main__":
    main()
