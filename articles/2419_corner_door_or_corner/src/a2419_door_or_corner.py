"""2419 通路の途中に幅0.8mの扉があると、通れない物のうち扉で止まる物は何割で、曲がり角で止まる物は何割なのか？（曲がり角の搬入）

企画135の共通の場（場の種2409）。基準の角（1.0m → 1.4m、直角）の手前、入る通路の途中に扉（幅0.8m・高さ2.0m）。
平らに回す。物は入口から扉、角の順に進み、最初に通れない所で止まると数える。
扉は平らのまままっすぐ通るので、幅 w ≤ 0.8m なら通る（厚さは0.8m 以下で扉の高さ2.0m より低い）。
扉で止まった物のうち、角でも止まる物の数も出す。確かめに、扉を角の先に置く（順番を入れかえる）、扉0.7・0.9m、傾けてよい場合。
この場面は場面の乱数を使わない（場面の種2419は使わない）。
"""
import json
import time
import numpy as np
import matplotlib.pyplot as plt
from common import (make_field, lmax, pass_tilt, pass_door, field_check, FIELD_EXPECTED, A_IN, B_OUT, DOOR_W, DOOR_H,
                    RES, DATA, save, BLUE, ORANGE, GRAY, GREEN, INK, LIGHT)

SRC = "出典：作成者が置いた架空のデータ（記事2419）。企画135の共通の場、乱数 seed 2409"


def wcsv(path, rows):
    with open(path, "w", encoding="utf-8") as f:
        ks = list(rows[0].keys()); f.write(",".join(ks) + "\n")
        for x in rows:
            f.write(",".join(f"{x[k]:.6f}" if isinstance(x[k], float) else str(x[k]) for k in ks) + "\n")


def stops(pd, pc, door_first=True):
    """扉（pd）と角（pc）の通れるか から、止まる所を数える"""
    fail = ~(pd & pc)
    if door_first:
        s_door = ~pd; s_corner = pd & ~pc
    else:
        s_corner = ~pc; s_door = pc & ~pd
    nf = int(fail.sum())
    return {"door_first": door_first, "pass_all": int((pd & pc).sum()), "fail_n": nf,
            "stop_door": int(s_door.sum()), "stop_corner": int(s_corner.sum()),
            "door_share_pct": float(100 * s_door.sum() / nf), "corner_share_pct": float(100 * s_corner.sum() / nf),
            "fail_both": int((~pd & ~pc).sum()), "fail_door_only": int((~pd & pc).sum()), "fail_corner_only": int((pd & ~pc).sum())}


def main():
    t0 = time.time()
    got = field_check()
    out = {"field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}}
    L, w, t = make_field()
    assert t.max() < DOOR_H

    pd = pass_door(w)
    pc = L <= lmax(A_IN, B_OUT, w)
    main = stops(pd, pc, True)
    main["door_stop_also_corner_fail"] = main["fail_both"]
    main["door_stop_would_pass_corner"] = main["fail_door_only"]
    main["pass_corner_flat"] = int(pc.sum()); main["pass_door"] = int(pd.sum())
    main["corner_after"] = stops(pd, pc, False)
    out["main"] = main
    print("main", round(time.time() - t0, 2))

    # 確かめ：扉の幅・傾けてよい場合・順番
    pct = pass_tilt(L, w, t)
    rob = []
    for dw in [0.7, 0.8, 0.9]:
        pdd = pass_door(w, dw)
        for tilt in (False, True):
            pcc = pct if tilt else pc
            for first in (True, False):
                s = stops(pdd, pcc, first)
                rob.append({"door_w": dw, "tilt": int(tilt), "door_first": int(first), **{k: v for k, v in s.items() if k != "door_first"}})
    out["robust"] = rob

    # 幅で分けた表（扉が手前）
    by_w = []
    edges = np.round(np.arange(0.3, 1.01, 0.1), 2)
    for lo, hi in zip(edges[:-1], edges[1:]):
        mk = (w >= lo - 1e-9) & ((w < hi - 1e-9) if hi < 1.0 else (w <= hi + 1e-9))
        by_w.append({"w_from": float(lo), "w_to": float(hi), "n": int(mk.sum()), "pass_all": int((pd & pc & mk).sum()),
                     "stop_door": int((~pd & mk).sum()), "stop_corner": int((pd & ~pc & mk).sum()),
                     "stop_door_also_corner_fail": int((~pd & ~pc & mk).sum())})
    out["by_width_bin"] = by_w
    sec = round(time.time() - t0, 2)

    # ---- 書き出し ----
    with open(RES / "a2419_main.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    wcsv(RES / "robust.csv", rob)
    wcsv(RES / "by_width_bin.csv", by_w)
    with open(DATA / "objects_stop.csv", "w", encoding="utf-8") as f:
        f.write("id,L,w,pass_door,pass_corner,stop_door_first,stop_corner_first\n")
        for i in range(len(L)):
            a = "door" if not pd[i] else ("corner" if not pc[i] else "pass")
            b = "corner" if not pc[i] else ("door" if not pd[i] else "pass")
            f.write(f"B{i + 1:04d},{L[i]:.2f},{w[i]:.2f},{int(pd[i])},{int(pc[i])},{a},{b}\n")

    # ---- 図1：順番で、止まる所の割り振りが変わる ----
    fig, ax = plt.subplots(figsize=(8.5, 3.8))
    ca = main["corner_after"]
    rows = [("扉が手前\n（扉→角）", main), ("扉が角の先\n（角→扉）", ca)]
    for i, (lab, s) in enumerate(rows):
        y = 1 - i
        if s["door_first"]:
            parts = [(s["stop_door"], ORANGE, "扉で止まる"), (s["stop_corner"], BLUE, "角で止まる")]
        else:
            parts = [(s["stop_corner"], BLUE, "角で止まる"), (s["stop_door"], ORANGE, "扉で止まる")]
        left = 0
        for v, col, nm in parts:
            ax.barh(y, v, left=left, color=col, height=0.55)
            lab_ = f"{nm} {v:,}個（{100 * v / s['fail_n']:.1f}%）"
            if v > 600:
                ax.text(left + v / 2, y, lab_.replace(" ", "\n", 1), ha="center", va="center", fontsize=9, color="white")
            else:
                ax.text(left + v, y + 0.31, lab_, ha="right", va="bottom", fontsize=9, color=INK)
            left += v
    ax.set_yticks([1, 0]); ax.set_yticklabels([r[0] for r in rows])
    ax.set_xlim(0, main["fail_n"] * 1.02); ax.set_ylim(-0.45, 1.5); ax.set_xlabel("通れない物の数（5,000個のうち3,506個）")
    ax.set_title("通れない物の数は同じでも、止まる所の割り振りは順番で変わる")
    save(fig, "a2419_order.png", SRC + "。扉の幅0.8m、平らに回す。最初に通れない所で止まると数えた")

    # ---- 図2：幅で分けた、止まる所 ----
    fig, ax = plt.subplots(figsize=(8.5, 4.3))
    x = np.arange(len(by_w))
    a_ = np.array([r["pass_all"] for r in by_w]); b_ = np.array([r["stop_corner"] for r in by_w])
    c_ = np.array([r["stop_door"] - r["stop_door_also_corner_fail"] for r in by_w])
    d_ = np.array([r["stop_door_also_corner_fail"] for r in by_w])
    ax.bar(x, a_, color=GRAY, width=0.6, label="扉も角も通れる")
    ax.bar(x, b_, bottom=a_, color=BLUE, width=0.6, label="角で止まる")
    ax.bar(x, d_, bottom=a_ + b_, color=ORANGE, width=0.6, label="扉で止まる（角でも通れない物）")
    ax.bar(x, c_, bottom=a_ + b_ + d_, color="#f4b69b", width=0.6, label="扉で止まる（角なら通れる物）")
    ax.set_xticks(x); ax.set_xticklabels([f"{r['w_from']:.1f}〜{r['w_to']:.1f}" for r in by_w], fontsize=9)
    ax.set_xlabel("物の幅（m）"); ax.set_ylabel("物の数")
    ax.set_ylim(0, max(r["n"] for r in by_w) * 1.45)
    ax.legend(frameon=False, fontsize=8.5, ncol=2, loc="upper left")
    ax.set_title("幅0.8m を超える物は扉で止まり、その多くは角でも通れない")
    save(fig, "a2419_by_width.png", SRC + "。扉が手前（扉→角）、扉の幅0.8m、平らに回す")

    # ---- 図3：扉の幅と傾け方を変えた確かめ（扉が手前） ----
    fig, ax = plt.subplots(figsize=(8.5, 4.2))
    sel = [r for r in rob if r["door_first"] == 1]
    x = np.arange(len(sel))
    v = [r["door_share_pct"] for r in sel]
    cols = [ORANGE if (r["door_w"] == 0.8 and r["tilt"] == 0) else (GREEN if r["tilt"] else LIGHT) for r in sel]
    ax.bar(x, v, color=cols, width=0.6)
    for xi, r in zip(x, sel):
        ax.text(xi, r["door_share_pct"] + 1, f"{r['door_share_pct']:.1f}%\n（{r['stop_door']:,}/{r['fail_n']:,}）", ha="center", fontsize=8.5)
    ax.set_xticks(x); ax.set_xticklabels([f"扉{r['door_w']:.1f}m\n{'傾けてよい' if r['tilt'] else '平らに回す'}" for r in sel], fontsize=9)
    ax.set_ylim(0, 100); ax.set_ylabel("通れない物のうち扉で止まる割合（%）")
    ax.set_title("扉が広いほど扉で止まる割合は下がり、傾けてよいときは上がる", fontsize=12)
    save(fig, "a2419_variants.png", SRC + "。扉が手前（扉→角）。傾けても扉は幅 w ≤ 扉の幅で決まる")
    print("done", sec)


if __name__ == "__main__":
    main()
