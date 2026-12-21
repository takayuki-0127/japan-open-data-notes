"""2605 300m以上遠いと来ない客がいると、2つの売り場は真ん中に寄らなくなるのか、来ない客は何%になるのか？（置く場所の取り合い）

企画151の共通の場（場の種2601）の一様の客10,000人。いちばん近い売り場まで300m を超える客は来ない（ちょうど300m は来る）。
2つの売り場を250m・750m から交互に動かし（400回まで）、落ち着く位置と来ない客の割合を数える。
確かめ：真ん中（503m・503m）から始める、遠いと来ない距離200・250・400m となし、場を作り直す（seed 260501〜260505）。
この場面は場面の乱数を使わない（場面の種2605は使わない）。
"""
import json
import time
import numpy as np
import matplotlib.pyplot as plt
from common import (make_field, shares_line, response_line, dynamics, field_check, FIELD_EXPECTED, SPOTS,
                    RES, DATA, save, BLUE, ORANGE, GRAY, INK, LIGHT, GREEN)

SRC = "出典：作成者が置いた架空のデータ（記事2605。企画151の共通の場、乱数 seed 2601）"
CUT = 300
CUTS = [200, 250, 300, 400, None]


def run(x, cut, init=(250, 750), moves=400):
    d = dynamics(x, list(init), moves=moves, cutoff=cut)
    fin = [float(v) for v in d["pos"][-1]]
    r = shares_line(x, fin, cutoff=cut)
    return d, {"cutoff": cut, "init": [float(v) for v in init], "final_pos": fin, "settled": bool(d["settled"]),
               "moves": int(d["moves"]), "share": [float(v) for v in r["share"]], "come": float(r["come"]),
               "no_visit": float(1 - r["come"]), "dist_mean": r["dist_mean"], "dist_all_mean": r["dist_all_mean"]}


def stack_center(x, cut, p=503.0):
    """真ん中の客の位置に2つ重ねたときの来ない客（比べ）"""
    r = shares_line(x, [p, p], cutoff=cut)
    return {"pos": [p, p], "share": [float(v) for v in r["share"]], "no_visit": float(1 - r["come"]),
            "dist_mean": r["dist_mean"]}


def main():
    t0 = time.time()
    got = field_check()
    out = {"field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}}
    F = make_field()
    x = F["x"]

    # ---- 主な比べ：300m を超えると来ない ----
    d300, m300 = run(x, CUT)
    d_none, m_none = run(x, None)
    st300 = stack_center(x, CUT)
    out["main"] = {"cut300": m300, "no_cutoff": m_none, "stack_center_cut300": st300,
                   "no_visit_gap_vs_stack_pt": 100 * (st300["no_visit"] - m300["no_visit"])}
    print("main", m300["final_pos"], m300["moves"], round(time.time() - t0, 1))

    # ---- 確かめ1：真ん中（503m・503m）から始める ----
    _, mc = run(x, CUT, init=(503, 503))
    out["start_center"] = mc

    # ---- 確かめ2：遠いと来ない距離を変える ----
    by_cut = []
    for c in CUTS:
        _, m = run(x, c)
        s = stack_center(x, c) if c is not None else stack_center(x, None)
        by_cut.append({"cutoff": "なし" if c is None else c, "pos1": m["final_pos"][0], "pos2": m["final_pos"][1],
                       "settled": m["settled"], "moves": m["moves"], "share1": m["share"][0], "share2": m["share"][1],
                       "no_visit": m["no_visit"], "stack_center_no_visit": s["no_visit"], "dist_mean": m["dist_mean"]})
    out["by_cutoff"] = by_cut

    # ---- 確かめ3：場を作り直す ----
    refield = []
    for k in range(1, 6):
        Fk = make_field(seed=2605 * 100 + k)
        _, m = run(Fk["x"], CUT)
        s = stack_center(Fk["x"], CUT, p=float(np.round(np.median(Fk["x"]))))
        refield.append({"seed": 2605 * 100 + k, "pos1": m["final_pos"][0], "pos2": m["final_pos"][1], "settled": m["settled"],
                        "moves": m["moves"], "share1": m["share"][0], "share2": m["share"][1], "no_visit": m["no_visit"],
                        "stack_pos": s["pos"][0], "stack_center_no_visit": s["no_visit"]})
    out["refield"] = refield

    # ---- 相手が700m にいるときの、1つ目の売り場の位置ごとの取り分 ----
    xs = np.sort(x)
    resp300 = response_line(xs, [700.0], cutoff=CUT)
    resp_none = response_line(xs, [700.0])
    i300 = int(np.argmax(resp300)); inone = int(np.argmax(resp_none))
    out["response_vs_700"] = {"cut300_best_pos": float(SPOTS[i300]), "cut300_best_share": float(resp300[i300]),
                              "no_cutoff_best_pos": float(SPOTS[inone]), "no_cutoff_best_share": float(resp_none[inone]),
                              "cut300_share_at_500": float(resp300[500]), "cut300_share_at_300": float(resp300[300])}

    # ---- 書き出し ----
    def wcsv(path, rows):
        with open(path, "w", encoding="utf-8") as f:
            ks = list(rows[0].keys()); f.write(",".join(ks) + "\n")
            for r in rows:
                f.write(",".join(f"{r[k]:.6f}" if isinstance(r[k], float) else str(r[k]) for k in ks) + "\n")
    wcsv(RES / "by_cutoff.csv", by_cut)
    wcsv(RES / "refield.csv", refield)
    rows = []
    for t in range(len(d_none["pos"])):
        p300 = d300["pos"][min(t, len(d300["pos"]) - 1)]
        rows.append({"move": t, "cut300_pos1": float(p300[0]), "cut300_pos2": float(p300[1]),
                     "none_pos1": float(d_none["pos"][t][0]), "none_pos2": float(d_none["pos"][t][1])})
    wcsv(DATA / "moves_positions.csv", rows)
    wcsv(DATA / "response_vs_700.csv", [{"pos": float(SPOTS[i]), "share_cut300": float(resp300[i]), "share_none": float(resp_none[i])}
                                        for i in range(len(SPOTS))])
    with open(RES / "a2605_main.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)

    # ---- 図1：落ち着いた位置と、来る客の範囲 ----
    fig, axes = plt.subplots(2, 1, figsize=(9, 4.4), sharex=True)
    cases = [(axes[0], m300["final_pos"], f"300m を超えると来ない：{m300['final_pos'][0]:.0f}m・{m300['final_pos'][1]:.0f}m に落ち着く"
              f"（来ない客 {100 * m300['no_visit']:.2f}%）"),
             (axes[1], st300["pos"], f"比べ：真ん中（503m）に2つ重ねたとき（来ない客 {100 * st300['no_visit']:.2f}%）")]
    for ax, pos, tt in cases:
        cov = np.zeros(1000, bool)
        for p in pos:
            cov[max(0, int(p - CUT)):min(1000, int(p + CUT))] = True
        for a0 in range(1000):
            if not cov[a0]:
                ax.add_patch(plt.Rectangle((a0, 0.35), 1, 0.3, color=GRAY, lw=0))
        for p, col in zip(pos, [BLUE, ORANGE]):
            lo, hi = max(0, p - CUT), min(1000, p + CUT)
            ax.add_patch(plt.Rectangle((lo, 0.35), hi - lo, 0.3, color=col, alpha=0.35, lw=0))
            ax.plot([p], [0.5], marker="v", color=col, ms=11)
        ax.set_ylim(0, 1); ax.set_yticks([]); ax.set_xlim(-10, 1010)
        ax.spines["left"].set_visible(False)
        ax.set_title(tt, fontsize=10.5, loc="left")
    axes[1].set_xlabel("通りの上の位置（m）")
    axes[1].text(0, 0.08, "灰色：どちらの売り場からも300m を超える所（来ない客）。青とだいだいの帯が重なる所は色が混ざる", fontsize=8.5, color=INK)
    fig.suptitle("売り場から300m 以内の範囲（色の帯）と、落ち着いた位置（▼）", y=1.01)
    fig.tight_layout()
    save(fig, "a2605_settled_reach.png", SRC + "。客10,000人は0〜1,000m に一様", y=-0.03)

    # ---- 図2：遠いと来ない距離ごとの来ない客 ----
    fig, ax = plt.subplots(figsize=(8, 4.2))
    lab = [f"{c}m" if c is not None else "なし" for c in CUTS]
    a = [100 * r["no_visit"] for r in by_cut]
    b = [100 * r["stack_center_no_visit"] for r in by_cut]
    xx = np.arange(len(CUTS))
    ax.bar(xx - 0.2, a, width=0.38, color=BLUE, label="交互に動かして落ち着いた位置")
    ax.bar(xx + 0.2, b, width=0.38, color=GRAY, label="比べ：真ん中（503m）に2つ重ねる")
    for xi, v in zip(xx, a):
        ax.text(xi - 0.2, v + 0.8, f"{v:.2f}", ha="center", fontsize=8.5)
    for xi, v in zip(xx, b):
        ax.text(xi + 0.2, v + 0.8, f"{v:.2f}", ha="center", fontsize=8.5)
    ax.set_xticks(xx); ax.set_xticklabels([f"{l}\n（{r['pos1']:.0f}m・{r['pos2']:.0f}m）" for l, r in zip(lab, by_cut)], fontsize=9)
    ax.set_xlabel("遠いと来ない距離（かっこ内は落ち着いた位置）")
    ax.set_ylabel("来ない客の割合（%）"); ax.set_ylim(0, max(b) * 1.2)
    ax.legend(frameon=False, fontsize=9)
    ax.set_title("落ち着いた位置では、200m のときだけ来ない客が残る")
    save(fig, "a2605_no_visit_by_cutoff.png", SRC, y=-0.05)

    # ---- 図3：相手が700m のとき、1つ目の売り場の位置ごとの取り分 ----
    fig, ax = plt.subplots(figsize=(8, 4.2))
    ax.plot(SPOTS, 100 * resp_none, color=GRAY, lw=1.6, label="遠くても来る")
    ax.plot(SPOTS, 100 * resp300, color=BLUE, lw=1.8, label="300m を超えると来ない")
    ax.plot([SPOTS[i300]], [100 * resp300[i300]], "o", color=BLUE, ms=6)
    ax.annotate(f"{SPOTS[i300]:.0f}m で {100 * resp300[i300]:.2f}%", (SPOTS[i300], 100 * resp300[i300]), xytext=(60, 62),
                fontsize=9, arrowprops=dict(arrowstyle="->", color=INK, lw=0.8))
    ax.plot([SPOTS[inone]], [100 * resp_none[inone]], "o", color=GRAY, ms=6)
    ax.annotate(f"{SPOTS[inone]:.0f}m で {100 * resp_none[inone]:.2f}%", (SPOTS[inone], 100 * resp_none[inone]), xytext=(720, 72),
                fontsize=9, arrowprops=dict(arrowstyle="->", color=INK, lw=0.8))
    ax.axvline(700, color=ORANGE, lw=1, ls="--"); ax.text(705, 3, "相手（700m）", color=ORANGE, fontsize=9)
    ax.set_xlim(0, 1000); ax.set_ylim(0, 85)
    ax.set_xlabel("1つ目の売り場の位置（m）"); ax.set_ylabel("1つ目の売り場の取り分（%）")
    ax.legend(frameon=False, fontsize=9, loc="upper left")
    ax.set_title("来ない客がいると、相手に近づくより左端の客を残すほうが多く取れる")
    save(fig, "a2605_response_vs_700.png", SRC + "。2つ目の売り場は700m に置いたまま", y=-0.03)
    print("done", round(time.time() - t0, 1))


if __name__ == "__main__":
    main()
