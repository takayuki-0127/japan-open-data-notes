"""2610 先に置く側が、あとから置かれることを見込んで位置を選ぶと、何mに置けば取り分がいちばん大きく、見込まずに真ん中に置くより何%多く取れるのか？（置く場所の取り合い）

企画151の共通の場（場の種2601）の一様の客10,000人。遠いと来ない客の決まりを入れる（いちばん近い売り場まで300m を超えると来ない、
ちょうど300m は来る）。売り場は2つ：先に1つを L に置き、あとから置く側は L を見て1回だけいちばん良い点を選び（pick の決まり）、
そのあと動かない。L を1,001か所全部で数え、先に置く側の取り分がいちばん大きい L と、真ん中500m に置いたときを比べる。
「何%多く」は取り分どうしの比−1（差のポイントも出す）。
確かめ：遠いと来ない決まりなし・200m・400m、場の作り直し make_field(seed=2610×100＋k)（k＝1〜5）。
場面のくり返しの乱数は使わない（共通の場の客に置き方を当てるだけ）。
"""
import json
import time
import numpy as np
import matplotlib.pyplot as plt
from common import (make_field, response_line, pick, shares_line, field_check, FIELD_EXPECTED, SPOTS,
                    RES, DATA, save, BLUE, ORANGE, GRAY, INK, LIGHT, GREEN)

NO = 2610
SRC = f"出典：作成者が置いた架空のデータ（記事{NO}）。企画151の共通の場（架空のまっすぐな通り・客10,000人、乱数 seed 2601）"


def leader_curve(x, cut):
    """先の位置 L（1,001か所）ごとに、あとから置く側の位置と、先に置く側の取り分・来る客の割合"""
    xs = np.sort(x)
    lead = np.empty(len(SPOTS)); fol = np.empty(len(SPOTS)); fsh = np.empty(len(SPOTS)); come = np.empty(len(SPOTS))
    for i, L in enumerate(SPOTS):
        val = response_line(xs, [L], SPOTS, "half", cut)
        p, s = pick(SPOTS, val)
        r = shares_line(x, [L, p], cutoff=cut)
        lead[i] = r["share"][0]; fol[i] = p; fsh[i] = r["share"][1]; come[i] = r["come"]
    return lead, fol, fsh, come


def summarize(lead, fol, fsh, come):
    i = int(np.argmax(lead))
    best_val = lead[i]
    ties = [float(SPOTS[j]) for j in np.where(lead >= best_val - 1e-12)[0]]
    m = 500
    return {"best_pos": float(SPOTS[i]), "best_pos_all": ties, "best_share_pct": float(best_val * 100),
            "best_follower_pos": float(fol[i]), "best_follower_share_pct": float(fsh[i] * 100), "best_come_pct": float(come[i] * 100),
            "mid_share_pct": float(lead[m] * 100), "mid_follower_pos": float(fol[m]), "mid_follower_share_pct": float(fsh[m] * 100),
            "mid_come_pct": float(come[m] * 100),
            "more_pct": float((best_val / lead[m] - 1) * 100), "more_pt": float((best_val - lead[m]) * 100)}


def main():
    t0 = time.time()
    got = field_check()
    out = {"field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}}
    F = make_field()
    x = F["x"]

    curves = {}
    by_cut = []
    for cut in (300, None, 200, 400):
        c = leader_curve(x, cut)
        curves[cut] = c
        s = summarize(*c)
        s = {"cutoff_m": "なし" if cut is None else cut, **s}
        by_cut.append(s)
        print("cut", cut, round(time.time() - t0, 1))
    out["main"] = dict(by_cut[0])
    # 真ん中500m に置いたとき、先に置く側の来る客の範囲（300m）
    fm = by_cut[0]["mid_follower_pos"]
    out["main"]["mid_leader_range_m"] = [max(0.0, 500 - 300.0), (500 + fm) / 2]
    # 式（客が一様に連続でいるとき、300m）：700m に置くとあとから300m に置かれて500〜1,000m で50%、
    # 真ん中500m に置くとあとから700m に置かれて200〜600m で40%（25% 多い）
    out["main"]["formula_best_share_pct"] = 50.0
    out["main"]["formula_mid_share_pct"] = 40.0
    out["main"]["formula_more_pct"] = 25.0
    out["by_cutoff"] = by_cut

    remake = []
    for k in range(1, 6):
        Fk = make_field(seed=NO * 100 + k)
        s = summarize(*leader_curve(Fk["x"], 300))
        remake.append({"seed": NO * 100 + k, "best_pos": s["best_pos"], "best_share_pct": s["best_share_pct"],
                       "best_follower_pos": s["best_follower_pos"], "mid_share_pct": s["mid_share_pct"],
                       "mid_follower_pos": s["mid_follower_pos"], "more_pct": s["more_pct"], "more_pt": s["more_pt"]})
        print("remake", k, round(time.time() - t0, 1))
    out["remake"] = remake

    # ---- 書き出し ----
    def wcsv(path, rows):
        with open(path, "w", encoding="utf-8") as f:
            ks = list(rows[0].keys()); f.write(",".join(ks) + "\n")
            for r in rows:
                f.write(",".join(f"{r[k]:.6f}" if isinstance(r[k], float) else str(r[k]).replace(",", ";") for k in ks) + "\n")
    with open(RES / f"a{NO}_main.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    wcsv(RES / "by_cutoff.csv", [{k: v for k, v in b.items() if k != "best_pos_all"} for b in by_cut])
    wcsv(RES / "remake.csv", remake)
    rows = []
    for i, L in enumerate(SPOTS):
        r = {"leader_m": float(L)}
        for cut, tag in [(300, "c300"), (None, "none"), (200, "c200"), (400, "c400")]:
            lead, fol, fsh, come = curves[cut]
            r[f"leader_share_pct_{tag}"] = float(lead[i] * 100); r[f"follower_m_{tag}"] = float(fol[i])
        rows.append(r)
    wcsv(DATA / "leader_curve.csv", rows)

    # ---- 図1：先の位置ごとの先に置く側の取り分（300m と、決まりなし） ----
    fig, ax = plt.subplots(figsize=(8.8, 4.6))
    ax.plot(SPOTS, curves[300][0] * 100, color=BLUE, lw=1.6, label="遠いと来ない（300m）")
    ax.plot(SPOTS, curves[None][0] * 100, color=GRAY, lw=1.2, ls="--", label="遠いと来ない決まりなし")
    m = out["main"]
    ax.plot([m["best_pos"]], [m["best_share_pct"]], "o", color=BLUE)
    ax.plot([500], [m["mid_share_pct"]], "o", color=ORANGE)
    ax.annotate(f"{m['best_pos']:.0f}m・{m['best_share_pct']:.2f}%", (m["best_pos"], m["best_share_pct"]),
                xytext=(m["best_pos"] - 230, m["best_share_pct"] + 4), fontsize=9.5, color=BLUE,
                arrowprops=dict(arrowstyle="-", color=BLUE, lw=0.8))
    ax.annotate(f"真ん中500m・{m['mid_share_pct']:.2f}%\n（あとから{m['mid_follower_pos']:.0f}m に置かれる）", (500, m["mid_share_pct"]),
                xytext=(380, 14), fontsize=9.5, color=ORANGE, arrowprops=dict(arrowstyle="-", color=ORANGE, lw=0.8))
    ax.set_xlim(-20, 1020); ax.set_ylim(0, 62)
    ax.set_xlabel("先に置く位置（m）"); ax.set_ylabel("先に置く側の取り分（%）")
    ax.set_title("あとから置かれるのを見込んだときの、先に置く側の取り分")
    ax.legend(loc="lower left", fontsize=9, frameon=False)
    save(fig, f"a{NO}_leader_curve.png", SRC + "。あとから置く側は1回だけ決めて動かない")

    # ---- 図2：遠いと来ない距離ごとの、いちばん良い位置と真ん中 ----
    fig, ax = plt.subplots(figsize=(8.8, 4.4))
    order = [None, 400, 300, 200]
    bc = {b["cutoff_m"]: b for b in by_cut}
    keys = ["なし", 400, 300, 200]
    xx = np.arange(len(keys))
    ax.bar(xx - 0.2, [bc[k]["best_share_pct"] for k in keys], 0.38, color=BLUE, label="いちばん良い位置に置く")
    ax.bar(xx + 0.2, [bc[k]["mid_share_pct"] for k in keys], 0.38, color=ORANGE, label="真ん中500m に置く")
    for i, k in enumerate(keys):
        b = bc[k]
        ax.text(i - 0.2, b["best_share_pct"] + 1, f"{b['best_share_pct']:.2f}%\n({b['best_pos']:.0f}m)", ha="center", fontsize=8.5)
        ax.text(i + 0.2, b["mid_share_pct"] + 1, f"{b['mid_share_pct']:.2f}%", ha="center", fontsize=8.5)
    ax.set_xticks(xx); ax.set_xticklabels(["遠いと来ない\n決まりなし", "400m", "300m\n（主な比べ）", "200m"])
    ax.set_ylim(0, 65); ax.set_ylabel("先に置く側の取り分（%）")
    ax.set_title("遠いと来ない距離ごとの、いちばん良い位置と真ん中")
    ax.legend(loc="upper right", fontsize=9, frameon=False, ncol=2)
    save(fig, f"a{NO}_by_cutoff.png", SRC)

    # ---- 図3：受け持ちの範囲（300m）：いちばん良い位置と真ん中 ----
    fig, ax = plt.subplots(figsize=(8.8, 3.4))
    cases = [("真ん中500m に置く", 500.0, m["mid_follower_pos"]), (f"{m['best_pos']:.0f}m に置く", m["best_pos"], m["best_follower_pos"])]
    for j, (lab, L, P) in enumerate(cases):
        y = 1 - j
        lo_L, hi_L = sorted([L, P])
        mid = (L + P) / 2
        if L < P:
            Lr = (max(0, L - 300), min(mid, L + 300)); Pr = (max(mid, P - 300), min(1000, P + 300))
        else:
            Lr = (max(mid, L - 300), min(1000, L + 300)); Pr = (max(0, P - 300), min(mid, P + 300))
        ax.plot([0, 1000], [y, y], color=LIGHT, lw=8, solid_capstyle="butt")
        ax.plot(Lr, [y, y], color=BLUE, lw=8, solid_capstyle="butt")
        ax.plot(Pr, [y, y], color=ORANGE, lw=8, solid_capstyle="butt")
        ax.plot([L], [y + 0.22], "v", color=BLUE, ms=8); ax.plot([P], [y + 0.22], "v", color=ORANGE, ms=8)
        ax.text(L, y + 0.32, f"先 {L:.0f}m", ha="center", fontsize=8.5, color=BLUE)
        ax.text(P, y + 0.32, f"あと {P:.0f}m", ha="center", fontsize=8.5, color=ORANGE)
        ax.text(-30, y, lab, ha="right", va="center", fontsize=9.5)
    ax.set_xlim(-330, 1030); ax.set_ylim(-1.0, 1.75)
    ax.set_yticks([]); ax.spines["left"].set_visible(False)
    ax.set_xticks(range(0, 1001, 100)); ax.set_xlabel("通りの位置（m）")
    ax.plot([], [], color=BLUE, lw=6, label="先に置く側に来る客"); ax.plot([], [], color=ORANGE, lw=6, label="あとから置く側に来る客")
    ax.plot([], [], color=LIGHT, lw=6, label="来ない客")
    ax.legend(loc="lower center", bbox_to_anchor=(0.6, 0.0), ncol=3, fontsize=9, frameon=False)
    ax.set_title("遠いと来ない（300m）ときの受け持ちの範囲")
    save(fig, f"a{NO}_ranges.png", SRC, y=-0.07)
    print("sec", round(time.time() - t0, 1))


if __name__ == "__main__":
    main()
