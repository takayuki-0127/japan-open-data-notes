"""2521 歯の数24と36の組は、同じ歯どうしが何回転ごとに再びかみ合い、片方を37枚にすると何回転に延びるのか？（歯車）

企画144の共通の場（場の種2517）。手持ちに必ず入れた24・36 の2枚を、1段でかみ合わせる。
「同じ歯どうしが再びかみ合う」＝ある歯の対がかみ合ってから、次に同じ対がかみ合うまでに送る歯の数＝最小公倍数（式どおり）。
主は 36 を 37 にする（24・37）。24 を 37 にする（37・36）、24・35、25・36 も並べる。
確かめに、歯を1枚ずつ送って数える（mesh_period_sim）、どの歯どうしがかみ合うかを1周期ぶん数える、
手持ち20種の190組の最大公約数と周期を数える。乱数は共通の場の手持ちを作るときだけ（場面の種2521は使わない）。
"""
import csv
import json
import time
import numpy as np
import matplotlib.pyplot as plt
from common import (make_field, field_check, mesh_period, mesh_period_sim, FIELD_EXPECTED, q_inv, round_half_up,
                    RES, DATA, save, BLUE, ORANGE, GRAY, INK, LIGHT, GREEN)

SRC = "出典：作成者が置いた架空のデータ（記事2521）。企画144の共通の場（乱数 seed 2517）の決まり"
PAIRS = [(24, 36), (24, 37), (37, 36), (24, 35), (25, 36)]
LABEL = {(24, 36): "24・36（共通の場）", (24, 37): "24・37（36を37に）", (37, 36): "37・36（24を37に）",
         (24, 35): "24・35", (25, 36): "25・36"}


def meet_map(z1, z2):
    """歯を1枚ずつ送り、1周期（最小公倍数）のあいだにかみ合う歯の対 (i, j) を数える（0始まりの歯の番号）"""
    l = int(np.lcm(z1, z2))
    k = np.arange(l)
    i, j = k % z1, k % z2
    pairs = set(zip(i.tolist(), j.tolist()))
    partners = len({jj for ii, jj in pairs if ii == 0})          # 歯の0番がかみ合う相手の歯の数
    return dict(steps=l, distinct_pairs=len(pairs), all_pairs=z1 * z2, partners_of_tooth0=partners,
                partners_formula=z2 // int(np.gcd(z1, z2))), np.array(sorted(pairs))


def main():
    t0 = time.time()
    got = field_check()
    out = {"field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}}
    F = make_field()
    h = [int(x) for x in F["hand"]]
    assert 24 in h and 36 in h and 37 not in h

    # ---- 主な比べと並べた組 ----
    rows = []
    maps = {}
    for z1, z2 in PAIRS:
        m = mesh_period(z1, z2)
        sim = mesh_period_sim(z1, z2)
        mm, pts = meet_map(z1, z2)
        maps[(z1, z2)] = pts
        rows.append(dict(z1=z1, z2=z2, gcd=m["gcd"], lcm_teeth=m["lcm"], turns1=m["turns1"], turns2=m["turns2"],
                         sim_teeth=sim, sim_equal=sim == m["lcm"], distinct_pairs=mm["distinct_pairs"],
                         all_pairs=mm["all_pairs"], partners_of_tooth0=mm["partners_of_tooth0"],
                         partners_formula=mm["partners_formula"]))
    base, main_ = rows[0], rows[1]
    out["main"] = {
        "pair_24_36": base, "pair_24_37": main_,
        "stretch_turns_of_24": main_["turns1"] / base["turns1"],
        "stretch_teeth": main_["lcm_teeth"] / base["lcm_teeth"],
        "stretch_turns_of_24_r": round_half_up(main_["turns1"] / base["turns1"], 2),
    }
    out["pairs"] = rows
    with open(RES / "pairs_period.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader(); w.writerows(rows)

    # ---- 確かめ：手持ち20種の190組 ----
    hp = []
    for a in range(len(h)):
        for b in range(a + 1, len(h)):
            z1, z2 = h[a], h[b]
            m = mesh_period(z1, z2)
            hp.append(dict(z_small=z1, z_large=z2, gcd=m["gcd"], lcm_teeth=m["lcm"], turns_small=m["turns1"],
                           turns_large=m["turns2"], sim_equal=mesh_period_sim(z1, z2) == m["lcm"]))
    g = np.array([r["gcd"] for r in hp]); ts = np.array([r["turns_small"] for r in hp])
    by_gcd = {int(k): int((g == k).sum()) for k in np.unique(g)}
    out["hand_pairs"] = {
        "n_pairs": len(hp), "all_sim_equal": all(r["sim_equal"] for r in hp),
        "n_gcd1": int((g == 1).sum()), "share_gcd1_pct": float((g == 1).mean() * 100),
        "by_gcd": by_gcd, "max_gcd_pair": [hp[int(np.argmax(g))]["z_small"], hp[int(np.argmax(g))]["z_large"]],
        "max_gcd": int(g.max()),
        "turns_small": {"min": int(ts.min()), "median": float(q_inv(ts, 0.5)), "max": int(ts.max()), "mean": float(ts.mean())},
        "n_turns_small_le_24_36": int((ts <= base["turns1"]).sum()),
    }
    with open(DATA / "hand_pairs_period.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(hp[0].keys()))
        w.writeheader(); w.writerows(hp)

    # ---- 図1：再びかみ合うまでの回転数 ----
    fig, ax = plt.subplots(figsize=(8.2, 4.2))
    x = np.arange(len(rows)); wdt = 0.38
    t1 = [r["turns1"] for r in rows]; t2 = [r["turns2"] for r in rows]
    b1 = ax.bar(x - wdt / 2, t1, wdt, color=BLUE, label="1枚目（左の歯の数）の回転数")
    b2 = ax.bar(x + wdt / 2, t2, wdt, color=ORANGE, label="2枚目（右の歯の数）の回転数")
    for bars in (b1, b2):
        for bb in bars:
            ax.text(bb.get_x() + bb.get_width() / 2, bb.get_height() + 0.5, f"{int(bb.get_height())}",
                    ha="center", va="bottom", fontsize=9, color=INK)
    ax.set_xticks(x); ax.set_xticklabels([LABEL[(r["z1"], r["z2"])] for r in rows], fontsize=9)
    ax.set_ylabel("同じ歯どうしが再びかみ合うまでの回転数"); ax.set_ylim(0, 44)
    ax.set_title("24・36 は 24 の歯車3回転ごと、24・37 は37回転ごと")
    ax.legend(frameon=False, fontsize=9, loc="upper right")
    save(fig, "a2521_turns_by_pair.png", SRC + "。回転数＝最小公倍数÷歯の数（式どおり）、歯を1枚ずつ送って数えた値と一致")

    # ---- 図2：1周期にかみ合う歯の対 ----
    fig, axs = plt.subplots(1, 2, figsize=(9.6, 4.4))
    for ax, key, col in zip(axs, [(24, 36), (24, 37)], [BLUE, ORANGE]):
        pts = maps[key]; r = rows[PAIRS.index(key)]
        ax.scatter(pts[:, 0] + 1, pts[:, 1] + 1, s=6, color=col, linewidths=0)
        ax.set_xlim(0, 25); ax.set_ylim(0, 38)
        ax.set_xlabel("24枚の歯車の歯の番号"); ax.set_ylabel(f"{key[1]}枚の歯車の歯の番号")
        ax.set_title(f"{key[0]}・{key[1]}：かみ合う対 {r['distinct_pairs']:,}／{r['all_pairs']:,}", fontsize=11)
    fig.suptitle("1周期のあいだにかみ合う歯の対（点）", fontsize=13)
    fig.tight_layout()
    save(fig, "a2521_meeting_pairs.png", SRC + "。歯を1枚ずつ送り、同じ対が再びかみ合うまでの1周期で数えた")

    # ---- 図3：手持ち190組の最大公約数 ----
    fig, ax = plt.subplots(figsize=(8.2, 4.0))
    ks = sorted(by_gcd); vs = [by_gcd[k] for k in ks]
    cols = [ORANGE if k == base["gcd"] else (GREEN if k == 1 else BLUE) for k in ks]
    bars = ax.bar([str(k) for k in ks], vs, color=cols)
    for bb, v in zip(bars, vs):
        ax.text(bb.get_x() + bb.get_width() / 2, v + 1, str(v), ha="center", va="bottom", fontsize=9)
    ax.set_xlabel("2枚の歯の数の最大公約数"); ax.set_ylabel("組の数（手持ち20種の190組）")
    ax.set_ylim(0, max(vs) * 1.15)
    ax.set_title("手持ちの190組のうち、公約数が1の組（緑）と 24・36 の12（橙）")
    save(fig, "a2521_hand_pairs_gcd.png", SRC + "。どの2枚をかみ合わせても、周期は最小公倍数（歯を1枚ずつ送って数えた値と一致）", y=-0.06)

    with open(RES / "a2521_main.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1, default=int)
    print(json.dumps(out["main"], ensure_ascii=False, default=int))
    print(json.dumps(out["hand_pairs"], ensure_ascii=False, default=int))
    print("sec", round(time.time() - t0, 1))


if __name__ == "__main__":
    main()
