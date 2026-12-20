"""2379 途中から刻みを5cmから2cmに小さくすると、上位3人の順が本当の力の順と合う割合はどれだけ上がるのか？（跳ぶ高さ）

企画132の共通の場（場の種2373）の大会1,000回×24人の乱数を使う。
高さの並び：刻み5cm のまま（180・185・190…）、200cm までは5cm・そのあと2cm（…195・200・202・204…）、全部2cm。
「上位3人の順が合う」：1〜3位が同じ順位なしで1人ずつ決まり、その3人が本当の力の上位3人 J21・J24・J15 の順と同じ大会の割合。
1大会の試した回数の合計（24人）も並べる。
この場面は場面の乱数を使わない（場面の種2379は使わない）。
"""
import json
import time
import numpy as np
import matplotlib.pyplot as plt
from common import (make_field, simulate, heights, heights_switch, ranks, field_check, q_inv, FIELD_EXPECTED,
                    RES, DATA, save, BLUE, ORANGE, GRAY, GREEN, INK, LIGHT)

SRC = "出典：作成者が置いた架空のデータ（記事2379。架空の跳ぶ競技、共通の場の乱数 seed 2373）"


def jname(i):
    return f"J{int(i) + 1:02d}"


def measure(b, d, e, hs):
    r = simulate(b, d, e, hs=hs)
    rk = ranks(r)
    true3 = np.argsort(-b)[:3]
    # 1・2・3位がそれぞれちょうど1人ずつ
    no_tie = np.all(np.stack([(rk == k).sum(axis=1) == 1 for k in (1, 2, 3)]), axis=0)
    exact = no_tie & (rk[:, true3[0]] == 1) & (rk[:, true3[1]] == 2) & (rk[:, true3[2]] == 3)
    in_top3 = np.all(rk[:, true3] <= 3, axis=1)
    set_match = no_tie & in_top3
    sole_j21 = (rk[:, true3[0]] == 1) & ((rk == 1).sum(axis=1) == 1)
    # 上位3人の3組で、力の強い方が上の組の割合（同じ順位は0.5）
    pa = []
    for a, c in ((0, 1), (0, 2), (1, 2)):
        ra, rc = rk[:, true3[a]], rk[:, true3[c]]
        pa.append(np.where(ra < rc, 1.0, np.where(ra == rc, 0.5, 0.0)))
    pa = np.mean(pa, axis=0)
    att = r["att"].sum(axis=1)
    return {"n_heights_180_to_220": int(((hs >= 180) & (hs <= 220)).sum()),
            "top3_exact": float(exact.mean()), "top3_no_tie": float(no_tie.mean()),
            "top3_set_match": float(set_match.mean()), "j21_sole_winner": float(sole_j21.mean()),
            "top3_pair_agree": float(pa.mean()),
            "att_per_meet": float(att.mean()), "att_per_meet_q10": float(q_inv(att, 0.1)), "att_per_meet_q90": float(q_inv(att, 0.9)),
            "mean_rec": float(np.nanmean(r["rec"]))}, exact, att


def main():
    t0 = time.time()
    got = field_check()
    out = {"field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}}
    b, d, e = make_field()
    out["true_top3"] = [jname(i) for i in np.argsort(-b)[:3]]

    settings = [("刻み5cm のまま", "step5", heights(180, 5)),
                ("200cm から2cm（主な比べ）", "step5_to2_at200", heights_switch(180, 5, 200, 2)),
                ("全部2cm", "step2", heights(180, 2))]
    main_rows, exact_by, att_by = [], {}, {}
    for name, key, hs in settings:
        s, ex, at = measure(b, d, e, hs)
        s.update({"setting": name, "key": key, "heights_head": [float(v) for v in hs[:12]]})
        main_rows.append(s); exact_by[key] = ex; att_by[key] = at
    out["main"] = main_rows
    out["main_diff"] = {"top3_exact_switch_minus_step5": main_rows[1]["top3_exact"] - main_rows[0]["top3_exact"],
                        "att_switch_minus_step5": main_rows[1]["att_per_meet"] - main_rows[0]["att_per_meet"],
                        "att_step2_minus_step5": main_rows[2]["att_per_meet"] - main_rows[0]["att_per_meet"]}
    ea, eb, ec = exact_by["step5"], exact_by["step5_to2_at200"], exact_by["step2"]
    out["main_paired_meets"] = {"switch_only_vs_step5": int((eb & ~ea).sum()), "step5_only_vs_switch": int((ea & ~eb).sum()),
                                "both_switch_step5": int((ea & eb).sum()),
                                "switch_only_vs_step2": int((eb & ~ec).sum()), "step2_only_vs_switch": int((ec & ~eb).sum()),
                                "both_switch_step2": int((eb & ec).sum())}
    print("main", round(time.time() - t0, 1))

    # ---- 確かめ：切りかえる高さ195・205cm、切りかえ後の刻み1・3cm ----
    rob = []
    for name, sw, s2 in [("195cm から2cm", 195, 2), ("200cm から2cm（主な比べ）", 200, 2), ("205cm から2cm", 205, 2),
                         ("200cm から1cm", 200, 1), ("200cm から3cm", 200, 3)]:
        s = main_rows[1] if name.endswith("（主な比べ）") else measure(b, d, e, heights_switch(180, 5, sw, s2))[0]
        rob.append({"variant": name, "switch_at": sw, "step_after": s2,
                    **{k: s[k] for k in ("top3_exact", "top3_no_tie", "top3_set_match", "j21_sole_winner",
                                         "top3_pair_agree", "att_per_meet", "mean_rec")}})
    for name, st in [("全部1cm", 1), ("全部3cm（共通の場）", 3)]:
        s = measure(b, d, e, heights(180, st))[0]
        rob.append({"variant": name, "switch_at": 0, "step_after": st,
                    **{k: s[k] for k in ("top3_exact", "top3_no_tie", "top3_set_match", "j21_sole_winner",
                                         "top3_pair_agree", "att_per_meet", "mean_rec")}})
    out["robust"] = rob
    print("robust", round(time.time() - t0, 1))

    # ---- 書き出し ----
    with open(RES / "a2379_main.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)

    def wcsv(path, rows):
        with open(path, "w", encoding="utf-8") as f:
            ks = list(rows[0].keys()); f.write(",".join(ks) + "\n")
            for x in rows:
                f.write(",".join(f"{x[k]:.6f}" if isinstance(x[k], float) else str(x[k]) for k in ks) + "\n")
    wcsv(RES / "main.csv", [{k: v for k, v in r.items() if k != "heights_head"} for r in main_rows])
    wcsv(RES / "robust.csv", rob)
    with open(DATA / "meets_top3_att.csv", "w", encoding="utf-8") as f:
        f.write("meet,exact_step5,exact_switch200,exact_step2,att_step5,att_switch200,att_step2\n")
        for mm in range(len(d)):
            f.write(f"{mm + 1},{int(exact_by['step5'][mm])},{int(exact_by['step5_to2_at200'][mm])},{int(exact_by['step2'][mm])},"
                    f"{int(att_by['step5'][mm])},{int(att_by['step5_to2_at200'][mm])},{int(att_by['step2'][mm])}\n")

    # ---- 図1：合う割合と試す回数 ----
    lab = ["刻み5cm\nのまま", "200cm から\n2cm", "全部2cm"]
    cols = [GRAY, BLUE, LIGHT]
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2))
    ax = axes[0]
    v = [r["top3_exact"] * 100 for r in main_rows]
    ax.bar(range(3), v, color=cols, width=0.55)
    for i, vv in enumerate(v):
        ax.text(i, vv + 0.25, f"{vv:.1f}%", ha="center", fontsize=9.5)
    ax.set_xticks(range(3)); ax.set_xticklabels(lab, fontsize=9.5); ax.set_ylim(0, max(v) * 1.25)
    ax.set_ylabel("上位3人の順が J21・J24・J15 と合う大会（%）"); ax.set_title("上位3人の順が合う割合", fontsize=12)
    ax = axes[1]
    v = [r["att_per_meet"] for r in main_rows]
    ax.bar(range(3), v, color=cols, width=0.55)
    for i, vv in enumerate(v):
        ax.text(i, vv + 5, f"{vv:.3f}回", ha="center", fontsize=9.5)
    ax.set_xticks(range(3)); ax.set_xticklabels(lab, fontsize=9.5); ax.set_ylim(0, max(v) * 1.18)
    ax.set_ylabel("1大会の試した回数の合計（24人）"); ax.set_title("1大会の試す回数", fontsize=12)
    save(fig, "a2379_top3_and_attempts.png", SRC + "。大会1,000回の平均")

    # ---- 図2：「合う」の内わけ ----
    fig, ax = plt.subplots(figsize=(9, 4.3))
    keys = [("top3_no_tie", "1〜3位に同じ順位がない"), ("top3_set_match", "そのうえ顔ぶれが J21・J24・J15"),
            ("top3_exact", "そのうえ順も同じ")]
    w = 0.26
    for j, (k, nm) in enumerate(keys):
        vals = [r[k] * 100 for r in main_rows]
        ax.bar(np.arange(3) + (j - 1) * w, vals, width=w, color=[GRAY, BLUE, ORANGE][j], label=nm)
        for i, vv in enumerate(vals):
            ax.text(i + (j - 1) * w, vv + 1, f"{vv:.1f}", ha="center", fontsize=8)
    ax.set_xticks(range(3)); ax.set_xticklabels(lab, fontsize=9.5)
    ax.set_ylabel("大会の割合（%）"); ax.set_ylim(0, 100)
    ax.legend(frameon=False, fontsize=9, loc="upper left")
    ax.set_title("同じ順位が減っても、顔ぶれと順が合う大会は少ない")
    save(fig, "a2379_top3_breakdown.png", SRC + "。大会1,000回のうちの割合")

    # ---- 図3：置き方ごとの試す回数と合う割合 ----
    pts = [("刻み5cm のまま", main_rows[0]), ("全部2cm", main_rows[2])] + [(r["variant"].replace("（主な比べ）", ""), r) for r in rob]
    fig, ax = plt.subplots(figsize=(8.8, 4.6))
    offs = {"刻み5cm のまま": (6, -4), "全部2cm": (-8, 6), "195cm から2cm": (6, -12), "200cm から2cm": (6, 4),
            "205cm から2cm": (6, -6), "200cm から1cm": (-6, 6), "200cm から3cm": (6, -6), "全部1cm": (-6, -14),
            "全部3cm（共通の場）": (6, -6)}
    for nm, r in pts:
        c = BLUE if "から" in nm else GRAY
        ax.plot(r["att_per_meet"], r["top3_exact"] * 100, "o", color=c, ms=6)
        dx, dy = offs.get(nm, (6, 0))
        ax.annotate(nm, (r["att_per_meet"], r["top3_exact"] * 100), textcoords="offset points", xytext=(dx, dy),
                    fontsize=8.5, ha="right" if dx < 0 else "left")
    ax.set_xlabel("1大会の試した回数の合計（24人、1,000回の平均）"); ax.set_ylabel("上位3人の順が合う大会（%）")
    ax.set_ylim(0, None); ax.set_xlim(150, None)
    ax.set_title("置き方ごとの試す回数と、上位3人の順が合う割合")
    save(fig, "a2379_variants.png", SRC + "。青は途中で刻みを変えた並び、灰は全部同じ刻み")
    print("done", round(time.time() - t0, 1))


if __name__ == "__main__":
    main()
