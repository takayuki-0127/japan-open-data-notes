"""2550 遊ぶ人100人の記録で作物の人気を植えたマスの数で数えると、早く育つ作物ほど何度も植え直される分で、
植えた人の数で数えるより何倍多く見えるのか？（畑の回し方）

企画146の共通の場（場の種2541）の遊ぶ人100人（1日に植えられる上限8、30日）。
作物ごとに「植えた回数（マス×回、植えかえも数える）」の割合と「1回以上植えた人の数」の割合を出し、
植えた回数の割合÷植えた人の割合（何倍多く見えるか）を数える。
確かめ：毎日来る人だけ・2日に1回の人だけ、遊ぶ人を作り直す（make_players(seed=255001〜255005)）。
"""
import json
import time
import numpy as np
import matplotlib.pyplot as plt
from common import (base_field, grow, make_players, visits, field_check, FIELD_EXPECTED, GROW, CROPS,
                    RES, DATA, save, BLUE, ORANGE, GRAY, INK, LIGHT, GREEN)

SRC = "出典：作成者が置いた架空のデータ（記事2550）。架空の畑のゲーム（企画146の共通の場）"
SEEDS = [255001, 255002, 255003, 255004, 255005]


def shares(pl):
    """pl：(人, 6) の植えた回数 → 作物ごとの値"""
    npl = pl.sum(axis=0); nper = (pl > 0).sum(axis=0)
    s_pl = npl / npl.sum(); s_p = nper / nper.sum()
    ratio = s_pl / s_p
    per = np.where(nper > 0, npl / np.maximum(nper, 1), 0.0)
    return {"plantings": [int(x) for x in npl], "planters": [int(x) for x in nper],
            "share_plantings": [float(x) for x in s_pl], "share_planters": [float(x) for x in s_p],
            "ratio": [float(x) for x in ratio], "ratio_A_over_F": float(ratio[0] / ratio[5]),
            "plantings_per_planter": [float(x) for x in per],
            "plantings_per_planter_all": float(npl.sum() / nper.sum()),
            "rank_by_plantings": [int((npl > x).sum()) + 1 for x in npl],
            "rank_by_planters": [int((nper > x).sum()) + 1 for x in nper]}


def main():
    t0 = time.time()
    got = field_check()
    out = {"field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}}

    P = make_players()
    R = grow(P["choice"], visits(P["vtype"], P["offset"]))
    pl = R["plantings"][:, :6]
    m0 = P["vtype"] == 0
    main = shares(pl)
    # 作りどおりの関係の確かめ：割合の比＝その作物の1人あたりの植えた回数÷全作物の1人あたり
    ident = np.array(main["plantings_per_planter"]) / main["plantings_per_planter_all"]
    main["identity_max_abs_diff"] = float(np.abs(ident - np.array(main["ratio"])).max())
    main["n_players"] = int(len(pl)); main["n_daily"] = int(m0.sum())
    main["total_plantings"] = int(pl.sum()); main["total_planter_pairs"] = int((pl > 0).sum())
    out["main"] = main
    out["daily_only"] = shares(pl[m0])
    out["two_day_only"] = shares(pl[~m0])

    # 参考：作物1種だけの24マス（毎日、上限8）の植えた回数（作りどおり）
    out["single_crop_field_plantings"] = {CROPS[c]: int(base_field(np.array([c] * 24))["plantings"][0].sum()) for c in range(6)}

    # ---- 確かめ：遊ぶ人を作り直す ----
    remake = []
    for s in SEEDS:
        Q = make_players(seed=s)
        Rq = grow(Q["choice"], visits(Q["vtype"], Q["offset"]))
        sh = shares(Rq["plantings"][:, :6])
        remake.append({"seed": s, **{f"ratio_{CROPS[c]}": sh["ratio"][c] for c in range(6)},
                       "ratio_A_over_F": sh["ratio_A_over_F"], "n_daily": int((Q["vtype"] == 0).sum())})
    out["remake"] = remake
    ra = np.array([[r[f"ratio_{CROPS[c]}"] for c in range(6)] for r in remake])
    out["remake_range"] = {CROPS[c]: [float(ra[:, c].min()), float(ra[:, c].max())] for c in range(6)}
    out["remake_range_A_over_F"] = [float(min(r["ratio_A_over_F"] for r in remake)), float(max(r["ratio_A_over_F"] for r in remake))]
    print("calc", round(time.time() - t0, 2))

    # ---- 書き出し ----
    with open(RES / "a2550_main.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)

    def wcsv(path, rows):
        with open(path, "w", encoding="utf-8") as f:
            ks = list(rows[0].keys()); f.write(",".join(ks) + "\n")
            for x in rows:
                f.write(",".join(f"{x[k]:.6f}" if isinstance(x[k], float) else str(x[k]) for k in ks) + "\n")
    rows = []
    for c in range(6):
        rows.append({"crop": CROPS[c], "grow_days": int(GROW[c]), "plantings": main["plantings"][c], "planters": main["planters"][c],
                     "share_plantings": main["share_plantings"][c], "share_planters": main["share_planters"][c],
                     "ratio": main["ratio"][c], "plantings_per_planter": main["plantings_per_planter"][c],
                     "ratio_daily_only": out["daily_only"]["ratio"][c], "ratio_two_day_only": out["two_day_only"]["ratio"][c],
                     "ratio_remake_min": out["remake_range"][CROPS[c]][0], "ratio_remake_max": out["remake_range"][CROPS[c]][1]})
    wcsv(RES / "by_crop.csv", rows)
    wcsv(RES / "remake.csv", remake)
    wcsv(DATA / "plantings_by_player.csv",
         [{"player": i + 1, "visit_type": int(P["vtype"][i]), **{CROPS[c]: int(pl[i, c]) for c in range(6)}} for i in range(len(pl))])

    xs = np.arange(6); w = 0.36
    # ---- 図1：割合の2つの数え方 ----
    fig, ax = plt.subplots(figsize=(8.5, 4.5))
    a = 100 * np.array(main["share_plantings"]); b = 100 * np.array(main["share_planters"])
    ax.bar(xs - w / 2, a, w, color=BLUE, label="植えた回数（マス×回）で数えた割合")
    ax.bar(xs + w / 2, b, w, color=LIGHT, label="植えた人の数で数えた割合")
    for i in range(6):
        ax.text(xs[i] - w / 2, a[i] + 0.4, f"{a[i]:.2f}", ha="center", fontsize=8)
        ax.text(xs[i] + w / 2, b[i] + 0.4, f"{b[i]:.2f}", ha="center", fontsize=8)
    ax.set_xticks(xs); ax.set_xticklabels([f"{CROPS[c]}\n{GROW[c]}日" for c in range(6)])
    ax.set_ylabel("6種の中の割合（%）"); ax.set_ylim(0, max(a.max(), b.max()) * 1.25)
    ax.legend(frameon=False, fontsize=9, loc="upper right")
    ax.set_title("遊ぶ人100人の記録で数えた作物の割合")
    save(fig, "a2550_shares.png", SRC + "。遊ぶ人100人（場の種2541）、上限8、30日。作物の下は育つ日数")

    # ---- 図2：何倍に見えるか（作り直した5通りの幅） ----
    fig, ax = plt.subplots(figsize=(8.5, 4.5))
    r0 = np.array(main["ratio"])
    lo = np.array([out["remake_range"][CROPS[c]][0] for c in range(6)]); hi = np.array([out["remake_range"][CROPS[c]][1] for c in range(6)])
    ax.axhline(1, color=GRAY, lw=0.8)
    ax.vlines(GROW[:6], lo, hi, color=LIGHT, lw=6, label="遊ぶ人を作り直した5通りの幅")
    ax.plot(GROW[:6], out["daily_only"]["ratio"], "s", color=ORANGE, ms=6, label="毎日来る人だけ")
    ax.plot(GROW[:6], r0, "o-", color=BLUE, ms=7, label="共通の場の100人")
    for c in range(6):
        ax.annotate(f"{CROPS[c]} {r0[c]:.3f}", (GROW[c], r0[c]), textcoords="offset points", xytext=(8, 6), fontsize=9)
    ax.set_xlabel("育つ日数（日）"); ax.set_ylabel("植えた回数の割合÷植えた人の割合（倍）")
    ax.set_xticks(GROW[:6]); ax.set_ylim(0.5, 1.5); ax.set_xlim(1, 13.5)
    ax.legend(frameon=False, fontsize=9, loc="upper right")
    ax.set_title("早く育つ作物ほど、植えた回数で数えると多く見える")
    save(fig, "a2550_ratio_by_grow.png", SRC + "。1を超えると、植えた人で数えるより多く見える")

    # ---- 図3：1人あたりの植えた回数 ----
    fig, ax = plt.subplots(figsize=(8.5, 4.5))
    d = np.array(out["daily_only"]["plantings_per_planter"]); t = np.array(out["two_day_only"]["plantings_per_planter"])
    ax.bar(xs - w / 2, d, w, color=BLUE, label="毎日来る人")
    ax.bar(xs + w / 2, t, w, color=ORANGE, label="2日に1回来る人")
    ax.plot(xs, main["plantings_per_planter"], "o", color=INK, ms=6, label="100人")
    for i in range(6):
        ax.text(xs[i], max(d[i], t[i]) + 4, f"{main['plantings_per_planter'][i]:.1f}", ha="center", fontsize=9)
    ax.set_xticks(xs); ax.set_xticklabels([f"{CROPS[c]}\n{GROW[c]}日" for c in range(6)])
    ax.set_ylabel("植えた人1人あたりの植えた回数")
    ax.set_ylim(0, max(d.max(), t.max()) * 1.2)
    ax.legend(frameon=False, fontsize=9, loc="upper right")
    ax.set_title("その作物を植えた人1人が30日に植えた回数")
    save(fig, "a2550_per_planter.png", SRC + "。数字は100人での1人あたり（その作物を1回以上植えた人で割った）")
    print("sec", round(time.time() - t0, 2))


if __name__ == "__main__":
    main()
