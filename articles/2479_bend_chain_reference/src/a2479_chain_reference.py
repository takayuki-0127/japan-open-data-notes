"""2479 前の曲げの位置を基準に次を曲げると、ずれが順に引き継がれて、8か所目の後の辺の長さは何mmまで振れるのか？（曲げの伸び）

企画140の共通の場（場の種2469）の P02（厚さ2mm・丸み2mm・90度8か所、外の寸法 40,30,…,40mm）の10,000個の乱数を使う。
曲げる位置の基準を「前の曲げ」（ref="chain"：ずれが順に足される）と「板の端」（ref="edge"、共通の場）で比べ、
最後の辺 F'_8 の図面（40mm）との差の0.135%点〜99.865%点・最小〜最大を数える。位置のずれだけ（thick_sd＝0）と厚さも入れた場合の両方。
場面の乱数は使わない（場面の種2479は使わない）。
"""
import json
import time
import numpy as np
import matplotlib.pyplot as plt
from common import (make_field, finished, cut_length, bend_ded, field_check, q_inv, FIELD_EXPECTED, THICK_SD, POS_SD,
                    RES, DATA, save, BLUE, ORANGE, GRAY, GREEN, INK, LIGHT)

SRC = "出典：作成者が置いた架空のデータ（記事2479）。企画140の共通の場（乱数 seed 2469）"


def finished_restart(p, zt, zp, restart, thick_sd=THICK_SD, pos_sd=POS_SD):
    """common.finished と同じ作りで、曲げの位置のずれだけを「restart か所目（0始まり）で端から測り直す」決まりにしたもの。
    restart より前は前の曲げを基準（ずれが順に足される）、restart か所目は端から測る（そのか所のずれだけ）、
    その後はまた前の曲げを基準にする"""
    ang = np.asarray(p["ang"], float)
    n = len(ang); F = np.asarray(p["F"], float)
    D = bend_ded(ang, p["r"], p["t"])
    L = cut_length(p, "true", ang=ang)
    x = np.array([F[:i + 1].sum() - D[:i].sum() - D[i] / 2 for i in range(n)])
    tp = p["t"] * (1 + thick_sd * zt)[:, None]
    Dp = bend_ded(ang[None, :], p["r"], tp)
    e = pos_sd * zp[:, :n]
    e = np.concatenate([np.cumsum(e[:, :restart], axis=1), np.cumsum(e[:, restart:], axis=1)], axis=1)
    xp = x[None, :] + e
    out = np.empty((zt.shape[0], n + 1))
    out[:, 0] = xp[:, 0] + Dp[:, 0] / 2
    for j in range(1, n):
        out[:, j] = xp[:, j] - xp[:, j - 1] + Dp[:, j - 1] / 2 + Dp[:, j] / 2
    out[:, n] = L - xp[:, n - 1] + Dp[:, n - 1] / 2
    return out


def spread(x):
    x = np.asarray(x)
    return {"mean": float(x.mean()), "sd": float(x.std()), "q00135": float(q_inv(x, 0.00135)), "q99865": float(q_inv(x, 0.99865)),
            "half_w9973": float((q_inv(x, 0.99865) - q_inv(x, 0.00135)) / 2), "min": float(x.min()), "max": float(x.max()),
            "max_abs": float(np.abs(x).max()), "pct_over_02": float(100 * (np.abs(x) > 0.2).mean())}


def sub_part(p, n):
    """P02 の前の n か所の曲げと n+1 本の辺だけを使う部品"""
    return dict(name=f"{p['name']}_n{n}", t=p["t"], r=p["r"], ang=list(p["ang"][:n]), F=list(p["F"][:n + 1]), n=n)


def main():
    t0 = time.time()
    got = field_check()
    out = {"field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}}
    parts, zt, zp = make_field()
    p2 = parts[1]; zt2, zp2 = zt[1], zp[1]
    F = np.asarray(p2["F"])
    last = F[-1]

    fins = {}
    for ref in ("edge", "chain"):
        fins[ref] = finished(p2, zt2, zp2, thick_sd=0, ref=ref)
        fins[ref + "_with_thick"] = finished(p2, zt2, zp2, ref=ref)
    main_ = {k: spread(v[:, -1] - last) for k, v in fins.items()}
    main_["formula_sd_chain"] = float(np.sqrt(8) * POS_SD)
    main_["formula_sd_edge"] = float(POS_SD)
    main_["ratio_half_w_chain_over_edge"] = main_["chain"]["half_w9973"] / main_["edge"]["half_w9973"]
    main_["ratio_sd_chain_over_edge"] = main_["chain"]["sd"] / main_["edge"]["sd"]
    main_["ratio_formula"] = float(np.sqrt(8))
    # 辺ごとの標準偏差（位置のずれだけ）
    flange = []
    for j in range(len(F)):
        mid = 0 < j < len(F) - 1
        flange.append({"flange": j, "drawing": float(F[j]),
                       "sd_edge": float((fins["edge"][:, j] - F[j]).std()), "sd_chain": float((fins["chain"][:, j] - F[j]).std()),
                       "formula_sd_edge": float(POS_SD * (np.sqrt(2) if mid else 1.0)),
                       "formula_sd_chain": float(POS_SD * (np.sqrt(8) if j == len(F) - 1 else 1.0))})
    main_["flanges"] = flange
    # 仕上がりの長さ（全部の辺の合計）は基準の取り方で変わらない
    main_["total_diff_max_abs_chain_vs_edge"] = float(np.abs(fins["chain"].sum(1) - fins["edge"].sum(1)).max())
    # 自前の作り（finished_restart）が common.finished と同じ値を出すか（restart=0 なら端の一つ前から全部 chain）
    main_["restart_impl_check_chain"] = bool(np.allclose(finished_restart(p2, zt2, zp2, 0, thick_sd=0), fins["chain"], rtol=0, atol=1e-12))
    out["main"] = main_
    print("main", round(time.time() - t0, 2))

    # ---- 確かめ ----
    rob = []
    for n in range(2, 9):
        pn = sub_part(p2, n)
        for ref in ("edge", "chain"):
            s = spread(finished(pn, zt2, zp2, thick_sd=0, ref=ref)[:, -1] - pn["F"][-1])
            rob.append({"variant": f"曲げ{n}か所", "kind": "n", "n": n, "ref": ref, "pos_pm": 0.2, "thick": False,
                        "formula_sd": float(POS_SD * (np.sqrt(n) if ref == "chain" else 1.0)), **s})
    s = spread(finished_restart(p2, zt2, zp2, 3, thick_sd=0)[:, -1] - last)
    rob.append({"variant": "4か所目で端から測り直す", "kind": "restart", "n": 8, "ref": "restart4", "pos_pm": 0.2, "thick": False,
                "formula_sd": float(POS_SD * np.sqrt(5)), **s})
    for pm in (0.1, 0.3):
        for ref in ("edge", "chain"):
            s = spread(finished(p2, zt2, zp2, thick_sd=0, pos_sd=pm / 3, ref=ref)[:, -1] - last)
            rob.append({"variant": f"位置のずれ ±{pm}mm", "kind": "pos", "n": 8, "ref": ref, "pos_pm": pm, "thick": False,
                        "formula_sd": float(pm / 3 * (np.sqrt(8) if ref == "chain" else 1.0)), **s})
    out["robust"] = rob
    half = {(r["kind"], r["ref"], r["pos_pm"], r["n"]): r for r in rob}
    out["robust_ratios"] = {
        "restart4_half_w_over_chain": half[("restart", "restart4", 0.2, 8)]["half_w9973"] / half[("n", "chain", 0.2, 8)]["half_w9973"],
        "sd_chain_over_edge_pos01": half[("pos", "chain", 0.1, 8)]["sd"] / half[("pos", "edge", 0.1, 8)]["sd"],
        "sd_chain_over_edge_pos03": half[("pos", "chain", 0.3, 8)]["sd"] / half[("pos", "edge", 0.3, 8)]["sd"]}
    print("robust", round(time.time() - t0, 2))

    # ---- 書き出し ----
    with open(RES / "a2479_main.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)

    def wcsv(path, rws):
        with open(path, "w", encoding="utf-8") as f:
            ks = list(rws[0].keys()); f.write(",".join(ks) + "\n")
            for x in rws:
                f.write(",".join(f"{x[k]:.6f}" if isinstance(x[k], float) else str(x[k]) for k in ks) + "\n")
    wcsv(RES / "robust.csv", rob)
    wcsv(RES / "flange_sd.csv", flange)
    with open(DATA / "last_flange_pieces.csv", "w", encoding="utf-8") as f:
        f.write("piece,edge,chain,edge_with_thick,chain_with_thick\n")
        for i in range(zt2.shape[0]):
            f.write(f"{i + 1}," + ",".join(f"{fins[k][i, -1] - last:.6f}" for k in ("edge", "chain", "edge_with_thick", "chain_with_thick")) + "\n")

    # ---- 図1：最後の辺のずれの分かれ方 ----
    fig, ax = plt.subplots(figsize=(8.5, 4.6))
    bins = np.linspace(-0.72, 0.72, 73)
    ax.hist(fins["edge"][:, -1] - last, bins=bins, color=BLUE, alpha=0.75, label="板の端を基準（共通の場）")
    ax.hist(fins["chain"][:, -1] - last, bins=bins, color=ORANGE, alpha=0.6, label="前の曲げを基準")
    for k, c in (("edge", BLUE), ("chain", ORANGE)):
        for q in ("q00135", "q99865"):
            ax.axvline(main_[k][q], color=c, lw=1, ls="--")
    ax.text(main_["chain"]["q99865"] + 0.01, ax.get_ylim()[1] * 0.5, f"99.865%点\n{main_['chain']['q99865']:+.4f}", color=ORANGE, fontsize=8)
    ax.text(main_["chain"]["q00135"] - 0.01, ax.get_ylim()[1] * 0.5, f"0.135%点\n{main_['chain']['q00135']:+.4f}", color=ORANGE, fontsize=8, ha="right")
    ax.set_xlabel("8か所目の後の辺の長さ−図面（40mm）（mm、位置のずれだけ）")
    ax.set_ylabel("個数（10,000個のうち）")
    ax.set_title("前の曲げを基準にすると、最後の辺の振れは約2.8倍に広がる")
    ax.legend(loc="upper left", fontsize=9, frameon=False)
    save(fig, "a2479_last_flange_hist.png", SRC)

    # ---- 図2：辺ごとの標準偏差 ----
    fig, ax = plt.subplots(figsize=(9, 4.4))
    xs = np.arange(len(F)); w = 0.38
    ax.bar(xs - w / 2, [r["sd_edge"] for r in flange], width=w, color=BLUE, label="板の端を基準")
    ax.bar(xs + w / 2, [r["sd_chain"] for r in flange], width=w, color=ORANGE, label="前の曲げを基準")
    ax.scatter(xs - w / 2, [r["formula_sd_edge"] for r in flange], marker="_", s=180, color=INK, zorder=3, label="式の値")
    ax.scatter(xs + w / 2, [r["formula_sd_chain"] for r in flange], marker="_", s=180, color=INK, zorder=3)
    ax.set_xticks(xs); ax.set_xticklabels([f"F'{j}\n（{int(F[j])}mm）" for j in xs], fontsize=8.5)
    ax.set_ylabel("辺の長さの標準偏差（mm、位置のずれだけ）")
    ax.set_ylim(0, 0.23)
    ax.set_title("前の曲げを基準にしたときのずれは、最後の辺にまとめて出る")
    ax.legend(loc="upper left", fontsize=9, frameon=False)
    save(fig, "a2479_flange_sd.png", SRC)

    # ---- 図3：曲げの数と最後の辺の振れ ----
    fig, ax = plt.subplots(figsize=(8, 4.4))
    ns = np.arange(2, 9)
    for ref, c, lab in (("edge", BLUE, "板の端を基準"), ("chain", ORANGE, "前の曲げを基準")):
        v = [r["half_w9973"] for r in rob if r["kind"] == "n" and r["ref"] == ref]
        ax.plot(ns, v, "o-", color=c, label=f"{lab}（0.135%点〜99.865%点の幅の半分）")
        ax.plot(ns, [3 * POS_SD * (np.sqrt(n) if ref == "chain" else 1) for n in ns], ":", color=c, lw=1.2)
    rs = [r for r in rob if r["kind"] == "restart"][0]
    ax.scatter([8], [rs["half_w9973"]], marker="s", color=GREEN, zorder=3, label="4か所目で端から測り直す（8か所）")
    ax.plot([], [], ":", color=GRAY, label="式の値（標準偏差の3倍）")
    ax.set_xlabel("曲げの数（P02 の前の辺から使う）")
    ax.set_ylabel("最後の辺の振れ（mm）")
    ax.set_ylim(0, 0.7)
    ax.set_title("前の曲げを基準にすると、振れは曲げの数の平方根で広がる")
    ax.legend(loc="upper left", fontsize=8.5, frameon=False)
    save(fig, "a2479_by_bends.png", SRC)
    print("done", round(time.time() - t0, 1))


if __name__ == "__main__":
    main()
