"""2494 速さの比を1.5から1.1に下げると、追いつくまでの時間は何倍に延びるのか？（追いかける敵）

企画142の共通の場（場の種2493）。基本の置き方（敵は原点、印は (10, 0) から +y の向きへまっすぐ、速さ1）で、
相手の方を向く決まり・曲がり放題の敵の速さを1.5 と1.1（打ち切り400秒）にして、追いつく時刻の比を数える。
確かめ：速さの比1.05〜2 の並び、真後ろから追う形（one_path(psi=0)）、追いついたとする距離0.01、
共通の場の1,000通り（速さ1.1 は打ち切り600秒）。場面の乱数は使わない（共通の場の逃げ道をそのまま使う）。
"""
import json
import time
import numpy as np
import matplotlib.pyplot as plt
from common import (make_field, one_path, chase, field_check, FIELD_EXPECTED, t_pure_cross, t_tail, q_inv,
                    RES, DATA, save, BLUE, ORANGE, GRAY, INK, LIGHT, GREEN, KINDS)

SRC = "出典：作成者が置いた架空のデータ（記事2494）。企画142の共通の場（乱数 seed 2493）"
D0 = 10.0
V_HI, V_LO = 1.5, 1.1


def T1(P, v, catch_r=1.0, t_max=400.0):
    return float(chase(P, v=v, catch_r=catch_r, t_max=t_max)["T"][0])


def main():
    t0 = time.time()
    got = field_check()
    out = {"field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}}
    print("field_check", got == FIELD_EXPECTED, round(time.time() - t0, 1))

    B = one_path(); TL = one_path(psi=0.0)
    # ---- 主な比べ：基本の置き方 ----
    th, tl = T1(B, V_HI), T1(B, V_LO)
    fh, fl = float(t_pure_cross(D0, V_HI)), float(t_pure_cross(D0, V_LO))
    out["main"] = {"T_v15": th, "T_v11": tl, "ratio": tl / th, "diff_sec": tl - th,
                   "formula_T_v15": fh, "formula_T_v11": fl, "formula_ratio": fl / fh,
                   "speed_ratio_itself": V_HI / V_LO, "closing_speed_ratio": (V_HI - 1) / (V_LO - 1)}
    # ---- 確かめ：追いついたとする距離0.01、真後ろから追う形 ----
    r01 = {"T_v15": T1(B, V_HI, 0.01), "T_v11": T1(B, V_LO, 0.01)}
    r01["ratio"] = r01["T_v11"] / r01["T_v15"]
    tail = {"T_v15": T1(TL, V_HI), "T_v11": T1(TL, V_LO),
            "formula_T_v15": float(t_tail(D0, V_HI, 1.0)), "formula_T_v11": float(t_tail(D0, V_LO, 1.0))}
    tail["ratio"] = tail["T_v11"] / tail["T_v15"]; tail["formula_ratio"] = tail["formula_T_v11"] / tail["formula_T_v15"]
    out["check_catch_r001"] = r01
    out["check_tail"] = tail
    # ---- 確かめ：速さの比の並び（基本の置き方） ----
    sweep = []
    for v in [1.05, 1.1, 1.15, 1.2, 1.3, 1.4, 1.5, 1.6, 1.8, 2.0]:
        tv = T1(B, v, t_max=600.0); tv01 = T1(B, v, 0.01, t_max=600.0)
        sweep.append({"v": v, "T": tv, "T_r001": tv01, "formula_T": float(t_pure_cross(D0, v)),
                      "ratio_to_v15": tv / th, "formula_ratio_to_v15": float(t_pure_cross(D0, v)) / fh,
                      "T_tail": T1(TL, v, t_max=600.0), "formula_T_tail": float(t_tail(D0, v, 1.0))})
    out["sweep"] = sweep
    print("basic", round(time.time() - t0, 1))

    # ---- 確かめ：共通の場の1,000通り ----
    P = make_field()
    Th = chase(P, v=V_HI)["T"]
    Tl = chase(P, v=V_LO, t_max=600.0)["T"]
    rr = Tl / Th
    fld = {"n": int(len(Th)), "not_caught_v15": int(np.isnan(Th).sum()), "not_caught_v11": int(np.isnan(Tl).sum()),
           "mean_v15": float(np.mean(Th)), "mean_v11": float(np.mean(Tl)), "ratio_of_means": float(np.mean(Tl) / np.mean(Th)),
           "ratio_mean": float(np.mean(rr)), "ratio_q10": float(q_inv(rr, 0.1)), "ratio_q50": float(q_inv(rr, 0.5)),
           "ratio_q90": float(q_inv(rr, 0.9)), "ratio_min": float(np.min(rr)), "ratio_max": float(np.max(rr)),
           "max_T_v11": float(np.max(Tl)), "by_kind": []}
    for k in range(3):
        m = P["kind"] == k
        fld["by_kind"].append({"kind": KINDS[k], "n": int(m.sum()), "mean_v15": float(np.mean(Th[m])),
                               "mean_v11": float(np.mean(Tl[m])), "ratio_of_means": float(np.mean(Tl[m]) / np.mean(Th[m])),
                               "ratio_q50": float(q_inv(rr[m], 0.5))})
    out["field"] = fld
    print("field", round(time.time() - t0, 1))

    # ---- 書き出し ----
    with open(RES / "a2494_main.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)

    def wcsv(path, rows):
        with open(path, "w", encoding="utf-8") as f:
            ks = list(rows[0].keys()); f.write(",".join(ks) + "\n")
            for x in rows:
                f.write(",".join(f"{x[k]:.6f}" if isinstance(x[k], float) else str(x[k]) for k in ks) + "\n")
    wcsv(RES / "speed_sweep.csv", sweep)
    wcsv(RES / "field_by_kind.csv", fld["by_kind"])
    with open(DATA / "field_paths_T.csv", "w", encoding="utf-8") as f:
        f.write("path,kind,D,T_v15,T_v11\n")
        for i in range(len(Th)):
            f.write(f"{i + 1},{int(P['kind'][i])},{P['D'][i]:.6f},{Th[i]:.2f},{Tl[i]:.2f}\n")

    # ---- 図1：速さの比と追いつく時刻（基本の置き方） ----
    vs = np.array([s["v"] for s in sweep])
    fig, ax = plt.subplots(figsize=(7.8, 4.4))
    vv = np.linspace(1.04, 2.02, 200)
    ax.plot(vv, t_pure_cross(D0, vv), color=GRAY, lw=1.5, label="式（点で追いつく）：D·n/(n²−1)")
    ax.plot(vs, [s["T"] for s in sweep], "o-", color=BLUE, ms=5, lw=1.5, label="シミュレーション（距離1で追いつく）")
    for v, c in [(V_LO, ORANGE), (V_HI, ORANGE)]:
        s = [x for x in sweep if x["v"] == v][0]
        ax.plot([v], [s["T"]], "o", color=c, ms=8)
        ax.annotate(f"速さの比{v:g}：{s['T']:.2f}秒", (v, s["T"]), xytext=(12, 8), textcoords="offset points", fontsize=9.5)
    ax.set_yscale("log"); ax.set_xlabel("速さの比（敵の速さ÷印の速さ）"); ax.set_ylabel("追いついた時刻（秒、対数の目盛り）")
    ax.legend(frameon=False, fontsize=9); ax.set_title("速さの比が1に近づくと、追いつく時刻は急に延びる")
    save(fig, "a2494_time_vs_speed.png", SRC + "。基本の置き方（横に10、まっすぐ横切る）、相手の方を向く決まり")

    # ---- 図2：何倍に延びるか（置き方ごと） ----
    items = [("速さそのものの比\n1.5÷1.1", V_HI / V_LO, GRAY),
             ("基本の置き方\n（距離1）", tl / th, BLUE),
             ("基本の置き方\n（式、点で追いつく）", fl / fh, LIGHT),
             ("真後ろから追う\n（距離1）", tail["ratio"], ORANGE),
             ("1,000通り\n平均どうし", fld["ratio_of_means"], GREEN),
             ("1,000通り\n道ごとの比の中央値", fld["ratio_q50"], GREEN)]
    fig, ax = plt.subplots(figsize=(9.2, 4.4))
    x = np.arange(len(items))
    ax.bar(x, [v for _, v, _ in items], color=[c for _, _, c in items], width=0.6)
    for xi, (_, v, _) in zip(x, items):
        ax.text(xi, v + 0.08, f"{v:.3f}倍", ha="center", fontsize=9.5)
    ax.set_xticks(x); ax.set_xticklabels([n for n, _, _ in items], fontsize=8.8)
    ax.set_ylabel("速さの比1.1 の時刻÷1.5 の時刻"); ax.set_ylim(0, max(v for _, v, _ in items) * 1.15)
    ax.set_title("速さの比を1.5から1.1に下げたとき、追いつく時刻は何倍か")
    save(fig, "a2494_ratio_by_setting.png", SRC + "。相手の方を向く決まり・曲がり放題")

    # ---- 図3：1,000通りの道ごとの比 ----
    fig, ax = plt.subplots(figsize=(7.8, 4.3))
    bins = np.arange(1.0, rr.max() + 0.1, 0.1)
    for k, c in zip(range(3), [BLUE, ORANGE, GREEN]):
        ax.hist(rr[P["kind"] == k], bins=bins, color=c, histtype="step", lw=1.6, label=f"{KINDS[k]}（{int((P['kind'] == k).sum())}本）")
    ax.axvline(fld["ratio_q50"], color=INK, ls="--", lw=1.2, label=f"中央値 {fld['ratio_q50']:.3f}倍")
    ax.axvline(tl / th, color=GRAY, ls=":", lw=1.5, label=f"基本の置き方 {tl / th:.3f}倍")
    ax.set_xlabel("道ごとの比（速さの比1.1 の時刻÷1.5 の時刻）"); ax.set_ylabel("道の数（1,000通りのうち）")
    ax.legend(frameon=False, fontsize=9); ax.set_title("1,000通りでは、道によって延び方が大きく違う")
    save(fig, "a2494_field_ratio.png", SRC + "。速さの比1.1 は打ち切り600秒（追いつかない道はなかった）")
    print("done", round(time.time() - t0, 1))


if __name__ == "__main__":
    main()
