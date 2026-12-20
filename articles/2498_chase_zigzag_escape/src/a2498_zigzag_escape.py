"""2498 ジグザグに逃げる相手を相手の方を向いて追うと、まっすぐ逃げる相手より追いつく時間は何%延びるのか？（追いかける敵）

企画142の共通の場（場の種2493）の1,000通りのうち、ジグザグの334本と、同じ道（始めの位置・もとの向き）を
まっすぐにしたもの（kind を0 にする）を、相手の方を向く決まり・曲がり放題・速さの比1.5 で比べる。
確かめ：前へ進む速さをそろえる（まっすぐの道の印の速さを cos a にする）、曲がれる速さ15度/秒、基本の置き方（L＝2秒・a＝45度）。
この場面は新しい乱数を使わない（場面の種2498 は使わない）。
"""
import json
import time
import numpy as np
import matplotlib.pyplot as plt
from common import (make_field, one_path, subset, chase, field_check, q_inv, FIELD_EXPECTED, RES, DATA, save,
                    BLUE, ORANGE, GRAY, GREEN, INK, LIGHT)

NO = 2498
SRC = f"出典：作成者が置いた架空のデータ（記事{NO}）。架空の平らな面、共通の場（乱数 seed 2493）のジグザグの334本"


def pct(a, b):
    return float((np.mean(a) / np.mean(b) - 1) * 100)


def compare(tz, ts):
    ok = ~np.isnan(tz) & ~np.isnan(ts)
    r = tz[ok] / ts[ok]
    return {"n_both": int(ok.sum()), "not_caught_zig": int(np.isnan(tz).sum()), "not_caught_straight": int(np.isnan(ts).sum()),
            "mean_zig": float(np.mean(tz[ok])), "mean_straight": float(np.mean(ts[ok])), "pct": pct(tz[ok], ts[ok]),
            "mean_of_ratio_pct": float((np.mean(r) - 1) * 100), "median_ratio": float(q_inv(r, 0.5)),
            "share_zig_shorter_pct": float(100 * np.mean(r < 1)), "share_zig_longer_pct": float(100 * np.mean(r > 1))}


def wcsv(path, rows):
    with open(path, "w", encoding="utf-8") as f:
        ks = list(rows[0].keys()); f.write(",".join(ks) + "\n")
        for x in rows:
            f.write(",".join(f"{x[k]:.6f}" if isinstance(x[k], float) else str(x[k]) for k in ks) + "\n")


def main():
    t0 = time.time()
    got = field_check()
    out = {"field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}}
    P = make_field()
    idx = np.nonzero(P["kind"] == 2)[0]
    Z = subset(P, P["kind"] == 2)
    Zs = dict(Z, kind=np.zeros_like(Z["kind"]))          # 同じ始めの位置・もとの向きでまっすぐ
    Zc = dict(Zs, s=np.cos(Z["a"]))                      # 前へ進む速さをそろえたまっすぐ（速さ cos a）

    tz = chase(Z)["T"]; ts = chase(Zs)["T"]; tc = chase(Zc)["T"]
    main_c = compare(tz, ts); same_fwd = compare(tz, tc)
    main_c["mean_cos_a"] = float(np.mean(np.cos(Z["a"])))
    main_c["mean_a_deg"] = float(np.mean(np.rad2deg(Z["a"])))
    out["main"] = {"n_zigzag": int(len(idx)), "zig_vs_straight": main_c, "zig_vs_straight_same_forward": same_fwd,
                   "straight_same_forward_mean": float(np.mean(tc))}
    print("main", round(time.time() - t0, 1))

    # ---- 確かめ：振れの角度 a ごと（20〜33・33〜47・47〜60度） ----
    adeg = np.rad2deg(Z["a"])
    by_a = []
    for lo, hi in [(20, 100 / 3), (100 / 3, 140 / 3), (140 / 3, 60)]:
        m = (adeg >= lo) & (adeg < hi)
        by_a.append({"a_from": float(lo), "a_to": float(hi), "n": int(m.sum()), "pct_vs_straight": pct(tz[m], ts[m]),
                     "pct_vs_same_forward": pct(tz[m], tc[m]), "mean_cos_a": float(np.mean(np.cos(Z["a"][m])))})
    out["by_a"] = by_a

    # ---- 確かめ：曲がれる速さ15度/秒 ----
    tz15 = chase(Z, turn=15)["T"]; ts15 = chase(Zs, turn=15)["T"]; tc15 = chase(Zc, turn=15)["T"]
    out["turn15"] = {"zig_vs_straight": compare(tz15, ts15), "zig_vs_straight_same_forward": compare(tz15, tc15)}
    print("turn15", round(time.time() - t0, 1))

    # ---- 確かめ：基本の置き方（横に10、+y の向き。ジグザグは L＝2秒・a＝45度） ----
    bz = chase(one_path(kind=2, L=2.0, a_deg=45.0))["T"][0]
    bs = chase(one_path())["T"][0]
    bc_path = one_path(); bc_path["s"] = np.array([np.cos(np.deg2rad(45.0))])
    bc = chase(bc_path)["T"][0]
    out["basic"] = {"zig": float(bz), "straight": float(bs), "pct": float((bz / bs - 1) * 100),
                    "straight_same_forward": float(bc), "pct_vs_same_forward": float((bz / bc - 1) * 100)}

    # ---- 書き出し ----
    with open(RES / f"a{NO}_main.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    rob = [{"variant": "曲がり放題（主な比べ）", "mean_zig": main_c["mean_zig"], "mean_straight": main_c["mean_straight"],
            "pct": main_c["pct"], "mean_straight_same_forward": same_fwd["mean_straight"], "pct_vs_same_forward": same_fwd["pct"]},
           {"variant": "曲がれる速さ15度/秒", "mean_zig": out["turn15"]["zig_vs_straight"]["mean_zig"],
            "mean_straight": out["turn15"]["zig_vs_straight"]["mean_straight"], "pct": out["turn15"]["zig_vs_straight"]["pct"],
            "mean_straight_same_forward": out["turn15"]["zig_vs_straight_same_forward"]["mean_straight"],
            "pct_vs_same_forward": out["turn15"]["zig_vs_straight_same_forward"]["pct"]},
           {"variant": "基本の置き方（L＝2秒・a＝45度）", "mean_zig": float(bz), "mean_straight": float(bs), "pct": out["basic"]["pct"],
            "mean_straight_same_forward": float(bc), "pct_vs_same_forward": out["basic"]["pct_vs_same_forward"]}]
    wcsv(RES / "robust.csv", rob)
    wcsv(RES / "by_angle.csv", by_a)
    with open(DATA / "paths_zigzag.csv", "w", encoding="utf-8") as f:
        f.write("path,D,a_deg,L_sec,T_zig,T_straight,T_straight_same_forward\n")
        for j, i in enumerate(idx):
            f.write(f"{i + 1},{P['D'][i]:.6f},{adeg[j]:.6f},{Z['L'][j]:.6f},{tz[j]:.2f},{ts[j]:.2f},{tc[j]:.2f}\n")

    # ---- 図1：平均の比べ ----
    fig, ax = plt.subplots(figsize=(8, 4.3))
    v = [main_c["mean_zig"], main_c["mean_straight"], same_fwd["mean_straight"]]
    lab = ["ジグザグ\n（334本）", "同じ道をまっすぐ\n（速さ1）", "同じ道をまっすぐ\n（前へ進む速さ cos a）"]
    ax.bar([0, 1, 2], v, color=[ORANGE, BLUE, LIGHT], width=0.55)
    for i, vv in enumerate(v):
        ax.text(i, vv + 0.6, f"{vv:.3f}秒", ha="center", fontsize=9.5)
    ax.set_xticks([0, 1, 2]); ax.set_xticklabels(lab, fontsize=9.5)
    ax.set_ylabel("追いついた時刻の平均（秒）"); ax.set_ylim(0, max(v) * 1.18)
    ax.set_title("ジグザグの方が追いつく時間は短い。前へ進む速さをそろえるとほぼ同じ")
    save(fig, f"a{NO}_means.png", SRC + "。速さの比1.5・相手の方を向く・曲がり放題")

    # ---- 図2：道ごとの比べ ----
    fig, ax = plt.subplots(figsize=(6.4, 5.6))
    ax.scatter(ts, tz, s=10, color=ORANGE, alpha=0.7, label="ジグザグ と まっすぐ（速さ1）")
    ax.scatter(tc, tz, s=10, color=BLUE, alpha=0.5, label="ジグザグ と まっすぐ（速さ cos a）")
    mx = float(np.nanmax([ts.max(), tz.max(), tc.max()])) * 1.05
    ax.plot([0, mx], [0, mx], color=INK, lw=0.8, ls="--", label="同じ時刻の線")
    ax.set_xlim(0, mx); ax.set_ylim(0, mx)
    ax.set_xlabel("まっすぐの道で追いついた時刻（秒）"); ax.set_ylabel("ジグザグの道で追いついた時刻（秒）")
    ax.legend(frameon=False, fontsize=8.5, loc="upper left")
    ax.set_title("道ごとの追いついた時刻（334本）", fontsize=12)
    save(fig, f"a{NO}_per_path.png", SRC)

    # ---- 図3：振れの角度ごとの比 ----
    fig, ax = plt.subplots(figsize=(8, 4.3))
    ax.scatter(adeg, (tz / ts - 1) * 100, s=10, color=ORANGE, alpha=0.7, label="まっすぐ（速さ1）と比べる")
    ax.scatter(adeg, (tz / tc - 1) * 100, s=10, color=BLUE, alpha=0.6, label="まっすぐ（速さ cos a）と比べる")
    aa = np.linspace(20, 60, 100)
    ax.plot(aa, (np.cos(np.deg2rad(aa)) - 1) * 100, color=INK, lw=1, ls="--", label="cos a − 1（前へ進む速さの落ち）")
    ax.axhline(0, color=GRAY, lw=0.8)
    ax.set_xlabel("ジグザグの振れの角度 a（度）"); ax.set_ylabel("ジグザグ÷まっすぐ−1（%）")
    ax.legend(frameon=False, fontsize=8.5, loc="lower left")
    ax.set_title("振れが大きいほどジグザグの方が早く追いつく（道ごと）")
    save(fig, f"a{NO}_by_angle.png", SRC)
    print("done", round(time.time() - t0, 1))


if __name__ == "__main__":
    main()
