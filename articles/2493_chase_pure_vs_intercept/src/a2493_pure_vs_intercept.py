"""2493 横に10離れた所から、まっすぐ逃げる相手を速さ1.5でいつも相手の方を向いて追うと、
追いつくまでの時間は先回りしてまっすぐ向かうより何%長いのか？（追いかける敵）

企画142の共通の場（場の種2493）。基本の置き方（敵は原点、印は (10, 0) から +y の向きへまっすぐ、速さ1）で、
相手の方を向く決まり（rule="pure"）と先回り（rule="intercept"）の追いつく時刻を比べる。曲がり放題。
確かめ：追いついたとする距離を1・0.5・0.1・0.01 にする、速さの比1.2・2、共通の場の1,000通りでの比べ。
場面の乱数は使わない（場面の種2493 は場の種と同じ番号で、共通の場の逃げ道をそのまま使う）。
"""
import json
import time
import numpy as np
import matplotlib.pyplot as plt
from common import (make_field, one_path, chase, prey, field_check, FIELD_EXPECTED, t_pure_cross, t_intercept_cross,
                    q_inv, RES, DATA, save, BLUE, ORANGE, GRAY, INK, LIGHT, GREEN, KINDS)

SRC = "出典：作成者が置いた架空のデータ（記事2493）。企画142の共通の場（乱数 seed 2493）"
D0 = 10.0


def trace(P, v=1.5, rule="pure", catch_r=1.0, dt=0.01, t_max=200.0):
    """1本の道で、chase() と同じ順に進めて敵と印の位置をためる（曲がり放題・毎刻み・敵1体。図のため）"""
    cx, cy = 0.0, 0.0
    ex, ey, qx, qy = [cx], [cy], [float(P["x0"][0])], [float(P["y0"][0])]
    steps = int(round(t_max / dt))
    for i in range(steps):
        t = i * dt
        px, py, pvx, pvy = [float(a[0]) for a in prey(P, t)]
        if rule == "pure":
            ax, ay = px, py
        else:  # intercept
            rx, ry = px - cx, py - cy
            A = v * v - (pvx * pvx + pvy * pvy); B = -2 * (rx * pvx + ry * pvy); C = -(rx * rx + ry * ry)
            disc = B * B - 4 * A * C
            tau = (-B + np.sqrt(max(disc, 0.0))) / (2 * A) if disc >= 0 else 0.0
            tau = tau if tau > 0 else 0.0
            ax, ay = px + pvx * tau, py + pvy * tau
        hd = np.arctan2(ay - cy, ax - cx)
        cx += v * dt * np.cos(hd); cy += v * dt * np.sin(hd)
        nx, ny = [float(a[0]) for a in prey(P, t + dt)[:2]]
        ex.append(cx); ey.append(cy); qx.append(nx); qy.append(ny)
        if np.hypot(nx - cx, ny - cy) <= catch_r:
            return np.array(ex), np.array(ey), np.array(qx), np.array(qy), (i + 1) * dt
    return np.array(ex), np.array(ey), np.array(qx), np.array(qy), np.nan


def basic_pair(v=1.5, catch_r=1.0, D=D0):
    B = one_path(D=D)
    tp = float(chase(B, v=v, catch_r=catch_r)["T"][0])
    ti = float(chase(B, v=v, rule="intercept", catch_r=catch_r)["T"][0])
    fp, fi = float(t_pure_cross(D, v)), float(t_intercept_cross(D, v))
    return {"v": v, "catch_r": catch_r, "D": D, "T_pure": tp, "T_intercept": ti, "pct_longer": 100 * (tp / ti - 1),
            "diff_sec": tp - ti, "path_pure": v * tp, "path_intercept": v * ti,
            "formula_pure": fp, "formula_intercept": fi, "formula_pct_longer": 100 * (fp / fi - 1),
            "formula_minus_T_pure": fp - tp, "formula_minus_T_intercept": fi - ti,
            "intercept_closing_speed": D / fi, "intercept_sec_for_catch_r": catch_r * fi / D,
            "tail_sec_for_catch_r": catch_r / (v - 1)}


def main():
    t0 = time.time()
    got = field_check()
    out = {"field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}}
    print("field_check", got == FIELD_EXPECTED, round(time.time() - t0, 1))

    # ---- 主な比べ：基本の置き方、速さ1.5、追いついたとする距離1 ----
    main_r = basic_pair()
    # 先回りでは、敵の向きは始めに決まったまま変わらないことを確かめる（回した向きの最大）
    B = one_path()
    main_r["turn_max_intercept"] = float(chase(B, rule="intercept")["turn_max"][0])
    main_r["turn_max_pure"] = float(chase(B)["turn_max"][0])
    out["main"] = main_r

    # ---- 確かめ1：追いついたとする距離 ----
    by_r = [basic_pair(catch_r=r) for r in [1.0, 0.5, 0.1, 0.01]]
    out["by_catch_r"] = by_r
    # ---- 確かめ2：速さの比 ----
    by_v = [basic_pair(v=v) for v in [1.2, 1.5, 2.0]]
    by_v += [basic_pair(v=v, catch_r=0.01) for v in [1.2, 2.0]]
    out["by_speed"] = by_v
    print("basic", round(time.time() - t0, 1))

    # ---- 確かめ3：共通の場の1,000通り ----
    P = make_field()
    Tp = chase(P)["T"]; Ti = chase(P, rule="intercept")["T"]
    ratio = Tp / Ti
    fld = {"n": int(len(Tp)), "not_caught_pure": int(np.isnan(Tp).sum()), "not_caught_intercept": int(np.isnan(Ti).sum()),
           "mean_pure": float(np.mean(Tp)), "mean_intercept": float(np.mean(Ti)),
           "pct_longer_of_means": 100 * float(np.mean(Tp) / np.mean(Ti) - 1),
           "pct_longer_mean_of_ratio": 100 * float(np.mean(ratio - 1)),
           "ratio_q10": float(q_inv(ratio, 0.1)), "ratio_q50": float(q_inv(ratio, 0.5)), "ratio_q90": float(q_inv(ratio, 0.9)),
           "ratio_max": float(np.max(ratio)), "share_pure_longer": float(np.mean(Tp > Ti)),
           "share_equal": float(np.mean(Tp == Ti)), "share_pure_shorter": float(np.mean(Tp < Ti)),
           "by_kind": []}
    for k in range(3):
        m = P["kind"] == k
        fld["by_kind"].append({"kind": KINDS[k], "n": int(m.sum()), "mean_pure": float(np.mean(Tp[m])),
                               "mean_intercept": float(np.mean(Ti[m])),
                               "pct_longer_of_means": 100 * float(np.mean(Tp[m]) / np.mean(Ti[m]) - 1),
                               "pct_longer_mean_of_ratio": 100 * float(np.mean(ratio[m] - 1)),
                               "share_pure_shorter": float(np.mean(Tp[m] < Ti[m])),
                               "ratio_min": float(np.min(ratio[m])), "ratio_max": float(np.max(ratio[m]))})
    out["field"] = fld
    print("field", round(time.time() - t0, 1))

    # ---- 書き出し ----
    with open(RES / "a2493_main.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)

    def wcsv(path, rows):
        with open(path, "w", encoding="utf-8") as f:
            ks = list(rows[0].keys()); f.write(",".join(ks) + "\n")
            for x in rows:
                f.write(",".join(f"{x[k]:.6f}" if isinstance(x[k], float) else str(x[k]) for k in ks) + "\n")
    wcsv(RES / "basic_variants.csv", [dict(variant="追いついたとする距離", **r) for r in by_r] +
         [dict(variant="速さの比", **r) for r in by_v])
    wcsv(RES / "field_by_kind.csv", fld["by_kind"])
    with open(DATA / "field_paths_T.csv", "w", encoding="utf-8") as f:
        f.write("path,kind,D,T_pure,T_intercept\n")
        for i in range(len(Tp)):
            f.write(f"{i + 1},{int(P['kind'][i])},{P['D'][i]:.6f},{Tp[i]:.2f},{Ti[i]:.2f}\n")

    # ---- 図1：基本の置き方の道すじ ----
    ex1, ey1, qx1, qy1, T1 = trace(B, rule="pure")
    ex2, ey2, qx2, qy2, T2 = trace(B, rule="intercept")
    assert abs(T1 - main_r["T_pure"]) < 1e-9 and abs(T2 - main_r["T_intercept"]) < 1e-9
    with open(DATA / "basic_tracks.csv", "w", encoding="utf-8") as f:
        f.write("rule,t,enemy_x,enemy_y,prey_x,prey_y\n")
        for name, ex, ey, qx, qy in [("pure", ex1, ey1, qx1, qy1), ("intercept", ex2, ey2, qx2, qy2)]:
            for j in range(0, len(ex), 10):
                f.write(f"{name},{j * 0.01:.2f},{ex[j]:.6f},{ey[j]:.6f},{qx[j]:.6f},{qy[j]:.6f}\n")
    fig, ax = plt.subplots(figsize=(6.4, 6.4))
    ax.plot(qx1, qy1, color=GRAY, lw=2.5, label="印の道（まっすぐ、速さ1）")
    ax.plot(ex1, ey1, color=BLUE, lw=2, label=f"相手の方を向く決まり：{T1:.2f}秒")
    ax.plot(ex2, ey2, color=ORANGE, lw=2, ls="--", label=f"先回り：{T2:.2f}秒")
    ax.plot([ex1[-1]], [ey1[-1]], "o", color=BLUE, ms=6); ax.plot([qx1[-1]], [qy1[-1]], "o", color=GRAY, ms=6)
    ax.plot([ex2[-1]], [ey2[-1]], "o", color=ORANGE, ms=6); ax.plot([qx2[-1]], [qy2[-1]], "o", color=GRAY, ms=6)
    ax.plot([0], [0], "s", color=INK, ms=6); ax.text(0.3, -0.7, "敵の出発（原点）", fontsize=9)
    ax.text(10.3, -0.7, "印の出発 (10, 0)", fontsize=9)
    ax.set_aspect("equal"); ax.set_xlim(-1, 13); ax.set_ylim(-1.5, 12.5)
    ax.set_xlabel("x"); ax.set_ylabel("y"); ax.legend(frameon=False, fontsize=9, loc="upper left")
    ax.set_title("基本の置き方（速さの比1.5、距離1で追いつく）")
    save(fig, "a2493_tracks.png", SRC + "。点は追いついた時刻の位置")

    # ---- 図2：追いついたとする距離と「何%長いか」 ----
    fig, ax = plt.subplots(figsize=(7.6, 4.3))
    x = np.arange(len(by_r))
    vals = [r["pct_longer"] for r in by_r]
    ax.bar(x, vals, color=[BLUE] + [LIGHT] * (len(by_r) - 1), width=0.55, label="シミュレーション（刻み0.01秒）")
    ax.axhline(main_r["formula_pct_longer"], color=INK, ls="--", lw=1.2,
               label=f"式（点で追いつく）：{main_r['formula_pct_longer']:.2f}%")
    for j, (xi, r) in enumerate(zip(x, by_r)):
        ax.text(xi, r["pct_longer"] / 2, f"{r['pct_longer']:.2f}%\n\n{r['T_pure']:.2f}秒\n÷{r['T_intercept']:.2f}秒",
                ha="center", va="center", fontsize=9, color="white" if j == 0 else INK)
    ax.set_xticks(x); ax.set_xticklabels([f"{r['catch_r']:g}" for r in by_r])
    ax.set_xlabel("追いついたとする距離"); ax.set_ylabel("相手の方を向く決まりが何%長いか")
    ax.set_ylim(0, 45); ax.legend(frameon=False, fontsize=9, loc="upper right")
    ax.set_title("距離1で追いつくと、式の34.16%より小さく出る")
    save(fig, "a2493_catch_r.png", SRC + "。基本の置き方、速さの比1.5")

    # ---- 図3：1,000通りの道ごとの比 ----
    fig, ax = plt.subplots(figsize=(7.6, 4.3))
    bins = np.arange(np.floor(ratio.min() * 50) / 50 - 0.005, ratio.max() + 0.02, 0.01)
    for k, c in zip(range(3), [BLUE, ORANGE, GREEN]):
        ax.hist(ratio[P["kind"] == k], bins=bins, color=c, histtype="step", lw=1.6, label=f"{KINDS[k]}（{int((P['kind'] == k).sum())}本）")
    ax.axvline(main_r["T_pure"] / main_r["T_intercept"], color=INK, ls="--", lw=1.2, label=f"基本の置き方（{main_r['T_pure'] / main_r['T_intercept']:.4f}）")
    ax.set_xlabel("道ごとの比（相手の方を向く決まりの時刻÷先回りの時刻）"); ax.set_ylabel("道の数（1,000通りのうち）")
    ax.axvline(1.0, color=GRAY, lw=1)
    ax.legend(frameon=False, fontsize=9)
    ax.set_title(f"1,000通りでは、相手の方を向く決まりの方が短い道も{100 * np.mean(Tp < Ti):.1f}%ある")
    save(fig, "a2493_field_ratio.png", SRC + "。先回りは、印が今の向きのまままっすぐ進むとして出会う点を狙う")
    print("done", round(time.time() - t0, 1))


if __name__ == "__main__":
    main()
