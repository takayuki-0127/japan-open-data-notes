"""2495 速さの比が1.05のとき、追いつくまでに追う側が走る道は、始めの距離の何倍なのか？（追いかける敵）

企画142の共通の場（場の種2493）。基本の置き方（敵は原点、印は (10, 0) から +y の向きへまっすぐ、速さ1）で、
相手の方を向く決まり・曲がり放題の敵の速さを1.05（打ち切り400秒）にし、走る道＝1.05×追いついた時刻を
始めの距離10 で割る。確かめ：追いついたとする距離0.5・0.1・0.01、速さの比1.1・1.2・1.5・2、始めの距離5・20・50。
場面の乱数は使わない（基本の置き方は乱数を使わない）。
"""
import json
import time
import numpy as np
import matplotlib.pyplot as plt
from common import (one_path, chase, prey, field_check, FIELD_EXPECTED, t_pure_cross, round_half_up,
                    RES, DATA, save, BLUE, ORANGE, GRAY, INK, LIGHT, GREEN)

SRC = "出典：作成者が置いた架空のデータ（記事2495）。企画142の共通の場（乱数 seed 2493）"
V = 1.05


def formula_ratio(n):
    """点で追いつくとき、走る道÷始めの距離＝n·D·n/(n²−1)÷D＝n²/(n²−1)"""
    return n * n / (n * n - 1)


def run(v=V, D=10.0, catch_r=1.0, t_max=400.0):
    T = float(chase(one_path(D=D), v=v, catch_r=catch_r, t_max=t_max)["T"][0])
    return {"v": v, "D": D, "catch_r": catch_r, "T": T, "path": v * T, "path_over_D": v * T / D,
            "prey_path_over_D": T / D, "formula_T": float(t_pure_cross(D, v)), "formula_path_over_D": formula_ratio(v),
            "formula_T_minus_T": float(t_pure_cross(D, v)) - T, "tail_sec_for_catch_r": catch_r / (v - 1)}


def trace(P, v, dt=0.01, catch_r=1.0, t_max=400.0):
    """1本の道で chase() と同じ順に進め、敵と印の位置をためる（相手の方を向く・曲がり放題・敵1体。図のため）"""
    cx, cy = 0.0, 0.0
    ex, ey, qx, qy = [cx], [cy], [float(P["x0"][0])], [float(P["y0"][0])]
    for i in range(int(round(t_max / dt))):
        t = i * dt
        px, py = [float(a[0]) for a in prey(P, t)[:2]]
        hd = np.arctan2(py - cy, px - cx)
        cx += v * dt * np.cos(hd); cy += v * dt * np.sin(hd)
        nx, ny = [float(a[0]) for a in prey(P, t + dt)[:2]]
        ex.append(cx); ey.append(cy); qx.append(nx); qy.append(ny)
        if np.hypot(nx - cx, ny - cy) <= catch_r:
            return np.array(ex), np.array(ey), np.array(qx), np.array(qy), (i + 1) * dt
    return np.array(ex), np.array(ey), np.array(qx), np.array(qy), np.nan


def main():
    t0 = time.time()
    got = field_check()
    out = {"field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}}
    print("field_check", got == FIELD_EXPECTED, round(time.time() - t0, 1))

    # ---- 主な値：速さの比1.05、始めの距離10、距離1で追いつく ----
    m = run()
    out["main"] = m
    # ---- 確かめ：追いついたとする距離 ----
    by_r = [m] + [run(catch_r=r) for r in [0.5, 0.1, 0.01]]
    out["by_catch_r"] = by_r
    # ---- 確かめ：速さの比 ----
    by_v = []
    for v in [1.05, 1.1, 1.2, 1.5, 2.0]:
        a = m if v == V else run(v=v)
        b = run(v=v, catch_r=0.01)
        by_v.append({"v": v, "T": a["T"], "path_over_D": a["path_over_D"], "T_r001": b["T"],
                     "path_over_D_r001": b["path_over_D"], "formula_path_over_D": formula_ratio(v)})
    out["by_speed"] = by_v
    print("speed", round(time.time() - t0, 1))
    # ---- 確かめ：始めの距離 ----
    by_D = []
    for D in [5.0, 10.0, 20.0, 50.0]:
        a = m if D == 10.0 else run(D=D, t_max=800.0)
        b = run(D=D, catch_r=0.01, t_max=800.0)
        by_D.append({"D": D, "T": a["T"], "path": a["path"], "path_over_D": a["path_over_D"], "T_r001": b["T"],
                     "path_over_D_r001": b["path_over_D"], "formula_T": a["formula_T"],
                     "formula_path_over_D": formula_ratio(V)})
    out["by_start_distance"] = by_D
    print("D", round(time.time() - t0, 1))

    # ---- 書き出し ----
    with open(RES / "a2495_main.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)

    def wcsv(path, rows):
        with open(path, "w", encoding="utf-8") as f:
            ks = list(rows[0].keys()); f.write(",".join(ks) + "\n")
            for x in rows:
                f.write(",".join(f"{x[k]:.6f}" if isinstance(x[k], float) else str(x[k]) for k in ks) + "\n")
    wcsv(RES / "by_catch_r.csv", by_r)
    wcsv(RES / "by_speed.csv", by_v)
    wcsv(RES / "by_start_distance.csv", by_D)

    # ---- 図1：速さの比1.05 の道すじ ----
    ex, ey, qx, qy, T = trace(one_path(), V)
    assert abs(T - m["T"]) < 1e-9
    seg = np.hypot(np.diff(ex), np.diff(ey)).sum()
    with open(DATA / "track_v105.csv", "w", encoding="utf-8") as f:
        f.write("t,enemy_x,enemy_y,prey_x,prey_y,enemy_path\n")
        cum = np.concatenate([[0.0], np.cumsum(np.hypot(np.diff(ex), np.diff(ey)))])
        for j in range(0, len(ex), 50):
            f.write(f"{j * 0.01:.2f},{ex[j]:.6f},{ey[j]:.6f},{qx[j]:.6f},{qy[j]:.6f},{cum[j]:.6f}\n")
    fig, ax = plt.subplots(figsize=(9.0, 3.8))
    ax.plot(qy, qx, color=GRAY, lw=2.5, label=f"印の道（速さ1）：長さ{round_half_up(T, 2):.2f}")
    ax.plot(ey, ex, color=BLUE, lw=2, label=f"敵の道（速さ1.05）：長さ{round_half_up(seg, 3):.3f}")
    ax.plot([0, 0], [0, 10], color=INK, lw=1, ls=":")
    ax.text(-1.0, 5, "始めの距離 10", va="center", ha="right", fontsize=9)
    ax.plot([ey[-1]], [ex[-1]], "o", color=BLUE, ms=6); ax.plot([qy[-1]], [qx[-1]], "o", color=GRAY, ms=6)
    ax.annotate(f"{round_half_up(T, 2):.2f}秒で追いつく", (ey[-1], ex[-1]), xytext=(-40, -40), textcoords="offset points",
                fontsize=9, arrowprops=dict(arrowstyle="-", color=GRAY, lw=0.8))
    ax.plot([0], [0], "s", color=INK, ms=6)
    ax.set_xlim(-14, 90); ax.set_ylim(-1, 13)
    ax.set_xlabel("y（印の進む向き）"); ax.set_ylabel("x"); ax.legend(frameon=False, fontsize=9, loc="lower right")
    ax.set_title("速さの比1.05：敵は印の後ろに回り込み、ほぼ真後ろから長く追う")
    save(fig, "a2495_track.png", SRC + "。基本の置き方、相手の方を向く決まり、距離1で追いつく。縦と横の目盛りの幅は同じでない", y=-0.06)

    # ---- 図2：速さの比と、走る道÷始めの距離 ----
    fig, ax = plt.subplots(figsize=(7.8, 4.4))
    nn = np.linspace(1.04, 2.02, 200)
    ax.plot(nn, formula_ratio(nn), color=GRAY, lw=1.5, label="式（点で追いつく）：n²/(n²−1)")
    vs = [b["v"] for b in by_v]
    ax.plot(vs, [b["path_over_D_r001"] for b in by_v], "s", color=ORANGE, ms=6, label="距離0.01で追いつく")
    ax.plot(vs, [b["path_over_D"] for b in by_v], "o", color=BLUE, ms=6, label="距離1で追いつく（共通の場）")
    for b in by_v:
        ax.annotate(f"{round_half_up(b['path_over_D'], 3):.3f}倍", (b["v"], b["path_over_D"]), xytext=(8, -14), textcoords="offset points",
                    fontsize=8.5, color=BLUE)
    ax.set_xlim(1.0, 2.12); ax.set_ylim(0, 13)
    ax.set_xlabel("速さの比（敵の速さ÷印の速さ）"); ax.set_ylabel("走る道÷始めの距離")
    ax.legend(frameon=False, fontsize=9); ax.set_title("速さの比が1に近いほど、走る道は始めの距離の何倍にもなる")
    save(fig, "a2495_ratio_vs_speed.png", SRC + "。基本の置き方（始めの距離10）")

    # ---- 図3：始めの距離と、走る道÷始めの距離（速さの比1.05） ----
    fig, ax = plt.subplots(figsize=(7.6, 4.3))
    x = np.arange(len(by_D))
    w = 0.36
    ax.bar(x - w / 2, [b["path_over_D"] for b in by_D], width=w, color=BLUE, label="距離1で追いつく（共通の場）")
    ax.bar(x + w / 2, [b["path_over_D_r001"] for b in by_D], width=w, color=LIGHT, label="距離0.01で追いつく")
    ax.axhline(formula_ratio(V), color=INK, ls="--", lw=1.2, label=f"式（点で追いつく）：{round_half_up(formula_ratio(V), 3):.3f}倍")
    for xi, b in zip(x, by_D):
        ax.text(xi - w / 2, b["path_over_D"] / 2, f"{round_half_up(b['path_over_D'], 3):.3f}", ha="center", va="center", fontsize=8.5, color="white")
        ax.text(xi + w / 2, b["path_over_D_r001"] / 2, f"{round_half_up(b['path_over_D_r001'], 3):.3f}", ha="center", va="center", fontsize=8.5,
                color=INK)
    ax.set_xticks(x); ax.set_xticklabels([f"始めの距離{b['D']:g}" for b in by_D])
    ax.set_ylabel("走る道÷始めの距離"); ax.set_ylim(0, 13.5)
    ax.legend(frameon=False, fontsize=9, loc="upper left", ncol=2)
    ax.set_title("距離1で追いつくと、始めの距離が短いほど式より小さく出る（速さの比1.05）")
    save(fig, "a2495_by_start_distance.png", SRC + "。基本の置き方の始めの距離だけを変えた")
    print("done", round(time.time() - t0, 1))


if __name__ == "__main__":
    main()
