"""4019 輪の弧の両端と真ん中の3か所の読みから半径を出し、2割より大きく外れる割合を数える。

読みの位置は、縦・横とも同じ大きさのずれを持つ。輪どうしのふれ合いは使わない。
"""
import csv
import json
import numpy as np
import matplotlib.pyplot as plt
from common import (field_check, rounded, FIELD_EXPECTED, round_half_up, save, DATA, RES, BLUE, GRAY, INK, LIGHT)

ART = 4019
ARCS = (90, 60, 45)
RADIUS, WOBBLE = 5.0, 0.1
TIMES = 200000
SRC = "出典：作成者が置いた架空のデータ（記事4019）。乱数の種 4019"


def r4(v):
    return round_half_up(v, 4)


def clean(x):
    """小数を四捨五入で4桁にそろえる"""
    if isinstance(x, dict):
        return {str(k): clean(v) for k, v in x.items()}
    if isinstance(x, (list, tuple, np.ndarray)):
        return [clean(v) for v in x]
    if isinstance(x, (bool, np.bool_)):
        return bool(x)
    if isinstance(x, (float, np.floating)):
        return r4(x)
    if isinstance(x, np.integer):
        return int(x)
    return x


def write_csv(path, rows):
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()), lineterminator="\n")
        w.writeheader()
        w.writerows([clean(r) for r in rows])
    with open(path, encoding="utf-8", newline="") as f:
        n = {len(r) for r in csv.reader(f)}
    assert len(n) == 1, path


def checked():
    got = rounded(field_check())
    return {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}


def spots(arc, n, radius=RADIUS):
    """弧の両端と、その間を等分した n か所の本当の位置（弧の真ん中が右の向き）"""
    t = np.deg2rad(np.linspace(-arc / 2, arc / 2, n))
    return np.stack([radius * np.cos(t), radius * np.sin(t)], 1)


def through_three(P):
    """3点を通る円の半径：3辺の積÷（4×三角形の面積）"""
    A, M, B = P[:, 0], P[:, 1], P[:, 2]
    a, b, c = (np.hypot(*(U - V).T) for U, V in ((M, B), (A, B), (A, M)))
    area2 = np.abs((M - A)[:, 0] * (B - A)[:, 1] - (M - A)[:, 1] * (B - A)[:, 0])
    return a * b * c / (2 * area2)


def fit_circle(P):
    """x²+y²＝p×x＋q×y＋s の外れを2乗で小さくする円の、中心と半径"""
    A = np.concatenate([P, np.ones(P.shape[:2] + (1,))], 2)
    b = (P ** 2).sum(2)
    c = np.linalg.solve(A.transpose(0, 2, 1) @ A, (A * b[..., None]).sum(1)[..., None])[..., 0]
    return c[:, :2] / 2, np.sqrt(np.maximum(c[:, 2] + (c[:, 0] ** 2 + c[:, 1] ** 2) / 4, 0))


def read(rng, arc, times=TIMES, wobble=WOBBLE, radius=RADIUS, n=3):
    return spots(arc, n, radius) + rng.normal(0, wobble, (times, n, 2))


def times_of_true(rng, arc, times=TIMES, wobble=WOBBLE, radius=RADIUS, n=3):
    """見込んだ半径÷本当の半径"""
    P = read(rng, arc, times, wobble, radius, n)
    return (through_three(P) if n == 3 else fit_circle(P)[1]) / radius


def off(q):
    m = np.abs(q - 1) > 0.2
    p = 100 * m.mean()
    lo, mid, hi = np.quantile(q, [0.1, 0.5, 0.9])
    return {"off_pct": p, "ci": 1.96 * np.sqrt(p * (100 - p) / len(q)), "large_pct": 100 * (q > 1.2).mean(), "small_pct": 100 * (q < 0.8).mean(),
            "median": mid, "q10": lo, "q90": hi, "over_double_pct": 100 * (q > 2).mean()}


def main():
    out = {"field_check": checked()}

    # ---- 主な値と、種を変えた作り直し ----
    rng = np.random.default_rng([ART, 1])
    main_q = {a: times_of_true(rng, a) for a in ARCS}
    R = []
    for s in range(1, 6):
        g = np.random.default_rng([ART * 100 + s, 1])
        R.append([off(times_of_true(g, a))["off_pct"] for a in ARCS])
    R = np.array(R)
    rows = [{"arc_deg": a, **off(main_q[a]), "redo_low": R[:, i].min(), "redo_high": R[:, i].max(),
             "arc_length_m": RADIUS * np.deg2rad(a), "bulge_m": RADIUS * (1 - np.cos(np.deg2rad(a / 2)))} for i, a in enumerate(ARCS)]
    out["main"] = rows
    write_csv(RES / "off_by_arc.csv", rows)

    # ---- 置き方を1つ変える（5万回。どの置き方も同じ種から始める） ----
    var = []
    for name, kw in (("主な置き方", {}), ("位置のずれ5cm", {"wobble": 0.05}), ("位置のずれ20cm", {"wobble": 0.2}), ("半径3m", {"radius": 3.0}),
                     ("半径10m", {"radius": 10.0}), ("5か所に円を当てはめる", {"n": 5}), ("10か所に円を当てはめる", {"n": 10})):
        g = np.random.default_rng([ART, 2])
        r = {"changed": name}
        for a in (180,) + ARCS:
            o = off(times_of_true(g, a, times=50000, **kw))
            r[f"off_{a}"], r[f"median_{a}"], r[f"large_{a}"], r[f"small_{a}"] = o["off_pct"], o["median"], o["large_pct"], o["small_pct"]
        var.append(r)
    out["variants"] = var
    write_csv(RES / "variants.csv", var)

    # ---- 外れの線を変える ----
    out["line"] = [{"line_pct": c, **{f"off_{a}": 100 * (np.abs(main_q[a] - 1) > c / 100).mean() for a in ARCS}} for c in (10, 20, 30, 50)]
    write_csv(RES / "line_of_off.csv", out["line"])

    # ---- 弧の角度を5度おきに動かす（5万回ずつ） ----
    sweep = []
    for a in range(30, 271, 5):
        r = {"arc_deg": a}
        for key, w in (("main", 0.1), ("wobble5cm", 0.05), ("wobble20cm", 0.2)):
            g = np.random.default_rng([ART, 3, a])
            o = off(times_of_true(g, a, times=50000, wobble=w))
            r[f"off_{key}"] = o["off_pct"]
            if key == "main":
                r["q10"], r["median"], r["q90"] = o["q10"], o["median"], o["q90"]
        sweep.append(r)
    out["sweep"] = sweep
    write_csv(DATA / "off_by_arc_angle.csv", sweep)
    out["arc_for_line"] = {key: {f"below_{c}pct": next(r["arc_deg"] for r in sweep if r[f"off_{key}"] < c) for c in (20, 10, 1)}
                           for key in ("main", "wobble5cm", "wobble20cm")}

    # ---- 別の出し方：1回ずつ、中心までの距離が等しい所を解く ----
    P = read(np.random.default_rng([ART, 4]), 60, times=1000)
    worst = 0.0
    for p, r in zip(P, through_three(P)):
        c = np.linalg.solve(2 * (p[1:] - p[0]), (p[1:] ** 2).sum(1) - (p[0] ** 2).sum())
        worst = max(worst, abs(np.hypot(*(p[0] - c)) / r - 1))
    out["other_way"] = {"times": 1000, "largest_gap_below_1e_8": bool(worst < 1e-8)}

    # ---- 図1：弧と、読みから引いた円 ----
    fig, axes = plt.subplots(1, 3, figsize=(12, 4.6))
    t = np.linspace(0, 2 * np.pi, 721)
    for ax, a in zip(axes, ARCS):
        P = read(np.random.default_rng([ART, 5, a]), a, times=30)
        c, r = fit_circle(P)
        for j in range(30):
            ax.plot(c[j, 0] + r[j] * np.cos(t), c[j, 1] + r[j] * np.sin(t), color=LIGHT, lw=0.8, zorder=1)
        ax.plot(RADIUS * np.cos(t), RADIUS * np.sin(t), color=INK, lw=1.2, ls=":", zorder=3)
        u = np.deg2rad(np.linspace(-a / 2, a / 2, 100))
        ax.plot(RADIUS * np.cos(u), RADIUS * np.sin(u), color=BLUE, lw=3.5, zorder=4)
        s = spots(a, 3)
        ax.plot(s[:, 0], s[:, 1], "o", color=BLUE, mec="white", ms=8, zorder=5)
        ax.set_xlim(-10, 8); ax.set_ylim(-9, 9); ax.set_aspect("equal")
        ax.set_title(f"{a}度の弧"); ax.set_xlabel("横（m）")
    axes[0].set_ylabel("縦（m）")
    axes[0].plot([], [], color=BLUE, lw=3.5, marker="o", label="見えている弧と、読む3か所")
    axes[0].plot([], [], color=INK, lw=1.2, ls=":", label="本当の輪（半径5m）")
    axes[0].plot([], [], color=LIGHT, lw=1.2, label="読みから引いた円（始めの30回）")
    fig.legend(*axes[0].get_legend_handles_labels(), frameon=False, ncol=3, loc="upper center", bbox_to_anchor=(0.5, 1.05), fontsize=10)
    fig.tight_layout()
    save(fig, "a4019_circles_from_arc.png", SRC + "。3か所の位置を、縦・横とも標準偏差10cmのずれで読む", y=0.0)

    # ---- 図2：見込んだ半径の散らばり ----
    fig, axes = plt.subplots(3, 1, figsize=(8.4, 6.4), sharex=True)
    bins = np.arange(0, 3.0001, 0.05)
    for ax, a, r in zip(axes, ARCS, rows):
        h = 100 * np.histogram(main_q[a], bins)[0] / TIMES
        mid = (bins[1:] + bins[:-1]) / 2
        in20 = np.abs(mid - 1) < 0.2
        ax.bar(mid[in20], h[in20], width=0.046, color=LIGHT, label="本当の2割以内")
        ax.bar(mid[~in20], h[~in20], width=0.046, color=BLUE, label="2割より大きく外れた")
        ax.axvline(1, color=INK, lw=1, ls=":")
        ax.set_ylabel("回の割合（%）")
        ax.text(0.99, 0.60, f"{a}度の弧：外れは{round_half_up(r['off_pct'], 2):.2f}%\n図の右の外（3倍より大きい）は{int((main_q[a] > 3).sum()):,}回", transform=ax.transAxes, ha="right", va="center", fontsize=10.5)
    axes[0].legend(frameon=False, fontsize=9.5, loc="upper left")
    axes[2].set_xlabel("見込んだ半径が、本当の半径の何倍か"); axes[2].set_xlim(0, 3)
    fig.tight_layout()
    save(fig, "a4019_radius_spread.png", SRC + "。半径5m、位置のずれ10cm、20万回", y=0.0)
    out["over_3_times"] = {a: {"times": int((main_q[a] > 3).sum()), "pct": 100 * (main_q[a] > 3).mean()} for a in ARCS}

    # ---- 図3：弧の角度を動かす ----
    fig, ax = plt.subplots(figsize=(8.4, 4.5))
    x = [r["arc_deg"] for r in sweep]
    ax.plot(x, [r["off_wobble20cm"] for r in sweep], color=GRAY, lw=1.8, ls="--", label="位置のずれ20cm")
    ax.plot(x, [r["off_main"] for r in sweep], color=BLUE, lw=2.4, label="位置のずれ10cm（主な置き方）")
    ax.plot(x, [r["off_wobble5cm"] for r in sweep], color=GRAY, lw=1.8, ls=":", label="位置のずれ5cm")
    for r in rows:
        ax.plot(r["arc_deg"], r["off_pct"], "o", color=BLUE)
    ax.set_xlabel("見えている弧の角度（度）"); ax.set_ylabel("半径が2割より大きく外れる割合（%）")
    ax.set_xticks(range(30, 271, 30)); ax.set_xlim(28, 272); ax.set_ylim(0, 100)
    ax.legend(frameon=False, fontsize=10)
    ax.set_title("弧が短いほど、また位置のずれが大きいほど外れる")
    save(fig, "a4019_off_by_angle.png", SRC + "。半径5m、5万回ずつ、5度おき")

    with open(RES / "a4019_main.json", "w", encoding="utf-8") as g:
        json.dump(clean(out), g, ensure_ascii=False, indent=1)


if __name__ == "__main__":
    main()
