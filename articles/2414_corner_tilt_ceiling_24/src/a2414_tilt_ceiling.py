"""2414 天井の高さ2.4mの所で板を斜めに立てて回すと、平らに回すより何m長い板まで通るのか？（曲がり角の搬入）

企画135の共通の場（場の種2409）。a＝b＝1.0m の直角の角。
細い板（幅・厚さ0、主）と、幅0.4m・厚さ0.03m の板（従）について、
傾けてよいときの上限（foot_tilt(L, t) ≤ lmax(1, 1, w) となる最も長い L、二分法）−平らの上限 を数える。
基準の角（1.0m→1.4m）での5,000個の通れる数（平ら・傾けてよい）も並べる。
確かめ：天井2.2〜3.0m、厚さ0.01〜0.2m、通路の幅1.2m。場面の乱数は使わない。
"""
import json
import time
import numpy as np
import matplotlib.pyplot as plt
from common import (make_field, lmax, foot_tilt, pass_tilt, field_check, FIELD_EXPECTED, A_IN, B_OUT, CEIL,
                    RES, DATA, save, BLUE, ORANGE, GRAY, INK, LIGHT, GREEN)

NO = 2414
SRC = f"出典：作成者が置いた架空のデータ（記事{NO}）。企画135の共通の場（乱数 seed 2409）"


def solve_len(lim, t, ceil):
    """foot_tilt(L, t, ceil) ≤ lim となる最も長い L（二分法、0〜20m）"""
    lo, hi = 0.0, 20.0
    for _ in range(100):
        m = (lo + hi) / 2
        if foot_tilt(m, t, ceil) <= lim: lo = m
        else: hi = m
    return lo


def tilt_angle_deg(L, t, ceil):
    """天井に当たらない最も大きい傾き（度）。真上に立てられるなら90"""
    D = np.hypot(L, t)
    if D <= ceil:
        return 90.0
    return float(np.degrees(np.arcsin(ceil / D) - np.arctan2(t, L)))


def one(a, w, t, ceil):
    flat = float(lmax(a, a, w))
    tl = solve_len(flat, t, ceil)
    return {"a": a, "w": w, "t": t, "ceil": ceil, "flat": flat, "tilt": tl, "gain": tl - flat,
            "gain_pct": (tl / flat - 1) * 100, "phi_deg_at_max": tilt_angle_deg(tl, t, ceil),
            "formula_thin": float(np.hypot(flat, ceil)) if (w == 0 and t == 0) else None}


def main():
    t0 = time.time()
    got = field_check()
    out = {"field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}}
    thin = one(1.0, 0.0, 0.0, CEIL)
    board = one(1.0, 0.4, 0.03, CEIL)
    L, w, t = make_field()
    pf = L <= lmax(A_IN, B_OUT, w)
    pt = pass_tilt(L, w, t)
    gained = pt & ~pf
    out["main"] = {"thin": thin, "board_w04_t003": board,
                   "base_pass_flat": int(pf.sum()), "base_pass_tilt": int(pt.sum()),
                   "base_gained": int(gained.sum()), "base_lost": int((pf & ~pt).sum()),
                   "base_gained_t_mean": float(t[gained].mean()), "base_all_t_mean": float(t.mean()),
                   "base_gained_L_mean": float(L[gained].mean()),
                   "base_upright_n": int((np.hypot(L, t) <= CEIL).sum())}
    # 厚さで分けた5,000個（基準の角）
    tb = []
    edges = [0.05, 0.2, 0.35, 0.5, 0.65, 0.8]
    for i in range(len(edges) - 1):
        sel = (t >= edges[i] - 1e-9) & ((t < edges[i + 1] - 1e-9) if i < len(edges) - 2 else (t <= edges[i + 1] + 1e-9))
        tb.append({"t_from": edges[i], "t_to": edges[i + 1], "n": int(sel.sum()), "pass_flat": int((sel & pf).sum()),
                   "pass_tilt": int((sel & pt).sum()), "gained": int((sel & gained).sum())})
    out["base_by_thickness"] = tb
    print("main", round(time.time() - t0, 2))

    # 確かめ：天井・厚さ・通路の幅
    by_ceil = []
    for c in [2.2, 2.4, 2.6, 2.8, 3.0]:
        a1 = one(1.0, 0.0, 0.0, c); a2 = one(1.0, 0.4, 0.03, c)
        by_ceil.append({"ceil": c, "thin_tilt": a1["tilt"], "thin_gain": a1["gain"], "thin_formula": a1["formula_thin"],
                        "board_tilt": a2["tilt"], "board_gain": a2["gain"],
                        "base_pass_tilt": int(pass_tilt(L, w, t, ceil=c).sum())})
    by_t = []
    for tt in [0.0, 0.01, 0.03, 0.05, 0.1, 0.15, 0.2]:
        a2 = one(1.0, 0.4, tt, CEIL)
        by_t.append({"t": tt, "board_flat": a2["flat"], "board_tilt": a2["tilt"], "board_gain": a2["gain"],
                     "phi_deg_at_max": a2["phi_deg_at_max"]})
    w12 = {"thin": one(1.2, 0.0, 0.0, CEIL), "board": one(1.2, 0.4, 0.03, CEIL)}
    out["by_ceiling"] = by_ceil
    out["by_thickness_board_w04"] = by_t
    out["corridor_12"] = w12

    with open(RES / f"a{NO}_main.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    wcsv(RES / "by_ceiling.csv", by_ceil)
    wcsv(RES / "by_thickness_board.csv", by_t)
    wcsv(RES / "base_by_thickness.csv", tb)
    # 図のもと：板の長さごとの、傾けたときの床に映した長さ（天井2.4m）
    curve = []
    for x in np.round(np.arange(1.0, 4.001, 0.01), 2):
        curve.append({"L": float(x), "foot_thin": float(foot_tilt(x, 0.0)), "foot_board_t003": float(foot_tilt(x, 0.03))})
    wcsv(DATA / "foot_by_length.csv", curve)

    # 図1：平らと傾け（細い板・幅0.4m の板）
    fig, ax = plt.subplots(figsize=(8, 4.3))
    x = np.arange(2)
    v1 = [thin["flat"], board["flat"]]; v2 = [thin["tilt"], board["tilt"]]
    ax.bar(x - 0.18, v1, 0.34, color=LIGHT, label="平らに回す")
    ax.bar(x + 0.18, v2, 0.34, color=BLUE, label="傾けてよい（天井2.4m）")
    for xi, a, b in zip(x, v1, v2):
        ax.text(xi - 0.18, a + 0.05, f"{a:.3f}m", ha="center", fontsize=9)
        ax.text(xi + 0.18, b + 0.05, f"{b:.3f}m", ha="center", fontsize=9)
        ax.text(xi, b + 0.38, f"＋{b - a:.3f}m", ha="center", fontsize=10, color=ORANGE)
    ax.set_xticks(x); ax.set_xticklabels(["細い板（幅・厚さ0）", "幅0.4m・厚さ0.03m の板"])
    ax.set_ylabel("通れる板の長さの上限（m）"); ax.set_ylim(0, 4.6)
    ax.legend(frameon=False, fontsize=9, loc="upper right")
    ax.set_title("幅1.0m どうしの直角の角：傾けると通れる長さが延びる", fontsize=12)
    save(fig, f"a{NO}_flat_vs_tilt.png", SRC + "。a＝b＝1.0m、直角")

    # 図2：天井の高さを変える
    fig, ax = plt.subplots(figsize=(8, 4.3))
    cs = [r["ceil"] for r in by_ceil]
    ax.plot(cs, [r["thin_gain"] for r in by_ceil], "o-", color=BLUE, label="細い板")
    ax.plot(cs, [r["board_gain"] for r in by_ceil], "s-", color=ORANGE, label="幅0.4m・厚さ0.03m の板")
    for r in by_ceil:
        ax.text(r["ceil"], r["thin_gain"] - 0.1, f"{r['thin_gain']:.3f}", ha="center", fontsize=8.5, color=BLUE)
        ax.text(r["ceil"], r["board_gain"] + 0.05, f"{r['board_gain']:.3f}", ha="center", fontsize=8.5, color=ORANGE)
    ax.set_xticks(cs); ax.set_xlabel("天井の高さ（m）"); ax.set_ylabel("傾けて延びる長さ（m）")
    ax.set_ylim(0, max(r["board_gain"] for r in by_ceil) * 1.2)
    ax.legend(frameon=False, fontsize=9, loc="upper left")
    ax.set_title("天井が高いほど、傾けて延びる長さは大きい", fontsize=12)
    save(fig, f"a{NO}_by_ceiling.png", SRC + "。a＝b＝1.0m、直角")

    # 図3：基準の角での5,000個（厚さの区分ごと）
    fig, ax = plt.subplots(figsize=(8.5, 4.3))
    x = np.arange(len(tb))
    ax.bar(x - 0.18, [r["pass_flat"] for r in tb], 0.34, color=LIGHT, label="平らに回して通れる")
    ax.bar(x + 0.18, [r["pass_tilt"] for r in tb], 0.34, color=BLUE, label="傾けてよいとき通れる")
    for xi, r in zip(x, tb):
        ax.text(xi - 0.18, r["pass_flat"] + 8, f"{r['pass_flat']}", ha="center", fontsize=8.5)
        ax.text(xi + 0.18, r["pass_tilt"] + 8, f"{r['pass_tilt']}", ha="center", fontsize=8.5)
    ax.set_xticks(x); ax.set_xticklabels([f"{r['t_from']:.2f}〜\n{r['t_to']:.2f}m" for r in tb], fontsize=9)
    ax.set_xlabel("物の厚さの区分（各区分の物の数は約1,000個）"); ax.set_ylabel("通れる物の数（個）")
    ax.set_ylim(0, max(r["pass_tilt"] for r in tb) * 1.2)
    ax.legend(frameon=False, fontsize=9, loc="upper right")
    ax.set_title(f"基準の角（1.0m→1.4m）：平ら{out['main']['base_pass_flat']:,}個 → 傾けてよい{out['main']['base_pass_tilt']:,}個", fontsize=12)
    save(fig, f"a{NO}_base_by_thickness.png", SRC + "。最後の区分は厚さ0.8m を含む", y=-0.05)
    print("done", round(time.time() - t0, 2))


def wcsv(path, rows):
    with open(path, "w", encoding="utf-8") as f:
        ks = list(rows[0].keys()); f.write(",".join(ks) + "\n")
        for x in rows:
            f.write(",".join(f"{x[k]:.6f}" if isinstance(x[k], float) else str(x[k]) for k in ks) + "\n")


if __name__ == "__main__":
    main()
