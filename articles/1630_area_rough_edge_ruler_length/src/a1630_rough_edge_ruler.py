"""1630 細かくでこぼこした境の線を、1m・10cm・1cm の物差しで測ると（広さの測り方）

企画70の共通の場：線D（架空の展示会場の植え込みのふち。作成者が1cm刻みの点の列で、細かいでこぼこを重ねて置く。
本当の線はこの点の列）。
物差しの測り方：決まった長さの物差しの片方の端をふちの上に置き、もう片方の端がふちに届く所まで進めることをくり返し、
（回数×物差しの長さ＋最後に残った分）を線の長さとする。物差しの端を結んだ多角形の面積を、囲まれた面積とする。
"""
import json
import time

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from common import DATA, RES, BLUE, ORANGE, GRAY, INK, LIGHT, GREEN, save

SEED = 1630
A_HALF, B_HALF = 4.0, 2.5            # もとのなめらかな形：横8m×縦5mの楕円
STEP = 0.01                          # 点の列の刻み（もとの線に沿って1cm）
WAVES = [2.56, 1.28, 0.64, 0.32, 0.16, 0.08, 0.04]   # でこぼこの波の長さ（m）
C_BASE = 0.06                        # でこぼこの高さ＝波の長さ×C（波の長さごと）
PER_OCT = 3                          # 1つの波の長さの帯に重ねる波の数
RULERS = [1.0, 0.5, 0.2, 0.1, 0.05, 0.02, 0.01]
N_START = 20                         # 物差しを当て始める場所の数（ふちの上に等間隔）
SRC = "出典：架空の植え込みのふち（作成者が置いた形とでこぼこからの乱数、seed 1630）"


def base_curve():
    """楕円を、線に沿って STEP ごとの点に分ける。点・外向きの向き・線に沿った位置を返す"""
    th = np.linspace(0, 2 * np.pi, 400001)
    x = A_HALF * np.cos(th); y = B_HALF * np.sin(th)
    seg = np.hypot(np.diff(x), np.diff(y))
    s = np.concatenate([[0], np.cumsum(seg)])
    L = s[-1]
    n = int(round(L / STEP))
    sq = np.arange(n) * (L / n)
    tq = np.interp(sq, s, th)
    px = A_HALF * np.cos(tq); py = B_HALF * np.sin(tq)
    tx = -A_HALF * np.sin(tq); ty = B_HALF * np.cos(tq)
    tn = np.hypot(tx, ty)
    nx, ny = ty / tn, -tx / tn  # 外向き
    return np.c_[px, py], np.c_[nx, ny], sq, L


def make_edge(rng, c=C_BASE, waves=WAVES):
    """もとの線に、外向きにでこぼこを足した点の列（1cm刻み）"""
    P0, N, sq, L = base_curve()
    disp = np.zeros(len(sq))
    for lam in WAVES:   # 乱数の並びをそろえるため、使わない波も引く
        ks = np.unique(np.clip(np.round(L / (lam * rng.uniform(0.8, 1.25, PER_OCT))), 1, None))
        ph = rng.uniform(0, 2 * np.pi, PER_OCT)
        if lam not in waves:
            continue
        amp = c * lam / np.sqrt(len(ks))
        for k, p in zip(ks, ph[:len(ks)]):
            disp += amp * np.sin(2 * np.pi * k * sq / L + p)
    return P0 + N * disp[:, None], L


def poly_len(P):
    Q = np.vstack([P, P[:1]])
    return float(np.hypot(*np.diff(Q, axis=0).T).sum())


def poly_area(P):
    x, y = P[:, 0], P[:, 1]
    return float(0.5 * abs(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1))))


def ruler_walk(P, s, start):
    """点の列 P（閉じた線）を、start の点から長さ s の物差しで1周たどる。長さと端の点の列を返す"""
    Q = np.vstack([np.roll(P, -start, axis=0), P[start:start + 1]])
    m = len(Q)
    cur = Q[0].copy()
    i = 0              # cur は線分 Q[i]→Q[i+1] の上
    verts = [cur.copy()]
    n = 0
    chunk = max(64, int(s / STEP * 4))
    while True:
        j0 = i + 1
        found = -1
        while j0 < m:
            j1 = min(m, j0 + chunk)
            d = np.hypot(Q[j0:j1, 0] - cur[0], Q[j0:j1, 1] - cur[1])
            hit = np.nonzero(d >= s)[0]
            if len(hit):
                found = j0 + hit[0]
                break
            j0 = j1
        if found < 0:
            rem = float(np.hypot(*(Q[-1] - cur)))
            return n * s + rem, np.array(verts)
        a = Q[found - 1] if found - 1 > i else cur
        b = Q[found]
        dv = b - a; w = a - cur
        qa = dv @ dv; qb = 2 * (dv @ w); qc = w @ w - s * s
        u = (-qb + np.sqrt(max(qb * qb - 4 * qa * qc, 0.0))) / (2 * qa)
        cur = a + u * dv
        i = found - 1
        n += 1
        verts.append(cur.copy())


def measure(P, rulers=RULERS, n_start=N_START):
    rows = []
    starts = (np.arange(n_start) * len(P) // n_start).astype(int)
    for s in rulers:
        Ls, As = [], []
        for st in starts:
            Lm, V = ruler_walk(P, s, st)
            Ls.append(Lm); As.append(poly_area(V))
        rows.append((s, np.array(Ls), np.array(As)))
    return rows


def r(x, k=4):
    return float(round(float(x), k))


def main():
    t0 = time.time()
    settings = [
        ("base", "共通の場（でこぼこ高さ＝波長×0.06、波長4cm〜2.56m）", C_BASE, WAVES),
        ("smooth", "でこぼこなし（なめらかな楕円）", 0.0, WAVES),
        ("coarse", "粗いでこぼこだけ（波長64cm以上）", C_BASE, [w for w in WAVES if w >= 0.64]),
        ("c003", "でこぼこ低め（波長×0.03）", 0.03, WAVES),
        ("c009", "でこぼこ高め（波長×0.09）", 0.09, WAVES),
    ]
    out_rows = []
    main_res = {}
    curves = {}
    for key, label, c, waves in settings:
        rng = np.random.default_rng(SEED)   # どの通りも同じ波の並び・位相
        P, Lbase = make_edge(rng, c, waves)
        trueL = poly_len(P); trueA = poly_area(P)
        rows = measure(P)
        curves[key] = (label, rows, trueL, trueA)
        for s, Ls, As in rows:
            out_rows.append({"setting": key, "label": label, "ruler_m": s,
                             "length_mean_m": r(Ls.mean(), 3), "length_min_m": r(Ls.min(), 3), "length_max_m": r(Ls.max(), 3),
                             "length_to_true_pct": r(Ls.mean() / trueL * 100, 2),
                             "area_mean_m2": r(As.mean(), 3), "area_min_m2": r(As.min(), 3), "area_max_m2": r(As.max(), 3),
                             "area_to_true_pct": r(As.mean() / trueA * 100, 2),
                             "true_length_m": r(trueL, 3), "true_area_m2": r(trueA, 3)})
        if key == "base":
            pd.DataFrame({"x_m": np.round(P[:, 0], 5), "y_m": np.round(P[:, 1], 5)}).to_csv(DATA / "edge_points.csv", index=False)
            main_res["n_points"] = int(len(P))
            main_res["mean_point_spacing_cm"] = r(trueL / len(P) * 100, 2)
            main_res["max_point_spacing_cm"] = r(np.hypot(*np.diff(np.vstack([P, P[:1]]), axis=0).T).max() * 100, 2)
            main_res["smooth_ellipse_length_m"] = r(Lbase, 3)
            main_res["smooth_ellipse_area_m2"] = r(np.pi * A_HALF * B_HALF, 3)
    df = pd.DataFrame(out_rows)
    df.to_csv(RES / "by_ruler.csv", index=False)

    def get(key, s, col):
        return float(df[(df.setting == key) & (df.ruler_m == s)][col].iloc[0])

    for key, *_ in settings:
        L1m, L10, L1 = get(key, 1.0, "length_mean_m"), get(key, 0.1, "length_mean_m"), get(key, 0.01, "length_mean_m")
        A1m, A10, A1 = get(key, 1.0, "area_mean_m2"), get(key, 0.1, "area_mean_m2"), get(key, 0.01, "area_mean_m2")
        main_res[key] = {
            "label": curves[key][0],
            "true_length_m": r(curves[key][2], 3), "true_area_m2": r(curves[key][3], 3),
            "length_1m": L1m, "length_10cm": L10, "length_1cm": L1,
            "ratio_10cm_to_1m": r(L10 / L1m, 4), "ratio_1cm_to_10cm": r(L1 / L10, 4), "ratio_1cm_to_1m": r(L1 / L1m, 4),
            "area_1m": A1m, "area_10cm": A10, "area_1cm": A1,
            "area_change_1m_to_1cm_pct": r((A1 - A1m) / A1m * 100, 2),
            "length_change_1m_to_1cm_pct": r((L1 - L1m) / L1m * 100, 2),
            "length_1m_range": [get(key, 1.0, "length_min_m"), get(key, 1.0, "length_max_m")],
            "area_1m_range": [get(key, 1.0, "area_min_m2"), get(key, 1.0, "area_max_m2")],
        }
    main_res["note"] = "長さ・面積は、物差しを当て始める場所20か所の平均。範囲は20か所の最小〜最大"
    (RES / "a1630_main.json").write_text(json.dumps(main_res, ensure_ascii=False, indent=1), encoding="utf-8")

    # ---- 図1：物差しの長さと、線の長さ・面積（1mの物差しの値を100とする） ----
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2), sharey=True)
    cols = {"base": BLUE, "smooth": GRAY, "coarse": ORANGE}
    short = {"base": "共通の場", "coarse": "粗いでこぼこだけ（波長64cm以上）", "smooth": "でこぼこなし（なめらかな楕円）"}
    for key in ("base", "coarse", "smooth"):
        sub = df[df.setting == key]
        axes[0].plot(sub.ruler_m * 100, sub.length_mean_m / sub.length_mean_m.iloc[0] * 100, "o-",
                     color=cols[key], label=short[key])
        axes[1].plot(sub.ruler_m * 100, sub.area_mean_m2 / sub.area_mean_m2.iloc[0] * 100, "o-",
                     color=cols[key], label=curves[key][0])
    for ax in axes:
        ax.set_xscale("log"); ax.invert_xaxis()
        ax.set_xticks([100, 50, 20, 10, 5, 2, 1]); ax.set_xticklabels(["1m", "50cm", "20cm", "10cm", "5cm", "2cm", "1cm"])
        ax.minorticks_off()
        ax.set_xlabel("物差しの長さ（右ほど細かい）")
        ax.axhline(100, color=GRAY, lw=0.6, ls=":")
    axes[0].set_ylabel("1mの物差しで測った値を100とした値")
    axes[0].set_title("線の長さ")
    axes[1].set_title("物差しの端を結んだ面積")
    axes[0].legend(frameon=False, fontsize=8, loc="upper left")
    fig.suptitle("線の長さは物差しで大きく動き、面積は2%足らずしか動かない（20か所から当てた平均）", fontsize=12, y=1.02)
    save(fig, "a1630_length_area.png", SRC)

    # ---- 図2：ふちの一部と、1m・10cm の物差しの端 ----
    rng = np.random.default_rng(SEED)
    P, _ = make_edge(rng)
    _, V1 = ruler_walk(P, 1.0, 0)
    _, V10 = ruler_walk(P, 0.1, 0)
    fig, ax = plt.subplots(figsize=(8, 4.6))
    sel = (P[:, 0] > 0.5) & (P[:, 1] > 0)
    ax.plot(P[sel, 0], P[sel, 1], color=INK, lw=0.8, label="本当のふち（1cm刻みの点の列）")
    for V, col, lab in ((V10, ORANGE, "10cmの物差しの端"), (V1, BLUE, "1mの物差しの端")):
        m = (V[:, 0] > 0.5) & (V[:, 1] > 0)
        ax.plot(V[m, 0], V[m, 1], "o-", color=col, ms=3 if col == ORANGE else 5, lw=1, label=lab)
    ax.set_aspect("equal")
    ax.set_xlabel("横（m）"); ax.set_ylabel("縦（m）")
    ax.set_title("ふちの右上の部分：物差しが長いほど、細かいでこぼこを飛ばす")
    ax.legend(frameon=False, fontsize=8, loc="lower left")
    save(fig, "a1630_edge_zoom.png", SRC)

    # ---- 図3：1m→1cm で線の長さと面積が何%変わるか（5通り） ----
    fig, ax = plt.subplots(figsize=(8.4, 4.2))
    keys = [k for k, *_ in settings]
    labs = ["共通の場", "でこぼこなし", "粗いでこぼこだけ", "でこぼこ低め", "でこぼこ高め"]
    lv = [main_res[k]["length_change_1m_to_1cm_pct"] for k in keys]
    av = [main_res[k]["area_change_1m_to_1cm_pct"] for k in keys]
    x = np.arange(len(keys)); wb = 0.38
    ax.bar(x - wb / 2, lv, wb, color=BLUE, label="線の長さ")
    ax.bar(x + wb / 2, av, wb, color=ORANGE, label="囲まれた面積")
    for xi, v in zip(x - wb / 2, lv):
        ax.text(xi, v + 0.6, f"{v:+.2f}%", ha="center", fontsize=8)
    for xi, v in zip(x + wb / 2, av):
        ax.text(xi, max(v, 0) + 0.6, f"{v:+.2f}%", ha="center", fontsize=8)
    ax.axhline(0, color=INK, lw=0.8)
    ax.set_xticks(x); ax.set_xticklabels(labs, fontsize=9)
    ax.set_ylabel("物差し1m→1cm で変わった割合（%）")
    ax.set_ylim(min(0, min(av) - 2), max(lv) * 1.18)
    ax.set_title("物差しを1mから1cmにしたときの変わり方\n（面積の動きの大半は、でこぼこなしでも出る全体の丸みの分）", fontsize=11)
    ax.legend(frameon=False)
    save(fig, "a1630_settings.png", SRC)

    print(json.dumps(main_res, ensure_ascii=False, indent=1))
    print(df.to_string())
    print(f"{time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
