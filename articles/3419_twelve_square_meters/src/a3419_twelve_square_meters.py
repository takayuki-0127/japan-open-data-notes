"""3419 よく吸う板を12平方メートル貼ると、面の吸う割合が0.05の部屋と0.4の部屋とで、縮む秒数は何倍違うのか？（響きの長さ）

共通の場（場の種3417）を使う。式の倍率を出し、床の4分の1に板を貼った部屋を数えて並べる。場面の乱数は使わない。
"""
import csv, json
import numpy as np
import matplotlib.pyplot as plt
from common import *

SOURCE = "出典：作成者が置いた架空の部屋（乱数の種 3417）"
REMAKES = (341701, 341702, 341703, 341704, 341705)
KINDS = (("smooth", SMOOTH), ("diffuse", DIFFUSE))
same = lambda v: (v,) * 6


def write(path, rows):
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, lineterminator="\n"); w.writerow(rows[0].keys())
        for r in rows:
            w.writerow([f"{v:.6f}" if isinstance(v, float) else v for v in r.values()])


def checked():
    got = rounded(field_check())
    return {"field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}}


def dump(out, name):
    json.dump(out, open(RES / name, "w", encoding="utf-8"), ensure_ascii=False, indent=1)


def T(room, absorb, scatter, seed=FIELD_SEED, **k):
    """響きの長さ（秒、回ごと）。種は必ず名前を付けて渡す"""
    return read_time(trace(room, absorb, scatter, seed=seed, **k))


def pct(a, b):
    """平均どうしの比を、何%長いか（負なら短い）に直したもの"""
    return tuple(100 * (v - 1) for v in boot_band(ratio_of_means, a, b))


def err(v):
    """棒や点に付ける幅の線の長さ（下・上）"""
    return [[v[0] - v[1]], [v[2] - v[0]]]


def straight(room, absorb, src, seconds, near=20.0, nz=400, na=400, dt=0.005):
    """別の作り：なめらかな壁なら、折り返さずまっすぐ進めた先で面をまたいだ回数を数えても同じになる（向きは格子。乱数なし）。
    時刻・残る強さ・そのうち水平から near 度以内の線が占める割合を返す"""
    z = 1 - 2 * (np.arange(nz) + .5) / nz; a = 2 * np.pi * (np.arange(na) + .5) / na; h = np.sqrt(1 - z * z); keep = 1 - np.asarray(absorb)
    d = (h[:, None] * np.cos(a), h[:, None] * np.sin(a), z[:, None]); flat = np.abs(z) < np.sin(np.radians(near)); ts = np.arange(0, seconds, dt); E, S = [], []
    for t in ts:
        w = np.ones((1, 1))
        for k in range(3):
            i = np.floor((src[k] + SPEED * t * d[k]) / room[k]).astype(int); m = np.abs(i)
            first, second = (m + 1) // 2, m // 2                # はじめに当たる側の面と、その反対の面に当たる回数
            w = w * np.where(i >= 0, keep[2 * k + 1] ** first * keep[2 * k] ** second, keep[2 * k] ** first * keep[2 * k + 1] ** second)
        w = w.mean(1); E.append(w.mean()); S.append(w[flat].sum() / w.sum())
    return ts, np.array(E), np.array(S), float(flat.mean())


def straight_view(room, absorb, src, seconds):
    ts, E, S, start = straight(room, absorb, src, seconds); y = 10 * np.log10(E); k = (y <= -5) & (y >= -35)
    if y[-1] > -35: raise ValueError("追う長さが足りない")
    at = int(np.argmax(y <= -20))
    return {"time": float(-60 / np.polyfit(ts[k], y[k], 1)[0]), "flat_share_start_pct": 100 * start, "flat_share_at20db_pct": float(100 * S[at]), "at20db_sec": float(ts[at])}


BOARD, AREA, ROOMS = .8, 12.0, (.05, .4)      # 板の吸う割合、板の広さ（m²）、もとの面の吸う割合
S = float(faces(ROOM).sum()); FLOOR_AREA = float(faces(ROOM)[4])
SEC = 5.0                                      # 吸う割合0.05の部屋は響きが長いので5秒追う
FEW = 40                                       # 確かめ（ほかの板・ほかの貼り方）の回数。主な値は100回


def on_floor(a, board=BOARD):
    """床の4分の1に板を細かくまぜて貼る（床の吸う割合が、広さで重みを付けた平均になる）"""
    return (a, a, a, a, a + (board - a) * AREA / FLOOR_AREA, a)


def formula_view(f, board):
    v = {}
    for a in ROOMS: p, q = f(ROOM, same(a)), f(ROOM, same((a * (S - AREA) + board * AREA) / S)); v[str(a)] = {"before": p, "after": q, "cut": p - q, "cut_pct": 100 * (1 - q / p)}
    v["times"] = v["0.05"]["cut"] / v["0.4"]["cut"]; return v


def main():
    out = checked(); out["formula"] = {n: {str(b): formula_view(f, b) for b in (.3, .5, .8, 1.0)} for n, f in (("add", formula_add), ("left", formula_left))}
    curve, before, after, out["counted"] = {}, {}, {}, {}

    def keep(name, absorb, sc):                   # 響きの長さと、図に使う下がり方（100回の平均）
        E = trace(ROOM, absorb, sc, seed=FIELD_SEED, seconds=SEC); curve[name] = level(E.mean(0))[0]; return read_time(E)
    for a in ROOMS:
        for s, sc in KINDS: before[a, s] = keep((s, a, "before"), same(a), sc)

    def cuts(s, new):
        old = {a: before[a, s][:len(new[a])] for a in ROOMS}; d = {a: old[a] - new[a] for a in ROOMS}
        return {**{str(a): {"before": mean_band(old[a]), "after": mean_band(new[a]), "cut": mean_band(d[a]), "cut_pct": 100 * float(d[a].mean() / old[a].mean())} for a in ROOMS}, "times": boot_band(ratio_of_means, d[.05], d[.4])}
    for s, sc in KINDS:
        after[s] = {a: keep((s, a, "after"), on_floor(a), sc) for a in ROOMS}; out["counted"][s] = cuts(s, after[s])
    f = out["formula"]["add"]["0.8"]
    out["smooth_cut_over_formula"] = {str(a): out["counted"]["smooth"][str(a)]["cut"][0] / f[str(a)]["cut"] for a in ROOMS}
    out["other_boards"] = {str(b): {s: cuts(s, {a: T(ROOM, on_floor(a, b), sc, seconds=SEC, reps=FEW) for a in ROOMS}) for s, sc in KINDS} for b in (.3, .5, 1.0)}
    out["other_places"] = {}
    for n in ("one_piece", "spread_all"):         # 床の片側へ1枚にまとめる／6つの面へ広さどおりに薄く分ける
        def put(a, sc):
            if n == "one_piece": return T(ROOM, same(a), sc, seconds=SEC, reps=FEW, board=same(BOARD), boarded=(0., 0., 0., 0., AREA / FLOOR_AREA, 0.))
            return T(ROOM, same(a + (BOARD - a) * AREA / S), sc, seconds=SEC, reps=FEW)
        out["other_places"][n] = {s: cuts(s, {a: put(a, sc) for a in ROOMS}) for s, sc in KINDS}
    out["remake"] = []
    for q in REMAKES:
        g = {"seed": q}
        for s, sc in KINDS:
            d = [float((T(ROOM, same(a), sc, q, seconds=SEC) - T(ROOM, on_floor(a), sc, q, seconds=SEC)).mean()) for a in ROOMS]; g[s] = {"cut_0.05": d[0], "cut_0.4": d[1], "times": d[0] / d[1]}
        out["remake"].append(g)
    out["straight"] = {"before_0.05": straight_view(ROOM, same(.05), SRC, 2.4), "after_0.05": straight_view(ROOM, on_floor(.05), SRC, 2.4)}
    dump(out, "a3419_main.json"); C = out["counted"]
    write(RES / "boards.csv", [{"board": b, "how": h, "cut_0.05": v["0.05"]["cut"] if h in ("add", "left") else v["0.05"]["cut"][0], "cut_0.4": v["0.4"]["cut"] if h in ("add", "left") else v["0.4"]["cut"][0], "times": v["times"] if h in ("add", "left") else v["times"][0]}
          for b in ("0.3", "0.5", "0.8", "1.0") for h, v in (("add", out["formula"]["add"][b]), ("left", out["formula"]["left"][b]), *((s, (C if b == "0.8" else out["other_boards"][b])[s]) for s in ("diffuse", "smooth")))])
    write(DATA / "runs.csv", [{"run": i + 1, **{f"{s}_{a}_{w}": float(v[i]) for s, _ in KINDS for a in ROOMS for w, v in (("before", before[a, s]), ("after", after[s][a]))}} for i in range(REPS)])

    # 図
    fig, axs = plt.subplots(1, 2, figsize=(10.4, 4.5)); LAB = ("式の値\n（足す形）", "数えた値\n散る壁", "数えた値\nなめらかな壁")
    for ax, a, top, nd in zip(axs, ("0.05", "0.4"), (1.6, .025), (3, 4)):
        v = [f[a]["cut"], C["diffuse"][a]["cut"][0], C["smooth"][a]["cut"][0]]
        for x, h, c, l in zip(range(3), v, (GRAY, ORANGE, BLUE), ("式の値", "散る壁", "なめらかな壁")): ax.bar(x, h, .6, color=c, label=l); ax.text(x, h + top * .03, f"{h:.{nd}f}秒", ha="center", fontsize=10)
        for x, s in ((1, "diffuse"), (2, "smooth")): ax.errorbar(x, C[s][a]["cut"][0], yerr=err(C[s][a]["cut"]), color=INK, lw=1.2, capsize=3)
        ax.set_xticks(range(3), LAB); ax.set(ylim=(0, top), ylabel="縮む秒数", title=f"もとの面が{a}の部屋"); ax.legend(frameon=False, fontsize=9, loc="upper right")
    fig.suptitle("同じ12m²の板でも、縮む秒数は60倍あまり違う（左右で縦の目盛りが違う）", fontsize=13); fig.tight_layout()
    save(fig, "a3419_seconds_cut.png", SOURCE + "。8×6×3m。吸う割合0.8の板を床の4分の1に細かくまぜて貼る")

    fig, ax = plt.subplots(figsize=(9, 4.7)); g = np.arange(.2, 1.001, .01); k = lambda b: 1000 * (formula_add(ROOM, same((.4 * (S - AREA) + b * AREA) / S)) - formula_add(ROOM, same(.4)))
    ax.plot(g, [k(b) for b in g], color=GRAY, lw=2.2, label="式の値（足す形）"); W = {b: (C if b == .8 else out["other_boards"][str(b)]) for b in (.3, .5, .8, 1.0)}
    for s, c, m, l in (("diffuse", ORANGE, "o", "数えた値：散る壁"), ("smooth", BLUE, "s", "数えた値：なめらかな壁")): ax.plot(list(W), [-1000 * v[s]["0.4"]["cut"][0] for v in W.values()], m, color=c, ms=8, label=l)
    ax.axhline(0, color=INK, ls=":", lw=1.2); ax.axvline(.4, color=INK, ls=":", lw=1.2); ax.text(.405, -27, "板ともとの面が同じ0.4", fontsize=9); ax.annotate("0.3の板：\n響きが長くなる", (.3, k(.3)), xytext=(.215, 13.5), fontsize=9.5, ha="left")
    ax.set(xlabel="板の吸う割合", ylabel="響きの長さの変わり方（ミリ秒）", xlim=(.2, 1.03), ylim=(-33, 24)); ax.legend(frameon=False, fontsize=9.5, loc="upper right"); ax.set_title("もとの面が0.4の部屋では、0.4より弱い板を貼ると響きは長くなる"); save(fig, "a3419_weak_board.png", SOURCE + "。8×6×3m。12m²の板が、もとの面を置きかえる")

    fig, axs = plt.subplots(1, 2, figsize=(10.6, 4.4), sharey=True); t = np.arange(int(SEC / STEP)) * STEP
    for ax, (s, sc), c, n in zip(axs, KINDS, (BLUE, ORANGE), ("なめらかな壁", "散る壁")):
        for w, ls, l in (("before", "-", "貼る前"), ("after", "--", "板を貼ったあと")): ax.plot(t, curve[s, .05, w], color=c, ls=ls, lw=1.8, label=l)
        for y in (-5, -35): ax.axhline(y, color=INK, ls=":", lw=.8)
        ax.set(xlim=(0, 2.2), ylim=(-45, 2), xlabel="出してからの時間（秒）", title=n + f"：{C[s]['0.05']['before'][0]:.2f}→{C[s]['0.05']['after'][0]:.2f}秒"); ax.legend(frameon=False, fontsize=9.5, loc="lower left")
    axs[0].set_ylabel("残る音の強さ（デシベル）"); fig.suptitle("もとの面が0.05の部屋：同じ板でも、なめらかな壁だとあまり縮まない", fontsize=13); fig.tight_layout()
    save(fig, "a3419_decay.png", SOURCE + "。100回の平均。点線は5と35デシベル下。この間で響きの長さを読む")


if __name__ == "__main__":
    main()
