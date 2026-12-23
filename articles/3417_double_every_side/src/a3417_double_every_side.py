"""3417 部屋の縦・横・高さを全部2倍にすると、広さから出す式の響きの長さは何倍になるのか？（響きの長さ）

共通の場（場の種3417）を使う。式の倍率を出し、縦・横・高さの一部だけを2倍にした部屋も数えて並べる。場面の乱数は使わない。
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


BIG = {"all": (16., 12., 6.), "length_width": (16., 12., 3.), "height": (8., 6., 6.), "length": (16., 6., 3.)}
NAMES = {"all": "縦・横・高さを\n全部2倍", "length_width": "縦と横だけ\n2倍", "height": "高さだけ\n2倍", "length": "縦だけ\n2倍"}
start = lambda k: tuple(2 * v for v in SRC) if k == "all" else SRC       # 全部2倍のときだけ、出す場所も2倍の位置


def main():
    out = checked(); base = {s: T(ROOM, EVEN, sc) for s, sc in KINDS}; run = {}
    out["base"] = {"add": formula_add(ROOM, EVEN), "left": formula_left(ROOM, EVEN), **{s: mean_band(v) for s, v in base.items()}}
    out["rooms"] = {}
    for k, r in BIG.items():
        v = {"room": r, "volume": float(np.prod(r)), "faces": float(faces(r).sum()), "add": formula_add(r, EVEN), "left": formula_left(r, EVEN)}
        v["add_times"] = v["add"] / out["base"]["add"]; v["left_times"] = v["left"] / out["base"]["left"]
        for s, sc in KINDS:
            run[k, s] = x = T(r, EVEN, sc, src=start(k)); v[s] = mean_band(x); v[s + "_times"] = boot_band(ratio_of_means, x, base[s])
        out["rooms"][k] = v
    out["times_by_absorb"] = {str(a): {k: formula_add(r, same(a)) / formula_add(ROOM, same(a)) for k, r in BIG.items()} for a in (.05, .2, .4, .6)}
    out["remake"] = []
    for q in REMAKES:
        g = {"seed": q}
        for s, sc in KINDS:
            b = T(ROOM, EVEN, sc, q)
            for k in ("all", "length_width"): g[f"{k}_{s}_times"] = float(T(BIG[k], EVEN, sc, q, src=start(k)).mean() / b.mean())
        out["remake"].append(g)
    out["straight"] = {"base": straight_view(ROOM, EVEN, SRC, .6), **{k: straight_view(r, EVEN, start(k), 1.2) for k, r in BIG.items()}}
    for k in BIG: out["straight"][k]["times"] = out["straight"][k]["time"] / out["straight"]["base"]["time"]
    dump(out, "a3417_main.json"); R = out["rooms"]
    write(RES / "times.csv", [{"room": k, **{c: float(v[c]) for c in ("volume", "faces", "add", "left", "add_times", "left_times")}, **{f"{s}{t}": v[s + t][0] for t in ("", "_times") for s, _ in KINDS}} for k, v in R.items()])
    write(DATA / "runs.csv", [{"run": i + 1, **{f"base_{s}": float(base[s][i]) for s, _ in KINDS}, **{f"{k}_{s}": float(run[k, s][i]) for k in BIG for s, _ in KINDS}} for i in range(REPS)])

    # 図
    fig, ax = plt.subplots(figsize=(9, 4.6)); i = np.arange(4)
    ax.bar(i - .27, [v["add_times"] for v in R.values()], .25, color=GRAY, label="式の値（式で決まる）")
    for j, (s, c, l) in enumerate((("diffuse", ORANGE, "数えた値：散る壁"), ("smooth", BLUE, "数えた値：なめらかな壁"))):
        ax.bar(i + .27 * j, [v[s + "_times"][0] for v in R.values()], .25, color=c, label=l)
        for a, v in zip(i, R.values()): ax.errorbar(a + .27 * j, v[s + "_times"][0], yerr=err(v[s + "_times"]), color=INK, lw=1.2, capsize=2)
    for a, v in zip(i, R.values()):
        for x, t in ((-.27, v["add_times"]), (0, v["diffuse_times"][0]), (.27, v["smooth_times"][0])): ax.text(a + x, t + .04, f"{t:.2f}", ha="center", fontsize=9)
    ax.axhline(1, color=INK, ls=":", lw=1); ax.set_xticks(i, [NAMES[k] for k in BIG]); ax.set(ylabel="もとの8×6×3mの部屋の何倍か", ylim=(0, 2.55)); ax.legend(frameon=False, fontsize=9, ncol=3, loc="upper center")
    ax.set_title("2倍になるのは全部を2倍にしたとき。一部だけなら倍率は変わる"); save(fig, "a3417_times.png", SOURCE + "。全部の面の吸う割合0.2。点線は1倍（変わらない）", y=-.01)

    fig, axs = plt.subplots(1, 2, figsize=(10.6, 4.4), sharey=True); t = np.arange(4000) * STEP
    for ax, (s, sc), c, l in zip(axs, KINDS, (BLUE, ORANGE), ("なめらかな壁", "散る壁")):
        for r, src, ls, n in ((ROOM, SRC, "-", "もとの8×6×3m"), (BIG["length_width"], SRC, "--", "16×12×3m（縦と横だけ2倍）"), (BIG["all"], start("all"), ":", "16×12×6m（全部2倍）")):
            ax.plot(t, level(trace(r, EVEN, sc, src=src).mean(0))[0], color=c, ls=ls, lw=1.8, label=n)
        for y in (-5, -35): ax.axhline(y, color=INK, ls=":", lw=.8)
        ax.set(xlim=(0, 1), ylim=(-62, 2), xlabel="出してからの時間（秒）", title=l); ax.legend(frameon=False, fontsize=9, loc="lower left")
    axs[0].set_ylabel("残る音の強さ（デシベル）"); axs[1].text(.985, -4.4, "−5デシベル", ha="right", fontsize=8.5); axs[1].text(.985, -34.4, "−35デシベル", ha="right", fontsize=8.5)
    fig.suptitle("縦と横だけ2倍にした部屋は、なめらかな壁だと全部2倍に近い下がり方になる", fontsize=13); fig.tight_layout()
    save(fig, "a3417_decay.png", SOURCE + "。吸う割合0.2、100回の平均。点線の間（5〜35デシベル）で響きの長さを読む")

    S = out["straight"]; K = ("base", "length_width", "height", "length", "all"); L = ("もと\n8×6×3m", "縦と横だけ\n16×12×3m", "高さだけ\n8×6×6m", "縦だけ\n16×6×3m", "全部\n16×12×6m")
    fig, ax = plt.subplots(figsize=(8.8, 4.4)); i = np.arange(5); ax.bar(i, [S[k]["flat_share_at20db_pct"] for k in K], .55, color=BLUE, label="20デシベル下がった時に残る強さのうち、水平に近い線の分")
    for a, k in zip(i, K): ax.text(a, S[k]["flat_share_at20db_pct"] + 1.5, f"{S[k]['flat_share_at20db_pct']:.1f}%", ha="center", fontsize=10)
    ax.axhline(S["base"]["flat_share_start_pct"], color=INK, ls=":", lw=1.3, label=f"出した時の割合（{S['base']['flat_share_start_pct']:.1f}%）"); ax.set_xticks(i, L); ax.set(ylabel="水平から20度以内の線の割合（%）", ylim=(0, 112)); ax.legend(frameon=False, fontsize=9, loc="upper right")
    ax.set_title("なめらかな壁では、平たい部屋ほど水平に近い線があとに残る"); save(fig, "a3417_flat_lines.png", "出典：作成者が置いた架空の部屋。向きを格子で並べた別の計算（乱数なし）。吸う割合0.2")


if __name__ == "__main__":
    main()
