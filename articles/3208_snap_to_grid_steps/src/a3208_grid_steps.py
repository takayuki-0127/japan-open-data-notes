"""3208 点をマス目に合わせて縦と横の動きだけで長さを足すと、曲がった線では同じ長さの物差しの何倍になり、マスを大きくするとどう変わるのか（曲がった線の長さ）

線ごとに向きとマス目の置き場所をでたらめにし（場面の種3208）、点を全部いちばん近い角へ移す。
足した長さのうち、行って戻る動きの分がどれだけあるかを数える。
"""
import json
import numpy as np
import matplotlib.pyplot as plt
from common import *

NO = 3208
SRC = "出典：作成者が置いた架空の曲がった線（乱数の種 3201）。"
REMAKE = (320101, 320102, 320103, 320104, 320105)      # 線を作り直すときの種
LAYS = (("主な線（強さ0.22・11段）", {}), ("弱い線（強さ0.12）", dict(strength=WEAK)), ("細かいほど弱い線", dict(fade=FADE)),
        ("強さ0.17", dict(strength=.17)), ("強さ0.27", dict(strength=.27)), ("10段", dict(levels=10)),
        ("12段（1,000本）", dict(levels=12, lines=1000)), ("11段の同じ1,000本", dict(lines=1000)))


def show(v, nd=1):
    """図の数字（四捨五入）"""
    return f"{round_half_up(round(v, 9), nd):.{nd}f}"


def pct(t):
    """割合の［値, 下, 上］を%にする"""
    return [100 * float(v) for v in t]


def share(t):
    """組の割合の［値, 下, 上］を%にする。幅は0と100で止める"""
    return [100 * float(t[0]), max(100 * float(t[1]), 0.0), min(100 * float(t[2]), 100.0)]


def flat(name, m):
    """［値, 下, 上］を csv の3列に広げる"""
    return {name: m[0], name + "_lo": m[1], name + "_hi": m[2]}


def write_csv(path, rows):
    ks = list(rows[0])
    with open(path, "w", encoding="utf-8") as h:
        h.write(",".join(ks) + "\n")
        for r in rows:
            h.write(",".join(f"{r[k]:.6f}" if isinstance(r[k], float) else str(r[k]) for k in ks) + "\n")


def check_field():
    """共通の場の確かめの値と照らす"""
    raw = field_check(); got = rounded(raw)
    return {"expected": FIELD_EXPECTED, "got": got, "got_raw": raw, "all_equal": got == FIELD_EXPECTED}


def err(rows, key):
    """棒や点に付ける幅の線（下と上の長さ）"""
    return np.maximum(np.array([[r[key] - r[key + "_lo"] for r in rows], [r[key + "_hi"] - r[key] for r in rows]]), 0)


def self_cross(X):
    """線が自分と交わる所の数（線ごと）。となり合わない2つの線分の組を全部調べる"""
    out = []
    for P in X:
        a, d = P[:-1], np.diff(P, axis=0); n = len(a); k = 0
        for s in range(0, n, 256):
            w = a[None] - a[s:s + 256, None]; e = d[s:s + 256, None]
            den = e[..., 0] * d[:, 1] - e[..., 1] * d[:, 0]
            with np.errstate(all="ignore"):
                t = (w[..., 0] * d[:, 1] - w[..., 1] * d[:, 0]) / den; u = (w[..., 0] * e[..., 1] - w[..., 1] * e[..., 0]) / den
            far = np.arange(n)[None] >= np.arange(s, min(s + 256, n))[:, None] + 2
            k += int(((t > 0) & (t < 1) & (u > 0) & (u < 1) & far).sum())
        out.append(k)
    return np.array(out)


def crossing_rows():
    """最初の30本で、自分と交わる線の数と、1本あたりの交わりの数"""
    out = []
    for name, v in LAYS[:3]:
        c = self_cross(make_lines(lines=30, **v)); out.append({"lay": name, "lines": 30, "crossing_lines": int((c > 0).sum()), "mean_crossings": float(c.mean())})
    c = self_cross(make_lines(lines=30)[:, ::16])
    out.append({"lay": "主な線を16個に1個の点で見る", "lines": 30, "crossing_lines": int((c > 0).sum()), "mean_crossings": float(c.mean())})
    return out


CELLS = (5, 10, 20, 50)      # マスの大きさ（物差しの長さと同じ）


def turn(X):
    """線ごとにでたらめな向きに回し、マス目の置き場所もでたらめにする（場面の種3208。置き場所はマスの大きさに対する割合）。
    乱数は2,000本分を引き、線が少ないときは前から使う"""
    g = np.random.default_rng(NO); t = 2 * np.pi * g.random(LINES)[:len(X)]; o = g.random((LINES, 1, 2))[:len(X)]; c, s = np.cos(t)[:, None], np.sin(t)[:, None]
    return np.stack([c * X[..., 0] - s * X[..., 1], s * X[..., 0] + c * X[..., 1]], -1), o


def cell(X, o, m):
    """点にいちばん近いマス目の角の番号"""
    return np.floor(X / m + o + .5).astype(np.int64)


def grid(X, o, m):
    """点をいちばん近いマス目の角へ移し、縦と横の動きを足した長さ（線ごと）"""
    return m * np.abs(np.diff(cell(X, o, m), axis=1)).sum((1, 2)).astype(float)


def unback(q):
    """1本の角の並びから、行ってすぐ元の角へ戻る動きを、なくなるまで消したあとの並び"""
    st = []
    for p in q[np.r_[True, (np.diff(q, axis=0) != 0).any(1)]].tolist():
        if len(st) > 1 and st[-2] == p: st.pop()
        else: st.append(p)
    return np.array(st)


def forward(X, o, m):
    """行って戻る動きを消したあとの、縦と横の動きを足した長さ（線ごと）"""
    return np.array([m * float(np.abs(np.diff(unback(q), axis=0)).sum()) for q in cell(X, o, m)])


def measure(X, o, T, m):
    """マスの大きさ m での値をまとめる"""
    R = ruler(X, m); G = grid(X, o, m); F = forward(X, o, m)
    return {"cell": m, "grid_mean": float(G.mean()), "forward_mean": float(F.mean()), "ruler_mean": float(R.mean()), "true_mean": float(T.mean()),
            **flat("over_ruler", ratio_band(G, R)), **flat("over_true", ratio_band(G, T)), **flat("back_pct", pct(ratio_band(G - F, G))),
            **flat("fwd_over_ruler", ratio_band(F, R)), **flat("fwd_over_true", ratio_band(F, T))}


def measures(X0, cells=(5, 20)):
    X, o = turn(X0); T = length(X0)
    return [measure(X, o, T, m) for m in cells]


def main():
    out = {"field_check": check_field(), "formula": 4 / np.pi}
    X0 = make_lines(); out["cells"] = measures(X0, CELLS); X, o = turn(X0)
    b = {r["cell"]: r for r in out["cells"]}; g5, g20, r5, r20 = grid(X, o, 5), grid(X, o, 20), ruler(X, 5), ruler(X, 20)
    out["main"] = {"cell5_over_ruler": [b[5]["over_ruler"], b[5]["over_ruler_lo"], b[5]["over_ruler_hi"]], "cell20_over_ruler": [b[20]["over_ruler"], b[20]["over_ruler_lo"], b[20]["over_ruler_hi"]],
                   "back5_pct": [b[5]["back_pct"], b[5]["back_pct_lo"], b[5]["back_pct_hi"]], "back20_pct": [b[20]["back_pct"], b[20]["back_pct_lo"], b[20]["back_pct_hi"]],
                   "cell20_over_cell5": list(ratio_band(g20, g5)), "ruler20_over_ruler5": list(ratio_band(r20, r5))}
    # ---- まっすぐな線（同じ向きと置き場所） ----
    S0 = np.stack([np.linspace(0, 1, X.shape[1]) * SPAN, np.zeros(X.shape[1])], -1)[None].repeat(LINES, 0); S = turn(S0)[0]; st = []
    for m in CELLS:
        G, F = grid(S, o, m), forward(S, o, m); st.append({"cell": m, **flat("over_true", mean_band(G / SPAN)), "back_total": float((G - F).sum())})
    out["straight"] = st
    # ---- 物差しで置いた点だけをマスに合わせる ----
    pts = []
    for m in CELLS:
        P = walk(X, m, True)[2]; R = ruler(X, m); G, F = grid(P, o, m), forward(P, o, m)
        pts.append({"cell": m, **flat("over_ruler", ratio_band(G, R)), **flat("back_pct", pct(ratio_band(G - F, G)))})
    out["ruler_points"] = pts
    # ---- 素朴な数え方との照らし合わせ（3本） ----
    d = 0.
    for i in range(3):
        for m in CELLS:
            s, last, path = 0., None, []
            for x, y in X[i]:
                p = tuple(int(np.floor(v / m + w + .5)) for v, w in zip((x, y), o[i, 0]))
                if last is not None: s += m * (abs(p[0] - last[0]) + abs(p[1] - last[1]))
                if p != last: path.append(p)
                last = p
            while True:                                     # 「行ってすぐ戻る」を1つずつ探して消す
                j = next((j for j in range(len(path) - 2) if path[j] == path[j + 2]), None)
                if j is None: break
                del path[j + 1:j + 3]
            u = m * sum(abs(a[0] - c[0]) + abs(a[1] - c[1]) for a, c in zip(path[:-1], path[1:]))
            d = max(d, abs(s - grid(X[i:i + 1], o[i:i + 1], m)[0]), abs(u - forward(X[i:i + 1], o[i:i + 1], m)[0]))
    out["check_naive"] = d
    # ---- 置き方と作り直し ----
    out["robust"] = [{"lay": name, "lines": v.get("lines", LINES), **r} for name, v in LAYS for r in measures(make_lines(**v))]
    out["remake"] = [{"seed": z, **r} for z in REMAKE for r in measures(make_lines(z))]; out["crossing"] = crossing_rows()

    with open(RES / "a3208_main.json", "w", encoding="utf-8") as h:
        json.dump(out, h, ensure_ascii=False, indent=1)
    for k in ("cells", "straight", "ruler_points", "robust", "remake"):
        write_csv(RES / f"{k}.csv", out[k])
    T = length(X0); f5, f20 = forward(X, o, 5), forward(X, o, 20)
    write_csv(DATA / "line_lengths.csv", [{"line": i + 1, "true": float(T[i]), "ruler5": float(r5[i]), "cell5": float(g5[i]), "cell5_no_back": float(f5[i]),
                                           "ruler20": float(r20[i]), "cell20": float(g20[i]), "cell20_no_back": float(f20[i])} for i in range(LINES)])

    # ---- 図1：線の一部をマス目に合わせる ----
    fig, axes = plt.subplots(1, 2, figsize=(9.8, 5.6), sharex=True, sharey=True); m = 10; s = slice(1460, 1611); P = X[0, s] / m + o[0]; q = cell(X[:1], o[:1], m)[0, s]; u = unback(q)
    def steps(Q):                                           # 斜めの動きは横→縦の順に描く
        z = [Q[0]]
        for a in Q[1:]: z += [np.array([a[0], z[-1][1]]), a]
        return np.array(z, float)
    for ax, Q, tt in ((axes[0], q, "点を全部、いちばん近い角へ移す"), (axes[1], u, "行って戻る動きを消す")):
        Z = steps(Q); n = int(np.abs(np.diff(Q, axis=0)).sum()); ax.plot(*P.T, color=INK, lw=.8, label="元の線")
        ax.plot(*Z.T, "-", color=BROWN, lw=2.4, alpha=.9, label="縦と横だけの動き")
        if Q is q:
            seen = {}
            for a, c in zip(Z[:-1], Z[1:]):
                if (a != c).any(): k = tuple(sorted((tuple(a), tuple(c)))); seen[k] = seen.get(k, 0) + 1
            for (a, c), k in seen.items():
                if k > 1: ax.text((a[0] + c[0]) / 2 + .06, (a[1] + c[1]) / 2 + .06, f"{k}回", fontsize=9.5, color=INK, bbox=dict(facecolor="white", edgecolor="none", pad=.6, alpha=.85), zorder=6)
        ax.set_title(f"{tt}\n動きは{n}マス分", fontsize=11.5); ax.set_aspect("equal")
        lo, hi = np.floor(np.minimum(P.min(0), q.min(0)) - .5), np.ceil(np.maximum(P.max(0), q.max(0)) + .5)
        ax.set_xticks(np.arange(lo[0], hi[0] + 1)); ax.set_yticks(np.arange(lo[1], hi[1] + 1)); ax.grid(color="#dddddd", lw=.7); ax.tick_params(labelbottom=False, labelleft=False, length=0)
    axes[0].legend(frameon=False, fontsize=9, loc="upper center", bbox_to_anchor=(.5, -.02), ncol=2)
    save(fig, "a3208_example.png", SRC + "1本目の線の1,461〜1,611番目の点（行って戻る動きの多い所）、マスの大きさ10。「2回」などは同じ辺を通った回数", y=.0)
    # ---- 図2：足した長さの中身 ----
    c = out["cells"]; x = np.arange(len(c)); fig, ax = plt.subplots(figsize=(8.4, 5)); f = np.array([r["forward_mean"] for r in c]); a = np.array([r["grid_mean"] for r in c]); r = [k["ruler_mean"] for k in c]
    ax.bar(x, f, color=BROWN, width=.55, label="行って戻る動きを消した長さ"); ax.bar(x, a - f, bottom=f, color="white", edgecolor=BROWN, linewidth=1.5, width=.55, label="行って戻る動きの分")
    ax.plot(x, r, "D", color=BLUE, ms=8, label="同じ長さの物差しで測った長さ"); ax.axhline(c[0]["true_mean"], color=INK, ls=":", lw=1.2, label="本当の長さ")
    for i, k in enumerate(c): ax.text(i, (f[i] + a[i]) / 2, show(k["back_pct"], 2) + "%", ha="center", va="center", fontsize=10, bbox=dict(facecolor="white", edgecolor="none", pad=1), zorder=6); ax.text(i, a[i] + 40, show(a[i], 1), ha="center", fontsize=9.5)
    ax.set_xticks(x); ax.set_xticklabels([f"マス{m}" for m in CELLS]); ax.set_ylim(0, 4400); ax.set_ylabel("線1本の長さの平均（%は、足した長さのうちの割合）", fontsize=10); ax.legend(frameon=False, fontsize=9, loc="upper center", ncol=2)
    ax.set_title("足した長さはほぼ同じでも、行って戻る動きの分が増えていく"); save(fig, "a3208_back_and_forth.png", SRC + "2,000本の平均。向きとマス目の置き場所はでたらめ（乱数の種 3208）")
    # ---- 図3：何倍か ----
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.8), sharey=True)
    for ax, k1, k2, tt in ((axes[0], "over_ruler", "fwd_over_ruler", "同じ長さの物差しの何倍か"), (axes[1], "over_true", "fwd_over_true", "本当の長さの何倍か")):
        ax.plot(x, [k[k1] for k in c], "o-", color=BROWN, lw=1.8, label="点を全部移して足した長さ"); ax.plot(x, [k[k2] for k in c], "o--", color=BROWN, mfc="white", lw=1.5, label="行って戻る動きを消した長さ")
        ax.axhline(out["formula"], color=GRAY, lw=1.5, label="式の値（まっすぐな線の平均）"); ax.set_title(tt, fontsize=12); ax.set_xticks(x); ax.set_xticklabels([f"マス{m}" for m in CELLS]); ax.set_ylim(0, 2.6); ax.set_xlim(-.4, 3.4)
        for i, k in enumerate(c):
            ax.text(i, k[k1] + .07, show(k[k1], 3), ha="center", fontsize=9)
            ax.text(i, k[k2] + (-.17 if k2 == "fwd_over_true" else (.07 if i == 0 else -.17)), show(k[k2], 3), ha="center", fontsize=9)
    axes[0].set_ylabel("倍"); axes[0].legend(frameon=False, fontsize=9, loc="lower left"); fig.suptitle("何と比べるかで、マスを大きくしたときの読みが変わる", y=1.0)
    save(fig, "a3208_ratio.png", SRC + "2,000本の長さの合計どうしの割り算")


if __name__ == "__main__":
    main()
