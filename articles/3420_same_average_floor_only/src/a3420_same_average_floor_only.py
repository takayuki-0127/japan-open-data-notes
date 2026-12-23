"""3420 吸う割合の平均が同じ0.25でも、全部の面が同じ部屋と床だけが吸う部屋とでは、壁で音が散るときの響きの長さは何%違うのか？（響きの長さ）

共通の場（場の種3417）を使う。吸う面の置き方と散り方を変え、平均をそろえた部屋と比べる。場面の乱数は使わない。
"""
import csv, json
import numpy as np
import matplotlib.pyplot as plt
from common import *

SOURCE = "出典：作成者が置いた架空の部屋（乱数の種 3417）"
REMAKES = (341701, 341702, 341703, 341704, 341705)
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


CASES = (("floor", ROOM, FLOOR, "8×6×3m：床だけ"), ("end_wall", ROOM, (.05, .8, .05, .05, .05, .05), "8×6×3m：縦の奥の壁だけ"), ("side_wall", ROOM, (.05, .05, .05, .8, .05, .05), "8×6×3m：横の奥の壁だけ"),
         ("floor_ceiling", ROOM, (.05,) * 4 + (.8, .8), "8×6×3m：床と天井"), ("long_floor", LONG, FLOOR, "20×4×3m：床だけ"), ("long_end_wall", LONG, (.05, .8, .05, .05, .05, .05), "20×4×3m：縦の奥の壁だけ"))


def pair(room, absorb, scatter, seed=FIELD_SEED):
    """平均をそろえて全部の面を同じにした部屋（a）と、片寄った部屋（b）"""
    m = mean_absorb(room, absorb); a, b = T(room, same(m), scatter, seed), T(room, absorb, scatter, seed)
    return {"mean_absorb": m, "even": mean_band(a), "uneven": mean_band(b), "diff_pct": pct(b, a), "add": formula_add(room, absorb), "left": formula_left(room, absorb)}, a, b


def hit_share(room, absorb, reps=20):
    """いつも散る部屋で、残っている強さのうち、よく吸う面（0.8）に当たる分の割合（%）。5〜35デシベル下がる間を10ミリ秒ごとに見て平均する。
    線の向きは共通の場と同じ乱数（はじめの reps 回）"""
    from common import _mix
    room, absorb = np.asarray(room), np.asarray(absorb); src = SRC_LONG if tuple(room) == LONG else SRC; bins = 300; hit = np.zeros((bins, 2)); lost = np.zeros(4000); strong = absorb > .5
    for r in range(reps):
        s = _mix(_mix(_mix(np.array([FIELD_SEED], np.uint64)) + np.uint64(r)) + np.arange(LINES, dtype=np.uint64)); n = np.arange(LINES)

        def draw():
            nonlocal s
            u = (_mix(s) >> np.uint64(11)) * 2.0 ** -53; s = s + np.uint64(0x9E3779B97F4A7C15); return u
        u, v = draw(), draw(); z = 1 - 2 * u; h = np.sqrt(1 - z * z); d = np.stack([h * np.cos(2 * np.pi * v), h * np.sin(2 * np.pi * v), z], 1)
        x = np.tile(np.asarray(src, float), (LINES, 1)); w = np.ones(LINES); t = np.zeros(LINES)
        while t.min() < 2.5:
            go = np.where(d > 0, (room - x) / d, np.where(d < 0, -x / d, 1e300)); a = go.argmin(1); go = go[n, a]; t = t + go / SPEED
            side = d[n, a] > 0; face = 2 * a + side; x = x + d * go[:, None]; x[n, a] = np.where(side, room[a], 0)
            i = np.minimum((t / .01).astype(int), bins - 1); hit[:, 0] += np.bincount(i, w, bins); hit[:, 1] += np.bincount(i, w * strong[face], bins)
            np.add.at(lost, np.minimum(np.ceil(t / STEP).astype(int), 3999), w * absorb[face]); w = w * (1 - absorb[face])
            draw(); h, g = draw(), draw(); d = np.empty_like(d); d[n, a] = np.where(side, -1, 1) * np.sqrt(1 - h)
            d[n, (a + 1) % 3] = np.sqrt(h) * np.cos(2 * np.pi * g); d[n, (a + 2) % 3] = np.sqrt(h) * np.sin(2 * np.pi * g)
    E = 1 - np.cumsum(lost) / (LINES * reps); y = 10 * np.log10(np.maximum(E, 1e-9)); lo, hi = int(np.argmax(y <= -5)) // 10, int(np.argmax(y <= -35)) // 10
    q = hit[lo:hi]; return {"by_area_pct": float(100 * faces(room)[strong].sum() / faces(room).sum()), "counted_pct": float(100 * (q[:, 1] / q[:, 0]).mean())}


def main():
    out = checked(); out["main"], a, b = pair(ROOM, FLOOR, DIFFUSE)
    out["by_scatter"] = {f"{sc:g}": pair(ROOM, FLOOR, sc)[0] for sc in (0., .1, .3, .5)}; out["by_scatter"]["1"] = out["main"]
    out["by_place"] = {k: out["main"] if k == "floor" else pair(r, ab, DIFFUSE)[0] for k, r, ab, _ in CASES}
    for k, r, ab, _ in CASES: out["by_place"][k] = {**out["by_place"][k], "hits_on_strong_face": hit_share(r, ab)}
    out["average_by_count"] = {"mean_of_six": float(np.mean(FLOOR)), "time": mean_band(T(ROOM, same(.175), DIFFUSE)), "add": formula_add(ROOM, same(.175))}
    out["remake"] = [{"seed": q, **{k: (v[0] if isinstance(v, tuple) else v) for k, v in pair(ROOM, FLOOR, DIFFUSE, q)[0].items() if k in ("even", "uneven", "diff_pct")}} for q in REMAKES]
    dump(out, "a3420_main.json"); P, Q = out["by_scatter"], out["by_place"]
    write(RES / "cases.csv", [{"case": k, "scatter": s, "mean_absorb": v["mean_absorb"], "even": v["even"][0], "uneven": v["uneven"][0], "diff_pct": v["diff_pct"][0], "low": v["diff_pct"][1], "high": v["diff_pct"][2]}
          for k, s, v in [("floor", s, v) for s, v in P.items()] + [(k, "1", v) for k, v in Q.items() if k != "floor"]])
    write(DATA / "runs.csv", [{"run": i + 1, "even": float(a[i]), "floor_only": float(b[i])} for i in range(REPS)])

    # 図
    fig, ax = plt.subplots(figsize=(8.8, 4.6)); t = np.arange(4000) * STEP; M = out["main"]
    ax.plot(t, -60 * t / M["add"], color=GRAY, lw=1.6, label=f"足す形の式（どちらの部屋も{M['add']:.3f}秒）"); ax.plot(t, -60 * t / M["left"], color=GRAY, lw=1.6, ls="--", label=f"残る割合の形の式（どちらの部屋も{M['left']:.3f}秒）")
    for ab, ls, l in ((same(.25), "-", f"全部の面が0.25（{M['even'][0]:.3f}秒）"), (FLOOR, (0, (1, 1)), f"床だけ0.8・ほか0.05（{M['uneven'][0]:.3f}秒）")): ax.plot(t, level(trace(ROOM, ab, DIFFUSE).mean(0))[0], color=ORANGE, ls=ls, lw=2.4, label=l)
    for y in (-5, -35): ax.axhline(y, color=INK, ls=":", lw=.8)
    ax.set(xlim=(0, .35), ylim=(-42, 1), xlabel="出してからの時間（秒）", ylabel="残る音の強さ（デシベル）"); ax.legend(frameon=False, fontsize=9.5, loc="upper right", bbox_to_anchor=(1, .83)); ax.set_title("壁で散るとき、平均0.25が同じでも床だけの部屋が先に下がる")
    save(fig, "a3420_decay.png", SOURCE + "。8×6×3m、100回の平均。細い点線は5と35デシベル下。この間で響きの長さを読む")

    fig, ax = plt.subplots(figsize=(9.2, 4.7)); K = ("0", "0.1", "0.3", "0.5", "1"); i = np.arange(5)
    for x, k in zip(i, K):
        c = BLUE if k == "0" else ORANGE if k == "1" else GREEN; v = P[k]; ax.bar(x - .2, v["even"][0], .38, color=c); ax.bar(x + .2, v["uneven"][0], .38, color="white", edgecolor=c, hatch="///", lw=1.6)
        ax.text(x - .2, v["even"][0] + .04, f"{v['even'][0]:.2f}", ha="center", fontsize=9, bbox=dict(fc="white", ec="none", pad=.6)); ax.text(x + .2, v["uneven"][0] + .04, f"{v['uneven'][0]:.2f}", ha="center", fontsize=9, bbox=dict(fc="white", ec="none", pad=.6)); ax.errorbar(x + .2, v["uneven"][0], yerr=err(v["uneven"]), color=INK, lw=1.2, capsize=2)
        ax.text(x, max(v["even"][0], v["uneven"][0]) + .2, f"{v['diff_pct'][0]:+.1f}%".replace("-", "−"), ha="center", fontsize=10.5, fontweight="bold")
    ax.axhline(M["add"], color=GRAY, lw=1.6, zorder=0); from matplotlib.patches import Patch; from matplotlib.lines import Line2D
    ax.legend(handles=[Patch(color=INK, alpha=.55, label="塗り：全部の面が0.25"), Patch(facecolor="white", edgecolor=INK, hatch="///", label="斜線：床だけ0.8・ほか0.05"), Patch(color=BLUE, label="なめらか"), Patch(color=GREEN, label="一部だけ散る"), Patch(color=ORANGE, label="いつも散る"), Line2D([], [], color=GRAY, lw=1.6, label="足す形の式")], frameon=False, fontsize=9, ncol=2, loc="upper right")
    ax.set_xticks(i, ["散らない\n（なめらか）", "10%だけ\n散る", "30%散る", "50%散る", "いつも散る"]); ax.set(ylabel="響きの長さ（秒）", ylim=(0, 3)); ax.set_title("床だけの部屋が短いのは、よく散るとき。散り方が減ると逆に長くなる")
    save(fig, "a3420_by_scatter.png", SOURCE + "。8×6×3m。太い数字は、床だけの部屋が何%長いか（負は短い）")

    fig, ax = plt.subplots(figsize=(9.2, 4.7)); y = np.arange(len(CASES))[::-1]; ax.axvline(0, color=INK, ls=":", lw=1.2)
    for z, (k, _, _, n) in zip(y, CASES):
        v = Q[k]["diff_pct"]; ax.barh(z, v[0], .5, color="white", edgecolor=INK, lw=1.4, label="片寄った部屋は、全部同じ部屋より何%長いか" if z == y[0] else None); ax.errorbar(v[0], z, xerr=err(v), color=INK, lw=1.2, capsize=3)
        ax.text(v[2] + .7 if v[0] > 0 else v[1] - .7, z, f"{v[0]:+.1f}%".replace("-", "−"), va="center", ha="left" if v[0] > 0 else "right", fontsize=10)
    ax.set_yticks(y, [f"{n}\n（平均{Q[k]['mean_absorb']:.3f}）" for k, _, _, n in CASES], fontsize=9.5); ax.set(xlabel="全部の面が同じ部屋との差（%）", xlim=(-22, 28), ylim=(-.6, 6.1)); ax.legend(frameon=False, fontsize=9.5, loc="upper right")
    ax.set_title("いつも散る壁でも、どの面が吸うかで長くも短くもなる"); save(fig, "a3420_by_place.png", SOURCE + "。よく吸う面0.8・ほか0.05。広さで重みを付けた平均をそろえて比べる。細い線は95%の幅")


if __name__ == "__main__":
    main()
