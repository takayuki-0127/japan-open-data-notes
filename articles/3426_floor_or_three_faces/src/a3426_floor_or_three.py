"""3426 吸う面の量を変えずに、床1面に集めるのと床と壁の3面に分けるのとで、なめらかな壁の部屋の響きの長さは何分の1になるのか？（響きの長さ）

共通の場（場の種3417）を使う。床1面の部屋と3面に分けた部屋を、同じ番号の回で対にして比べる。場面の乱数は使わない。
"""
import csv, json
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon
from common import (trace, read_time, level, formula_add, formula_left, mean_absorb, mean_band, boot_band, ratio_of_means, field_check, rounded, fast_lib,
                    FIELD_EXPECTED, FIELD_SEED, ROOM, SRC, FLOOR, SMOOTH, DIFFUSE, SPEED, STEP, REPS, RES, DATA, save, BLUE, ORANGE, GREEN, INK, LIGHT)

SOURCE = "出典：作成者が置いた架空の部屋（乱数の種 3417）"
REMAKES = (341701, 341702, 341703, 341704, 341705)
FEW = 40                                  # 確かめの表の回数


def mixed(share):
    """面ごとの、吸う0.8の面が占める割合 → 細かくまぜて貼ったときの吸う割合（残りは0.05）"""
    return tuple(.05 + .75 * v for v in share)


# 面の順：縦の手前18・縦の奥18・横の手前24・横の奥24・床48・天井48（m²）。どれも0.8の面は合計48m²
SHARE3 = (0, 16 / 18, 0, 16 / 24, 16 / 48, 0)
THREE = mixed(SHARE3)
OTHERS = {"floor_and_side": mixed((0, 0, 0, 24 / 24, 24 / 48, 0)), "floor_and_ceiling": mixed((0, 0, 0, 0, .5, .5)), "four_walls": mixed((48 / 84,) * 4 + (0, 0))}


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


def slow_check(**k):
    """numpy だけの版と C の版の答えの、いちばん大きい違い（400本・2回）"""
    a, b = (trace(seed=FIELD_SEED, lines=400, reps=2, slow=s, **k) for s in (False, True))
    return {"used_c": bool(fast_lib()), "largest_gap": float(np.abs(a - b).max())}


def times(absorb, way=SMOOTH, seed=FIELD_SEED, reps=FEW, cut=(5, 35), **k):
    return read_time(trace(ROOM, absorb, way, seed=seed, reps=reps, **k), *cut)


def lumped(way=SMOOTH, seed=FIELD_SEED):
    """0.8の面を、3つの面それぞれの端から1か所にまとめて貼る"""
    return times((.05,) * 6, way, seed, board=(.8,) * 6, boarded=SHARE3)


def pair(one, new):
    """床1面の長さ one は、置きかえた長さ new の何倍か（＝何分の1になるか）。その逆数も並べる"""
    n = min(len(one), len(new)); return {"sec": mean_band(new), "one_over": boot_band(ratio_of_means, one[:n], new[:n]), "times": boot_band(ratio_of_means, new[:n], one[:n])}


# ---- 別に書いた2つの作り（なめらかな壁だけ） ----
def turns(i):
    """写した部屋の番号 i までに、手前の面・奥の面に当たる回数"""
    m = np.abs(i); return np.where(i >= 0, m // 2, (m + 1) // 2), np.where(i >= 0, (m + 1) // 2, m // 2)


def straight(absorb, seconds=.5, nz=1000, na=600, dt=.01):
    """折り返さない線：向きを格子に並べ、まっすぐ進んだ先が何番目の写した部屋かで、当たった回数を出す（乱数なし）"""
    z = 1 - 2 * (np.arange(nz) + .5) / nz; a = 2 * np.pi * (np.arange(na) + .5) / na; h = np.sqrt(1 - z * z); R = 1 - np.asarray(absorb); T = np.arange(0, seconds, dt); out = []
    for t in T:
        c = SPEED * t; w = np.ones((1, 1))
        for k, q in enumerate((SRC[0] + c * h[:, None] * np.cos(a)[None], SRC[1] + c * h[:, None] * np.sin(a)[None], SRC[2] + c * z[:, None])):
            lo, hi = turns(np.floor(q / ROOM[k]).astype(int)); w = w * R[2 * k] ** lo * R[2 * k + 1] ** hi
        out.append(w.mean())
    return T, np.array(out)


def copied(absorb, seconds=.5, spots=20, bin=.005):
    """写した点：音を出す場所を面の向こうへ写し、20か所で聞いた強さを足す"""
    g = np.random.default_rng(1); reach = SPEED * seconds; R = 1 - np.asarray(absorb); L = np.array(ROOM); h = np.zeros(int(round(seconds / bin)))
    ix = [np.arange(-int(reach / l) - 2, int(reach / l) + 3) for l in L]; pos = [np.where(i % 2 == 0, i * l + s, (i + 1) * l - s) for i, l, s in zip(ix, L, SRC)]
    gain = [R[2 * k] ** turns(i)[0] * R[2 * k + 1] ** turns(i)[1] for k, i in enumerate(ix)]
    for p in g.random((spots, 3)) * L:
        yz = ((pos[1] - p[1])[:, None] ** 2 + (pos[2] - p[2])[None] ** 2).ravel(); gy = (gain[1][:, None] * gain[2][None]).ravel()
        for x, gx in zip(pos[0] - p[0], gain[0]):
            r = x * x + yz; ok = (r < reach ** 2) & (gy * gx > 1e-13); h += np.bincount((np.sqrt(r[ok]) / SPEED / bin).astype(int), gx * gy[ok] / r[ok], minlength=len(h))[:len(h)]
    return np.arange(len(h)) * bin + bin / 2, h / (4 * np.pi * spots) * np.prod(L) / (SPEED * bin)     # 1点の強さ→部屋全体の強さ


def read_curve(t, E):
    g = np.arange(0, t[-1], STEP); y = np.interp(g, t, 10 * np.log10(E)); k = (y <= -5) & (y >= -35)
    return float(-60 / np.polyfit(g[k], y[k], 1)[0])


# ---- 見取り図 ----
def flat(p):
    """縦x・横y・高さzの点を、斜めから見た図の点にする"""
    x, y, z = p; return (x + .55 * y, .45 * y + z)


def sketch(ax, tiles, title):
    X, Y, Z = ROOM; g = np.random.default_rng(3426)
    spots = {"floor": [((i, j, 0), (i + 1, j, 0), (i + 1, j + 1, 0), (i, j + 1, 0)) for i in range(8) for j in range(6)],
             "side": [((i, Y, k), (i + 1, Y, k), (i + 1, Y, k + 1), (i, Y, k + 1)) for i in range(8) for k in range(3)],
             "end": [((X, j, k), (X, j + 1, k), (X, j + 1, k + 1), (X, j, k + 1)) for j in range(6) for k in range(3)]}
    for face, cells in spots.items():
        on = set(g.permutation(len(cells))[:tiles.get(face, 0)].tolist())
        for n, c in enumerate(cells): ax.add_patch(Polygon([flat(p) for p in c], fc=LIGHT if n in on else "white", ec=INK, lw=.5, hatch="///" if n in on else None))
    for a, b in (((0, 0, 0), (0, 0, Z)), ((0, 0, Z), (0, Y, Z)), ((0, Y, Z), (X, Y, Z)), ((0, 0, Z), (X, 0, Z)), ((X, 0, Z), (X, Y, Z)), ((X, 0, 0), (X, 0, Z)), ((0, Y, 0), (0, Y, Z))): ax.plot(*zip(flat(a), flat(b)), color=INK, lw=1)
    ax.set_title(title, fontsize=12); ax.set(xlim=(-.4, 12), ylim=(-1.1, 6.2), aspect="equal"); ax.axis("off")


def main():
    out = checked(); out["slow_check"] = slow_check(room=ROOM, absorb=(.05,) * 6, scatter=SMOOTH, board=(.8,) * 6, boarded=SHARE3)
    out["layout"] = {"three_faces_absorb": list(THREE), "mean_absorb": {"floor": mean_absorb(ROOM, FLOOR), "three": mean_absorb(ROOM, THREE), **{k: mean_absorb(ROOM, v) for k, v in OTHERS.items()}}, "formula_add_sec": formula_add(ROOM, THREE), "formula_left_sec": formula_left(ROOM, THREE)}
    E, H = trace(ROOM, FLOOR, SMOOTH, seed=FIELD_SEED), trace(ROOM, THREE, SMOOTH, seed=FIELD_SEED); a, b = read_time(E), read_time(H); out["main"] = {"floor_sec": mean_band(a), **pair(a, b)}
    out["read_cut_one_over"] = {"%d-%d" % c: boot_band(ratio_of_means, read_time(E[:FEW], *c), read_time(H[:FEW], *c)) for c in ((0, 10), (5, 25), (5, 65))}
    out["remake"] = [{"seed": s, "floor_sec": mean_band(p), **pair(p, q)} for s in REMAKES for p, q in [(times(FLOOR, SMOOTH, s, REPS), times(THREE, SMOOTH, s, REPS))]]
    out["other_ways_three_sec"] = {"straight": read_curve(*straight(THREE)), "copied": read_curve(*copied(THREE))}
    out["by_scatter"] = {}
    for way in (.1, .3, DIFFUSE): p = times(FLOOR, way); out["by_scatter"][str(way)] = {"floor_sec": mean_band(p), **pair(p, times(THREE, way))}
    out["other_splits"] = {k: pair(a, times(v)) for k, v in OTHERS.items()}
    out["lumped"] = {"smooth": pair(a, lumped()), "diffuse": pair(times(FLOOR, DIFFUSE), lumped(DIFFUSE))}
    out["check_remake"] = [{"seed": s, "lumped_smooth": pair(times(FLOOR, SMOOTH, s), lumped(SMOOTH, s)), "diffuse": pair(times(FLOOR, DIFFUSE, s), times(THREE, DIFFUSE, s))} for s in REMAKES]
    dump(out, "a3426_main.json")
    S, O, L = out["by_scatter"], out["other_splits"], out["lumped"]
    rows = [("床と壁の3面（主）", "smooth", REPS, out["main"]), ("3面の端から1か所にまとめる", "smooth", FEW, L["smooth"]), ("壁4面だけ", "smooth", FEW, O["four_walls"]), ("床と横の壁の2面", "smooth", FEW, O["floor_and_side"]), ("床と天井に半分ずつ", "smooth", FEW, O["floor_and_ceiling"]),
            ("床と壁の3面・10%散る", "10%", FEW, S["0.1"]), ("床と壁の3面・30%散る", "30%", FEW, S["0.3"]), ("床と壁の3面・いつも散る", "diffuse", FEW, S["1.0"])]
    write(RES / "by_layout.csv", [{"layout": n, "walls": w, "runs": k, "sec": v["sec"][0], "one_over": v["one_over"][0], "low": v["one_over"][1], "high": v["one_over"][2]} for n, w, k, v in rows])
    write(DATA / "runs.csv", [{"run": i + 1, "floor": float(a[i]), "three_faces": float(b[i])} for i in range(REPS)])
    P, Q = level(E.mean(0))[0], level(H.mean(0))[0]; write(DATA / "fall_curves.csv", [{"sec": i * STEP, "floor": float(P[i]), "three_faces": float(Q[i])} for i in range(0, 2001, 10)])

    # 図
    fig, axs = plt.subplots(1, 2, figsize=(10.8, 3.6)); sketch(axs[0], {"floor": 48}, "床1面に48m²"); sketch(axs[1], {"floor": 16, "side": 16, "end": 16}, "床と壁2枚に16m²ずつ")
    axs[0].text(5.6, -.9, "斜線＝吸う割合0.8の面。白＝0.05", ha="center", fontsize=9); axs[1].text(5.6, -.9, "計算では、面の中で細かくまざっていると置く", ha="center", fontsize=9)
    fig.tight_layout(); save(fig, "a3426_layout.png", "出典：作成者が置いた架空の部屋（8×6×3m）。1ますは1m²。右の斜線の並びは、まざり方を示す例")

    fig, ax = plt.subplots(figsize=(8.8, 4.5)); t = np.arange(2001) * STEP
    ax.plot(t, P[:2001], color=BLUE, lw=1.8, label=f"床1面に集める（{out['main']['floor_sec'][0]:.3f}秒）"); ax.plot(t, np.where(Q > -75, Q, np.nan)[:2001], color=BLUE, ls="--", lw=1.8, label=f"3面に分ける（{out['main']['sec'][0]:.3f}秒）")
    for y in (-5, -35): ax.axhline(y, color=INK, ls=":", lw=1)
    ax.text(1.98, -9.5, "点線の間（5〜35）で読む", fontsize=9, ha="right"); ax.set(xlabel="出した時からの秒数", ylabel="音の強さ（デシベル。出した瞬間が0）", xlim=(0, 2), ylim=(-60, 2)); ax.legend(frameon=False, fontsize=9, loc="lower right", bbox_to_anchor=(1, .02))
    ax.set_title("なめらかな壁：3面に分けると、床1面のときのゆっくりした下がりが消える"); save(fig, "a3426_fall.png", SOURCE + "。4,000本を100回計算し直した平均の下がり方")

    fig, ax = plt.subplots(figsize=(9.2, 5)); y = np.arange(len(rows))[::-1]; col = {"smooth": (BLUE, "なめらかな壁"), "10%": (GREEN, "一部だけ散る壁"), "30%": (GREEN, None), "diffuse": (ORANGE, "いつも散る壁")}; seen = set()
    for q, (n, w, k, v) in zip(y, rows):
        c, lab = col[w]; ax.barh(q, v["one_over"][0], .62, color=c, label=lab if lab and lab not in seen else None); seen.add(lab); ax.hlines(q, *v["one_over"][1:], color=INK, lw=1.4)
        ax.text(max(v["one_over"][2], 1) + .1, q, f"{v['one_over'][0]:.2f}分の1" if v["one_over"][0] > 1 else f"{v['times'][0]:.2f}倍に延びる", va="center", fontsize=9.5)
    ax.axvline(1, color=INK, ls=":", lw=1.2, label="床1面と同じ長さ"); ax.set_yticks(y, [r[0] for r in rows]); ax.set(xlabel="響きの長さが、床1面に集めたときの何分の1になるか（1より左は延びる）", xlim=(0, 7.8)); ax.legend(frameon=False, fontsize=9, loc="lower right")
    ax.set_title("分け方と壁の散り方で、縮み方は大きく変わり、延びることもある"); save(fig, "a3426_cases.png", SOURCE + "。吸う割合0.8の面はどれも48m²。いちばん上は100回、ほかは40回")


if __name__ == "__main__":
    main()
