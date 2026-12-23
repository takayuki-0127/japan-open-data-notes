"""3421 床だけが吸う8×6×3の部屋で、壁がなめらかなときの響きの長さは、壁で音が散るときの何倍で、式の値からはどちらがどちら向きに外れるのか？（響きの長さ）

共通の場（場の種3417）を使う。場面の乱数は使わない。
"""
import csv, json
import numpy as np
import matplotlib.pyplot as plt
from common import *

SOURCE = "出典：作成者が置いた架空の部屋（乱数の種 3417）"
REMAKES = (341701, 341702, 341703, 341704, 341705)     # 場の作り直し5通り
CHECK_REPS = 40                                        # 確かめの表の計算し直しの回数


def write(path, rows):
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, lineterminator="\n"); w.writerow(rows[0].keys())
        for r in rows:
            w.writerow([f"{v:.6f}" if isinstance(v, float) else v for v in r.values()])


def six(v):
    """results に書く値を小数6桁にそろえる"""
    if isinstance(v, dict): return {k: six(x) for k, x in v.items()}
    if isinstance(v, (list, tuple)): return [six(x) for x in v]
    return round_half_up(v, 6) if isinstance(v, float) else v


def dump(out, name):
    with open(RES / name, "w", encoding="utf-8") as f:
        json.dump(six(out), f, ensure_ascii=False, indent=1)


def checked():
    got = rounded(field_check())
    return {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}


def t(v, nd=3): return f"{round_half_up(v, nd):,.{nd}f}"
def sg(v, nd=1): return ("＋" if round_half_up(v, nd) > 0 else "−" if round_half_up(v, nd) < 0 else "") + t(abs(v), nd)


def T(room, ab, sc, seed=FIELD_SEED, reps=CHECK_REPS, **k):
    """5〜35デシベルで読んだ響きの長さ（回ごと）"""
    return read_time(trace(room, ab, sc, seed=seed, reps=reps, **k))


def times(a, b): return boot_band(ratio_of_means, a, b)                       # 平均の比と幅
def change(a, b): return tuple(100 * (v - 1) for v in times(a, b))            # a は b より何%長いか


def straight(ts, E, top=5., bottom=35.):
    """粗い刻みの下がり方を0.001秒ごとにつなぎ、同じ読み方で響きの長さにする"""
    g = np.arange(0, ts[-1], STEP); y = np.interp(g, ts, 10 * np.log10(E)); k = (y <= -top) & (y >= -bottom)
    return float(-60 / np.polyfit(g[k], y[k], 1)[0])


def crossed(i):
    """折り返さずに進んだ先の部屋の番号 i までに、奥の面・手前の面をまたいだ回数"""
    m = np.abs(i); return np.where(i >= 0, m // 2, (m + 1) // 2), np.where(i >= 0, (m + 1) // 2, m // 2)


def unfold(room, absorb, seconds, near=None, src=SRC, nz=1000, na=600, dt=0.01):
    """別の作り（なめらかな部屋だけ。乱数なし）：向きを格子で並べ、はね返らせずにまっすぐ進め、またいだ面の数から強さを出す。
    near（向きの縦・横・高さの成分から True/False を返す）を渡すと、その向きの線が残る強さに占める割合も返す"""
    z = 1 - 2 * (np.arange(nz) + .5) / nz; a = 2 * np.pi * (np.arange(na) + .5) / na; h = np.sqrt(1 - z * z); R = 1 - np.asarray(absorb)
    d = (h[:, None] * np.cos(a)[None], h[:, None] * np.sin(a)[None], np.repeat(z[:, None], na, 1))
    pick = near(*d) if near else np.zeros((nz, na), bool); ts = np.arange(0, seconds + dt / 2, dt); E, part = [], []
    for s in ts:
        w = np.ones((nz, na))
        for k in range(3):
            lo, hi = crossed(np.floor((src[k] + SPEED * s * d[k]) / room[k]).astype(int)); w *= R[2 * k] ** lo * R[2 * k + 1] ** hi
        E.append(w.mean()); part.append(w[pick].sum() / w.sum())
    return ts, np.array(E), np.array(part)


LOW = float(np.sin(np.radians(5)))                     # 水平から5度以内：高さの向きの成分がこれより小さい


def march(room, absorb, scatter, seconds, lines=100000, src=SRC, dt=0.00025, seed=7):
    """別の作り：時計を0.25ミリ秒ずつ進め、外へ出た点を面で折り返す（当たる時刻を解かない。乱数も別）。
    時刻・残る強さ・水平から5度以内を向いている線が残る強さに占める割合を返す"""
    g = np.random.default_rng(seed); L = np.array(room); x = np.tile(np.array(src), (lines, 1)); d = g.standard_normal((lines, 3))
    d /= np.sqrt((d ** 2).sum(1))[:, None]; w = np.ones(lines); R = 1 - np.asarray(absorb); n = int(seconds / dt) + 1; E, low = np.empty(n), np.empty(n)
    for s in range(n):
        E[s] = w.mean(); low[s] = w[np.abs(d[:, 2]) < LOW].sum() / w.sum(); x += d * SPEED * dt
        for k in range(3):
            for hi in (0, 1):
                i = np.nonzero(x[:, k] >= L[k] if hi else x[:, k] <= 0)[0]
                if not len(i): continue
                w[i] *= R[2 * k + hi]; x[i, k] = 2 * L[k] * hi - x[i, k]; d[i, k] = -d[i, k]
                m = i[g.random(len(i)) < scatter]
                if len(m):
                    v = g.standard_normal((len(m), 3)); v /= np.sqrt((v ** 2).sum(1))[:, None]; v[:, k] += -1 if hi else 1
                    d[m] = v / np.sqrt((v ** 2).sum(1))[:, None]
    return np.arange(n) * dt, E, low


THREE = (.8, .05, .8, .05, .8, .05)                    # 床・縦の壁1枚・横の壁1枚が0.8
def low_angle(dx, dy, dz): return np.abs(dz) < np.sin(np.radians(5))


def pair(ab, room=ROOM, **k):
    a, b = T(room, ab, SMOOTH, **k), T(room, ab, DIFFUSE, **k)
    return {"smooth": mean_band(a), "diffuse": mean_band(b), "ratio": times(a, b), "formula_add": formula_add(room, ab), "formula_left": formula_left(room, ab)}


def main():
    out = {"field_check": checked()}
    ES, ED = trace(ROOM, FLOOR, SMOOTH), trace(ROOM, FLOOR, DIFFUSE); a, b = read_time(ES), read_time(ED); f, fl = formula_add(ROOM, FLOOR), formula_left(ROOM, FLOOR)
    out["main"] = {"smooth": mean_band(a), "diffuse": mean_band(b), "ratio": times(a, b), "formula_add": f, "formula_left": fl,
                   "smooth_over_add": a.mean() / f, "diffuse_over_add": b.mean() / f, "smooth_over_left": a.mean() / fl, "diffuse_over_left": b.mean() / fl}
    out["remake"] = {str(s): pair(FLOOR, seed=s, reps=REPS) for s in REMAKES}
    out["remake_range"] = {k: [min(r[k][0] for r in out["remake"].values()), max(r[k][0] for r in out["remake"].values())] for k in ("smooth", "diffuse", "ratio")}
    out["three_faces"] = pair(THREE); out["even"] = pair(EVEN, reps=REPS)
    out["three_faces_remake"] = {str(s): pair(THREE, seed=s) for s in REMAKES}
    out["other_faces"] = {str(w): pair((w,) * 4 + (.8, w), seconds=6) for w in (.02, .05, .1, .2)}
    out["source"] = {"・".join(map(str, s)): pair(FLOOR, src=s) for s in ((4., 3., 1.5), (1., 1., 1.), (7., 5., .5), (2., 2., 2.7))}
    many = T(ROOM, FLOOR, SMOOTH, reps=16, lines=100000); out["smooth_100000_lines"] = mean_band(many)
    ts, U, _ = unfold(ROOM, FLOOR, 1.6); _, _, low = unfold(ROOM, FLOOR, 1.6, low_angle, nz=4000, na=150);   # 割合は高さの向きを細かく並べて出す
    t3, U3, _ = unfold(ROOM, THREE, .4)
    m1, M1, lowd = march(ROOM, FLOOR, 1., .6); m3, M3, _ = march(ROOM, THREE, 1., .4)
    out["other_way"] = {"floor_smooth_unfold": straight(ts, U), "floor_diffuse_march": straight(m1, M1), "three_smooth_unfold": straight(t3, U3), "three_diffuse_march": straight(m3, M3)}
    at = lambda s: int(round(s / .01)); am = lambda s: int(round(s / .00025))
    out["low_angle_share_pct"] = {"smooth": {str(s): 100 * low[at(s)] for s in (0, .05, .1, .5, 1.2)}, "diffuse": {str(s): 100 * lowd[am(s)] for s in (0, .05, .1, .2, .3)}}
    dump(out, "a3421_main.json")
    rows = [("床だけ0.8・ほか0.05（主。100回）", out["main"]), ("床と縦・横の壁1枚ずつ0.8・ほか0.05", out["three_faces"]), ("全部0.2", out["even"])] + [(f"床0.8・ほか{w}", r) for w, r in out["other_faces"].items()] + [(f"出す場所（{s}）", r) for s, r in out["source"].items()]
    write(RES / "by_room.csv", [{"room": n, "smooth_sec": r["smooth"][0], "smooth_low": r["smooth"][1], "smooth_high": r["smooth"][2], "diffuse_sec": r["diffuse"][0], "diffuse_low": r["diffuse"][1], "diffuse_high": r["diffuse"][2],
                                 "ratio": r["ratio"][0], "ratio_low": r["ratio"][1], "ratio_high": r["ratio"][2], "formula_add_sec": r["formula_add"], "formula_left_sec": r["formula_left"]} for n, r in rows])
    ls, ld = level(ES.mean(0))[0], level(ED.mean(0))[0]
    write(DATA / "decay.csv", [{"sec": i * STEP, "smooth_db": float(ls[i]), "diffuse_db": float(ld[i])} for i in range(0, 1501, 10)])
    write(DATA / "low_angle.csv", [{"sec": float(s), "smooth_pct": float(100 * low[i]), "diffuse_pct": float(100 * lowd[am(s)]) if s <= .6 else ""} for i, s in enumerate(ts)])

    # 図1：下がり方
    M = out["main"]; x = np.arange(1501) * STEP; fig, ax = plt.subplots(figsize=(9, 5))
    ax.plot(x, ls[:1501], color=BLUE, lw=2.2, label=f"なめらかな壁（{t(M['smooth'][0])}秒）")
    k = ld[:1501] > -62; ax.plot(x[k], ld[:1501][k], color=ORANGE, lw=2.2, label=f"いつも散る壁（{t(M['diffuse'][0])}秒）")
    for v, s, n in ((f, "-", "式：足す形"), (fl, "--", "式：残る割合の形")): ax.plot([0, v], [0, -60], color=GRAY, ls=s, lw=1.8, label=f"{n}（{t(v)}秒）")
    for y in (-5, -35): ax.axhline(y, color=INK, ls=":", lw=1); ax.text(1.5, y + .7, f"{y}デシベル".replace("-", "−"), ha="right", fontsize=9.5)
    ax.set(xlim=(0, 1.5), ylim=(-60, 1), xlabel="音を出してからの時間（秒）", ylabel="残っている音の強さ（出した瞬間が0デシベル）"); ax.legend(frameon=False, loc="upper right", bbox_to_anchor=(1, .9), title="かっこは60デシベル下がるまでの長さ")
    ax.set_title("床だけが吸う部屋では、式の線をはさんで両側に外れる"); save(fig, "a3421_decay.png", SOURCE + "。8×6×3m、床0.8・ほかの面0.05。4,000本を100回。長さは2本の点線の間に直線を当てて読む")

    # 図2：吸う面の置き方を変える
    fig, axs = plt.subplots(1, 2, figsize=(12, 4.8), gridspec_kw={"width_ratios": (3, 4)})
    def bars(ax, items, top):
        for i, (n, r) in enumerate(items):
            for j, (kk, c) in enumerate((("smooth", BLUE), ("diffuse", ORANGE), ("formula_add", GRAY))):
                v = r[kk] if kk == "formula_add" else r[kk][0]; ax.bar(i + (j - 1) * .27, v, width=.25, color=c)
                if kk != "formula_add": ax.vlines(i + (j - 1) * .27, *r[kk][1:], color=INK, lw=1.2)
                ax.text(i + (j - 1) * .27, (v if kk == "formula_add" else r[kk][2]) + top * .012, t(v, 2), ha="center", fontsize=9)
        ax.set_xticks(range(len(items)), [n for n, _ in items]); ax.set_ylim(0, top); ax.set_ylabel("響きの長さ（秒）")
    bars(axs[0], [("床だけ\n（主な部屋）", M), ("全部の面0.2", out["even"]), ("床と壁2枚", out["three_faces"])], 3.0); axs[0].set_title("吸う面の置き方")
    bars(axs[1], [(w, r) for w, r in out["other_faces"].items()], 6.6); axs[1].set_title("床0.8のまま、ほかの面を変える"); axs[1].set_xlabel("床のほかの5面の吸う割合")
    from matplotlib.patches import Patch
    fig.legend(handles=[Patch(color=BLUE, label="なめらかな壁"), Patch(color=ORANGE, label="いつも散る壁"), Patch(color=GRAY, label="式の値（足す形）")], frameon=False, ncol=3, loc="upper center", bbox_to_anchor=(.5, .95))
    fig.suptitle("床だけが吸うと大きく離れ、床と壁2枚が吸うとなめらかな方がわずかに短い", y=1.0); fig.tight_layout(rect=(0, 0, 1, .92)); save(fig, "a3421_by_room.png", SOURCE + "。8×6×3m。左の床だけと全部0.2は100回、ほかは40回。黒い細い線は95%の幅")

    # 図3：水平に近い線の割合
    fig, ax = plt.subplots(figsize=(9, 4.8)); q = np.arange(0, len(m1), 40); q = q[m1[q] <= .4]
    ax.plot(ts, 100 * low, color=BLUE, lw=2.2, label="なめらかな壁"); ax.plot(m1[q], 100 * lowd[q], color=ORANGE, lw=2.2, label="いつも散る壁（0.4秒まで）")
    ax.axhline(100 * low[0], color=INK, ls=":", lw=1); ax.text(1.6, 100 * low[0] + 1.5, f"出した瞬間の割合 {t(100 * low[0], 1)}%", ha="right", fontsize=10)
    ax.set(xlim=(0, 1.6), ylim=(0, 104), xlabel="音を出してからの時間（秒）")
    ax.set_ylabel("水平から5度以内を向く線が\n残る強さに占める割合（%）", linespacing=1.6); ax.legend(frameon=False, loc="center right")
    ax.set_title("なめらかな部屋では、床にほとんど当たらない水平に近い線があとに残る"); save(fig, "a3421_low_angle.png", "出典：作成者が置いた架空の部屋。8×6×3m、床0.8・ほかの面0.05。なめらかな壁は向きを格子に並べた計算、散る壁は時計を刻む計算（乱数の種 7）")


if __name__ == "__main__":
    main()
