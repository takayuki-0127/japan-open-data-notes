"""3424 全部の面が0.2の部屋で、8×6×3の形と20×4×3の細長い形とでは、なめらかな壁のとき、響きの長さは式の値よりそれぞれ何%長いのか？（響きの長さ）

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


CUBE, SHORT, LONGER = (6., 6., 6.), (12., 4., 3.), (40., 4., 3.)
PLACE = {ROOM: SRC, LONG: SRC_LONG, CUBE: (2., 2., 1.5), SHORT: (2., 2., 1.5), LONGER: (1., 2., 1.5)}
NAME = {ROOM: "8×6×3", LONG: "20×4×3", CUBE: "6×6×6", SHORT: "12×4×3", LONGER: "40×4×3"}
def along(dx, dy, dz): return np.abs(dx) > np.cos(np.radians(20))


def over(v, f):
    """式の値 f より何%長いか（幅つき）"""
    return tuple(100 * (x / f - 1) for x in mean_band(v))


def one(room, sc, **k):
    v = T(room, EVEN, sc, src=PLACE[room], seconds=6, **k); return {"sec": mean_band(v), "over_add_pct": over(v, formula_add(room, EVEN)), "over_left_pct": over(v, formula_left(room, EVEN))}


def main():
    out = {"field_check": checked()}
    out["rooms"] = {NAME[r]: {"volume": float(np.prod(r)), "surface": float(faces(r).sum()), "formula_add": formula_add(r, EVEN), "formula_left": formula_left(r, EVEN)} for r in PLACE}
    out["main"] = {NAME[r]: one(r, SMOOTH, reps=REPS) for r in (ROOM, LONG)}
    a, b = (T(r, EVEN, SMOOTH, reps=REPS) for r in (ROOM, LONG)); out["long_over_main"] = times(b, a)
    out["remake"] = {str(s): {NAME[r]: one(r, SMOOTH, seed=s, reps=REPS) for r in (ROOM, LONG)} for s in REMAKES}
    out["remake_range_pct"] = {n: [f(r[n]["over_add_pct"][0] for r in out["remake"].values()) for f in (min, max)] for n in ("8×6×3", "20×4×3")}
    out["by_shape"] = {NAME[r]: {"smooth": one(r, SMOOTH), "diffuse": one(r, DIFFUSE)} for r in PLACE}
    out["ten"] = {NAME[r]: one(r, .1) for r in (ROOM, LONG)}
    out["cube_remake_pct"] = {str(s): one(CUBE, SMOOTH, seed=s)["over_add_pct"] for s in REMAKES}
    out["long_100000_lines"] = one(LONG, SMOOTH, reps=16, lines=100000)
    sh, un = {}, {}
    for r, s in ((ROOM, .8), (LONG, .9), (CUBE, .8)):
        ts, U, p = unfold(r, EVEN, s, along, src=PLACE[r]); sh[NAME[r]] = p; un[NAME[r]] = straight(ts, U)
    out["other_way_unfold"] = un; out["along_share_pct"] = {n: {str(s): float(100 * p[int(round(s / .01))]) for s in (0, .1, .3, .6)} for n, p in sh.items()}
    dump(out, "a3424_main.json")
    order = (CUBE, ROOM, SHORT, LONG, LONGER)
    write(RES / "by_shape.csv", [{"room": NAME[r], "volume_m3": float(np.prod(r)), "surface_m2": float(faces(r).sum()), "formula_add_sec": formula_add(r, EVEN), "formula_left_sec": formula_left(r, EVEN),
                                  **{f"{k}_{z}": out["by_shape"][NAME[r]][k][y][0] for k in ("smooth", "diffuse") for z, y in (("sec", "sec"), ("over_add_pct", "over_add_pct"), ("over_left_pct", "over_left_pct"))}} for r in order])
    write(DATA / "along_share.csv", [{"sec": i * .01, **{n + "_pct": float(100 * p[i]) for n, p in sh.items()}} for i in range(81)])

    # 図1：2つの部屋の長さと式
    from matplotlib.patches import Patch
    fig, ax = plt.subplots(figsize=(9.5, 5)); st = (dict(color=GRAY), dict(facecolor="white", edgecolor=GRAY, hatch="///", lw=1.4), dict(color=BLUE), dict(color=GREEN), dict(color=ORANGE))
    for i, r in enumerate((ROOM, LONG)):
        n = NAME[r]; R = out["rooms"][n]; v = [R["formula_add"], R["formula_left"], out["main"][n]["sec"], out["ten"][n]["sec"], out["by_shape"][n]["diffuse"]["sec"]]
        for j, (x, s) in enumerate(zip(v, st)):
            m = x if isinstance(x, float) else x[0]; ax.bar(i + (j - 2) * .17, m, width=.155, **s); ax.text(i + (j - 2) * .17, m + .025, t(m), ha="center", fontsize=9.5)
            if not isinstance(x, float): ax.vlines(i + (j - 2) * .17, x[1], x[2], color=INK, lw=1.2)
    ax.set_xticks((0, 1), ["8×6×3m", "20×4×3m（細長い）"]); ax.set(ylim=(0, 1.42), xlim=(-.5, 1.5), ylabel="響きの長さ（秒）")
    ax.legend(handles=[Patch(label=n, **s) for n, s in zip(("式の値（足す形）", "式の値（残る割合の形）", "なめらかな壁", "10%だけ散る壁", "いつも散る壁"), st)], frameon=False, loc="upper left")
    ax.set_title("式の値はほぼ同じ2つの部屋で、なめらかな壁だと大きく離れる"); save(fig, "a3424_two_rooms.png", SOURCE + "。全部の面の吸う割合0.2。なめらかな壁は100回、散る壁は40回。黒い細い線は95%の幅")

    # 図2：形と、式からの外れ
    fig, ax = plt.subplots(figsize=(10, 5))
    for i, r in enumerate(order):
        for j, (k, c) in enumerate((("smooth", BLUE), ("diffuse", ORANGE))):
            m, lo, hi = out["by_shape"][NAME[r]][k]["over_add_pct"]; x = i + (j - .5) * .36; ax.bar(x, m, width=.33, color=c); ax.vlines(x, lo, hi, color=INK, lw=1.2)
            ax.text(x, hi + 3 if m > 0 else lo - 3, sg(m) + "%", ha="center", va="bottom" if m > 0 else "top", fontsize=10)
    ax.axhline(0, color=INK, ls=":", lw=1.1); ax.set_xticks(range(5), [NAME[r] + "m" for r in order]); ax.set(ylim=(-25, 200), ylabel="式の値（足す形）より何%長いか"); ax.set_xlabel("部屋の縦×横×高さ")
    ax.legend(handles=[Patch(color=BLUE, label="なめらかな壁"), Patch(color=ORANGE, label="いつも散る壁")], frameon=False, loc="upper left"); ax.set_title("6×6×6mの部屋では式より短く、細長い部屋では大きく長い側に外れる")
    save(fig, "a3424_by_shape.png", SOURCE + "。全部の面の吸う割合0.2。どれも40回。黒い細い線は95%の幅。部屋の体積はそろえていない")

    # 図3：縦の向きに近い線の割合
    fig, ax = plt.subplots(figsize=(9, 4.8)); x = np.arange(81) * .01
    for n, s in (("20×4×3", "-"), ("8×6×3", "--"), ("6×6×6", ":")): ax.plot(x, 100 * sh[n][:81], color=BLUE, ls=s, lw=2.2, label=n + "m")
    ax.set(xlim=(0, .8), ylim=(0, 104), xlabel="音を出してからの時間（秒）")
    ax.set_ylabel("縦の向きから20度以内の線が\n残る強さに占める割合（%）", linespacing=1.6); ax.legend(frameon=False, title="なめらかな壁", loc="center left", bbox_to_anchor=(.02, .62))
    ax.set_title("細長い部屋では、長い向きに進む線があとに残る"); save(fig, "a3424_along_share.png", "出典：作成者が置いた架空の部屋。全部の面の吸う割合0.2。向きを格子に並べ、折り返さずに進めた計算（乱数なし）")


if __name__ == "__main__":
    main()
