"""3422 なめらかな壁で、はね返りの10%だけを散らすと、床だけが吸う部屋の響きの長さは何%縮むのか？（響きの長さ）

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


THREE = (.05, .05 + .75 * 16 / 18, .05, .05 + .75 * 16 / 24, .05 + .75 * 16 / 48, .05)   # 吸う0.8の面48m²を、縦の奥の壁・横の奥の壁・床に16m²ずつまぜる
SHARES = (.01, .02, .05, .1, .2, .3, .5, 1.)


def pair(ab, **k):
    a, b = T(ROOM, ab, SMOOTH, **k), T(ROOM, ab, .1, **k)
    return {"smooth": mean_band(a), "ten": mean_band(b), "change_pct": change(b, a), "formula_add": formula_add(ROOM, ab)}


def main():
    out = {"field_check": checked()}
    ES, ET = trace(ROOM, FLOOR, SMOOTH), trace(ROOM, FLOOR, .1); a, b = read_time(ES), read_time(ET)
    out["main"] = {"smooth": mean_band(a), "ten": mean_band(b), "change_pct": change(b, a), "formula_add": formula_add(ROOM, FLOOR), "formula_left": formula_left(ROOM, FLOOR)}
    out["remake"] = {str(s): pair(FLOOR, seed=s, reps=REPS) for s in REMAKES}
    out["remake_range_pct"] = [f(r["change_pct"][0] for r in out["remake"].values()) for f in (min, max)]
    base = a[:CHECK_REPS]; sweep = {0.: base, **{s: T(ROOM, FLOOR, s) for s in SHARES}}
    out["by_share"] = {str(s): {"sec": mean_band(v), "change_pct": change(v, base)} for s, v in sweep.items() if s}
    out["share_of_fall_at_ten_pct"] = 100 * (base.mean() - sweep[.1].mean()) / (base.mean() - sweep[1.].mean())
    out["three_faces"] = pair(THREE); out["even"] = pair(EVEN); out["mean_absorb_three"] = mean_absorb(ROOM, THREE)
    out["three_faces_remake"] = {str(s): pair(THREE, seed=s) for s in REMAKES}
    out["three_faces_100000_lines"] = pair(THREE, reps=16, lines=100000)
    d, e = T(ROOM, THREE, DIFFUSE), T(ROOM, THREE, SMOOTH); out["three_faces_always"] = {"sec": mean_band(d), "change_pct": change(d, e)}
    m0, M0, low0 = march(ROOM, FLOOR, 0., 1.6); m1, M1, low1 = march(ROOM, FLOOR, .1, .8)
    out["other_way"] = {"floor_smooth_march": straight(m0, M0), "floor_ten_march": straight(m1, M1)}
    am = lambda s: int(round(s / .00025))
    out["low_angle_share_pct"] = {n: {str(s): 100 * v[am(s)] for s in (0, .05, .1, .2, .3, .5, .7)} for n, v in (("smooth", low0), ("ten", low1))}
    dump(out, "a3422_main.json")
    write(RES / "by_share.csv", [{"scatter_pct": 100 * s, "sec": mean_band(v)[0], "low": mean_band(v)[1], "high": mean_band(v)[2], "change_pct": change(v, base)[0], "change_low": change(v, base)[1], "change_high": change(v, base)[2]} for s, v in sweep.items()])
    ls, lt = level(ES.mean(0))[0], level(ET.mean(0))[0]
    write(DATA / "decay.csv", [{"sec": i * STEP, "smooth_db": float(ls[i]), "ten_db": float(lt[i])} for i in range(0, 1501, 10)])
    write(DATA / "low_angle.csv", [{"sec": i * .01, "smooth_pct": float(100 * low0[am(i * .01)]), "ten_pct": float(100 * low1[am(i * .01)])} for i in range(81)])

    # 図1：散らす割合と長さ
    fig, ax = plt.subplots(figsize=(9.5, 4.9)); xs = list(sweep); M = out["main"]
    for i, s in enumerate(xs):
        m, lo, hi = mean_band(sweep[s]); ax.bar(i, m, width=.62, color=BLUE if s == 0 else ORANGE if s == 1 else GREEN); ax.vlines(i, lo, hi, color=INK, lw=1.3)
        ax.text(i, max(hi, M["formula_add"] if hi < M["formula_add"] else 0) + .04, t(m) + "秒" + ("" if s == 0 else f"\n{sg(change(sweep[s], base)[0])}%"), ha="center", fontsize=9.5)
    ax.axhline(M["formula_add"], color=GRAY, lw=1.8); ax.text(8.45, M["formula_add"] + .45, f"灰色の線：式の値\n（足す形）{t(M['formula_add'])}秒", ha="right", va="bottom", fontsize=9.5)
    ax.set_xticks(range(len(xs)), ["0%\nなめらか"] + [f"{100 * s:.0f}%" for s in xs[1:-1]] + ["100%\nいつも散る"]); ax.set(ylim=(0, 3.0), xlabel="はね返りのうち、散らす割合", ylabel="響きの長さ（秒）")
    from matplotlib.patches import Patch
    ax.legend(handles=[Patch(color=BLUE, label="なめらかな壁"), Patch(color=GREEN, label="一部だけ散る壁"), Patch(color=ORANGE, label="いつも散る壁")], frameon=False, loc="upper right")
    ax.set_title(f"床だけが吸う部屋では、縮みの約{t(out['share_of_fall_at_ten_pct'], 0)}%が、はじめの10%で出る"); save(fig, "a3422_by_share.png", SOURCE + "。8×6×3m、床0.8・ほかの面0.05。どれも40回。黒い細い線は95%の幅")

    # 図2：部屋で向きが変わる
    fig, ax = plt.subplots(figsize=(9, 4.7)); items = [("床だけが吸う\n（主な部屋）", M), ("全部の面0.2", out["even"]), ("吸う面を床と壁2枚に\n16㎡ずつ分ける", out["three_faces"])]
    for i, (_, r) in enumerate(items):
        v, lo, hi = r["change_pct"]; ax.bar(i, v, width=.5, facecolor="white", edgecolor=INK, lw=1.4); ax.vlines(i, lo, hi, color=INK, lw=1.4)
        ax.text(i, min(v, 0) - 2 if v < 0 else hi + 1.5, f"{sg(v, 2)}%\n（{t(r['smooth'][0])}→{t(r['ten'][0])}秒）", ha="center", va="top" if v < 0 else "bottom", fontsize=11)
    ax.axhline(0, color=INK, ls=":", lw=1); ax.set_xticks(range(3), [n for n, _ in items]); ax.set(ylim=(-72, 14), ylabel="10%だけ散らしたときの長さの変わり方（%）"); ax.set_title("同じ10%でも、吸う面を3面に分けた部屋ではほとんど変わらない")
    save(fig, "a3422_by_room.png", SOURCE + "。8×6×3m。主な部屋は100回、ほかは40回。黒い細い線は95%の幅（線の太さほどのものもある）")

    # 図3：水平に近い線の割合
    fig, ax = plt.subplots(figsize=(9, 4.8)); q = np.arange(0, am(.8) + 1, 40)
    ax.plot(m0[q], 100 * low0[q], color=BLUE, lw=2.2, label="なめらかな壁"); ax.plot(m1[q], 100 * low1[q], color=GREEN, lw=2.2, label="10%だけ散る壁")
    ax.axhline(100 * low0[0], color=INK, ls=":", lw=1); ax.text(.8, 100 * low0[0] - 5.5, f"出した瞬間の割合 {t(100 * low0[0], 1)}%", ha="right", fontsize=10)
    ax.set(xlim=(0, .8), ylim=(0, 104), xlabel="音を出してからの時間（秒）")
    ax.set_ylabel("水平から5度以内を向く線が\n残る強さに占める割合（%）", linespacing=1.6); ax.legend(frameon=False, loc="upper left")
    ax.set_title("10%散らすと、水平に近い線だけが残る形にならない"); save(fig, "a3422_low_angle.png", "出典：作成者が置いた架空の部屋（乱数の種 7）。8×6×3m、床0.8・ほかの面0.05。100,000本を1回、時計を0.25ミリ秒ずつ刻む計算")


if __name__ == "__main__":
    main()
