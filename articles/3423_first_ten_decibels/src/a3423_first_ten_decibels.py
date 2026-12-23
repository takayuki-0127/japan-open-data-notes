"""3423 床だけが吸うなめらかな部屋で、はじめの10デシベルの下がり方から読むのと、5〜35デシベルの下がり方から読むのとで、響きの長さは何倍違うのか？（響きの長さ）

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


THREE = (.05, .05 + .75 * 16 / 18, .05, .05 + .75 * 16 / 24, .05 + .75 * 16 / 48, .05)   # 吸う0.8の面48m²を、縦の奥の壁・横の奥の壁・床に16m²ずつまぜる
SPANS = ((0, 5), (0, 10), (0, 20), (5, 15), (5, 25), (5, 35), (10, 30), (20, 40), (30, 50), (5, 65))


def two(E):
    a, b = read_time(E, 0, 10), read_time(E)
    return {"first10": mean_band(a), "five35": mean_band(b), "ratio": times(b, a)}


def main():
    out = {"field_check": checked()}
    E = trace(ROOM, FLOOR, SMOOTH); out["main"] = {**two(E), "formula_add": formula_add(ROOM, FLOOR), "formula_left": formula_left(ROOM, FLOOR)}
    out["by_span"] = {f"{p}-{q}": mean_band(read_time(E, p, q)) for p, q in SPANS}; out["time_down_60"] = mean_band(time_down(E))
    out["remake"] = {str(s): two(trace(ROOM, FLOOR, SMOOTH, seed=s)) for s in REMAKES}
    out["remake_range"] = {k: [f(r[k][0] for r in out["remake"].values()) for f in (min, max)] for k in ("first10", "five35", "ratio")}
    rooms = (("floor_diffuse", "床だけ・いつも散る", ROOM, FLOOR, DIFFUSE), ("floor_ten", "床だけ・10%だけ散る", ROOM, FLOOR, .1), ("even_smooth", "全部0.2・なめらか", ROOM, EVEN, SMOOTH),
             ("even_diffuse", "全部0.2・いつも散る", ROOM, EVEN, DIFFUSE), ("three_smooth", "吸う面を3面に分ける・なめらか", ROOM, THREE, SMOOTH), ("long_smooth", "20×4×3m・全部0.2・なめらか", LONG, EVEN, SMOOTH))
    out["other_rooms"] = {k: two(trace(r, ab, sc, reps=CHECK_REPS)) for k, _, r, ab, sc in rooms}
    ts, U, _ = unfold(ROOM, FLOOR, 1.6)
    out["other_way_unfold"] = {"first10": straight(ts, U, 0, 10), "five35": straight(ts, U)}; o = out["other_way_unfold"]; o["ratio"] = o["five35"] / o["first10"]
    o["first10_gap_pct"] = 100 * (o["first10"] / out["main"]["first10"][0] - 1); o["five35_gap_pct"] = 100 * (o["five35"] / out["main"]["five35"][0] - 1)
    y = level(E.mean(0))[0]; each = level(E)
    out["order_of_mean_db"] = {str(s): {"strength_first": float(y[int(s * 1000)]), "db_first": float(each[:, int(s * 1000)].mean())} for s in (.1, 1.0, 2.0)}
    dump(out, "a3423_main.json")
    write(RES / "by_span.csv", [{"top_db": p, "bottom_db": q, "sec": out["by_span"][f"{p}-{q}"][0], "low": out["by_span"][f"{p}-{q}"][1], "high": out["by_span"][f"{p}-{q}"][2]} for p, q in SPANS])
    write(RES / "by_room.csv", [{"room": n, "first10_sec": r["first10"][0], "five35_sec": r["five35"][0], "ratio": r["ratio"][0], "ratio_low": r["ratio"][1], "ratio_high": r["ratio"][2]} for n, r in [("床だけ・なめらか（主。100回）", out["main"])] + [(n, out["other_rooms"][k]) for k, n, *_ in rooms]])
    write(DATA / "decay.csv", [{"sec": i * STEP, "db": float(y[i])} for i in range(0, 3001, 10)])

    # 図1：下がり方と2本の直線
    x = np.arange(1601) * STEP; z = y[:1601]; M = out["main"]; fig, ax = plt.subplots(figsize=(9.5, 5.2)); ax.plot(x, z, color=BLUE, lw=2.6, label="なめらかな壁の部屋の下がり方")
    for p, q, c, s, k, n in ((0, 10, PURPLE, "-", "first10", "0〜10デシベルに当てた直線"), (5, 35, INK, "--", "five35", "5〜35デシベルに当てた直線")):
        w = (z <= -p) & (z >= -q); g = np.polyfit(x[w], z[w], 1); ax.plot(x, np.polyval(g, x), color=c, ls=s, lw=1.7, label=f"{n}（60デシベル下がるまで{t(M[k][0])}秒）")
    for v in (-5, -10, -35): ax.axhline(v, color=INK, ls=":", lw=.9); ax.text(1.6, v + .5, f"{v}デシベル".replace("-", "−"), ha="right", fontsize=9)
    ax.set(xlim=(0, 1.6), ylim=(-45, 1), xlabel="音を出してからの時間（秒）", ylabel="残っている音の強さ（出した瞬間が0デシベル）"); ax.legend(frameon=False, loc="upper right", bbox_to_anchor=(1, .77), fontsize=10)
    ax.set_title("はじめは急に、あとはゆっくり下がるので、読む所で直線の傾きが違う"); save(fig, "a3423_two_lines.png", SOURCE + "。8×6×3m、床0.8・ほかの面0.05。100回の強さを平均してからデシベルに直した線。長さは1回ごとに読んだ値の平均")

    # 図2：読む区間
    fig, ax = plt.subplots(figsize=(10, 4.8))
    for i, (p, q) in enumerate(SPANS):
        m, lo, hi = out["by_span"][f"{p}-{q}"]; ax.bar(i, m, width=.62, color=PURPLE if (p, q) == (0, 10) else BLUE); ax.vlines(i, lo, hi, color=INK, lw=1.3); ax.text(i, hi + .05, t(m), ha="center", fontsize=10.5)
    ax.axhline(out["time_down_60"][0], color=INK, ls=":", lw=1.1); ax.text(-.45, out["time_down_60"][0] + .06, f"60デシベル下がった時刻 {t(out['time_down_60'][0])}秒", fontsize=10)
    ax.set_xticks(range(len(SPANS)), [f"{p}〜{q}" for p, q in SPANS]); ax.set(ylim=(0, 4.3), xlabel="直線を当てた区間（出した瞬間から何デシベル下がった所か）", ylabel="響きの長さ（秒）")
    from matplotlib.patches import Patch
    ax.legend(handles=[Patch(color=PURPLE, label="はじめの10デシベルで読む"), Patch(color=BLUE, label="ほかの区間で読む（なめらかな壁）")], frameon=False, loc="upper left")
    ax.set_title("同じ部屋でも、深い所を読むほど長く出る"); save(fig, "a3423_by_span.png", SOURCE + "。8×6×3m、床0.8・ほかの面0.05、なめらかな壁。100回。黒い細い線は95%の幅")

    # 図3：部屋ごとの倍率
    items = [("床だけ・なめらか（主な部屋）", M["ratio"])] + [(n, out["other_rooms"][k]["ratio"]) for k, n, *_ in rooms]; items.sort(key=lambda v: v[1][0])
    fig, ax = plt.subplots(figsize=(9.5, 4.6))
    for i, (n, (m, lo, hi)) in enumerate(items): ax.barh(i, m, height=.58, facecolor="white", edgecolor=INK, lw=1.4); ax.hlines(i, lo, hi, color=INK, lw=1.4); ax.text(hi + .06, i, t(m) + "倍", va="center", fontsize=11)
    ax.axvline(1, color=INK, ls=":", lw=1.1); ax.set_yticks(range(len(items)), [n for n, _ in items]); ax.set(xlim=(0, 5.3), xlabel="5〜35デシベルで読んだ長さは、0〜10デシベルで読んだ長さの何倍か（点線は1倍）")
    ax.set_title("いつも散る部屋では、どちらで読んでもほとんど同じ"); save(fig, "a3423_by_room.png", SOURCE + "。書いていない部屋は8×6×3m。主な部屋は100回、ほかは40回。黒い細い線は95%の幅")


if __name__ == "__main__":
    main()
