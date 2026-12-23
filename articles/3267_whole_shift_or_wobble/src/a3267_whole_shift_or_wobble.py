"""3267 帯ごとに丸ごとずれるぶれと、1本の帯の途中でゆれるぶれとで、大きさが同じ5なら、いちばん薄い所の厚さはどれだけ違うのか？（塗りの重ね幅）

共通の場（場の種3261）の先頭の1,000面を使い、途中のゆれのもとはこの場面の種（3267）で足す。
厚さは目標を100とした%、差はポイント。値の3つ組は［平均, 幅の下, 幅の上］。
"""
import json
import time
import numpy as np
import matplotlib.pyplot as plt
from common import *


SRC = f"出典：作成者が置いた架空の塗りの場（乱数の種 {FIELD_SEED}）"
REMAKES = (326101, 326102, 326103, 326104, 326105)      # 場を作り直すときの種
HEAD = 2500                                             # 確かめに使う面の数（主な値と作り直しは10,000面）
SHAPES = (("端で急に薄くなる山（主）", steep), ("端へなだらかに薄くなる山", gentle), ("真ん中が平らに近い山", broad))
HATCH = dict(hatch="///", edgecolor="white", linewidth=0)


def band(v):
    """面ごとの値の平均と幅［平均, 幅の下, 幅の上］"""
    return list(mean_band(v))


def ratio(a, b):
    """面ごとの値の平均どうしの比と、面を選び直した幅。割る側が0.05%に届かなければ、比が大きく振れるので None"""
    return list(boot_band(lambda x, y: x / y, a, b)) if np.mean(b) >= .05 else None


def head(F, n=HEAD):
    return {k: v[:n] for k, v in F.items()}


def cell(v):
    return "" if v is None else f"{round_half_up(v, 4):.4f}" if isinstance(v, (float, np.floating)) else str(v)


def write_csv(path, rows):
    """幅つきの値は 名前・名前_lo・名前_hi の3列に分ける。小数は四捨五入で4桁"""
    flat = []
    for r in rows:
        d = {}
        for k, v in r.items():
            if isinstance(v, list):
                d.update({k: v[0], k + "_lo": v[1], k + "_hi": v[2]})
            else:
                d[k] = v
        flat.append(d)
    keys = list(dict.fromkeys(k for d in flat for k in d))
    with open(path, "w", encoding="utf-8") as f:
        f.write(",".join(keys) + "\n")
        for d in flat:
            f.write(",".join(cell(d.get(k)) for k in keys) + "\n")


def err(rows):
    """幅の線の長さ（下の並び・上の並び）"""
    return [[b[0] - b[1] for b in rows], [b[2] - b[0] for b in rows]]


def start():
    got = rounded(field_check())
    return {"field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}}


def finish(out, name, t0):
    with open(RES / name, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    print("終わり", round(time.time() - t0, 1), "秒")
MAIN, SOME, LOT = 1000, 500, 50        # 主な値の面・足した確かめの面・1度に作る面


def sway(seed, faces, n, ell, step=10, part=0):
    """帯の途中のゆれのもと［面×縦の点×帯］。どの点でも標準偏差1で、縦になめらかに変わる。
    縦に d 離れた2点の関係は exp(−d²÷(4×ell²))。ell=50 なら100離れて0.37ほど"""
    m = int(np.ceil(4 * ell / step)); g = np.exp(-.5 * (np.arange(-m, m + 1) * step / ell) ** 2); g /= np.sqrt((g * g).sum()); ny = SIZE // step
    e = np.random.default_rng([3267, seed, part]).standard_normal((faces, ny + 2 * m, n)); out = np.zeros((faces, ny, n))
    for i, w in enumerate(g): out += w * e[:, i:i + ny]
    return out


def wave(seed, faces, n, length=400, step=10, part=0):
    """決まった長さの波のゆれ［面×縦の点×帯］。真ん中から片側へのいちばん大きいずれが1。波の始まりは帯ごとにでたらめ"""
    y = (np.arange(SIZE // step) * step)[None, :, None] / length
    return np.sin(2 * np.pi * (y + np.random.default_rng([3267, seed, 1000 + part]).random((faces, 1, n))))


def surface(F, lot, seed, pitch=P50, shake=SHAKE, shape=steep, ell=50, step=10, kind="sway", tall=SIZE):
    """途中のゆれで塗った面の厚さ［面×縦の点×横の点］。lot は50面ずつの番号"""
    b = lot * LOT; n = centers(F["phase"][:1, 0], F["z"][:1, 0], pitch).shape[1]
    q = sway(seed, LOT, n, ell, step, lot) if kind == "sway" else wave(seed, LOT, n, 400, step, lot)
    q = q[:, :tall // step]; ny = q.shape[1]
    return paint(centers(np.repeat(F["phase"][b:b + LOT, 0], ny), q.reshape(-1, n), pitch, shake), pitch, shape).reshape(LOT, ny, -1)


def compare(F, seed=FIELD_SEED, faces=MAIN, width=SIZE, keep=False, **w):
    """丸ごとのずれと途中のゆれを、面ごとに比べる"""
    a = coat(F, w.get("pitch", P50), w.get("shake", SHAKE), w.get("shape", steep))[:faces, :width]; x = lowest(a); got = []
    for lot in range(faces // LOT):
        T = surface(F, lot, seed, **w)[:, :, :width]
        got.append([100 * T.min((1, 2)), 100 * (T < LINE).mean((1, 2)), T.mean((1, 2)), (T * T).mean((1, 2)), 100 * T[:, T.shape[1] // 2].min(1)])
    lo, th, m1, m2, one = np.concatenate(got, 1)
    r = {"faces": faces, "whole": band(x), "wobble": band(lo), "wobble_minus_whole": band(lo - x), "wobble_thinner_pct": band(100.0 * (lo < x)), "thin_whole": band(thin(a)), "thin_wobble": band(th),
         "swing_whole": list(swing_band(a)), "swing_wobble": list(boot_band(swing, m1, m2)), "wobble_one_row": band(one)}
    return (r, x, lo) if keep else r


def main():
    t0 = time.time(); out = start(); F = make_field(faces=MAIN)
    out["main"], x, lo = compare(F, keep=True)
    rem = [{"seed": s, **compare(make_field(s, MAIN), s)} for s in REMAKES]
    out["remake"] = rem; write_csv(RES / "remake.csv", rem)
    rows = []
    def add(name, **w):
        rows.append({"setting": name, **compare(F, **w)})
    for ell in (15, 50, 150, 500): add(f"ゆれの長さ{2 * ell}", ell=ell)
    add("縦の間隔5", step=5)
    for k in (2, 10): add(f"ぶれ{k}", shake=k)
    add("重ね幅25%", pitch=P25); add("重ね幅67%", pitch=P67)
    for n, s in SHAPES[1:]: add(n, shape=s)
    out["settings"] = rows; write_csv(RES / "settings.csv", rows)
    # 逆になる置き方を探す（先頭の500面）
    more = []
    def try_(name, **w):
        more.append({"setting": name, **compare(F, faces=SOME, **w)})
    try_("主な置き方"); try_("ぶれ1", shake=1); try_("ぶれ20", shake=20)
    for p, o in ((P25, 25), (P67, 67)):
        for n, s in SHAPES[1:]: try_(f"重ね幅{o}%・{n}", pitch=p, shape=s)
    try_("平らに近い山・ぶれ1", shape=broad, shake=1); try_("平らに近い山・ゆれの長さ1000", shape=broad, ell=500)
    try_("横の広さ250", width=250); try_("縦の長さ100", tall=100); try_("縦の長さ300", tall=300)
    try_("波のゆれ（片側へ最大5）", kind="wave"); try_("波のゆれ（片側へ最大5）・平らに近い山", kind="wave", shape=broad); try_("波のゆれ（片側へ最大5）・重ね幅25%", kind="wave", pitch=P25)
    try_("波のゆれ（片側へ最大5）・なだらかな山", kind="wave", shape=gentle)
    # 波のゆれを、標準偏差が5になる大きさ（片側へ最大5×√2）にそろえる
    n = centers(F["phase"][:1, 0], F["z"][:1, 0]).shape[1]; g = []
    for lot in range(SOME // LOT):
        q = 2 ** .5 * wave(FIELD_SEED, LOT, n, 400, 10, lot); T = paint(centers(np.repeat(F["phase"][lot * LOT:(lot + 1) * LOT, 0], 100), q.reshape(-1, n))).reshape(LOT, 100, -1); g.append(100 * T.min((1, 2)))
    g = np.concatenate(g); out["wave_same_sd"] = {"faces": SOME, "whole": band(x[:SOME]), "wobble": band(g), "wobble_minus_whole": band(g - x[:SOME]), "wobble_thinner_pct": band(100.0 * (g < x[:SOME]))}
    out["search"] = more; write_csv(RES / "search.csv", more)

    # 図1：先頭の面を上から見た図
    from matplotlib.colors import LinearSegmentedColormap
    cm = LinearSegmentedColormap.from_list("ink", ["white", INK]); w = SIZE
    d = lo - x; f = int(np.abs(d[:LOT] - np.median(d)).argmin()); out["top_view_face"] = {"face": f + 1, "whole": float(x[f]), "wobble": float(lo[f]), "median_gap": float(np.median(d))}   # 差が真ん中の値にいちばん近い面
    a = 100 * np.repeat(coat(F)[f:f + 1, :w], w // 10, 0); b = 100 * surface(F, 0, FIELD_SEED)[f, :w // 10, :w]
    fig, axs = plt.subplots(1, 2, figsize=(9.8, 4.7), constrained_layout=True)
    for ax, z, t in zip(axs, (a, b), ("帯ごとに丸ごとずれる", "帯の途中でゆれる")):
        im = ax.imshow(z, cmap=cm, vmin=50, vmax=140, origin="lower", extent=(0, w, 0, w), interpolation="nearest", aspect="equal")
        ax.contour(np.arange(w) + .5, np.arange(w // 10) * 10 + 5, z, levels=[80], colors=[INK], linewidths=.6)
        i, j = np.unravel_index(z.argmin(), z.shape); i = i if t == "帯の途中でゆれる" else w // 20
        ax.plot(j + .5, i * 10 + 5, "o", ms=13, mfc="none", mec=INK, mew=1.6); ax.set_title(f"{t}\nこの面のいちばん薄い所 {z.min():.1f}%（丸印）", fontsize=11); ax.set_xlabel("横の位置"); ax.set_ylabel("縦の位置（帯の向き）")
    fig.colorbar(im, ax=axs, label="厚さ（目標を100とした%）", shrink=.85)
    save(fig, "a3267_seen_from_above.png", SRC + "。重ね幅50%・ぶれ5。先頭の50面のうち、差が1,000面の真ん中の値にいちばん近い面。細い線で囲んだ薄い色の所が8割未満")
    write_csv(DATA / "lowest_per_face.csv", [{"face": i + 1, "whole": float(x[i]), "wobble": float(lo[i])} for i in range(MAIN)])

    # 図2：山の形とゆれ方ごと
    wv = [r for r in more if r["setting"] == "波のゆれ（片側へ最大5）"][0]
    pick = [(SHAPES[0][0], out["main"])] + [(n, r) for n, _ in SHAPES[1:] for r in rows if r["setting"] == n] + [("主の山・波のゆれ\n（標準偏差5）", out["wave_same_sd"]), ("主の山・波のゆれ\n（片側へ最大5）", wv)]
    X = np.arange(5); fig, ax = plt.subplots(figsize=(11, 4.6))
    for d, k, t, h in ((-.19, "whole", "帯ごとに丸ごとずれる", {}), (.19, "wobble", "帯の途中でゆれる", HATCH)):
        v = [r[k] for _, r in pick]; ax.bar(X + d, [q[0] for q in v], width=.36, color=BLUE, label=t, **h); ax.errorbar(X + d, [q[0] for q in v], yerr=err(v), fmt="none", ecolor=INK, capsize=3, lw=1)
        for p, q in zip(X + d, v): ax.text(p, q[2] + 1.5, f"{q[0]:.1f}", ha="center", fontsize=10)
    ax.axvline(2.5, color=INK, lw=.6, alpha=.4); ax.set_xticks(X); ax.set_xticklabels([f"{n if chr(10) in n else n + chr(10) + '（なめらかなゆれ）'}\n差 {round_half_up(r['wobble_minus_whole'][0], 1) + 0.0:+.1f}ポイント" for n, r in pick], fontsize=9)
    ax.set_ylim(0, 92); ax.set_ylabel("いちばん薄い所の厚さ（目標を100とした%）"); ax.legend(frameon=False, fontsize=9, loc="upper right", ncol=2); ax.set_title("差の大きさは山の形とゆれ方で変わり、片側へ最大5の波では逆になる")
    save(fig, "a3267_by_shape.png", SRC + "。重ね幅50%・ぶれ5。左の3組は1,000面、右の2組は先頭の500面の平均。細い線は平均の幅。差は途中のゆれ−丸ごと")

    # 図3：ゆれの長さ
    r = rows[:4]; L = [30, 100, 300, 1000]; v = [q["wobble"] for q in r]; fig, ax = plt.subplots(figsize=(8, 4.2))
    ax.bar(range(4), [q[0] for q in v], width=.55, color=BLUE, label="帯の途中でゆれる", **HATCH); ax.errorbar(range(4), [q[0] for q in v], yerr=err(v), fmt="none", ecolor=INK, capsize=3, lw=1)
    w5 = out["main"]["whole"]; ax.bar(4, w5[0], width=.55, color=BLUE, label="帯ごとに丸ごとずれる"); ax.errorbar(4, w5[0], yerr=err([w5]), fmt="none", ecolor=INK, capsize=3, lw=1)
    for i, q in enumerate(v + [w5]): ax.text(i, q[2] + 1.2, f"{q[0]:.1f}%", ha="center", fontsize=10)
    ax.set_xticks(range(5)); ax.set_xticklabels([f"{k:,}" for k in L] + ["丸ごと"]); ax.set_xlabel("ゆれの長さ（2点の関係が0.37に落ちる縦の離れ）"); ax.set_ylim(0, 90)
    ax.set_ylabel("いちばん薄い所の厚さ（目標を100とした%）"); ax.legend(frameon=False, fontsize=9, loc="upper left", ncol=2); ax.set_title("ゆれが長いほど、丸ごとのずれに近づく")
    save(fig, "a3267_by_length.png", SRC + "。重ね幅50%・ぶれ5・主の山の形。1,000面の平均")
    finish(out, "a3267_main.json", t0)


if __name__ == "__main__":
    main()
