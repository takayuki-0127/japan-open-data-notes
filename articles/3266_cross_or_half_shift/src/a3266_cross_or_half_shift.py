"""3266 重ね幅25%で2回塗るとき、2回目を直角に塗るのと、送りの半分だけずらして同じ向きに塗るのとで、目標の8割に届かない広さは何倍違うのか？（塗りの重ね幅）

共通の場（場の種3261）を使う。この場面で足した乱数はない。
広さは面の%、差はポイント。値の3つ組は［平均, 幅の下, 幅の上］。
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


def cross(A, B, line=LINE):
    """1回目 A（横の位置で決まる）と2回目 B（縦の位置で決まる）を直角に重ねた面の、線に届かない広さ（面ごとの%）。
    2つの厚さの平均が線に届かない点の組を、並べ替えて数える（1,000×1,000の点を全部数えたのと同じ）"""
    n = A.shape[1]; A, B = np.sort(A, 1), np.sort(B, 1)
    return np.array([100 * np.searchsorted(b, 2 * line - a, side="left").sum() / n / n for a, b in zip(A, B)])


def second(F, pitch=P25, shake=SHAKE, shape=steep):
    """直角に塗る2回目：ぶれも、端と帯の位置の関係も、1回目と別"""
    return paint(centers(F["phase"][:, 1], F["z"][:, 1], pitch, shake), pitch, shape)


def compare(F, pitch=P25, shake=SHAKE, shape=steep, line=LINE):
    a = coat(F, pitch, shake, shape); x = cross(a, second(F, pitch, shake, shape), line)
    y = thin((a + coat(F, pitch, shake, shape, 1, .5)) / 2, line); z = thin((a + coat(F, pitch, shake, shape, 1)) / 2, line)
    return {"once": band(thin(a, line)), "same_place": band(z), "half_shift": band(y), "cross": band(x), "cross_over_half": ratio(x, y),
            "cross_minus_half": band(x - y), "cross_minus_same": band(x - z), "cross_narrower_pct": band(100.0 * (x < y))}


def main():
    t0 = time.time(); out = start(); F = make_field(); out["main"] = {"faces": FACES, **compare(F)}
    rem = [{"seed": s, **compare(make_field(s))} for s in REMAKES]
    out["remake"] = rem; write_csv(RES / "remake.csv", rem)
    G = head(F); by = []
    for n, s in SHAPES:
        for k in (0, 2, 3, 5, 7.5, 10, 12.5, 15, 20):
            by.append({"shape": n, "shake": float(k), "faces": HEAD, **compare(G, shake=k, shape=s)})
    out["by_shake"] = by; write_csv(RES / "by_shake.csv", by)
    rows = [{"setting": n, "faces": HEAD, **compare(G, **w)} for n, w in
            (("重ね幅50%", dict(pitch=P50)), ("重ね幅67%", dict(pitch=P67)), ("重ね幅50%・なだらかな山", dict(pitch=P50, shape=gentle)),
             ("重ね幅50%・平らに近い山", dict(pitch=P50, shape=broad)), ("線を7割", dict(line=.7)), ("線を7割5分", dict(line=.75)),
             ("線を8割5分", dict(line=.85)), ("線を9割", dict(line=.9)))]
    out["settings"] = rows; write_csv(RES / "settings.csv", rows)
    # いちばん薄い所と振れ
    a, b, c, d = coat(G, P25), second(G), coat(G, P25, turn=1, shift=.5), coat(G, P25, turn=1)
    out["other_measures"] = {"faces": HEAD, "lowest_cross": band((lowest(a) + lowest(b)) / 2), "lowest_half": band(lowest((a + c) / 2)), "lowest_same": band(lowest((a + d) / 2)),
                             "swing_cross": float(50 * np.sqrt(a.var() + b.var())), "swing_half": float(100 * ((a + c) / 2).std()), "swing_same": float(100 * ((a + d) / 2).std())}
    x = cross(a[:40], b[:40]); out["plain_check_max_gap"] = max(abs(x[i] - 100 * ((a[i][:, None] + b[i]) / 2 < LINE).mean()) for i in range(40))

    # 図1：4つの塗り方
    m = out["main"]; fig, ax = plt.subplots(figsize=(8, 4.4))
    st = [("once", "1回だけ", dict(color=ORANGE)), ("same_place", "同じ位置に2回", dict(facecolor="white", edgecolor=ORANGE, linewidth=2)),
          ("half_shift", "半分ずらして2回", dict(color=ORANGE, **HATCH)), ("cross", "2回目を直角に", dict(color=PURPLE))]
    for i, (k, t, w) in enumerate(st):
        v = m[k]; ax.bar(i, v[0], width=.6, label=t, **w); ax.errorbar(i, v[0], yerr=err([v]), fmt="none", ecolor=INK, capsize=3, lw=1); ax.text(i, v[2] + .25, f"{v[0]:.2f}%", ha="center", fontsize=11)
    ax.set_xticks(range(4)); ax.set_xticklabels([s[1] for s in st]); ax.set_ylim(0, 14); ax.set_ylabel("目標の8割に届かない広さ（面の%）"); ax.legend(frameon=False, fontsize=9, loc="upper right")
    ax.set_title("ぶれ5・主の山の形では、直角の方が半分ずらすより広い")
    save(fig, "a3266_four_ways.png", SRC + "。重ね幅25%・ぶれ5・10,000面の平均。細い線は平均の幅")

    # 図2：ぶれの大きさと山の形
    fig, axs = plt.subplots(1, 3, figsize=(11, 4.2), sharey=True)
    for ax, (n, _) in zip(axs, SHAPES):
        r = [q for q in by if q["shape"] == n]; X = [q["shake"] for q in r]
        ax.plot(X, [q["cross"][0] for q in r], "o-", color=PURPLE, lw=2, ms=5, label="2回目を直角に"); ax.plot(X, [q["half_shift"][0] for q in r], "s--", color=ORANGE, lw=2, ms=5, label="半分ずらして2回")
        ax.axvline(5, color=INK, ls=":", lw=1); ax.set_title(n, fontsize=11); ax.set_xlabel("手のぶれ（標準偏差）"); ax.set_xticks((0, 5, 10, 15, 20)); ax.set_ylim(0, 41)
    axs[0].set_ylabel("目標の8割に届かない広さ（面の%）"); axs[0].legend(frameon=True, framealpha=1, edgecolor="white", fontsize=9, loc="upper left")
    fig.suptitle("ぶれが大きいと差は消えて逆になり、平らに近い山ではぶれ5でほぼ重なる", fontsize=13); fig.tight_layout()
    save(fig, "a3266_by_shake_and_shape.png", SRC + "。重ね幅25%。先頭の2,500面の平均。点線はぶれ5")

    # 図3：先頭の面を上から見た図
    from matplotlib.colors import LinearSegmentedColormap
    cm = LinearSegmentedColormap.from_list("ink", ["white", INK]); w = 400
    Z = [100 * (a[0][None, :w] + b[0][:w, None]) / 2, np.repeat(100 * (a[0][None, :w] + c[0][None, :w]) / 2, w, 0)]
    fig, axs = plt.subplots(1, 2, figsize=(9.6, 4.6), constrained_layout=True)
    for ax, z, t in zip(axs, Z, ("2回目を直角に塗る", "半分ずらして同じ向きに塗る")):
        im = ax.imshow(z, cmap=cm, vmin=50, vmax=140, origin="lower", extent=(0, w, 0, w), interpolation="nearest"); ax.contour(np.arange(w) + .5, np.arange(w) + .5, z, levels=[80], colors=[INK], linewidths=.9)
        ax.set_title(f"{t}\n図の範囲で8割に届かない所 {100 * (z < 80).mean():.1f}%", fontsize=11); ax.set_xlabel("横の位置"); ax.set_ylabel("縦の位置")
    fig.colorbar(im, ax=axs, label="厚さ（目標を100とした%）", shrink=.85)
    save(fig, "a3266_seen_from_above.png", SRC + "。重ね幅25%・ぶれ5。先頭の面の隅400×400。細い線で囲んだ薄い色の所が8割未満")
    out["top_view_thin_pct"] = [float(100 * (z < 80).mean()) for z in Z]
    write_csv(DATA / "first_face_lines.csv", [{"position": float(XS[i]), "first": float(100 * a[0, i]), "second_cross": float(100 * b[0, i]), "second_half_shift": float(100 * c[0, i])} for i in range(w)])
    write_csv(DATA / "four_ways.csv", [{"way": t, "thin": m[k]} for k, t, _ in st])
    finish(out, "a3266_main.json", t0)


if __name__ == "__main__":
    main()
