"""3140 片方の版だけ点の間隔が2%広がると、角度をそろえた2枚で塗られる面積は、幅600画素の図の端と真ん中で何ポイント違うか（網点の重なり）

2枚目の間隔は12.24画素で、点の大きさは同じ。2枚は画像の真ん中でぴったり合う。端＝4つの辺の中央、測るのは24画素四方。
"""
import json
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch
from common import (make_phase, plate, painted, radius_for, overlap_at, mean_band, round_half_up, field_check, rounded, save,
                    FIELD_EXPECTED, SIZE, GAP, BASE, DATA, RES, ORANGE, INK, GRAY)

NO = 3140
REMAKE = (312901, 312902, 312903, 312904, 312905)      # 場を作り直すときの種
WIDE = .02                                             # 2枚目の間隔の広がり
WIDES = (.005, .01, .015, .02, .03, .04)
SRC = f"出典：作成者が置いた架空のデータ（記事{NO}）。"
SPOTS = ("center", "left", "right", "top", "bottom", "left_top", "right_top", "left_bottom", "right_bottom")      # 測る9か所


def band(v):
    """組ごとの値の［平均, 幅の下, 幅の上］"""
    return list(mean_band(v))


def span(rows):
    """作り直した場の値の［いちばん小さい, いちばん大きい］"""
    return [float(min(rows)), float(max(rows))]


def show(v, nd=2, plus=False):
    """図の数字（四捨五入。マイナスは全角の記号）"""
    x = round_half_up(v, nd)
    return ("+" if plus and x > 0 else "−" if x < 0 else "") + f"{abs(x):.{nd}f}"


def write_csv(path, rows):
    ks = list(rows[0])
    with open(path, "w", encoding="utf-8") as h:
        h.write(",".join(ks) + "\n")
        for r in rows:
            h.write(",".join(f"{r[k]:.6f}" if isinstance(r[k], float) else str(r[k]) for k in ks) + "\n")


def check_field():
    """共通の場の確かめの値（場の種3129）と照らす"""
    raw = field_check(); got = rounded(raw)
    return {"expected": FIELD_EXPECTED, "got": got, "got_raw": raw, "all_equal": got == FIELD_EXPECTED}


def picture(ax, m, color, both=None):
    """塗った画素の見本図。both があれば、重なった所を INK で塗る"""
    z = m.astype(int) if both is None else m.astype(int) + both.astype(int)
    ax.imshow(z, cmap=ListedColormap(["white", color] + ([] if both is None else [INK])), vmin=0, vmax=1 if both is None else 2, interpolation="nearest")
    ax.set_xticks([]); ax.set_yticks([])
    for s in ax.spines.values(): s.set_visible(True); s.set_color(GRAY)


def spots(m, s):
    """9か所の s 画素四方の、塗られる面積（%）"""
    k, e = (SIZE - s) // 2, SIZE - s; t = lambda i, j: painted(m[i:i + s, j:j + s])
    return [t(k, k), t(k, 0), t(k, e), t(0, k), t(e, k), t(0, 0), t(0, e), t(e, 0), t(e, e)]


def second(p, wide, grow, anchor, tilt, turn):
    """2枚目の版。anchor（画像の真ん中からの横・縦、画素）で2枚のずれが0になる"""
    r, g2 = radius_for(), GAP * (1 + wide); t = np.deg2rad(BASE + tilt)
    a = np.array([[np.cos(t), np.sin(t)], [-np.sin(t), np.cos(t)]]) @ np.array(anchor, float)
    return plate(tilt + turn, a / g2 - (a / GAP - p), r * (1 + wide) if grow else r, g2)


def by_formula(wide=WIDE, side=24, anchor=(0, 0), tilt=0):
    """角度も間隔も同じ2枚の重なりの式に、場所ごとの2枚のずれを入れた塗られる面積（%）。四方の中の画素ごとに出して平均する"""
    r, g2, k, e = radius_for(), GAP * (1 + wide), (SIZE - side) // 2, SIZE - side; t = np.deg2rad(BASE + tilt); q = np.arange(side) + .5 - SIZE / 2; out = {}
    for n, (i, j) in zip(SPOTS, ((k, k), (k, 0), (k, e), (0, k), (e, k), (0, 0), (0, e), (e, 0), (e, e))):
        x, y = np.meshgrid(j + q - anchor[0], i + q - anchor[1]); s = np.stack([x * np.cos(t) + y * np.sin(t), -x * np.sin(t) + y * np.cos(t)], -1) * (1 / GAP - 1 / g2)
        out[n] = float((80 - overlap_at(s % 1, r)).mean())
    e4, c4 = np.mean([out[n] for n in SPOTS[1:5]]), np.mean([out[n] for n in SPOTS[5:]])
    return {"center": out["center"], "edge": float(e4), "corner": float(c4), "edge_minus_center": float(e4 - out["center"]), "corner_minus_center": float(c4 - out["center"]), "spots": out}


def case(P, wide=WIDE, grow=False, side=24, anchor=(0, 0), tilt=0, turn=0):
    V, T = [], []
    for p in P:
        m = plate(tilt, p[0]) | second(p[0], wide, grow, anchor, tilt, turn); V.append(spots(m, side)); T.append(painted(m))
    V = np.array(V); c, e, k = V[:, 0], V[:, 1:5].mean(1), V[:, 5:].mean(1)
    return {"center": band(c), "edge": band(e), "corner": band(k), "edge_minus_center": band(e - c), "corner_minus_center": band(k - c), "sets_edge_higher": int((e > c).sum()),
            "spots": {n: float(V[:, i].mean()) for i, n in enumerate(SPOTS)}, "whole": band(T)}


def main():
    P = make_phase(); out = {"field_check": check_field()}
    A = {"主な置き方": {}, "左の辺の中央で合わせる": dict(anchor=(-300, 0)), "左上の角で合わせる": dict(anchor=(-300, -300)), "点の大きさも2%太る": dict(grow=True),
         "測る四方を12画素に": dict(side=12), "測る四方を50画素に": dict(side=50), "傾きを0度に": dict(tilt=-10), "15度の角度の差を付ける": dict(turn=15)}
    R = {k: case(P, **v) for k, v in A.items()}; M = R["主な置き方"]; out["main"] = M; out["other_cases"] = {k: v for k, v in R.items() if k != "主な置き方"}
    out["by_wide"] = {str(w): M if w == WIDE else case(P, w) for w in WIDES}
    out["by_formula"] = {"wide": {str(w): by_formula(w) for w in WIDES}, "左の辺の中央で合わせる": by_formula(anchor=(-300, 0)), "左上の角で合わせる": by_formula(anchor=(-300, -300)), "傾きを0度に": by_formula(tilt=-10)}
    r2 = GAP * (1 + WIDE); out["formula"] = {"gap2": r2, "edge_shift_px": 300 * WIDE, "stripe_gap": GAP * r2 / (r2 - GAP), "edge_shift_in_gaps": {str(w): 300 * w / GAP for w in WIDES}}
    xs = list(range(288, 577, 24)); prof = []
    for p in P:
        m = plate(0, p[0]) | second(p[0], WIDE, False, (0, 0), 0, 0); prof.append([painted(m[288:312, j:j + 24]) for j in xs])
    prof = [band(v) for v in np.array(prof).T]; out["profile"] = [{"px_from_center": j - 288, "painted": b} for j, b in zip(xs, prof)]
    re = [case(make_phase(k)) for k in REMAKE]
    out["remake"] = {"seeds": list(REMAKE), **{k: [z[k][0] for z in re] for k in ("center", "edge", "corner", "edge_minus_center", "corner_minus_center")}}
    out["remake_span"] = {k: span(v) for k, v in out["remake"].items() if k != "seeds"}
    json.dump(out, open(RES / f"a{NO}_main.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    row = lambda nm, w, z: {"case": nm, "wide_pct": float(100 * w), **{k: z[k][0] for k in ("center", "edge", "corner")}, "edge_minus_center": z["edge_minus_center"][0], "lo": z["edge_minus_center"][1], "hi": z["edge_minus_center"][2], "corner_minus_center": z["corner_minus_center"][0]}
    write_csv(RES / "cases.csv", [row(k, WIDE, v) for k, v in R.items()] + [row("間隔の広がりだけを変える", w, out["by_wide"][str(w)]) for w in WIDES if w != WIDE])
    write_csv(RES / "nine_spots.csv", [{"case": k, **v["spots"]} for k, v in R.items()])
    write_csv(DATA / "profile.csv", [{"px_from_center": j - 288, "painted": b[0], "lo": b[1], "hi": b[2]} for j, b in zip(xs, prof)])

    # 図1：真ん中から右の端まで
    fig, ax = plt.subplots(figsize=(8, 4.6)); x = np.array(xs) - 288; y = np.array(prof)
    ax.errorbar(x, y[:, 0], [y[:, 0] - y[:, 1], y[:, 2] - y[:, 0]], color=ORANGE, marker="o", ecolor=INK, elinewidth=1, capsize=3, label="24画素四方ごとの塗られる面積（縦の線は95%の幅）")
    for i in (0, -1): ax.text(x[i] + (4 if i == 0 else 0), y[i, 0] + (-3 if i == 0 else 1.8), f"{show(y[i, 0])}%", ha="left" if i == 0 else "center", fontsize=10)
    ax.set_xlabel("真ん中から右への距離（画素）"); ax.set_ylabel("2枚で塗られる面積（%）"); ax.set_ylim(0, 80); ax.set_xticks(x[::2]); ax.set_title("真ん中で合わせると、端へ行くほど塗られる面積が増える"); ax.legend(fontsize=9.5, frameon=False, loc="lower right")
    save(fig, f"a{NO}_profile.png", SRC + "片方の間隔が2%広い2枚。100組の平均")

    # 図2：合わせる場所を変える
    fig, axes = plt.subplots(1, 3, figsize=(11, 4.1), sharey=True)
    for ax, k, tt in zip(axes, ("主な置き方", "左の辺の中央で合わせる", "左上の角で合わせる"), ("真ん中で合わせる", "左の辺の中央で合わせる", "左上の角で合わせる")):
        s = R[k]["spots"]; ns = ("left", "center", "right", "top", "bottom"); v = [s[n] for n in ns]
        ax.bar(range(5), v, width=.6, color=ORANGE, label="2枚で塗られる面積")
        for i, z in enumerate(v): ax.text(i, z + 1.3, show(z, 1), ha="center", fontsize=9)
        ax.set_xticks(range(5)); ax.set_xticklabels(["左の端", "真ん中", "右の端", "上の端", "下の端"], fontsize=8.5); ax.set_ylim(0, 100); ax.set_title(f"{tt}\n端の平均−真ん中：{show(R[k]['edge_minus_center'][0], 2, True)}ポイント", fontsize=10.5)
    axes[0].set_ylabel("塗られる面積（%）"); axes[0].legend(fontsize=9, frameon=False, loc="upper left"); fig.suptitle("合わせる場所を変えると、端と真ん中の向きが入れかわる", fontsize=13); fig.tight_layout()
    save(fig, f"a{NO}_by_anchor.png", SRC + "片方の間隔が2%広い2枚。24画素四方、100組の平均", y=-.005)

    # 図3：広がりの大きさ
    fig, ax = plt.subplots(figsize=(8, 4.4)); z = [out["by_wide"][str(w)]["edge_minus_center"] for w in WIDES]; i = np.arange(len(WIDES)); y = np.array(z)
    ax.bar(i, y[:, 0], width=.6, color=ORANGE, label="端の平均−真ん中"); ax.errorbar(i, y[:, 0], [y[:, 0] - y[:, 1], y[:, 2] - y[:, 0]], fmt="none", ecolor=INK, capsize=3, lw=1, label="95%の幅")
    for a, b in zip(i, y): ax.text(a - .02, b[2] + .9, show(b[0], 2, True), ha="center", fontsize=9.5)
    ax.set_xticks(i); ax.set_xticklabels([f"{100 * w:g}%\n（{300 * w:g}画素）" for w in WIDES], fontsize=9); ax.set_xlabel("片方の版の間隔の広がり（かっこの中は、辺での2枚のずれ）"); ax.set_ylabel("塗られる面積の差（ポイント）"); ax.set_ylim(0, 31)
    ax.set_title("広がりが大きいほど、差が開くわけではない"); ax.plot(i + .2, [out["by_formula"]["wide"][str(w)]["edge_minus_center"] for w in WIDES], "D", color=GRAY, ms=6, label="重なりの式の値"); ax.legend(fontsize=9.5, frameon=False, loc="upper left")
    save(fig, f"a{NO}_by_wide.png", SRC + "2枚を真ん中で合わせたとき。100組の平均", y=-.04)

    # 図4：見本図
    a, b = plate(0, P[0, 0]), second(P[0, 0], WIDE, False, (0, 0), 0, 0); fig, axes = plt.subplots(1, 3, figsize=(10.5, 4.1)); n = 72
    for ax, (i, j), tt in zip(axes, ((264, 264), (264, 528), (0, 528)), ("真ん中", "右の端", "右上の角")):
        q = (slice(i, i + n), slice(j, j + n)); picture(ax, a[q], ORANGE, b[q]); ax.set_title(tt, fontsize=11.5)
    fig.legend(handles=[Patch(color=ORANGE, label="1枚だけで塗られた所"), Patch(color=INK, label="重なった所"), Patch(fc="white", ec=GRAY, label="塗られない所")], loc="lower center", ncol=3, fontsize=9.5, frameon=False, bbox_to_anchor=(.5, -.05))
    fig.suptitle("同じ2枚でも、場所で重なり方が違う（真ん中で合わせたとき）", fontsize=13); fig.tight_layout()
    save(fig, f"a{NO}_sample.png", SRC + "1組目の72画素四方ずつ", y=-.07)


if __name__ == "__main__":
    main()
