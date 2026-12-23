"""3265 同じ量を1回で塗るのと半分ずつ2回に分けて同じ向きに塗るのとで、いちばん薄い所の厚さは何ポイント違うのか？（塗りの重ね幅）

共通の場（場の種3261）を使う。3回に分ける確かめだけ、この場面の種（3265）で3回目のぶれを足す。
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


def two(F, pitch=P50, shake=SHAKE, shape=steep, shift=0.0, walk=False, width=SIZE):
    """1回で塗った面と、半分ずつ2回に分けて塗った面。shift=0.5 で2回目を間隔の半分ずらす。width は数える横の広さ"""
    a = coat(F, pitch, shake, shape, walk=walk)
    b = (a + coat(F, pitch, shake, shape, 1, shift, walk)) / 2
    return a[:, :width], b[:, :width]


def compare(a, b):
    x, y = lowest(a), lowest(b)
    return {"one": band(x), "two": band(y), "diff": band(y - x), "two_thinner_pct": band(100.0 * (y < x)),
            "swing_one": list(swing_band(a)), "swing_two": list(swing_band(b)), "thin_one": band(thin(a)), "thin_two": band(thin(b))}


def edge_low(F, turns):
    """主の形では、いちばん薄い所は必ず帯の縁か面の端にある（作りどおり）。その場所だけの厚さから出した本当の最小"""
    C = [centers(F["phase"][:, 0], F["z"][:, i]) for i in range(turns)]; c = np.concatenate(C, 1)
    x = np.clip(np.concatenate([c - 50, c + 50], 1), 0, SIZE); out = np.empty(len(c))
    for i in range(0, len(c), 250):
        s = slice(i, i + 250)
        out[s] = (steep((x[s, :, None] - c[s, None]) / 50).sum(2) * P50 / BAND / turns).min(1)
    return 100 * out


def plain_gap(F, a, b, faces=5, step=7):
    """照らし合わせ：先頭の面を、点ごと・帯ごとに1つずつ足して数えた厚さとの差の最大"""
    gap = 0.0
    for i in range(faces):
        for x in range(0, SIZE, step):
            t = []
            for turn in (0, 1):
                h = 0.0
                for k in range(26):
                    u = (x + .5 - (-LEFT + (k + F["phase"][i, 0]) * 50 + 5 * F["z"][i, turn, k])) / 50
                    if abs(u) < 1: h += 1.5 * (1 - u * u) * .5
                t.append(h)
            gap = max(gap, abs(t[0] - a[i, x]), abs((t[0] + t[1]) / 2 - b[i, x]))
    return float(gap)


def main():
    t0 = time.time(); out = start(); F = make_field(); a, b = two(F)
    out["main"] = {"faces": FACES, **compare(a, b)}
    out["calm"] = {n: float(100 * s(np.zeros(1))[0] * P50 / BAND) for n, s in SHAPES}   # 帯の真ん中では両隣の帯がちょうど0になる。どの形もそこがいちばん薄い
    out["calm_fine_points"] = {n: exact(P50, s)["lowest"] for n, s in SHAPES}
    out["plain_check_max_gap"] = plain_gap(F, a, b)
    gap = lowest(b) - lowest(a); out["gap_q10_q50_q90"] = [float(q_inv(gap, q)) for q in (.1, .5, .9)]
    e = np.arange(-24, 62, 2); H = np.histogram(gap, e)[0]
    hist = [{"from": int(e[i]), "to": int(e[i + 1]), "faces": int(H[i])} for i in range(len(H))]
    out["hist_outside"] = int(FACES - H.sum()); write_csv(DATA / "gap_hist.csv", hist)
    cut = {"x": XS[:400], "one": 100 * a[0, :400], "two": 100 * b[0, :400]}
    write_csv(DATA / "first_face_cut.csv", [{k: float(v[i]) for k, v in cut.items()} for i in range(400)])
    rem = []
    for s in REMAKES:
        rem.append({"seed": s, **compare(*two(make_field(s)))})
    out["remake"] = rem; write_csv(RES / "remake.csv", rem)

    G = head(F); rows = []
    def add(name, **w):
        rows.append({"setting": name, "faces": HEAD, **compare(*two(G, **w))})
    add("主な置き方")
    for k in (0, 1, 2, 3, 7.5, 10): add(f"ぶれ{k}", shake=k)
    add("重ね幅25%", pitch=P25); add("重ね幅67%", pitch=P67)
    for n, s in SHAPES[1:]: add(n, shape=s)
    add("なだらかに薄くなる山・ぶれ2", shape=gentle, shake=2); add("平らに近い山・ぶれ2", shape=broad, shake=2); add("平らに近い山・ぶれ10", shape=broad, shake=10)
    add("2回目を間隔の半分ずらす", shift=.5); add("ずれが積もる", walk=True); add("横の広さ500", width=500); add("横の広さ250", width=250)
    out["settings"] = rows; write_csv(RES / "settings.csv", rows)
    x, y = edge_low(G, 1), edge_low(G, 2)
    out["edge_calc"] = {"faces": HEAD, "one": band(x), "two": band(y), "diff": band(y - x)}
    z3 = np.random.default_rng([3265, FIELD_SEED]).standard_normal((HEAD, KMAX))
    c = (coat(G) + coat(G, turn=1) + paint(centers(G["phase"][:, 0], z3))) / 3
    out["three"] = {"faces": HEAD, "three": band(lowest(c)), "three_minus_two": band(lowest(c) - lowest(b[:HEAD]))}

    # 図1：1面の断面
    fig, axs = plt.subplots(2, 1, figsize=(8, 5.2), sharex=True, sharey=True)
    for ax, k, t, ls in zip(axs, ("one", "two"), ("1回で塗る", "半分ずつ2回に分けて塗る"), ("-", "--")):
        ax.plot(cut["x"], cut[k], color=BLUE, lw=1.8, ls=ls, label="厚さ"); ax.axhline(80, color=INK, ls=":", lw=1.1)
        ax.fill_between(cut["x"], cut[k], 80, where=cut[k] < 80, facecolor=LIGHT, edgecolor=INK, lw=.5, label="目標の8割に届かない所", interpolate=True)
        i = int(cut[k].argmin()); ax.plot(cut["x"][i], cut[k][i], "o", color=INK, ms=5, label=f"この範囲でいちばん薄い所（{cut[k][i]:.1f}%）")
        ax.set_ylim(40, 150); ax.set_ylabel("厚さ（目標を100とした%）", fontsize=9); ax.set_title(t, fontsize=11, loc="left"); ax.legend(frameon=False, fontsize=8.5, loc="upper right", ncol=3)
    axs[1].set_xlabel("帯を横切る向きの位置（帯の幅が100。先頭の面の左から400まで）"); fig.tight_layout()
    save(fig, "a3265_first_face_cut.png", SRC + "。重ね幅50%・ぶれ5")

    # 図2：山の形ごと
    pick = [rows[0]] + [r for r in rows if r["setting"] in (SHAPES[1][0], SHAPES[2][0])]
    fig, ax = plt.subplots(figsize=(8, 4.4)); X = np.arange(3)
    for d, k, t, w in ((-.19, "one", "1回で塗る", {}), (.19, "two", "半分ずつ2回に分けて塗る", HATCH)):
        v = [r[k] for r in pick]; ax.bar(X + d, [q[0] for q in v], width=.36, color=BLUE, label=t, **w)
        ax.errorbar(X + d, [q[0] for q in v], yerr=err(v), fmt="none", ecolor=INK, capsize=3, lw=1)
        for p, q in zip(X + d, v): ax.text(p, 48, f"{q[0]:.1f}", ha="center", va="center", fontsize=10.5, bbox=dict(facecolor="white", edgecolor="none", pad=2))
    for p, (n, _) in zip(X, SHAPES):
        ax.plot([p - .4, p + .4], [out["calm"][n]] * 2, color=INK, ls=":", lw=1.4, label="ぶれがないとき（計算）" if p == 0 else None)
    ax.set_xticks(X); ax.set_xticklabels([f"{n}\n差 {r['diff'][0]:.1f}ポイント" for (n, _), r in zip(SHAPES, pick)], fontsize=9.5)
    ax.set_ylim(0, 125); ax.set_ylabel("いちばん薄い所の厚さ（目標を100とした%）"); ax.legend(frameon=False, fontsize=9, loc="upper right", ncol=3)
    ax.set_title("2回に分けたときの差は、山の形で大きく変わる")
    save(fig, "a3265_by_shape.png", SRC + "。重ね幅50%・ぶれ5。先頭の2,500面の平均。細い線は平均の幅")

    # 図3：面ごとの差
    fig, ax = plt.subplots(figsize=(8, 4.2))
    ax.bar([h["from"] for h in hist], [h["faces"] for h in hist], width=2, align="edge", facecolor="white", edgecolor=INK, lw=.9, label="面の数")
    ax.axvline(0, color=INK, ls=":", lw=1.5); top = max(H); ax.set_ylim(0, top * 1.2)
    rv = out["main"]["two_thinner_pct"][0]
    ax.text(-1, top * 1.08, f"2回に分けた方が薄い面 {rv:.1f}%", ha="right", fontsize=10); ax.text(1, top * 1.08, "2回に分けた方が厚い面", fontsize=10)
    ax.set_xlim(-20, 30); ax.set_xlabel("いちばん薄い所の厚さの差（2回−1回、ポイント）"); ax.set_ylabel("面の数（10,000面のうち）")
    ax.legend(frameon=False, fontsize=9, loc="center right"); ax.set_title("平均では2回の方が厚いが、逆になる面もある")
    save(fig, "a3265_gap_per_face.png", SRC + "。重ね幅50%・ぶれ5・主の山の形")
    finish(out, "a3265_main.json", t0)


if __name__ == "__main__":
    main()
