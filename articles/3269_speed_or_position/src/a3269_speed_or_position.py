"""3269 送りの速さが帯ごとに±10%ばらつくのと、送りの位置が±5ぶれるのとでは、厚さの振れはどちらが何倍大きいのか？（塗りの重ね幅）

共通の場（場の種3261）を使う。±10%・±5はどちらも標準偏差。帯の量は1÷速さで、遅いほど厚い。
速さだけがばらつく面と、位置だけがぶれる面を、同じ10,000面で比べる。計算で出した振れも並べる。
場面の種 3269 は、最大で±10%の平らな散らばりの確かめだけに使う。
"""
import json
import numpy as np
from common import (make_field, coat, exact, moments, swing, swing_band, thin, mean_band, boot_band, field_check, rounded,
                    round_half_up, steep, gentle, broad, FIELD_EXPECTED, FIELD_SEED, P25, P50, P67, SHAKE, RES, DATA,
                    save, plt, BLUE, ORANGE, GREEN, GRAY, INK)

SRC = "出典：作成者が置いた架空の面（記事3269。乱数の種 3261）"
SEEDS = range(326101, 326106)            # 場の作り直しの種
HEAD = 2500                              # 確かめに使う面の数（先頭から）
SHAPES = (("主の形", steep, "-"), ("なだらかな山", gentle, "--"), ("平らに近い山", broad, ":"))


def head(F, n=HEAD):
    return {k: v[:n] for k, v in F.items()}


def still(pitch, shapes, n=20000):
    """ぶれのない面の厚さ（繰り返し1つ分、両端を入れた等間隔の点）。shapes は帯の番号ごとの形の並び"""
    k = len(shapes); x = np.linspace(0, k * pitch, k * n + 1); m = k * (int(np.ceil(100 / pitch)) + 2)
    return sum(shapes[j % k]((x - j * pitch) / 50) for j in range(-m, m + k + 1)) * pitch / 100


def area_below(t, line=.8):
    """線に届かない広さ（%）。点と点の間は直線でつないで、線を横切る所を出す"""
    a, b = t[:-1] - line, t[1:] - line; low = np.maximum(-a, 0) + np.maximum(-b, 0)
    return float(100 * np.where((a < 0) & (b < 0), 1, low / np.maximum(np.abs(a) + np.abs(b), 1e-300)).mean())


def pct_range(rows, key):
    """作り直しの値の、いちばん小さい値と大きい値"""
    v = [r[key][0] if isinstance(r[key], list) else r[key] for r in rows]
    return [min(v), max(v)]


def flat_row(d):
    """値・幅の下・幅の上の並びを、csv の3列に開く"""
    out = {}
    for k, v in d.items():
        if isinstance(v, (list, tuple)):
            out[k], out[k + "_low"], out[k + "_high"] = v
        else:
            out[k] = v
    return out


def wcsv(path, rows):
    rows = [flat_row(r) for r in rows]
    with open(path, "w", encoding="utf-8") as f:
        ks = list(rows[0]); f.write(",".join(ks) + "\n")
        for x in rows:
            f.write(",".join(f"{x[k]:.6f}" if isinstance(x[k], float) else str(x[k]) for k in ks) + "\n")


def lab(v, nd=2):
    """図の数字：四捨五入。負の符号は−"""
    return f"{round_half_up(round(v, 9), nd) + 0.0:.{nd}f}".replace("-", "−")


def checked():
    got = rounded(field_check())
    return {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}


def dump(name, out):
    with open(RES / name, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)


def whisker(ax, x, b):
    """幅の線"""
    ax.plot([x, x], b[1:], color=INK, lw=1.2)


def amount(F, c=.1):
    """帯ごとの量の倍率＝1÷速さ。速さは1のまわりに標準偏差 c でばらつく"""
    return 1 / (1 + c * F["v"])


def swing_calc(pitch, shake=SHAKE, shape=steep, am=1.0, asd=0.0, n=400):
    """計算で出す厚さの振れ：帯1本ずつの平均と2乗の平均を足し合わせる。am・asd は帯の量の倍率の平均と標準偏差"""
    x = (np.arange(n) + .5) / n * pitch; q = (np.arange(401) - 200) / 200 * 8; w = np.exp(-q * q / 2); w /= w.sum()
    m = int(np.ceil((50 + 8 * shake) / pitch)) + 1; A = np.zeros(n); V = np.zeros(n)
    for j in range(-m, m + 1):
        h = shape((x[:, None] - j * pitch - shake * q) / 50) if shake else shape((x[:, None] - j * pitch) / 50)
        ww = w if shake else np.ones(1); a, b = h @ ww, (h * h) @ ww
        A += am * a; V += (am ** 2 + asd ** 2) * b - (am * a) ** 2
    return float(100 * np.sqrt((V + A * A).mean() - A.mean() ** 2) / A.mean())


def added(s, z0):
    """もともとの振れ z0 を2乗で引いた、足された分"""
    return float(max(s * s - z0 * z0, 0) ** .5)


def compare(F, pitch=P50, shake=SHAKE, c=.1, shape=steep):
    """速さだけ・位置だけの2つの面の、振れ・足された分・薄い所の広さ"""
    z0 = exact(pitch, shape)["swing"]
    A, B = coat(F, pitch, 0, shape, amount=amount(F, c)), coat(F, pitch, shake, shape)
    a, b = moments(A), moments(B); ta, tb = thin(A), thin(B); sa, sb = swing_band(A), swing_band(B)
    return {"none": z0, "speed": list(sa), "position": list(sb),
            "ratio": list(boot_band(lambda x, y, u, v: swing(u, v) / swing(x, y), *a, *b)),
            "added_speed": added(sa[0], z0), "added_position": added(sb[0], z0),
            "added_ratio": list(boot_band(lambda x, y, u, v: added(swing(u, v), z0) / max(added(swing(x, y), z0), 1e-9), *a, *b)),
            "thin_none": area_below(still(pitch, [shape])), "thin_speed": list(mean_band(ta)), "thin_position": list(mean_band(tb)),
            "thin_diff": list(mean_band(tb - ta)), "mean_speed": float(100 * A.mean()), "mean_position": float(100 * B.mean())}


def main():
    out = {"field_check": checked()}
    F = make_field(); w = amount(F)
    out["main"] = compare(F)
    out["calc"] = {"amount_mean": float(w.mean()), "amount_sd": float(w.std()),
                   "speed": swing_calc(P50, 0, am=w.mean(), asd=w.std()), "position": swing_calc(P50)}
    out["calc"]["ratio"] = out["calc"]["position"] / out["calc"]["speed"]
    # ---- 速さがばらつく面は平均が1%ほど厚い。平均を目標にそろえても薄い所の広さを数える ----
    A = coat(F, P50, 0, amount=w); out["thin_speed_mean_adjusted"] = list(mean_band(thin(A / A.mean()))); del A
    # ---- 作り直し5通り（10,000面） ----
    rows = []
    for s in SEEDS:
        r = compare(make_field(s)); rows.append({"seed": s, **{k: r[k] for k in ("speed", "position", "ratio", "added_ratio", "thin_speed", "thin_position", "thin_diff")}})
    out["remake"] = rows; out["remake_range"] = {k: pct_range(rows, k) for k in rows[0] if k != "seed"}
    # ---- 確かめ（先頭の2,500面） ----
    H = head(F); chk = []
    def add(group, name, **k):
        chk.append({"group": group, "name": name, **compare(H, **k)})
    add("主", "主と同じ置き方")
    for o, p in ((25, P25), (67, P67)): add("重ね幅", "重ね幅%d%%" % o, pitch=p)
    for k in (2, 3, 4, 10): add("位置", "位置のぶれ%d" % k, shake=k)
    for c, t in ((.05, "5"), (.125, "12.5"), (.15, "15")): add("速さ", "速さのばらつき%s%%" % t, c=c)
    for nm, s, _ in SHAPES[1:]: add("山の形", nm, shape=s)
    out["checks"] = chk; wcsv(RES / "checks.csv", chk)
    # ---- つり合う位置のぶれ（計算） ----
    out["balance"] = [{"overlap": o, "speed10": swing_calc(p, 0, am=w.mean(), asd=w.std()),
                       **{"position%g" % k: swing_calc(p, k) for k in (3, 4, 4.25, 4.5, 5)}} for o, p in ((25, P25), (50, P50), (67, P67))]
    wcsv(RES / "balance.csv", out["balance"])
    # ---- 最大で±10%・±5の平らな散らばり、両方いっしょ ----
    U = np.random.default_rng([3269, FIELD_SEED]).uniform(-1, 1, H["v"].shape); G = dict(H)
    G["z"] = np.stack([np.random.default_rng([FIELD_SEED, 9, i]).uniform(-3 ** .5, 3 ** .5, H["z"][:, i].shape) for i in (0, 1)], 1)
    out["flat_spread"] = {"speed": list(swing_band(coat(H, shake=0, amount=1 / (1 + .1 * U)))), "position": list(swing_band(coat(G, shake=5 / 3 ** .5)))}
    T = coat(H, amount=amount(H)); out["both"] = {"swing": list(swing_band(T)), "thin": list(mean_band(thin(T)))}
    dump("a3269_main.json", out)
    wcsv(DATA / "ratio_by_setting.csv", [{"group": r["group"], "name": r["name"], "ratio": r["ratio"]} for r in chk])

    # ---- 図1：重ね幅ごとの振れ ----
    fig, ax = plt.subplots(figsize=(8.6, 4.4)); m = out["main"]
    by = [("25%", chk[1], ORANGE), ("50%（主）", m, BLUE), ("67%", chk[2], GREEN)]
    for i, (nm, r, c) in enumerate(by):
        for dx, k, fc in ((-.19, "speed", "white"), (.19, "position", c)):
            ax.bar(i + dx, r[k][0], .34, color=fc, edgecolor=c, lw=1.8); whisker(ax, i + dx, r[k])
            ax.text(i + dx, r[k][2] + .25, lab(r[k][0]), ha="center", fontsize=10)
        ax.plot([i - .4, i + .4], [r["none"]] * 2, color=INK, ls=":", lw=1.3)
    ax.bar(0, 0, color="white", edgecolor=INK, lw=1.5, label="速さだけがばらつく（標準偏差10%）"); ax.bar(0, 0, color=INK, label="位置だけがぶれる（標準偏差5）")
    ax.plot([], [], color=INK, ls=":", lw=1.3, label="どちらもないとき（計算の値）")
    ax.set_xticks(range(3)); ax.set_xticklabels(["重ね幅" + b[0] for b in by]); ax.set_ylim(0, 21); ax.set_ylabel("厚さの振れ（%）")
    ax.legend(frameon=False, fontsize=9.5, loc="upper right"); ax.set_title("重ね幅50%では、速さの10%と位置の5の振れはほとんど並ぶ", fontsize=12.5)
    save(fig, "a3269_swing_by_overlap.png", SRC + "。50%は10,000面、25%・67%は先頭の2,500面")
    # ---- 図2：何倍かは置き方で逆になる ----
    fig, ax = plt.subplots(figsize=(8.8, 5)); g = [r for r in chk if r["group"] != "重ね幅"]
    ys = []; y = 0; prev = None
    for r in g:
        if prev and r["group"] != prev: y += .6
        ys.append(y); y += 1; prev = r["group"]
    for r, y in zip(g, ys):
        v = r["ratio"]; ax.plot(v[1:], [y, y], color=INK, lw=1.4); ax.plot(v[0], y, "o", color=BLUE, ms=9 if r["group"] == "主" else 7)
        ax.text(v[2] + .025 if v[0] > 1 else v[1] - .025, y, lab(v[0], 2) + "倍", ha="left" if v[0] > 1 else "right", va="center", fontsize=10)
    ax.axvline(1, color=INK, ls="--", lw=1); ax.set_yticks(ys); ax.set_yticklabels(["位置のぶれ5・速さ10%（主）" if r["group"] == "主" else r["name"] for r in g]); ax.invert_yaxis()
    ax.set_xlim(.6, 2.0); ax.set_xlabel("位置だけの振れは、速さだけの振れの何倍か（1つだけ置き方を変える）")
    ax.text(.99, -.75, "← 速さの方が大きい", ha="right", fontsize=9.5); ax.text(1.01, -.75, "位置の方が大きい →", ha="left", fontsize=9.5)
    ax.set_title("どちらが大きいかは、ぶれの大きさと山の形で入れかわる（重ね幅50%）", fontsize=12.5, pad=16)
    save(fig, "a3269_which_is_larger.png", SRC + "。先頭の2,500面。横の線は面を選び直した幅")
    # ---- 図3：薄い所の広さ ----
    fig, ax = plt.subplots(figsize=(8.6, 4.4)); by = [("主の形", m), ("なだらかな山", chk[-2]), ("平らに近い山", chk[-1])]
    for i, (nm, r) in enumerate(by):
        for dx, k, fc in ((-.19, "thin_speed", "white"), (.19, "thin_position", BLUE)):
            ax.bar(i + dx, r[k][0], .34, color=fc, edgecolor=BLUE, lw=1.8, label={"thin_speed": "速さだけがばらつく（標準偏差10%）", "thin_position": "位置だけがぶれる（標準偏差5）"}[k] if i == 0 else None)
            whisker(ax, i + dx, r[k]); ax.text(i + dx, r[k][2] + .35, lab(r[k][0]), ha="center", fontsize=10, zorder=6, bbox=dict(fc="white", ec="none", pad=.6))
        ax.plot([i - .4, i + .4], [r["thin_none"]] * 2, color=INK, ls=":", lw=1.4, label="どちらもないとき（計算の値）" if i == 0 else None)
    ax.set_xticks(range(3)); ax.set_xticklabels([b[0] for b in by]); ax.set_ylim(0, 21); ax.set_ylabel("目標の8割に届かない広さ（面の%）")
    ax.legend(frameon=False, fontsize=9.5, loc="upper left"); ax.set_title("主の形でも、薄い所の広さで比べると差は振れより開く（重ね幅50%）", fontsize=12.5)
    save(fig, "a3269_thin_area.png", SRC + "。主の形は10,000面、ほかは先頭の2,500面")


if __name__ == "__main__":
    main()
