"""3215 手持ちの50色から16色を選んで塗ると、好きに選べる16色より色のずれは何倍になり、手持ちが200色なら何倍なのか？（色数を減らす絵）

30枚の架空の絵（場の種3213）と、絵ごとに別の手持ち200色（50色はその頭）を使う。
手持ちからは、ずれの2乗の合計がいちばん小さくなる色を1色ずつ足す。場面の種は使わない。
"""
import os
for _k in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_k] = "1"            # 足す順を決めて、流し直しの値をそろえる
import json
import time
import numpy as np
import matplotlib.pyplot as plt
from common import (make_field, make_hand, picked_colors, hand_colors, paint_near, gap, dist2, boot_band, mean_band, field_check, rounded, round_half_up, FIELD_EXPECTED, FIELD_SEED,
                    IMAGES, RES, DATA, save, BLUE, GREEN, INK)

SRC = "出典：作成者が置いた架空の絵30枚（乱数の種 3213）"
REMAKE = tuple(range(321301, 321306))       # 種を変えた作り直し5通り
VARY = [("ざらつき0.05", dict(noise=.05)), ("ざらつき0.15", dict(noise=.15)), ("区切り60", dict(patches=60)),
        ("区切り400", dict(patches=400)), ("色の幅半分", dict(span=.5)), ("なだらか2割", dict(flat=26)),
        ("なだらか8割", dict(flat=102))]


def tidy_num(z):
    """書き出す値を四捨五入で小数4桁にする（中の入れ物もたどる）"""
    if isinstance(z, dict):
        return {k: tidy_num(v) for k, v in z.items()}
    if isinstance(z, (list, tuple, np.ndarray)):
        return [tidy_num(v) for v in z]
    if isinstance(z, (bool, np.bool_)):
        return bool(z)
    if isinstance(z, (int, np.integer)):
        return int(z)
    return round_half_up(z, 4) if isinstance(z, (float, np.floating)) else z


def fmt(v, nd=4):
    return f"{round_half_up(v, nd):.{nd}f}"


def times(a, b):
    """30枚の平均どうしの割り算と、絵を選び直した幅"""
    return boot_band(lambda x, y: x / y, a, b)


def write_csv(path, head, rows):
    with open(path, "w", encoding="utf-8") as f:
        f.write(",".join(head) + "\n")
        for r in rows:
            f.write(",".join(fmt(x) if isinstance(x, (float, np.floating)) else str(x) for x in r) + "\n")


def check():
    got = rounded(field_check())
    return {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}


def near_gaps(F, P):
    """近い色で塗ったときの色のずれ［枚×行×列］。P は色の束［枚×色の数×3］"""
    return np.stack([gap(F[i], P[i][paint_near(F[i], P[i])]) for i in range(len(F))])


def picked(F, k, seed=FIELD_SEED, turn=0, rounds=30):
    """絵ごとに、絵の色から選んだ k 色"""
    return np.stack([picked_colors(F[i].reshape(-1, 3), k, i, seed, turn, rounds) for i in range(len(F))])


def swatch(ax, pal):
    """使う色の小さな列"""
    n = len(pal); w = 16 if n > 16 else n; h = -(-n // w); g = np.ones((h, w, 3)); g.reshape(-1, 3)[:n] = pal
    ax.imshow(g, interpolation="nearest", aspect="auto"); ax.set_xticks([]); ax.set_yticks([])
    for s in ax.spines.values():
        s.set_visible(False)


def picture(ax, img, title):
    ax.imshow(np.clip(img, 0, 1), interpolation="nearest"); ax.set_xticks([]); ax.set_yticks([]); ax.set_title(title, fontsize=11)
    for s in ax.spines.values():
        s.set_visible(True)


def on_hand(F, H, n, k):
    """手持ちの頭の n 色から、1色ずつ選んだ k 色"""
    return np.stack([H[i, hand_colors(F[i].reshape(-1, 3), H[i, :n], k)] for i in range(len(F))])


def snapped(P, H):
    """好きに選んだ色を、手持ちのいちばん近い色に置きかえる（同じ色が重なることがある）"""
    return np.stack([h[dist2(p, h).argmin(1)] for p, h in zip(P, H)])


def main():
    t0 = time.time(); out = {"field_check": check()}; g = lambda X, P: near_gaps(X, P).mean((1, 2))
    F, H = make_field(), make_hand(); P16 = picked(F, 16); base = g(F, P16)
    hand = {n: on_hand(F, H, n, 16) for n in (50, 100, 200)}; v = {n: g(F, hand[n]) for n in hand}
    out["main"] = {"picked16": mean_band(base)}
    for n in hand:
        r = v[n] / base
        out["main"]["hand%d" % n] = {"gap": mean_band(v[n]), "ratio": times(v[n], base), "images_hand_larger": int((v[n] > base).sum()), "ratio_per_image_min_max": [r.min(), r.max()]}
    out["ratio_50_over_200"] = times(v[50], v[200])
    whole = {n: g(F, H[:, :n]) for n in (50, 200)}
    out["use_all"] = {"hand%d" % n: {"gap": mean_band(whole[n]), "ratio": times(whole[n], base), "images_hand_larger": int((whole[n] > base).sum())} for n in whole}
    S = {n: snapped(P16, H[:, :n]) for n in (50, 200)}; sn = {n: g(F, S[n]) for n in S}
    out["snap"] = {"hand%d" % n: {"gap": mean_band(sn[n]), "ratio": times(sn[n], base), "different_colors_left": mean_band([len(np.unique(p, axis=0)) for p in S[n]])} for n in S}
    write_csv(DATA / "per_image.csv", ["image", "picked16", "hand50_16", "hand100_16", "hand200_16", "hand50_all", "hand200_all", "snap50", "snap200"],
              [(i + 1, base[i], v[50][i], v[100][i], v[200][i], whole[50][i], whole[200][i], sn[50][i], sn[200][i]) for i in range(IMAGES)])
    # 使う色の数
    rows = []
    for k in (8, 16, 32):
        b = base if k == 16 else g(F, picked(F, k))
        for n in (50, 200):
            x = v[n] if k == 16 else g(F, on_hand(F, H, n, k)); rows.append((k, n, b.mean(), x.mean()) + times(x, b))
    head = ["colors", "hand", "picked", "from_hand", "ratio", "low", "high"]
    out["by_colors"] = [dict(zip(head, z)) for z in rows]; write_csv(RES / "by_colors.csv", head, rows)
    print("色の数", round(time.time() - t0, 1), flush=True)
    kinds = [("主な絵", base, v[50], v[200])]
    for nm, kw in VARY:
        X = make_field(**kw); kinds.append((nm, g(X, picked(X, 16)), g(X, on_hand(X, H, 50, 16)), g(X, on_hand(X, H, 200, 16))))
    kr = [(k[0], k[1].mean(), k[2].mean(), k[3].mean()) + times(k[2], k[1]) + times(k[3], k[1]) for k in kinds]
    head = ["kind", "picked16", "hand50", "hand200", "ratio50", "low50", "high50", "ratio200", "low200", "high200"]
    out["by_kind"] = [dict(zip(head, z)) for z in kr]; write_csv(RES / "by_kind.csv", head, kr)
    print("絵の作り方", round(time.time() - t0, 1), flush=True)
    re = []
    for s in REMAKE:
        X, Y = make_field(s), make_hand(s); a, b, c, d = g(X, picked(X, 16, s)), g(X, on_hand(X, Y, 50, 16)), g(X, on_hand(X, Y, 200, 16)), g(X, Y[:, :50])
        re.append((s, a.mean(), b.mean(), c.mean(), b.mean() / a.mean(), c.mean() / a.mean(), d.mean() / a.mean(), int((b > a).sum()), int((c > a).sum())))
    head = ["seed", "picked16", "hand50", "hand200", "ratio50", "ratio200", "ratio50_all", "images_hand50_larger", "images_hand200_larger"]
    out["remake"] = [dict(zip(head, z)) for z in re]; write_csv(RES / "remake.csv", head, re)
    with open(RES / "a3215_main.json", "w", encoding="utf-8") as f:
        json.dump(tidy_num(out), f, ensure_ascii=False, indent=1)
    print("計算", round(time.time() - t0, 1), flush=True)

    st50, st200 = dict(color=GREEN, edgecolor=GREEN), dict(color="white", edgecolor=GREEN, hatch="///")
    bar = lambda ax, x, z, w, st, lab=None: (ax.bar(x, z[0], w, label=lab, linewidth=1.2, **st), ax.errorbar(x, z[0], [[z[0] - z[1]], [z[2] - z[0]]], fmt="none", ecolor=INK, lw=1, capsize=3))
    # ---- 図1：主な値 ----
    fig, ax = plt.subplots(figsize=(8.4, 4.4)); m = out["main"]
    for x, z, st, r, lab in ((0, m["picked16"], dict(color=BLUE, edgecolor=BLUE), None, "絵の色から選ぶ"), (1, m["hand50"]["gap"], st50, m["hand50"]["ratio"][0], "手持ち50色から選ぶ"),
                             (2, m["hand200"]["gap"], st200, m["hand200"]["ratio"][0], "手持ち200色から選ぶ")):
        bar(ax, x, z, .55, st, lab); ax.text(x, z[2] + .004, fmt(z[0]) + (f"（{fmt(r)}倍）" if r else ""), ha="center", fontsize=10)
    ax.axhline(m["picked16"][0], color=INK, ls=":", lw=1); ax.set_xticks(range(3)); ax.set_xticklabels(["好きに選べる16色", "手持ちの50色から16色", "手持ちの200色から16色"]); ax.set_ylim(0, .24); ax.legend(frameon=False, fontsize=9.5, loc="upper left", ncol=3)
    ax.set_ylabel("色のずれの平均"); ax.set_title("同じ16色でも、手持ちが少ないほど色のずれは大きい")
    save(fig, "a3215_main.png", SRC + "。細い線は平均の95%の幅、点線は好きに選べる16色の値")

    # ---- 図2：使う色の数 ----
    fig, axs = plt.subplots(1, 2, figsize=(10.4, 4.4), gridspec_kw={"width_ratios": [3, 2], "wspace": .1}, sharey=True)
    for j, (n, st) in enumerate(((50, st50), (200, st200))):
        for i, k in enumerate((8, 16, 32)):
            z = [t[4:] for t in rows if t[0] == k and t[1] == n][0]; bar(axs[0], i + (j - .5) * .38, z, .36, st, f"手持ち{n}色" if i == 0 else None)
            axs[0].text(i + (j - .5) * .38, z[2] + .03, fmt(z[0]), ha="center", fontsize=9)
        z = out["use_all"]["hand%d" % n]["ratio"]; bar(axs[1], j, z, .5, st); axs[1].text(j, z[2] + .03, fmt(z[0]), ha="center", fontsize=9)
    for ax in axs:
        ax.axhline(1, color=INK, ls=":", lw=1.2)
    axs[0].set_xticks(range(3)); axs[0].set_xticklabels(["8色を使う", "16色を使う", "32色を使う"]); axs[0].set_ylim(0, 2.5); axs[0].set_ylabel("色のずれの倍率"); axs[0].legend(frameon=False, fontsize=9.5, loc="upper left")
    axs[0].set_title("好きに選べる同じ数の色と比べる", fontsize=11.5); axs[1].set_title("手持ちを全部使い、\n好きに選べる16色と比べる", fontsize=11.5)
    axs[1].set_xticks([0, 1]); axs[1].set_xticklabels(["50色を全部", "200色を全部"]); axs[1].set_xlim(-.6, 1.6)
    save(fig, "a3215_by_colors.png", SRC + "。細い線は95%の幅、点線は1倍")

    # ---- 図3：絵の作り方 ----
    fig, ax = plt.subplots(figsize=(9, 4.8)); od = sorted(kr, key=lambda z: z[4]); y = np.arange(len(od))
    for a, mk, fc, lab, dy in ((4, "o", GREEN, "手持ち50色から16色", .13), (7, "o", "white", "手持ち200色から16色", -.13)):
        z = np.array([t[a:a + 3] for t in od]); ax.errorbar(z[:, 0], y + dy, xerr=[z[:, 0] - z[:, 1], z[:, 2] - z[:, 0]], fmt=mk, mfc=fc, mec=GREEN, mew=1.5, ms=8, ecolor=INK, elinewidth=1, capsize=3, label=lab)
        for yi, t in zip(y, z):
            ax.text(t[2] + .02, yi + dy, fmt(t[0]), fontsize=9, va="center")
    ax.axvline(1, color=INK, ls=":", lw=1.2); ax.set_yticks(y); ax.set_yticklabels([t[0] for t in od]); ax.set_xlim(.95, 2.45)
    ax.set_xlabel("好きに選べる16色と比べた、色のずれの倍率（点線は1倍）"); ax.legend(frameon=False, fontsize=9.5, loc="lower right"); ax.set_title("倍率は絵の作り方で動き、この8通りではどれも1倍を超える")
    save(fig, "a3215_by_kind.png", SRC + "。細い線は95%の幅")

    # ---- 図4：見本 ----
    fig, axs = plt.subplots(2, 4, figsize=(12.6, 4.1), gridspec_kw={"height_ratios": [7, 1], "hspace": .06}); picture(axs[0, 0], F[0], "元の絵（1枚目）"); axs[1, 0].axis("off")
    for j, (p, tt, z) in enumerate(((P16[0], "好きに選べる16色", base[0]), (hand[50][0], "手持ち50色から16色", v[50][0]), (hand[200][0], "手持ち200色から16色", v[200][0])), 1):
        picture(axs[0, j], p[paint_near(F[0], p)], f"{tt}\n（ずれ{fmt(z)}）"); swatch(axs[1, j], p); axs[1, j].set_xlabel("使った16色", fontsize=9)
    save(fig, "a3215_sample.png", SRC)
    print("done", round(time.time() - t0, 1))


if __name__ == "__main__":
    main()
