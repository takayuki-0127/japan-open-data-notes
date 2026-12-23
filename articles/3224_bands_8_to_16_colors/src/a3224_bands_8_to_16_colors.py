"""3224 なだらかな所だけを8色で塗ると、同じ色の帯は何本になり、16色に倍にすると帯の数も倍になるか（色数を減らす絵）

上の77行だけから色を選んで塗り、縦1列を上から下へたどって色が変わる回数＋1を帯の数とする。横の数え方と、つながったかたまりの数でも数える。
場面で足す乱数は、ざらつきを足す確かめの [3224, 絵の番号] だけ。
"""
import json
import numpy as np
import matplotlib.pyplot as plt
from common import (make_field, picked_colors, equal_colors, paint_near, gap, mean_band, boot_band, round_half_up, field_check, rounded, save,
                    FIELD_EXPECTED, FIELD_SEED, FLAT, IMAGES, DATA, RES, BLUE, ORANGE, INK)

NO = 3224
SRC = f"出典：作成者が置いた架空の絵のなだらかな所（乱数の種 3213。記事{NO}）。"
TURN = 6                                               # なだらかな所から選ぶときの、始めの色の回
MID = 64                                               # 真ん中の縦1列（左から数えて65列目）
GRAIN = .02                                            # 確かめで足すざらつき（標準偏差）
CASES = [("主な置き方（77行）", {}), ("なだらか2割（26行）", dict(flat=26)), ("なだらか8割（102行）", dict(flat=102)), ("色の幅半分", dict(span=.5))]
REMAKE = (321301, 321302, 321303, 321304, 321305)      # 絵を作り直すときの種


def show(v, nd=4):
    """図の数字（四捨五入。割り算で出る小数の端の誤差は、先に9桁で丸めて消す）"""
    return f"{round_half_up(round(float(v), 9), nd):.{nd}f}".replace("-", "−")


def flat3(name, m):
    """［値, 下, 上］を csv の3列に広げる"""
    return {name: m[0], name + "_lo": m[1], name + "_hi": m[2]}


def write_csv(path, rows):
    ks = list(rows[0])
    with open(path, "w", encoding="utf-8") as h:
        h.write(",".join(ks) + "\n")
        for r in rows:
            h.write(",".join(f"{r[k]:.6f}" if isinstance(r[k], float) else str(r[k]) for k in ks) + "\n")


def check_field():
    """共通の場の確かめの値（場の種3213）と照らす"""
    raw = field_check(); got = rounded(raw)
    return {"expected": FIELD_EXPECTED, "got": got, "got_raw": raw, "all_equal": got == FIELD_EXPECTED}


def band(v):
    """絵ごとの値の平均［値, 下, 上］"""
    return list(mean_band(v))


def times(a, b):
    """30枚の平均どうしの割り算 a÷b［値, 下, 上］（絵を選び直した幅）"""
    return list(boot_band(lambda x, y: x / y, a, b))


def span(rows, keys):
    """作り直した通りの最小と最大"""
    return {k: [min(r[k] for r in rows), max(r[k] for r in rows)] for k in keys}


def flatten(a):
    return a.reshape(-1, 3)


def painted_gap(img, pal):
    """1枚の絵を、近い色で塗ったときの色のずれの平均"""
    return float(gap(img, pal[paint_near(img, pal)]).mean())


def bar(ax, x, m, text, up=.0, width=.62, **k):
    """縦の棒と、幅の線、数字"""
    ax.bar(x, m[0], width=width, **k); ax.plot([x, x], m[1:], color=INK, lw=1.3)
    ax.text(x, m[2] + up, text, ha="center", va="bottom", fontsize=9)


def picture(ax, img, title, pal=None):
    """絵をマスのまま（ぼかさずに）出し、下に使った色の列を添える"""
    ax.imshow(img, interpolation="nearest", vmin=0, vmax=1); ax.set_xticks([]); ax.set_yticks([]); ax.set_title(title, fontsize=10.5)
    for s in ax.spines.values():
        s.set_visible(False)
    if pal is not None:
        q = ax.inset_axes([0, -.1, 1, .07]); p = pal[np.argsort(pal.sum(1), kind="stable")]
        q.imshow(p[None], aspect="auto", interpolation="nearest", vmin=0, vmax=1); q.set_xticks([]); q.set_yticks([]); q.spines[:].set_visible(False)


def down(a):
    """縦1列を上から下へたどった帯の数（列の平均）"""
    return float((a[1:] != a[:-1]).sum(0).mean() + 1)


def across(a):
    """横1行を左から右へたどった帯の数（行の平均）"""
    return down(a.T)


def areas(a):
    """上下左右で同じ色がつながるかたまりの数（かたまりの中でいちばん小さい番号を、動かなくなるまで配る）"""
    H, W = a.shape; lab = np.arange(H * W).reshape(H, W)
    while True:
        old = lab.copy()
        for ax in (0, 1):
            for rev in (False, True):
                b, l = (np.flip(a, ax), np.flip(lab, ax)) if rev else (a, lab); b, l = (b, l) if ax == 0 else (b.T, l.T)
                for r in range(1, len(b)):
                    l[r] = np.where(b[r] == b[r - 1], np.minimum(l[r], l[r - 1]), l[r])
        if np.array_equal(old, lab):
            return len(np.unique(lab))


def areas_plain(a):
    """かたまりの数の別の作り（1マスずつ隣へたどる）"""
    H, W = a.shape; seen = np.zeros((H, W), bool); n = 0
    for y0 in range(H):
        for x0 in range(W):
            if seen[y0, x0]:
                continue
            n += 1; todo = [(y0, x0)]; seen[y0, x0] = True
            while todo:
                y, x = todo.pop()
                for v, u in ((y - 1, x), (y + 1, x), (y, x - 1), (y, x + 1)):
                    if 0 <= v < H and 0 <= u < W and not seen[v, u] and a[v, u] == a[y, x]:
                        seen[v, u] = True; todo.append((v, u))
    return n


def paint(T, k, seed=FIELD_SEED):
    """なだらかな所だけから k 色を選んで塗る。色と番号"""
    P = [picked_colors(flatten(t), k, i, seed, TURN) for i, t in enumerate(T)]; return P, [paint_near(t, p) for t, p in zip(T, P)]


def count(T, k, seed=FIELD_SEED):
    P, A = paint(T, k, seed); f = lambda fn: np.array([float(fn(a)) for a in A])
    return {"down": f(down), "across": f(across), "middle": f(lambda a: (a[1:, MID] != a[:-1, MID]).sum() + 1), "areas": f(areas), "gap": np.array([gap(t, p[a]).mean() for t, p, a in zip(T, P, A)])}


def double(a, b):
    """8色の値 a と16色の値 b から、倍になるかを見る"""
    return {n: {"c8": band(a[n]), "c16": band(b[n]), "times": times(b[n], a[n])} for n in a}


def main():
    out = {"field_check": check_field()}; T = make_field()[:, :FLAT]; C = {k: count(T, k) for k in (4, 8, 16, 32, 64)}; r = C[16]["down"] / C[8]["down"]
    out["main"] = {**double(C[8], C[16]), "times_by_picture_min_max": [float(r.min()), float(r.max())], "pictures_twice_or_more": int((r >= 2).sum()), "pictures_areas_twice_or_more": int((C[16]["areas"] >= 2 * C[8]["areas"]).sum())}
    ks = list(C); out["by_colors"] = [{"colors": k, **{n: band(C[k][n]) for n in C[k]}, **{"times_" + n: times(C[k][n], C[k // 2][n]) if k > 4 else [1.0] * 3 for n in ("down", "areas")}} for k in ks]
    out["areas_second_way_equal"] = all(int(C[k]["areas"][i]) == areas_plain(a) for k in (8, 16) for i, a in enumerate(paint(T, k)[1]))
    # ざらつきを足した絵を、足す前に選んだ色で塗る
    Z = np.stack([np.clip(t + GRAIN * np.random.default_rng([NO, i]).standard_normal(t.shape), 0, 1) for i, t in enumerate(T)]); g = {k: np.array([down(paint_near(z, p)) for z, p in zip(Z, paint(T, k)[0])]) for k in (8, 16)}
    out["with_grain"] = {"c8": band(g[8]), "c16": band(g[16]), "times": times(g[16], g[8])}
    e = {m ** 3: np.array([down(paint_near(t, equal_colors(m))) for t in T]) for m in (2, 4)}; out["equal_colors"] = {"c8": band(e[8]), "c64": band(e[64]), "times": times(e[64], e[8])}
    out["cases"] = []
    for n, k in CASES:
        S = make_field(**k)[:, :k.get("flat", FLAT)]; a, b = count(S, 8), count(S, 16); out["cases"].append({"case": n, "down": double(a, b)["down"], "areas": double(a, b)["areas"]})
    out["remake"] = []
    for s in REMAKE:
        S = make_field(s)[:, :FLAT]; a, b = count(S, 8, s), count(S, 16, s); q = b["down"] / a["down"]
        out["remake"].append({"seed": s, **{f"{n}_{w}": float(v[n].mean()) for n in ("down", "areas") for w, v in (("c8", a), ("c16", b))}, **{f"{n}_times": float(b[n].mean() / a[n].mean()) for n in ("down", "across", "areas")}, "pictures_twice_or_more": int((q >= 2).sum())})
    out["remake_range"] = span(out["remake"], list(out["remake"][0])[1:]); out["remake_areas_below_twice"] = sum(q["areas_times"] < 2 for q in out["remake"])
    (RES / f"a{NO}_main.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    write_csv(RES / "by_colors.csv", [{"colors": q["colors"], **{c: w for n in list(q)[1:] for c, w in flat3(n, q[n]).items()}} for q in out["by_colors"]])
    write_csv(RES / "cases.csv", [{"case": q["case"], **{c: w for n in ("down", "areas") for z in ("c8", "c16", "times") for c, w in flat3(f"{n}_{z}", q[n][z]).items()}} for q in out["cases"]])
    write_csv(DATA / "bands_by_picture.csv", [{"picture": i + 1, **{f"{n}_{k}": float(C[k][n][i]) for n in ("down", "across", "areas") for k in (8, 16)}, "times_down": float(r[i])} for i in range(IMAGES)])

    # 図1：絵の見本（1枚目）と、真ん中の縦1列
    fig, axs = plt.subplots(1, 3, figsize=(11.4, 3.7)); picture(axs[0], T[0], "元の絵のなだらかな所\n（77行×128列）")
    for ax, k in ((axs[1], 8), (axs[2], 16)):
        P, A = paint(T[:1], k); picture(ax, P[0][A[0]], f"選んだ{k}色：縦に数えた帯は平均{show(C[k]['down'][0])}本\nかたまりは{int(C[k]['areas'][0])}個", P[0]); ax.axvline(MID, color=INK, lw=1, ls=":")
    fig.suptitle("なだらかな所を8色と16色で塗ると、同じ色が帯になる（1枚目の絵）", fontsize=12.5); fig.tight_layout(); save(fig, f"a{NO}_picture.png", SRC + "下の列は使った色。点線は真ん中の縦1列")

    # 図2：色の数と帯の数
    fig, ax = plt.subplots(figsize=(8.8, 4.7)); x = np.arange(len(ks))
    for i, q in enumerate(out["by_colors"]):
        bar(ax, i, q["down"], show(q["down"][0]) + "本", .2, color=BLUE, label="絵の色から選んだ色（縦に数えた帯の数）" if i == 0 else None)
    for i, k in ((2, 2), (3, 4)):
        ax.plot([i - .4, i + .4], [C[8]["down"].mean() * k] * 2, color=INK, lw=1.6, ls=":", label="8色の本数の2倍（16色）・4倍（32色）" if i == 2 else None)
    ax.set_xticks(x); ax.set_xticklabels([f"{q['colors']}色" + (f"\n（前の{show(q['times_down'][0])}倍）" if i else "") for i, q in enumerate(out["by_colors"])]); ax.set_ylim(0, 23); ax.set_xlabel("なだらかな所だけから選んだ色の数"); ax.set_ylabel("帯の数（30枚の平均）"); ax.legend(frameon=False, fontsize=9, loc="upper left")
    ax.set_title("色の数を倍にしても、帯の数は倍にならない", fontsize=12); save(fig, f"a{NO}_bands_by_colors.png", SRC + "細い縦の線は幅", y=-.08)

    # 図3：数え方と、倍になるか
    m = out["main"]; rows = [("縦の帯（主な数え方）", m["down"]["times"], [q["down_times"] for q in out["remake"]]), ("横の帯", m["across"]["times"], [q["across_times"] for q in out["remake"]]), ("真ん中の縦1列だけ", m["middle"]["times"], None), ("つながったかたまりの数", m["areas"]["times"], [q["areas_times"] for q in out["remake"]])]
    fig, ax = plt.subplots(figsize=(9, 3.9))
    for i, (_, v, w) in enumerate(rows):
        yy = len(rows) - 1 - i; ax.plot(v[1:], [yy, yy], color=INK, lw=1.4); ax.plot(v[0], yy, "o", color=BLUE, ms=9, label="この30枚の値" if i == 0 else None); ax.text(v[0], yy + .16, show(v[0]) + "倍", ha="center", va="bottom", fontsize=9)
        if w:
            ax.plot(w, [yy - .22] * len(w), "|", color=INK, ms=9, mew=1.4, lw=0, label="絵を作り直した5通りの値" if i == 0 else None)
    ax.axvline(2, color=INK, lw=1, ls=":"); ax.set_yticks(range(4)); ax.set_yticklabels([q[0] for q in rows][::-1]); ax.set_ylim(-.6, 4.1); ax.set_xlim(1, 2.6); ax.set_xlabel("8色から16色にしたとき何倍になるか（点線は2倍。軸は1倍から）"); ax.legend(frameon=False, fontsize=9, loc="upper left", ncol=2)
    ax.set_title("帯の本数では2倍に届かず、かたまりの数では2倍の前後になる", fontsize=12); save(fig, f"a{NO}_ways_to_count.png", SRC + "細い横の線は幅", y=-.08)


if __name__ == "__main__":
    main()
