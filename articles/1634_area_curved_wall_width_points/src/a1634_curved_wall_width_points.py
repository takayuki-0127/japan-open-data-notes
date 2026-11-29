"""A1634 片側が曲がった壁の床を、何か所かで測った幅の平均×奥行きで出すと、幅を測る場所の数と置き方で、
細かく区切って足した面積とどれだけずれるのか。
企画70の共通の場（床C：片側の壁が円弧の架空の店の床、奥行き 10m、幅 6〜8m。巻き尺の置き方）。seed 1634"""
import time, json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from common import save, RES, DATA, BLUE, ORANGE, GRAY, INK, LIGHT, GREEN

T0 = time.time()
SEED = 1634
SRC = "出典：架空の店の床C（作成者が置いた円弧の壁の形と、巻き尺の誤差の乱数、seed 1634）"
DEPTH = 10.0
TAPE_SD = 0.002      # 巻き尺の1回ごとの誤差（m）
KS = [1, 2, 3, 4, 5, 6, 10, 20]
N_REP = 20_000
rng = np.random.default_rng(SEED)


class Arc:
    """まっすぐな壁 x=0 と、円弧の壁 x=w(y)（0≦y≦奥行き）で囲む床。円弧は3点 (x0,0)・(xm,ym)・(x1,10) を通る円"""
    def __init__(self, name, p0, pm, p1):
        self.name = name
        (ax, ay), (bx, by), (cx, cy) = p0, pm, p1
        d = 2 * (ax * (by - cy) + bx * (cy - ay) + cx * (ay - by))
        ux = ((ax**2 + ay**2) * (by - cy) + (bx**2 + by**2) * (cy - ay) + (cx**2 + cy**2) * (ay - by)) / d
        uy = ((ax**2 + ay**2) * (cx - bx) + (bx**2 + by**2) * (ax - cx) + (cx**2 + cy**2) * (bx - ax)) / d
        self.cx, self.cy = ux, uy
        self.R = float(np.hypot(ax - ux, ay - uy))
        self.sign = 1.0 if bx > ux else -1.0      # 円の右側の弧か左側の弧か
        self.chord = (p0, p1); self.pm = pm

    def w(self, y):
        return self.cx + self.sign * np.sqrt(self.R**2 - (np.asarray(y, float) - self.cy) ** 2)

    def area_formula(self):
        """まっすぐな壁・上下の端・弦で囲む台形と、弦と弧の間の弓形（中心角から）の和（弧が外へふくらむなら足し、内へへこむなら引く）"""
        (x0, y0), (x1, y1) = self.chord
        trap = (x0 + x1) / 2 * (y1 - y0)
        c = float(np.hypot(x1 - x0, y1 - y0))
        theta = 2 * np.arcsin(c / 2 / self.R)
        seg = self.R**2 / 2 * (theta - np.sin(theta))
        # 弧の真ん中の点が弦より外（x の大きい側）か
        t = 0.5; mx, my = x0 + t * (x1 - x0), y0 + t * (y1 - y0)
        out = self.w(my) > mx
        return trap + seg if out else trap - seg


SHAPES = {
    "A 外へふくらむ（6→8→6m、基本）": Arc("A", (6, 0), (8, 5), (6, 10)),
    "B 内へへこむ（8→6→8m）": Arc("B", (8, 0), (6, 5), (8, 10)),
}
# C：幅 6m から 8m へ広がる壁が、弦から 0.5m 外へふくらむ弧
_c = np.hypot(2, 10); _mid = np.array([7.0, 5.0]); _n = np.array([10.0, -2.0]) / _c
_pm = _mid + _n * 0.5
SHAPES["C 片寄ったふくらみ（6→8m、弦から0.5m）"] = Arc("C", (6, 0), tuple(_pm), (8, 10))
BULGE = {f"A のふくらみ {b}m（6→{6+b}→6m）": Arc("A", (6, 0), (6 + b, 5), (6, 10)) for b in [1, 3]}


def tape(true, n):
    return np.round((true + rng.normal(0, TAPE_SD, (n,) + np.shape(true))) * 1000) / 1000


def positions(place, k):
    if place == "ends":
        return np.linspace(0, DEPTH, k) if k >= 2 else None
    if place == "mid":
        return (np.arange(k) + 0.5) * DEPTH / k
    raise ValueError


def estimate(shape, place, k, n=N_REP):
    """k か所の幅の平均×奥行き（巻き尺の誤差と1mm の読みを入れる）"""
    depth = tape(DEPTH, n)
    if place == "random":
        ys = rng.uniform(0, DEPTH, (n, k))
        ws = np.round((shape.w(ys) + rng.normal(0, TAPE_SD, (n, k))) * 1000) / 1000
    else:
        ys = positions(place, k)
        if ys is None:
            return None
        ws = tape(shape.w(ys), n)
    return ws.mean(axis=1) * depth


def fine_sum(shape, step=0.01):
    y = (np.arange(int(round(DEPTH / step))) + 0.5) * step
    return float((shape.w(y) * step).sum())


def summ(est, true):
    e = (est / true - 1) * 100
    return {"mean_pct": round(float(e.mean()), 4), "sd_pct": round(float(e.std()), 4),
            "p10_pct": round(float(np.quantile(e, .1)), 4), "p90_pct": round(float(np.quantile(e, .9)), 4),
            "mean_m2": round(float(est.mean()), 4)}


def main():
    base = SHAPES["A 外へふくらむ（6→8→6m、基本）"]
    true = {}
    for nm, sh in {**SHAPES, **BULGE}.items():
        true[nm] = {"formula_m2": round(sh.area_formula(), 4), "fine_1cm_m2": round(fine_sum(sh), 4),
                    "R_m": round(sh.R, 4), "w_min_m": round(float(sh.w(np.linspace(0, 10, 10001)).min()), 4),
                    "w_max_m": round(float(sh.w(np.linspace(0, 10, 10001)).max()), 4)}

    # 壁の形（data）
    y = np.round(np.arange(0, 101) * 0.1, 1)
    cols = {"w_A_m": SHAPES["A 外へふくらむ（6→8→6m、基本）"], "w_B_m": SHAPES["B 内へへこむ（8→6→8m）"],
            "w_C_m": SHAPES["C 片寄ったふくらみ（6→8m、弦から0.5m）"],
            "w_A_bulge1m_m": BULGE["A のふくらみ 1m（6→7→6m）"], "w_A_bulge3m_m": BULGE["A のふくらみ 3m（6→9→6m）"]}
    pd.DataFrame({"y_m": y, **{c: np.round(sh.w(y), 4) for c, sh in cols.items()}}).to_csv(DATA / "wall_widths_10cm.csv", index=False)

    # 1) 基本の形 A：場所の数×置き方
    rows = []
    for place, lab in [("ends", "両端を含めて等間隔"), ("mid", "等しく区切った区間の真ん中"), ("random", "でたらめな場所")]:
        for k in KS:
            est = estimate(base, place, k)
            if est is None:
                continue
            rows.append({"shape": "A", "place": lab, "k": k, **summ(est, true["A 外へふくらむ（6→8→6m、基本）"]["formula_m2"])})
    main_tab = pd.DataFrame(rows)
    main_tab.to_csv(RES / "shapeA_by_k.csv", index=False)

    # 巻き尺の誤差なしの値（置き方の分だけ、式どおり）
    noerr = []
    for nm, sh in {**SHAPES, **BULGE}.items():
        T = sh.area_formula()
        for place, lab in [("ends", "両端を含めて等間隔"), ("mid", "等しく区切った区間の真ん中")]:
            for k in KS:
                ys = positions(place, k)
                if ys is None:
                    continue
                v = float(sh.w(ys).mean() * DEPTH)
                noerr.append({"shape": nm, "place": lab, "k": k, "area_m2": round(v, 4), "err_pct": round((v / T - 1) * 100, 4)})
    noerr = pd.DataFrame(noerr)
    noerr.to_csv(RES / "no_tape_error_all_shapes.csv", index=False)

    # 2) 形を変えた確かめ（巻き尺の誤差あり、k=2・3・5・10 と区間の真ん中 k=1・2・3・5・10、でたらめ k=3・5・10）
    rob = []
    for nm, sh in {**SHAPES, **BULGE}.items():
        T = sh.area_formula()
        for place, lab, kk in [("ends", "両端を含めて等間隔", [2, 3, 5, 10]), ("mid", "等しく区切った区間の真ん中", [1, 2, 3, 5, 10]),
                               ("random", "でたらめな場所", [3, 5, 10])]:
            for k in kk:
                rob.append({"shape": nm, "place": lab, "k": k, **summ(estimate(sh, place, k, 10_000), T)})
    rob = pd.DataFrame(rob)
    rob.to_csv(RES / "robust_shapes.csv", index=False)

    def g(place, k, df=main_tab):
        r = df[(df.place == place) & (df.k == k)].iloc[0]
        return {c: r[c] for c in ["mean_pct", "sd_pct", "p10_pct", "p90_pct", "mean_m2"]}
    out = {"true": true,
           "fine_vs_formula_max_abs_m2": float(f"{max(abs(sh.area_formula() - fine_sum(sh)) for sh in {**SHAPES, **BULGE}.values()):.3g}"),
           "shapeA": {"ends_k2": g("両端を含めて等間隔", 2), "ends_k3": g("両端を含めて等間隔", 3), "ends_k5": g("両端を含めて等間隔", 5),
                      "ends_k10": g("両端を含めて等間隔", 10), "ends_k20": g("両端を含めて等間隔", 20),
                      "mid_k1": g("等しく区切った区間の真ん中", 1), "mid_k2": g("等しく区切った区間の真ん中", 2),
                      "mid_k3": g("等しく区切った区間の真ん中", 3), "mid_k5": g("等しく区切った区間の真ん中", 5),
                      "mid_k10": g("等しく区切った区間の真ん中", 10), "mid_k20": g("等しく区切った区間の真ん中", 20),
                      "random_k3": g("でたらめな場所", 3), "random_k5": g("でたらめな場所", 5), "random_k10": g("でたらめな場所", 10),
                      "random_k20": g("でたらめな場所", 20)},
           "tape_only_sd_pct_mid_k20": g("等しく区切った区間の真ん中", 20)["sd_pct"]}
    json.dump(out, open(RES / "a1634_main.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)

    # 図1：床の形と、3か所で測る2つの置き方
    fig, axs = plt.subplots(1, 2, figsize=(8.4, 4.6), sharey=True)
    yy = np.linspace(0, DEPTH, 400)
    for ax, (place, lab) in zip(axs, [("ends", "両端を含めて等間隔に3か所"), ("mid", "3つに区切った区間の真ん中に3か所")]):
        ax.fill_betweenx(yy, 0, base.w(yy), color=LIGHT, alpha=.6)
        ax.plot(base.w(yy), yy, color=INK, lw=1.5); ax.plot([0, 0], [0, DEPTH], color=INK, lw=1.5)
        ax.plot([0, base.w(0)], [0, 0], color=INK, lw=1.5); ax.plot([0, base.w(DEPTH)], [DEPTH, DEPTH], color=INK, lw=1.5)
        ys = positions(place, 3); ws = base.w(ys)
        for yv, wv in zip(ys, ws):
            ax.annotate("", xy=(wv, yv), xytext=(0, yv), arrowprops=dict(arrowstyle="<->", color=ORANGE, lw=1.4))
            ax.text(wv / 2, yv + 0.15, f"{wv:.3f}m", color=ORANGE, ha="center", fontsize=8.5)
        r = noerr[(noerr["shape"] == "A 外へふくらむ（6→8→6m、基本）") & (noerr.place.str.startswith("両端" if place == "ends" else "等しく")) & (noerr.k == 3)].iloc[0]
        ax.set_title(f"{lab}\n平均×10m＝{r.area_m2:.4f}㎡（{r.err_pct:+.4f}%）", fontsize=10)
        ax.set_xlim(-0.5, 9); ax.set_ylim(-0.5, 10.5); ax.set_aspect("equal"); ax.set_xlabel("幅の向き（m）")
    axs[0].set_ylabel("奥行きの向き（m）")
    fig.suptitle(f"床C（基本の形A）の本当の面積は{true['A 外へふくらむ（6→8→6m、基本）']['formula_m2']:.4f}㎡（式）", fontsize=12)
    save(fig, "a1634_shape.png", SRC)

    # 図2：場所の数とずれ（形A）
    fig, ax = plt.subplots(figsize=(7.4, 4.3))
    for lab, c, mk in [("両端を含めて等間隔", ORANGE, "o"), ("等しく区切った区間の真ん中", BLUE, "s")]:
        gg = main_tab[main_tab.place == lab]
        ax.plot(gg.k, gg.mean_pct, marker=mk, color=c, label=lab)
    gg = main_tab[main_tab.place == "でたらめな場所"]
    ax.fill_between(gg.k, gg.p10_pct, gg.p90_pct, color=GRAY, alpha=.3, label="でたらめな場所（10〜90%）")
    ax.axhline(0, color=GRAY, lw=.8)
    ax.set_xscale("log"); ax.set_xticks(KS); ax.set_xticklabels([str(k) for k in KS])
    ax.set_xlabel("幅を測る場所の数"); ax.set_ylabel("本当の面積からのずれ（%）")
    ax.legend(frameon=False, fontsize=8.5, loc="lower right")
    ax.set_title("両端を含めると小さく、区間の真ん中だと大きく出る（形A）", fontsize=12)
    save(fig, "a1634_by_k.png", SRC)

    # 図3：形を変えると（巻き尺の誤差なし、3か所・5か所）
    fig, ax = plt.subplots(figsize=(8.0, 4.4))
    names = list(SHAPES) + list(BULGE)
    short = ["A 外へ2m\n6→8→6（基本）", "B 内へ\n8→6→8", "C 片寄り\n6→8", "A 外へ1m\n6→7→6", "A 外へ3m\n6→9→6"]
    x = np.arange(len(names)); wbar = 0.2
    for j, (place, k, c) in enumerate([("両端", 3, ORANGE), ("両端", 5, "#f4a582"), ("等しく", 3, BLUE), ("等しく", 5, LIGHT)]):
        v = [noerr[(noerr["shape"] == nm) & noerr.place.str.startswith(place) & (noerr.k == k)].err_pct.iloc[0] for nm in names]
        ax.bar(x + (j - 1.5) * wbar, v, wbar, color=c,
               label=f"{'両端を含めて等間隔' if place == '両端' else '区間の真ん中'}に{k}か所")
    ax.axhline(0, color=INK, lw=.8)
    ax.set_xticks(x); ax.set_xticklabels(short, fontsize=8.5); ax.set_ylabel("本当の面積からのずれ（%）")
    ax.legend(frameon=False, fontsize=8, ncol=2, loc="lower left")
    ax.set_title("ずれの向きは、壁がふくらむかへこむかと置き方で入れかわる（巻き尺の誤差なし）", fontsize=11)
    save(fig, "a1634_shapes.png", SRC)
    print(json.dumps(out, ensure_ascii=False, indent=1)[:4000]); print("sec", round(time.time() - T0, 1))


if __name__ == "__main__":
    main()
