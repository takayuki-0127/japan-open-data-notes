"""3171 番号の小さい色から使う塗り方では、いちばん多く使われる色と5番目の色とで、塗られる区画の数は何倍違うのか？（塗り分けの色の数）

隣で使われていない色のうち番号のいちばん小さい色で塗り、色の番号ごとに、塗られた区画の数を全部の図で合わせて比べる。
場面の種（3171）は使っていない。
"""
import csv, json, time
import numpy as np
import matplotlib.pyplot as plt
from common import *

NO = 3171
JP = {"random": "でたらめな順", "many": "隣の多い順", "last": "後回しの順"}
CO = {"random": ORANGE, "many": GREEN, "last": BLUE}
SRC = "出典：作成者が置いた架空の場（乱数の種 3165）。"
REMAKE = [FIELD_SEED * 100 + k for k in range(1, 6)]
KINDS = (("空き地2割", dict(kind="blank")), ("形のそろった区画", dict(kind="even")), ("短い境は隣としない", dict(shortest=0.02)))
PALE = {1: "#f6d9a8", 2: "#cfe3c4", 3: "#d9d2ea", 4: "#f3c9cf", 5: "#c5e4ea", 6: "#e3dccb", 7: "#ffffff"}


def check_field():
    got = rounded(field_check()); return {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}


def neighbor_mean(F): return float(np.mean([2 * len(e) / F["n"] for e in F["E"]]))
def show(x, nd=2): return f"{round_half_up(x, nd):.{nd}f}"
def dist(u): return {str(int(a)): float(100 * (np.asarray(u) == a).mean()) for a in np.unique(u)}


def write_csv(path, head, rows):
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, lineterminator="\n"); w.writerow(head)
        w.writerows([[f"{x:.6f}" if isinstance(x, (float, np.floating)) else x for x in r] for r in rows])


def draw_map(ax, F, i, c, title, bold=(), ring=()):
    """図 i を色番号 c で塗った絵。0は塗れずに残った区画（白にハッチ）。bold の組の境は太い線、ring の区画は番号を四角で囲む"""
    P, n = F["P"][i], F["n"]; t = (np.arange(500) + .5) / 500
    who = ((t[:, None, None] - P[None, None, :, 1]) ** 2 + (t[None, :, None] - P[None, None, :, 0]) ** 2).argmin(2); c = np.asarray(c)
    rgb = np.array([matplotlib.colors.to_rgb(PALE.get(int(k), "#ffffff")) for k in c]); ax.imshow(rgb[who], extent=(0, 1, 0, 1), origin="lower", interpolation="nearest")
    for v in np.nonzero(c == 0)[0]: ax.contourf(t, t, (who == v).astype(float), levels=[.5, 1.5], colors="none", hatches=["////"])
    for e, s in zip(F["E"][i].tolist(), F["S"][i]):
        thick = tuple(e) in bold; ax.plot(s[[0, 2]], s[[1, 3]], color=INK, lw=3.4 if thick else .9, ls="-" if thick else ":", solid_capstyle="butt")
    s = (np.arange(140) + .5) / 140; X = np.stack(np.meshgrid(s, s), 2).reshape(-1, 2); D = ((X[:, None] - P[None]) ** 2).sum(2); w = D.argmin(1)      # 番号は、区画の境からいちばん遠い所に書く
    L = np.sqrt(((P[:, None] - P[None]) ** 2).sum(2)); L[np.arange(n), np.arange(n)] = np.inf; G = (D - D[np.arange(len(X)), w][:, None]) / (2 * L[w]); G[np.arange(len(X)), w] = np.inf
    room = np.minimum(G.min(1), np.minimum(X, 1 - X).min(1)); P = np.array([X[np.where(w == v, room, -1).argmax()] for v in range(n)])
    for v in range(n):
        if c[v] or v in ring: ax.text(P[v, 0], P[v, 1], str(int(c[v])) if c[v] else "×", ha="center", va="center", fontsize=9, color=INK, bbox=dict(boxstyle="square,pad=.18", fc="white", ec=INK, lw=1.3) if v in ring else None)
    ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.set_xticks([]); ax.set_yticks([]); ax.spines[["top", "right"]].set_visible(True); ax.set_title(title, fontsize=11.5)


def count(F, o="random"):
    """色の番号ごとに塗った区画の数［図×8］"""
    C = colors_of(F, o); return np.stack([(C == k).sum(1) for k in range(1, 9)], 1)


def compare(F, o="random"):
    q = count(F, o); t = q.sum(0); top = int(t.argmax()); div = lambda a, b: a / b
    v = {"neighbors": neighbor_mean(F), "share_pct": {str(k + 1): [100 * x / F["n"] for x in mean_band(q[:, k])] for k in range(8) if t[k]}, "top_color": top + 1,
         "top_over_5th": boot_band(div, q[:, top], q[:, 4]), "first_over_5th": boot_band(div, q[:, 0], q[:, 4]), "first_over_4th": boot_band(div, q[:, 0], q[:, 3]), "top_minus_5th_areas": mean_band(q[:, top] - q[:, 4]),
         "first_is_most_pct": [100 * x for x in mean_band(q[:, 0] == q.max(1))], "no_5th_pct": [100 * x for x in mean_band(q[:, 4] == 0)]}
    return v, q


def main():
    t0 = time.time(); out = {"field_check": check_field()}; F = make_field(); v, q = compare(F); ok = q[:, 4] > 0; r = q[ok].max(1) / q[ok, 4]; r1 = q[ok, 0] / q[ok, 4]
    out["main"] = {**v, "areas_total": q.sum(0).tolist(), "per_map": {"maps": int(ok.sum()), "first_over_5th_mean": mean_band(r1), "first_over_5th_median": float(np.median(r1)), "first_over_5th_q10_q90": [float(q_inv(r1, .1)), float(q_inv(r1, .9))], "most_over_5th_mean": mean_band(r)},
                   "most_color_only_one_pct": float(100 * ((q == q.max(1)[:, None]).sum(1) == 1).mean())}
    V = {o: compare(F, o) for o in ("many", "last")}; out["by_order"] = {"random": v, **{o: V[o][0] for o in V}}
    out["by_field"] = {"主な場（50区画）": v, "20区画": compare(make_field(20))[0], "200区画": compare(make_field(200))[0], **{k: compare(make_field(**kw))[0] for k, kw in KINDS}}
    out["remake"] = {str(s): compare(make_field(seed=s))[0] for s in REMAKE}
    json.dump(out, open(RES / f"a{NO}_main.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    rows = [("でたらめな順・" + k, x) for k, x in out["by_field"].items()] + [(JP[o], out["by_order"][o]) for o in ("many", "last")] + [("作り直し " + k, x) for k, x in out["remake"].items()]
    write_csv(RES / "by_setting.csv", ["setting", "neighbors"] + [f"color{k}_pct" for k in range(1, 9)] + ["top_color", "top_over_5th", "lo", "hi"], [[k, x["neighbors"]] + [x["share_pct"].get(str(c), [0.0])[0] for c in range(1, 9)] + [x["top_color"], *x["top_over_5th"]] for k, x in rows])
    write_csv(DATA / "maps_areas_by_color.csv", ["map"] + [f"color{k}" for k in range(1, 9)], [[i + 1] + q[i].tolist() for i in range(len(q))])

    # ---- 図1：見本の1枚 ----
    C = paint(F["nb"][0], order_random(F["nb"][0], F["rank"][0])); fig, ax = plt.subplots(1, 2, figsize=(11, 5.4), gridspec_kw={"width_ratios": [1.15, 1]}); draw_map(ax[0], F, 0, C, "番号の小さい色から塗った図")
    ax[1].bar(range(1, 6), q[0][:5], .62, color=ORANGE, label="でたらめな順"); [ax[1].text(k + 1, q[0][k] + .2, f"{q[0][k]}個", ha="center") for k in range(5)]; ax[1].set_xticks(range(1, 6)); ax[1].set_ylim(0, q[0].max() + 2.5); ax[1].legend(frameon=False)
    ax[1].set_xlabel("色の番号"); ax[1].set_ylabel("塗った区画の数"); ax[1].set_title("1枚目の図の数え上げ", fontsize=11.5); fig.tight_layout(); save(fig, f"a{NO}_sample_map.png", SRC + "1枚目の図（50区画）。図の中の数字は色の番号、点線は区画の境", y=-.01)

    # ---- 図2：塗る順ごとの、色の番号別の割合 ----
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.5), sharey=True)
    for ax, o in zip(axes, ("random", "many", "last")):
        x = out["by_order"][o]["share_pct"]
        for k in range(1, 8):
            b = x.get(str(k)); z = b[0] if b else 0; ax.bar(k, z, .68, color=CO[o], label=JP[o] if k == 1 else None)
            if b: ax.plot([k, k], b[1:], color=INK, lw=1.3)
            ax.text(k, z + .8, show(z, 1) if z >= .05 else (show(z, 2) if z else "0"), ha="center", fontsize=9.5)
        ax.set_ylim(0, 35); ax.set_xticks(range(1, 8)); ax.set_xlabel("色の番号"); ax.set_title(JP[o], fontsize=12); ax.legend(frameon=False, fontsize=9.5)
    axes[0].set_ylabel("塗られた区画の割合（%）"); fig.tight_layout(); save(fig, f"a{NO}_share_by_color.png", SRC + "50区画の図4,000枚を合わせた割合。細い縦線は95%の幅", y=-.02)

    # ---- 図3：置き方ごとの倍率 ----
    rows = list(out["by_field"].items()); fig, ax = plt.subplots(figsize=(8.8, 4.7))
    for i, (k, x) in enumerate(rows): b = x["top_over_5th"]; ax.barh(i, b[0], .55, color=ORANGE, label="でたらめな順" if i == 0 else None); ax.plot(b[1:], [i, i], color=INK, lw=1.4); ax.text(b[2] + .15, i, f"{show(b[0])}倍（{x['top_color']}番÷5番）", va="center", fontsize=10)
    ax.set_yticks(range(len(rows))); ax.set_yticklabels([f"{k}\n隣は平均{show(x['neighbors'])}" for k, x in rows], fontsize=9.5); ax.invert_yaxis(); ax.set_xlim(0, 15.5); ax.set_xlabel("いちばん多い色の区画の数÷5番目の色の区画の数（倍）"); ax.legend(frameon=False, loc="upper right")
    ax.set_title("何倍違うかは、図の作り方で大きく変わる"); save(fig, f"a{NO}_ratio_by_field.png", SRC + "20・50区画は4,000枚、200区画は1,000枚。細い横線は95%の幅", y=-.03)
    print("done", round(time.time() - t0, 1), out["field_check"]["all_equal"])


if __name__ == "__main__":
    main()
