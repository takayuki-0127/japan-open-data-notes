"""3443 くっつく割合を100%から10%に下げると、同じ300個の模様の半径は何%縮み、真ん中から10マスまでの円の中で粒の占める割合は何倍になるのか？（枝模様の育て方）

100%の側は共通の場（場の種3441）の始めの300個、10%の側は種3443で育てる。
"""
import csv, json
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.collections import PatchCollection
from matplotlib.lines import Line2D
from matplotlib.patches import Circle, Patch, Rectangle
from common import *

SRC = "出典：作成者が置いた架空の場（乱数の種 {}）"
REMAKES = (344101, 344102, 344103, 344104, 344105)
HATCH30, HATCH3 = dict(fc="white", ec=ORANGE, hatch="//"), dict(fc="white", ec=ORANGE, hatch="xx")


def write(path, rows):
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, lineterminator="\n"); w.writerow(rows[0].keys())
        for r in rows:
            w.writerow([f"{v:.6f}" if isinstance(v, (float, np.floating)) else v for v in r.values()])


def dump(out, name):
    with open(RES / name, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)


def checked(f):
    got = rounded(field_check(f))
    return {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}


def share_band(hit):
    """当てはまる模様の割合（%）と95%の幅（枚数が少ないので、割合の両端に寄せない式を使う）"""
    n = len(hit); p = float(np.mean(hit)); z = 1.96; c = (p + z * z / 2 / n) / (1 + z * z / n)
    h = z * np.sqrt(p * (1 - p) / n + z * z / 4 / n / n) / (1 + z * z / n)
    return [100 * p, 100 * (c - h), 100 * (c + h)]


def spread(v):
    return {"q10": float(q_inv(v, .1)), "q50": float(q_inv(v, .5)), "q90": float(q_inv(v, .9)), "min": float(np.min(v)), "max": float(np.max(v))}


def tx(v, nd=2):
    return f"{round_half_up(v, nd):.{nd}f}"


def cells(ax, x, y, **k):
    """粒のあるマスを四角で塗る"""
    ax.add_collection(PatchCollection([Rectangle((a - .5, b - .5), 1, 1) for a, b in zip(x, y)], **k))


def frame(ax, lim, title):
    ax.set(xlim=(-lim, lim), ylim=(-lim, lim), aspect="equal", xlabel="横（マス）", ylabel="縦（マス）"); ax.set_title(title, fontsize=11.5)


def bars(ax, rows, line=None, room=.02, nd=2, unit="倍"):
    """横の棒。rows＝(名前, [値, 幅の下, 幅の上], 塗り方)。上から順に描く"""
    y = np.arange(len(rows))[::-1]; top = max(r[1][2] for r in rows)
    for i, (_, b, st) in zip(y, rows):
        ax.barh(i, b[0], height=.62, lw=1.2, **({"fc": st, "ec": st} if isinstance(st, str) else st))
        ax.hlines(i, b[1], b[2], color=INK, lw=1.4)
        ax.text(max(b[2], line or 0) + top * room, i, tx(b[0], nd) + unit, ha="left", va="center", fontsize=9)
    if line is not None:
        ax.axvline(line, color=INK, ls=":", lw=1.3, zorder=3)
    ax.set_yticks(y, [r[0] for r in rows]); ax.set_ylim(-.6, len(rows) - .4)


N = 300


def packed(f, r, n=N):
    """真ん中から r までの円の中のマスのうち、粒のあるマスの割合（%。模様ごと）"""
    r = np.broadcast_to(np.asarray(r, float), len(f["x"])); m = int(np.ceil(r.max())); q = np.arange(-m, m + 1); dd = (q[:, None] ** 2 + q[None] ** 2).ravel()
    return np.array([100 * (np.hypot(a[:n], b[:n]) <= c + 1e-9).sum() / (dd <= (c + 1e-9) ** 2).sum() for a, b, c in zip(f["x"], f["y"], r)])


def versus(g, f, circles=(10,)):
    """もとの模様 f と比べた、g の半径の縮み（%）と、円の中で粒の占める割合の倍率"""
    a, b = far(f, N), far(g, N); r = ratio_band(b, a, False)
    out = {"radius_from": mean_band(a), "radius_to": mean_band(b), "shrink_pct": [100 * (1 - r[0]), 100 * (1 - r[2]), 100 * (1 - r[1])], "circle": {}}
    for c in circles:
        u, v = packed(f, c), packed(g, c); out["circle"][str(c)] = {"from_pct": mean_band(u), "to_pct": mean_band(v), "times": ratio_band(v, u, False)}
    return out


def join(fs):
    return {k: np.concatenate([f[k][:, :N] for f in fs]) for k in ("x", "y")}


def main():
    whole = grow(); f = {k: whole[k][:, :N] for k in ("x", "y")}; g = grow(3443, grains=N, stick=.1); again = grow(3443, grains=N, stick=.1, redo=True)
    out = {"field_check": checked(whole)}; C = (5, 10, 15, 20); q = np.arange(-20, 21); dd = (q[:, None] ** 2 + q[None] ** 2).ravel()
    out["cells_in_circle"] = {str(c): int((dd <= c * c).sum()) for c in C}
    out["main"] = versus(g, f, C); out["redo"] = versus(again, f, C)
    ra, rb = far(f, N), far(g, N); u, v = packed(f, ra), packed(g, rb)
    out["whole_circle"] = {"from_pct": mean_band(u), "to_pct": mean_band(v), "times": ratio_band(v, u, False)}
    out["sheets"] = {"radius_from": spread(ra), "radius_to": spread(rb), "circle10_from": spread(packed(f, 10)), "circle10_to": spread(packed(g, 10))}
    out["stick"] = {"30%": versus(grow(3443, grains=N, stick=.3), f), "10%": versus(g, f), "3%": versus(grow(3443, grains=N, stick=.03), f)}
    out["slant"] = versus(grow(3443, grains=N, stick=.1, slant=True), grow(3443, grains=N, slant=True))
    out["tips_times"] = ratio_band(tips(g, N), tips(f, N), False)
    out["remake"] = []; F, A = [], []
    for s in REMAKES:
        p = grow(s, grains=N); z = grow(s + 50, grains=N, stick=.1, redo=True); F.append(p); A.append(z)
        out["remake"].append({"seed": s, "seed_10pct": s + 50, "main": versus(grow(s + 50, grains=N, stick=.1), p), "redo": versus(z, p)})
    out["redo_remake_joined"] = versus(join(A), join(F))
    dump(out, "a3443_main.json")
    rows = [("くっつく割合30%", out["stick"]["30%"]), ("くっつく割合10%（主）", out["main"]), ("くっつく割合3%", out["stick"]["3%"]), ("10%・外から出し直す", out["redo"]), ("10%・斜めの隣も入れる（100%の側も）", out["slant"])]
    for z in out["remake"]:
        rows += [(f"作り直し {z['seed']}・10%", z["main"]), (f"作り直し {z['seed']}・10%・外から出し直す", z["redo"])]
    rows.append(("作り直し5通りを合わせる・10%・外から出し直す", out["redo_remake_joined"]))
    write(RES / "sweeps.csv", [{"setting": k, "radius_from": z["radius_from"][0], "radius_to": z["radius_to"][0], "shrink_pct": z["shrink_pct"][0], "shrink_low": z["shrink_pct"][1], "shrink_high": z["shrink_pct"][2], "circle10_from_pct": z["circle"]["10"]["from_pct"][0], "circle10_to_pct": z["circle"]["10"]["to_pct"][0], "circle10_times": z["circle"]["10"]["times"][0], "times_low": z["circle"]["10"]["times"][1], "times_high": z["circle"]["10"]["times"][2]} for k, z in rows])
    write(DATA / "circles.csv", [{"circle_radius": c, "cells": out["cells_in_circle"][str(c)], **{f"{nm}_pct": z["circle"][str(c)][k][0] for nm, z, k in (("stick100", out["main"], "from_pct"), ("stick10", out["main"], "to_pct"), ("stick10_redo", out["redo"], "to_pct"))}} for c in C])

    # 図1：1枚目どうし
    lim = 32; fig, ax = plt.subplots(1, 3, figsize=(13, 4.9), sharey=True); open_ = dict(fc="white", ec=ORANGE, lw=.8)
    for p, z, st, nm in ((ax[0], f, dict(fc=BLUE, ec="none"), "100%"), (ax[1], g, dict(fc=ORANGE, ec="none"), "10%・歩き続ける（主）"), (ax[2], again, open_, "10%・外から出し直す")):
        cells(p, z["x"][0], z["y"][0], **st); cells(p, [0], [0], fc=INK, ec="none"); p.add_patch(Circle((0, 0), 10, fill=False, ec=INK, lw=1.3, ls=":")); frame(p, lim, f"{nm}：半径{tx(far(z, N)[0])}マス")
    ax[1].set_ylabel(""); ax[2].set_ylabel("")
    fig.legend(handles=[Patch(fc=BLUE, label="100%の粒"), Patch(fc=ORANGE, label="10%の粒（歩き続ける）"), Patch(**open_, label="10%の粒（外から出し直す）"), Patch(fc=INK, label="始めの粒"), Line2D([], [], color=INK, ls=":", label="真ん中から10マスまでの円")], frameon=False, fontsize=9, ncol=5, loc="lower center", bbox_to_anchor=(.5, -.04))
    fig.suptitle("同じ300個。同じ10%でも、くっつかなかった粒をどうするかで形が変わる", y=1.0, fontsize=13); save(fig, "a3443_sample.png", SRC.format("3441 と 3443") + f"。それぞれ1枚目の模様。3つは同じ縮尺。200枚の平均の半径は、左から{tx(np.mean(far(f, N)))}・{tx(np.mean(far(g, N)))}・{tx(np.mean(far(again, N)))}マス", y=-.05)

    # 図2：円の大きさごとの、粒の占める割合
    fig, ax = plt.subplots(figsize=(8.8, 4.6)); x = np.arange(len(C)); w = .27
    for k, (z, key, st, lb) in enumerate(((out["main"], "from_pct", dict(fc=BLUE, ec=BLUE), "100%"), (out["main"], "to_pct", dict(fc=ORANGE, ec=ORANGE), "10%・歩き続ける（主）"), (out["redo"], "to_pct", dict(fc="white", ec=ORANGE), "10%・外から出し直す"))):
        for i, c in enumerate(C):
            b = z["circle"][str(c)][key]; ax.bar(i + (k - 1) * w, b[0], w * .92, lw=1.2, label=lb if i == 0 else None, **st); ax.vlines(i + (k - 1) * w, b[1], b[2], color=INK, lw=1.3); ax.text(i + (k - 1) * w, b[2] + 1, tx(b[0], 1), ha="center", va="bottom", fontsize=8.5)
    ax.set_xticks(x, [f"{c}マスまで" for c in C]); ax.set(xlabel="真ん中からの円の大きさ", ylabel="円の中のマスのうち粒のあるマス（%）", ylim=(0, 92)); ax.legend(frameon=False, fontsize=9)
    ax.set_title("歩き続ける決まりの10%は中がつまり、出し直す決まりでは100%と近い"); save(fig, "a3443_circles.png", SRC.format("3441 と 3443") + "。300個・200枚の平均。黒い細い線は95%の幅")

    # 図3：決まりごとの縮みと倍率
    P = [("30%・歩き続ける", out["stick"]["30%"], HATCH30), ("10%・歩き続ける（主）", out["main"], ORANGE), ("3%・歩き続ける", out["stick"]["3%"], HATCH3), ("10%・外から出し直す", out["redo"], dict(fc="white", ec=ORANGE))]
    fig, ax = plt.subplots(1, 2, figsize=(11, 3.7), sharey=True)
    bars(ax[0], [(n, z["shrink_pct"], st) for n, z, st in P], unit="%"); bars(ax[1], [(n, z["circle"]["10"]["times"], st) for n, z, st in P], line=1)
    ax[0].set(xlabel="100%の模様と比べた半径の縮み（%）", xlim=(0, 47)); ax[1].set(xlabel="10マスまでの円の中の割合が100%の模様の何倍か", xlim=(0, 2.4)); ax[1].legend(handles=[Line2D([], [], color=INK, ls=":", label="1倍（100%の模様と同じ）")], frameon=False, fontsize=8.5, loc="lower right", bbox_to_anchor=(1.02, .0))
    fig.suptitle("外から出し直す決まりなら、この場では10%に下げても差がほぼ消える", y=1.0, fontsize=13); save(fig, "a3443_rules.png", SRC.format("3441 と 3443") + "。300個・200枚の平均どうしの比べ。黒い細い線は95%の幅", y=-.06)


if __name__ == "__main__":
    main()
