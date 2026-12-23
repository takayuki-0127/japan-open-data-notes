"""3444 粒を250個から500個に倍にすると、隣に粒が1つしかない枝の先の数も2倍になるのか、何倍なのか？（枝模様の育て方）

共通の場（場の種3441）の200枚で、250個のときと500個のときの枝の先を同じ模様で比べる。
500個の先は、同じ種のまま1,000個まで延ばして数える。決まりを変えた確かめは、種3444で育てる。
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


def doubled(f, a, b, slant=False):
    """粒を a 個から b 個にしたときの枝の先の数と倍率"""
    u, v = tips(f, a, slant), tips(f, b, slant)
    return {"before": mean_band(u), "after": mean_band(v), "times": ratio_band(v, u), "grain_times": b / a, "share_before_pct": float(100 * u.mean() / a), "share_after_pct": float(100 * v.mean() / b)}


def tip_rows(x, y):
    return neighbors(x, y) == 1


def main():
    f = grow(grains=1000); head = grow()
    out = {"field_check": checked(head), "same_first_500": bool((f["x"][:, :500] == head["x"]).all() and (f["y"][:, :500] == head["y"]).all())}
    a, b = tips(f, 250), tips(f, 500); v = b / a; out["main"] = doubled(f, 250, 500)
    out["sheets"] = {"times": spread(v), "two_or_more_pct": share_band(v >= 2)}
    gone, add = [], []
    for x, y in zip(f["x"], f["y"]):
        p, q = tip_rows(x[:250], y[:250]), tip_rows(x[:500], y[:500]); gone.append(int((p & ~q[:250]).sum())); add.append(int(q[250:].sum()))
    out["inside"] = {"tips_250": mean_band(a), "lost": mean_band(gone), "kept": mean_band(a - gone), "new_among_later_250": mean_band(add), "tips_500": mean_band(b), "adds_up": bool((a - gone + add == b).all())}
    S = ((30, 60), (60, 125), (125, 250), (250, 500), (500, 1000)); out["steps"] = {f"{m}→{n}": doubled(f, m, n) for m, n in S}
    out["rules"] = {k: doubled(grow(3444, **p), 250, 500, p.get("slant", False)) for k, p in {"くっつく割合10%": dict(stick=.1), "くっつく割合3%": dict(stick=.03), "斜めの隣も入れる": dict(slant=True)}.items()}
    out["remake"] = [{"seed": s, **doubled(grow(s), 250, 500)} for s in REMAKES]
    dump(out, "a3444_main.json")
    rows = [(f"もとの決まり・{k}個", z) for k, z in out["steps"].items()] + [(f"{k}・250→500個", z) for k, z in out["rules"].items()] + [(f"作り直し {z['seed']}・250→500個", z) for z in out["remake"]]
    write(RES / "sweeps.csv", [{"setting": k, "tips_before": z["before"][0], "tips_after": z["after"][0], "times": z["times"][0], "low": z["times"][1], "high": z["times"][2], "grain_times": z["grain_times"], "share_before_pct": z["share_before_pct"], "share_after_pct": z["share_after_pct"]} for k, z in rows])
    write(DATA / "sheets.csv", [{"sheet": i + 1, "tips_250": int(a[i]), "lost": gone[i], "new_among_later_250": add[i], "tips_500": int(b[i]), "times": v[i]} for i in range(SHEETS)])

    # 図1：1枚目の250個と500個、枝の先
    lim = 41; fig, ax = plt.subplots(1, 2, figsize=(11, 5.7), sharey=True); x, y = f["x"][0], f["y"][0]; late = dict(fc=LIGHT, ec=INK, lw=.5)
    for p, n in ((ax[0], 250), (ax[1], 500)):
        cells(p, x[:250], y[:250], fc=BLUE, ec="none")
        if n > 250:
            cells(p, x[250:n], y[250:n], **late)
        t = tip_rows(x[:n], y[:n]); p.scatter(x[:n][t], y[:n][t], s=5, color=INK, zorder=3, lw=0); frame(p, lim, f"{n}個：枝の先{int(t.sum())}個")
    ax[1].set_ylabel("")
    fig.legend(handles=[Patch(fc=BLUE, label="始めの250個"), Patch(**late, label="後から来た250個"), Line2D([], [], color=INK, marker="o", ms=3, ls="", label="枝の先（隣に粒が1つしかない粒）")], frameon=False, fontsize=9, ncol=3, loc="lower center", bbox_to_anchor=(.5, -.02))
    fig.suptitle(f"粒を倍にすると、この1枚の枝の先は{tx(v[0])}倍（200枚の平均では{tx(out['main']['times'][0])}倍）", y=.98, fontsize=13); save(fig, "a3444_sample.png", SRC.format(3441) + "。1枚目の模様。2つは同じ縮尺", y=-.03)

    # 図2：内わけ
    I = out["inside"]; A, L, H, M, B = (I[k][0] for k in ("tips_250", "lost", "kept", "new_among_later_250", "tips_500")); fig, ax = plt.subplots(figsize=(8.6, 4.5))
    ax.bar(0, A, .6, fc=BLUE, ec=BLUE); ax.bar(1, H, .6, fc=BLUE, ec=BLUE); ax.bar(1, L, .6, bottom=H, fc="white", ec=BLUE, hatch="//"); ax.bar(2, H, .6, fc=BLUE, ec=BLUE); ax.bar(2, M, .6, bottom=H, fc=LIGHT, ec=INK, lw=.8); ax.axhline(2 * A, color=INK, ls=":", lw=1.3)
    for i, h, t in ((0, A + 1.5, tx(A, 1) + "個"), (1, A + 1.5, f"{tx(L, 1)}個が枝の先でなくなる"), (2, H + M / 2, f"後の250個のうち\n{tx(M, 1)}個"), (2, H / 2, f"残り{tx(H, 1)}個")):
        ax.text(i, h, t, ha="center", va="bottom" if h > A and i < 2 else "center", fontsize=9, color="white" if h == H / 2 else INK)
    ax.text(2.34, B, f"合計{tx(B, 1)}個", va="center", fontsize=9); ax.text(-.3, 2 * A + 1, f"ちょうど2倍なら{tx(2 * A, 1)}個", fontsize=9, va="bottom")
    ax.set_xticks([0, 1, 2], ["250個のとき", "そこから\nなくなる分", "500個のとき"]); ax.set(ylabel="枝の先の数（200枚の平均、個）", ylim=(0, 100), xlim=(-.5, 2.8)); ax.legend(handles=[Patch(fc=BLUE, label="始めの250個にある枝の先"), Patch(fc="white", ec=BLUE, hatch="//", label="枝の先でなくなった分"), Patch(fc=LIGHT, ec=INK, label="後から来た250個にある枝の先")], frameon=False, fontsize=8.5, ncol=3, loc="upper center", bbox_to_anchor=(.5, -.14))
    ax.set_title("前からの枝の先が減り、後から来た粒の枝の先が増える"); save(fig, "a3444_inside.png", SRC.format(3441), y=-.08)

    # 図3：粒の数と決まり
    T, K = out["steps"], out["rules"]; rows = [(k.replace("1000", "1,000") + "個", T[k]["times"], BLUE) for k in ("30→60", "125→250", "250→500", "500→1000")] + [("250→500個・斜めの隣も入れる", K["斜めの隣も入れる"]["times"], GREEN), ("250→500個・くっつく割合10%", K["くっつく割合10%"]["times"], ORANGE), ("250→500個・くっつく割合3%", K["くっつく割合3%"]["times"], HATCH3)]
    fig, ax = plt.subplots(figsize=(8.8, 4.5)); bars(ax, rows, line=2); ax.set(xlabel="枝の先の数が何倍になったか（倍）", xlim=(0, 2.4))
    ax.legend(handles=[Patch(fc=BLUE, label="もとの決まり（100%・上下左右の隣）"), Patch(fc=GREEN, label="斜めの隣も入れる（枝の先は8つの隣で数える）"), Patch(fc=ORANGE, label="くっつく割合を下げる（格子3%）"), Line2D([], [], color=INK, ls=":", label="2倍")], frameon=False, fontsize=8.5, ncol=2, loc="upper center", bbox_to_anchor=(.4, -.14))
    ax.set_title("この場では2倍に届かず、くっつく割合を下げるともっと離れる"); save(fig, "a3444_rules.png", SRC.format("3441。もとの決まりのほかは 3444") + "。200枚の平均どうしの割り算。黒い細い線は95%の幅", y=-.14)


if __name__ == "__main__":
    main()
