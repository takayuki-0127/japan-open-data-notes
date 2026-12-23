"""3349 行き先をでたらめに決めた16人で、全員が同じ時間で着くのと同じ速さで歩くのとで、途中で0.5より近づく組は増えるのか、減るのか、何組違うのか？（隊形の移り変わり）

共通の場（場の種3345）を使う。近づきは2人の間のいちばん小さい距離を式で出して見る。場面の乱数は使わない。
"""
import csv, json
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from matplotlib.lines import Line2D
from common import *

SRC = "出典：作成者が置いた架空の舞台（乱数の種 3345）"
REMAKES = (334501, 334502, 334503, 334504, 334505)


def write(path, rows):
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, lineterminator="\n"); w.writerow(rows[0].keys())
        for r in rows:
            w.writerow([f"{v:.6f}" if isinstance(v, float) else v for v in r.values()])


def checked():
    got = rounded(field_check())
    return {"field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}}


def dump(out, name):
    json.dump(out, open(RES / name, "w", encoding="utf-8"), ensure_ascii=False, indent=1)


def pct(b): return [100 * z for z in b]


def tx(v, nd=2): return f"{round_half_up(v, nd):.{nd}f}"


def label(ax, x, y, t, **k): ax.text(x, y, t, ha=k.pop("ha", "center"), va=k.pop("va", "bottom"), fontsize=k.pop("fontsize", 9), **k)


def count(S, E, how, near=NEAR):
    """近づきすぎた組の数。2,000通りずつに分けて数える（答えは同じで、使うメモリが小さくなる）"""
    return np.concatenate([near_pairs(S[k:k + 2000], E[k:k + 2000], how, near) for k in range(0, len(S), 2000)])


def both_walking(S, E):
    """同じ速さで歩くとき、2人とも歩いている間に近づきすぎた組の数"""
    i, j = np.triu_indices(S.shape[1], 1); d = np.sqrt(((E - S) ** 2).sum(-1)); t = np.minimum(d[:, i], d[:, j])
    at = lambda k: S[:, k] + (E - S)[:, k] * np.minimum(t / d[:, k], 1)[..., None]
    return (seg_min(S[:, i] - S[:, j], at(i) - at(j)) < NEAR).sum(1)


def compare(a, b):
    """a＝同じ時間、b＝同じ速さ"""
    return {"same_time": mean_band(a), "same_speed": mean_band(b), "diff": mean_band(b - a),
            "up_pct": float(100 * (b > a).mean()), "same_pct": float(100 * (b == a).mean()), "down_pct": float(100 * (b < a).mean())}


def ways(S, E, near=NEAR): return compare(count(S, E, "time", near), count(S, E, "speed", near))


def main():
    out = checked(); S, G, mx = make_field(); C = {"円": circle(), "格子": grid(), "2列": two_rows(), "くさび形": wedge()}
    go = {"でたらめ→でたらめ": (S, placed(G, mx)), "でたらめ→円": (S, placed(spread(C["円"]), mx))}
    out["main"], diffs = {}, {}
    for nm, (A, E) in go.items():
        a, b, w = count(A, E, "time"), count(A, E, "speed"), both_walking(A, E); diffs[nm] = b - a
        r, q = count(E, A, "time"), count(E, A, "speed")
        out["main"][nm] = {**compare(a, b), "speed_both_walking": mean_band(w), "speed_only_while_one_stands": mean_band(b - w), "both_walking_minus_same_time": mean_band(w - a),
                           "diff_10_50_90": [int(q_inv(b - a, z)) for z in (.1, .5, .9)],
                           "backward": {"same_time_equal_every_move": bool((r == a).all()), "same_speed": mean_band(q), "diff": mean_band(q - r)}}
    by = {nm: {k: out["main"][nm][k] for k in ("same_time", "same_speed", "diff", "up_pct", "same_pct", "down_pct")} for nm in go}
    for t in ("格子", "2列", "くさび形"): by["でたらめ→" + t] = ways(S, placed(spread(C[t]), mx))
    by["円→でたらめ"] = ways(spread(C["円"]), placed(G, mx))
    for a, b in (("格子", "円"), ("円", "格子"), ("2列", "格子"), ("格子", "2列")): by[a + "→" + b] = ways(spread(C[a]), placed(spread(C[b]), mx))
    out["by_shape"] = by
    out["by_line"] = {nm: {str(w): (ways(A, E, w) if w != NEAR else by[nm]) for w in (.3, .5, .7, 1.)} for nm, (A, E) in go.items()}
    out["by_people"] = {nm: {"16": by[nm]} for nm in go}
    for n in (8, 32):
        A, B, m = make_field(n=n)
        for nm, T in zip(go, (B, spread(circle(n)))): out["by_people"][nm][str(n)] = ways(A, placed(T, m))
    out["by_radius"] = {**{str(r): ways(S, placed(spread(circle(r=r)), mx)) for r in (2., 3.)}, "4.0": by["でたらめ→円"]}
    out["remake"] = []
    for s in REMAKES:
        A, B, m = make_field(s); out["remake"].append({"seed": s, **{nm: ways(A, placed(T, m)) for nm, T in zip(go, (B, spread(C["円"])))}})
    dump(out, "a3349_main.json")
    rows = [("形の組", k, v) for k, v in by.items()] + [(f"線（{nm}）", k, v) for nm in go for k, v in out["by_line"][nm].items()] + [(f"人数（{nm}）", k, out["by_people"][nm][k]) for nm in go for k in ("8", "16", "32")] + [("円の半径", k, v) for k, v in out["by_radius"].items()]
    write(RES / "sweeps.csv", [{"changed": a, "value": k, "same_time": v["same_time"][0], "same_speed": v["same_speed"][0], "diff": v["diff"][0], "low": v["diff"][1], "high": v["diff"][2]} for a, k, v in rows])
    lo, hi = min(d.min() for d in diffs.values()), max(d.max() for d in diffs.values())
    write(DATA / "diff_per_move.csv", [{"diff": int(k), **{nm: int((d == k).sum()) for nm, d in diffs.items()}} for k in range(lo, hi + 1)])

    # 図1：形の組ごと
    ks = ["でたらめ→でたらめ", "でたらめ→円", "円→でたらめ", "格子→円", "円→格子", "2列→格子", "でたらめ→2列"]; x = np.arange(len(ks)); fig, ax = plt.subplots(figsize=(10.5, 4.9))
    for sh, key, kw in ((-.2, "same_time", dict(color=ORANGE)), (.2, "same_speed", dict(color="white", edgecolor=ORANGE, linewidth=1.8))):
        ax.bar(x + sh, [by[k][key][0] for k in ks], width=.38, **kw); ax.vlines(x + sh, [by[k][key][1] for k in ks], [by[k][key][2] for k in ks], color=INK, lw=1.2)
    for i, k in enumerate(ks):
        d = by[k]["diff"][0]; label(ax, i, max(by[k]["same_time"][2], by[k]["same_speed"][2]) + .25, ("+" if d > 0 else "−") + tx(abs(d)) + "組")
    ax.legend(handles=[Patch(fc=ORANGE, label="同じ時間で着く"), Patch(fc="white", ec=ORANGE, lw=1.8, label="同じ速さで歩く（着いた人は立って待つ）")], frameon=False, fontsize=9, loc="upper left", ncol=2)
    ax.set_xticks(x, [k.replace("→", "\n→") for k in ks]); ax.set(ylabel="0.5より近づいた組（1回の移り変わりの平均）", ylim=(0, 16)); ax.set_title("同じ速さにすると近づく組が増えるか減るかは、形の組で逆になる"); save(fig, "a3349_by_shape.png", SRC + "。16人、行き先はでたらめ、1万通りの平均。棒の上の数は、同じ速さから同じ時間を引いた差", y=-.04)

    # 図2：内わけ
    fig, ax = plt.subplots(figsize=(8.2, 4.7)); M = out["main"]
    for i, nm in enumerate(go):
        t, w, s = M[nm]["same_time"][0], M[nm]["speed_both_walking"][0], M[nm]["speed_only_while_one_stands"][0]
        ax.bar(i - .2, t, width=.36, color=ORANGE); ax.bar(i + .2, w, width=.36, color="white", edgecolor=ORANGE, linewidth=1.8); ax.bar(i + .2, s, bottom=w, width=.36, color="white", edgecolor=ORANGE, linewidth=1.8, hatch="////")
        label(ax, i - .2, t + .12, tx(t)); label(ax, i + .2, w / 2, tx(w), va="center"); label(ax, i + .2, w + s + .12, tx(w + s)); label(ax, i + .4, w + s / 2, tx(s), ha="left", va="center")
    ax.legend(handles=[Patch(fc=ORANGE, label="同じ時間：2人とも歩いている間"), Patch(fc="white", ec=ORANGE, lw=1.8, label="同じ速さ：2人とも歩いている間"), Patch(fc="white", ec=ORANGE, lw=1.8, hatch="////", label="同じ速さ：片方が着いて立っている間だけ")], frameon=False, fontsize=9, loc="upper center")
    ax.set_xticks([0, 1], list(go)); ax.set(ylabel="0.5より近づいた組（平均）", ylim=(0, 14), xlim=(-.6, 1.6)); ax.set_title("同じ速さでは、歩いている間の近づきは減り、立っている間の分が足される"); save(fig, "a3349_inside.png", SRC + "。16人、行き先はでたらめ、1万通りの平均")

    # 図3：1通りごとの差
    fig, axs = plt.subplots(1, 2, figsize=(10.5, 4.3), sharey=True, sharex=True)
    for ax, (nm, d) in zip(axs, diffs.items()):
        k = np.arange(lo, hi + 1); ax.bar(k, [100 * (d == z).mean() for z in k], width=.85, color="white", edgecolor=INK, linewidth=1, label="移り変わりの割合"); ax.axvline(0, color=INK, ls=":", lw=1.4, label="差0")
        m = M[nm]; ax.set_title(nm, fontsize=11.5); ax.set_xlabel("同じ速さ−同じ時間（組）"); ax.set_xlim(lo - .8, -lo + .8)
        ax.text(.02, .97, f"減る {tx(m['down_pct'])}%", transform=ax.transAxes, va="top", fontsize=9.5); ax.text(.98, .97, f"増える {tx(m['up_pct'])}%", transform=ax.transAxes, va="top", ha="right", fontsize=9.5)
    axs[0].set(ylabel="移り変わりの割合（%）", ylim=(0, 19)); axs[1].legend(frameon=False, fontsize=8.5, loc="upper right", bbox_to_anchor=(1, .9)); fig.suptitle("1通りごとに見ると、どちらの形の組にも増える回と減る回がある", fontsize=13); save(fig, "a3349_per_move.png", SRC + "。16人、行き先はでたらめ、1万通り")


if __name__ == "__main__":
    main()
