"""3193 並びの6枚目の枠を1枚消して入れ直すと、いちばん低い列へ入れる決まりでは、後ろの枠の何%が別の列へ動くのか（段違いに並べる画面）

100枚の並びから6枚目を抜き、残りの99枚を並びの順に入れ直して、7〜100枚目の94枚のうち列の番号が変わった枠を数える。
列の名前をいちばん合うように付けかえた値と、関係のない置き方（1つ隣の並び）との違いも並べる。
消す場所・消す枠の高さ・列の数・枚数・決まりを変えた場合も数える。
"""
import itertools
import json
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from common import (make_field, by_low, stack, gap, mean_band, boot_band, q_inv, round_half_up, field_check, rounded, save,
                    PLACE, FIELD_EXPECTED, COLS, SETS, DATA, RES, BLUE, ORANGE, GREEN, GRAY, INK)

NO = 3193
AT = 5                                                 # 消す枠（0始まり。6枚目）
SRC = "出典：作成者が置いた架空の枠の並び（乱数の種 3189）。"
REMAKE = (318901, 318902, 318903, 318904, 318905)      # 場を作り直すときの種


def show(v, nd=1):
    """図の数字（四捨五入）"""
    return f"{round_half_up(round(float(v), 9), nd):,.{nd}f}"


def pct(t):
    """割合の［値, 下, 上］を%にする。幅は0と100で止める"""
    return [100 * t[0], max(100 * t[1], 0.0), min(100 * t[2], 100.0)]


def flat(name, m):
    """［値, 下, 上］を csv の3列に広げる"""
    return {name: float(m[0]), name + "_lo": float(m[1]), name + "_hi": float(m[2])}


def times(b, a):
    """平均どうしの比 b÷a と幅（並びを選び直した引き直し）"""
    return boot_band(lambda x, y: x / y, b, a)


def write_csv(path, rows):
    ks = list(rows[0])
    with open(path, "w", encoding="utf-8") as h:
        h.write(",".join(ks) + "\n")
        for r in rows:
            h.write(",".join(f"{r[k]:.6f}" if isinstance(r[k], float) else "" if r[k] is None else str(r[k]) for k in ks) + "\n")


def check_field():
    """共通の場の確かめの値と照らす"""
    raw = field_check(); got = rounded(raw)
    return {"expected": FIELD_EXPECTED, "got": got, "got_raw": raw, "all_equal": got == FIELD_EXPECTED}


def err(rows, key):
    """棒や点に付ける幅の線（下と上の長さ）"""
    return np.maximum(np.array([[r[key] - r[key + "_lo"] for r in rows], [r[key + "_hi"] - r[key] for r in rows]]), 0)


def dump(out, name):
    with open(RES / name, "w", encoding="utf-8") as h:
        json.dump(out, h, ensure_ascii=False, indent=1)


def moved(a, b, c=COLS):
    """同じ枠の列 a・b で、別の列へ動いた枚数。付けかえない場合と、列の名前をいちばん合うように付けかえた場合"""
    N, n = a.shape
    M = np.bincount((np.arange(N)[:, None] * c * c + a * c + b).ravel(), minlength=N * c * c).reshape(N, c, c)
    fit = np.max([sum(M[:, i, p[i]] for i in range(c)) for p in itertools.permutations(range(c))], 0)
    return n - np.trace(M, axis1=1, axis2=2), n - fit


def drop(H, at=AT, rule="low", c=COLS):
    """at の枠を抜いて入れ直す。前と後の、後ろの枠の列と、列の差"""
    a = PLACE[rule](H, c); G = np.delete(H, at, 1); b = PLACE[rule](G, c)
    return a[:, at + 1:], b[:, at:], gap(stack(H, a, c)[1]), gap(stack(G, b, c)[1])


def line(H, at=AT, rule="low", c=COLS):
    p, q, g0, g1 = drop(H, at, rule, c); m = p.shape[1]; x, y = moved(p, q, c)
    u, v = moved(p, np.roll(p, 1, 0), c)                # 関係のない置き方：1つ隣の並びの、同じ番号の枠の列
    return {**flat("moved_pct", pct(mean_band(x / m))), **flat("renamed_pct", pct(mean_band(y / m))),
            **flat("other_set_pct", pct(mean_band(u / m))), **flat("other_set_renamed_pct", pct(mean_band(v / m))),
            "formula_pct": 100 * (1 - 1 / c), **flat("gap_before", mean_band(g0)), **flat("gap_after", mean_band(g1)), "frames_after": m, "sets": len(H)}


def same_shape(H, at=AT):
    """列の高さを低い順に並べたときの差の形が、消す前と同じになっている並びの割合。i 枚目まで入れた所ごと"""
    A, B = by_low(H), by_low(np.delete(H, at, 1)); r = np.arange(len(H)); S = np.zeros((len(H), COLS), np.int64); T = S.copy(); same = []
    for i in range(H.shape[1]):
        S[r, A[:, i]] += H[:, i]
        if i != at: T[r, B[:, i - (i > at)]] += H[:, i]
        same.append((np.diff(np.sort(S, 1), axis=1) == np.diff(np.sort(T, 1), axis=1)).all(1))
    return np.array(same)


def draw(ax, H, col, n, mark, title, skip=()):
    """頭の n 枚を並べた見本。mark の枠は太い縁"""
    top, _ = stack(H[None], col[None]); num = [i + 1 for i in range(len(H) + len(skip)) if i + 1 not in skip]
    for i in range(n):
        x, y = col[i], top[0, i]; k = num[i]
        ax.add_patch(Rectangle((x + .03, y), .94, H[i], facecolor=BLUE, alpha=.13, edgecolor="none", zorder=1)); ax.add_patch(Rectangle((x + .03, y), .94, H[i], facecolor="none", edgecolor=INK, lw=.7, zorder=2))
        if k in mark: ax.add_patch(Rectangle((x + .06, y + 14), .88, H[i] - 28, facecolor="none", edgecolor=INK, lw=2.4, zorder=3))
        ax.text(x + .5, y + H[i] / 2, str(k), ha="center", va="center", fontsize=10, zorder=4)
    ax.set_xlim(0, 3); ax.set_ylim(1250, 0); ax.set_xticks([.5, 1.5, 2.5]); ax.set_xticklabels(["左の列", "真ん中の列", "右の列"], fontsize=9.5)
    ax.xaxis.tick_top(); ax.tick_params(length=0); ax.set_ylabel("画面の上からの高さ"); ax.spines["bottom"].set_visible(False); ax.set_xlabel(title, fontsize=10.5)


def main():
    out = {"field_check": check_field()}; H = make_field(); p, q, g0, g1 = drop(H); d = p != q; share = 100 * d.mean(1)
    # ---- 主な値 ----
    shut = gap(stack(np.delete(H, AT, 1), np.delete(by_low(H), AT, 1))[1]); sh = same_shape(H)
    out["main"] = {**line(H), "p10": float(q_inv(share, .1)), "median": float(q_inv(share, .5)), "p90": float(q_inv(share, .9)), "sets_no_move": int((share == 0).sum()),
                   **flat("gap_change", mean_band(g1 - g0)), **flat("gap_closed_up", mean_band(shut)),
                   "same_shape_pct": {str(k): pct(mean_band(sh[k - 1])) for k in (10, 20, 30, 50, 75, 100)}, "same_shape_stays": bool((sh[AT + 1:] | ~sh[AT:-1]).all())}
    place = [{"frame": AT + 2 + i, **flat("moved_pct", pct(mean_band(d[:, i])))} for i in range(d.shape[1])]
    out["by_frame_range_from_17"] = [min(r["moved_pct"] for r in place[10:]), max(r["moved_pct"] for r in place[10:])]
    # ---- 消した枠の高さ ----
    h = H[:, AT]; tall = [{"removed_height": f"{a}〜{b}", **{k: v for k, v in line(H[(h >= a) & (h <= b)]).items() if k[:3] in ("mov", "ren", "set")}} for a, b in ((100, 149), (150, 199), (200, 249), (250, 299), (300, 349), (350, 400), (100, 199), (200, 299), (300, 400))]
    # ---- 置き方 ----
    G = make_field(frames=200); rob = [{"setting": "主な場（3列・100枚・6枚目）", **line(H)}]
    rob += [{"setting": f"{a}枚目を消す", **line(H, a - 1)} for a in (1, 21, 50, 90)] + [{"setting": f"{n}枚の並び", **line(G[:, :n])} for n in (10, 20, 30, 200)]
    rob += [{"setting": f"{c}列", **line(H, c=c)} for c in (2, 4, 6)] + [{"setting": "低い枠が多い", **line(make_field(bend=2.0))}]
    rule = [{"rule": n, **line(H, rule=k)} for k, n in (("turn", "順番に入れる"), ("low", "いちばん低い列へ入れる"), ("small", "差を小さくする"))]
    remake = [{"seed": s, **line(make_field(s))} for s in REMAKE]
    out.update(by_frame=place, by_removed_height=tall, robust=rob, by_rule=rule, remake=remake); dump(out, "a3193_main.json")
    write_csv(RES / "by_frame.csv", place); write_csv(RES / "by_removed_height.csv", tall); write_csv(RES / "robust.csv", rob); write_csv(RES / "by_rule.csv", rule); write_csv(RES / "remake.csv", remake)
    x, y = moved(p, q)
    write_csv(DATA / "sets_moved.csv", [{"set": i + 1, "removed_height": int(h[i]), "moved": int(x[i]), "moved_renamed": int(y[i]), "gap_before": int(g0[i]), "gap_after": int(g1[i])} for i in range(SETS)])

    # ---- 図1：頭の15枚の見本（7〜15枚目の9枚のうち、動いた枚数が平均にいちばん近い7枚の並びで、いちばん先のもの） ----
    near = d[:, :9].sum(1); out["example"] = {"mean_moved_of_9": float(near.mean()), "set": int(np.where(near == 7)[0][0]) + 1}; dump(out, "a3193_main.json"); z = out["example"]["set"] - 1
    a, b = by_low(H[z:z + 1])[0], by_low(np.delete(H[z:z + 1], AT, 1))[0]; go = [i + 1 for i in range(AT + 1, 15) if a[i] != b[i - 1]]
    write_csv(DATA / "example_set.csv", [{"frame": i + 1, "height": int(H[z, i]), "column_before": int(a[i]) + 1, "column_after": None if i == AT else int(b[i - (i > AT)]) + 1} for i in range(15)])
    fig, axes = plt.subplots(1, 2, figsize=(9.6, 5.8)); draw(axes[0], H[z], a, 15, [AT + 1], "消す前（太い縁＝消す6枚目）"); draw(axes[1], np.delete(H[z], AT), b, 14, go, "6枚目を消して入れ直した後（太い縁＝別の列へ動いた枠）", (AT + 1,))
    fig.suptitle(f"1つの並びの頭の15枚の例：7〜15枚目の9枚のうち{len(go)}枚が別の列へ動く", y=.99, fontsize=12.5); fig.tight_layout()
    save(fig, "a3193_example.png", SRC + f"{z + 1}通り目の並び（動く枚数が平均に近い例）。数字は並びの何枚目か。いちばん低い列へ入れる決まり")

    # ---- 図2：後ろの何枚目かごと ----
    fig, ax = plt.subplots(figsize=(9.4, 4.5)); t = [r["frame"] for r in place]; v = [r["moved_pct"] for r in place]
    ax.bar(t, v, color=BLUE, width=.8, label="別の列へ動いた割合（低い列へ入れる決まり・付けかえない）")
    ax.axhline(200 / 3, color=GRAY, ls="--", lw=1.8, label="関係のない置き方の割合（式：3分の2）")
    for i in (0, 1): ax.annotate(f"{t[i]}枚目 {show(v[i])}%", (t[i], v[i]), xytext=(t[i] + 4, v[i] + 3 - i * 2), fontsize=9.5, va="center", arrowprops=dict(arrowstyle="-", color=INK, lw=.7))
    ax.text(100, v[-1] + 2.2, f"100枚目 {show(v[-1])}%", ha="right", fontsize=9.5)
    ax.set_xlim(5.5, 101); ax.set_ylim(0, 118); ax.set_yticks(range(0, 101, 20)); ax.set_xticks([7, 20, 30, 40, 50, 60, 70, 80, 90, 100]); ax.set_xlabel("並びの何枚目の枠か（6枚目を消した）"); ax.set_ylabel("別の列へ動いた割合（%）")
    ax.legend(frameon=False, fontsize=9.5, loc="upper right"); ax.set_title("3列のこの場では、動く割合は関係のない置き方と同じ3分の2ほどに落ち着く", fontsize=12.5)
    save(fig, "a3193_by_frame.png", SRC + "3列・100枚の並び20,000通りから6枚目を消して入れ直す")

    # ---- 図3：決まりごと・列の数ごとの、付けかえない値と付けかえた値 ----
    fig, axes = plt.subplots(1, 2, figsize=(10.6, 4.6), gridspec_kw={"width_ratios": [1, 1.25]})
    for i, (r, c) in enumerate(zip(rule, (ORANGE, BLUE, GREEN))):
        for s, k, f in ((-.2, "moved_pct", c), (.2, "renamed_pct", "white")):
            axes[0].bar(i + s, r[k], width=.36, color=f, edgecolor=c, lw=1.5); axes[0].text(i + s, r[k] + 1.6, show(r[k]), ha="center", fontsize=9.5)
    axes[0].set_xticks(range(3)); axes[0].set_xticklabels(["順番に\n入れる", "いちばん低い\n列へ入れる", "差を\n小さくする"]); axes[0].set_title("決まりごと（3列）", fontsize=11.5)
    by = {r["setting"]: r for r in rob}; cs = [by["2列"], rob[0], by["4列"], by["6列"]]
    for i, r in enumerate(cs):
        for s, k, f in ((-.2, "moved_pct", BLUE), (.2, "renamed_pct", "white")):
            axes[1].bar(i + s, r[k], width=.36, color=f, edgecolor=BLUE, lw=1.5); axes[1].text(i + s, r[k] + 1.6, show(r[k]), ha="center", fontsize=9.5)
        axes[1].plot([i - .4, i], [r["formula_pct"]] * 2, color=GRAY, lw=2.6, zorder=3); 
    axes[1].set_xticks(range(4)); axes[1].set_xticklabels(["2列", "3列", "4列", "6列"]); axes[1].set_title("列の数ごと（いちばん低い列へ入れる）", fontsize=11.5)
    for ax in axes: ax.set_ylim(0, 112); ax.set_yticks(range(0, 101, 20)); ax.set_ylabel("後ろの枠のうち別の列へ動いた割合（%）", fontsize=10)
    hd = [Rectangle((0, 0), 1, 1, facecolor=INK, edgecolor=INK), Rectangle((0, 0), 1, 1, facecolor="white", edgecolor=INK), plt.Line2D([], [], color=GRAY, lw=2.6)]
    fig.legend(hd, ["塗り：列の名前を付けかえない", "白抜き：いちばん合うように付けかえる", "関係のない置き方（式・付けかえない）"], frameon=False, fontsize=9.5, ncol=3, loc="lower center", bbox_to_anchor=(.5, -.05))
    fig.suptitle("順番・低い列の決まりでは、列の名前を付けかえて数えると動いた分が小さく出る", y=.99, fontsize=12.5); fig.tight_layout()
    save(fig, "a3193_rename_and_columns.png", SRC + "100枚の並び20,000通りから6枚目を消して入れ直す。値の幅はどれも±0.4ポイント以内", y=-0.07)


if __name__ == "__main__":
    main()
