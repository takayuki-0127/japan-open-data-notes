"""3195 横に2列分の枠を1割まぜると、上の段との間に残って埋まらない所は、画面全体の何%になるのか（段違いに並べる画面）

100枚の並びからちょうど10枚を2列分の枠にし、隣り合う2列の高い方にそろえて置いたときに、低い方の列に残る埋まらない所の広さを数える。
置く場所の選び方2つ、列の数、2列分の枠の枚数を変えた場合も数える。いちばん下に残る空きは別に数える。
"""
import json
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from common import (make_field, by_low, stack, gap, mean_band, ratio_band, gap_band, boot_band, round_half_up, field_check, rounded, save,
                    FIELD_EXPECTED, COLS, SETS, FRAMES, FRAMES_MAX, DATA, RES, BLUE, INK, LIGHT)

NO = 3195
WIDE = 10                                              # 2列分の枠の枚数
HOW = (("low", "いちばん上に置ける場所"), ("hole", "埋まらない所の小さい場所"))
SRC = "出典：作成者が置いた架空の枠の並び（乱数の種 3189、2列分の枠を選ぶ種 3195）。"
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


def pick(k=WIDE, n=FRAMES, seed=NO, sets=SETS):
    """並びごとに、でたらめに選んだちょうど k 枚［並び×枠］。乱数の値の小さい方から k 枚"""
    u = np.random.default_rng(seed).random((sets, FRAMES_MAX))[:, :n]
    return np.argsort(np.argsort(u, 1), 1) < k


def put(H, W, c=COLS, how="low"):
    """W の枠は隣り合う2列にまたがり、2列の高い方にそろえて置く。ほかの枠はいちばん低い列へ入れる。
    how="low"：上の端がいちばん上になる場所（同じなら埋まらない所の小さい方、次に左）。"hole"：埋まらない所がいちばん小さい場所（同じなら上の方、次に左）
    返すもの：埋まらない所の広さ（列の幅を1とする）、列の高さ、埋まらない所のできた2列分の枠の枚数、すぐ前の枠より上に来た枠の枚数、枠ごとの（左の列・上の端・埋まらない高さ・その列）"""
    N, n = H.shape; r = np.arange(N); s = np.zeros((N, c), np.int64); hole, cnt, up, last = (np.zeros(N, np.int64) for _ in range(4)); log = []
    for i in range(n):
        one = s.argmin(1); t = np.maximum(s[:, :-1], s[:, 1:]); g = np.abs(s[:, :-1] - s[:, 1:]); j = (t * 100000 + g if how == "low" else g * 100000 + t).argmin(1)
        w = W[:, i]; q = np.where(w, j, one); at = np.where(w, t[r, j], s[r, one]); h = np.where(w, g[r, j], 0); lowside = np.where(s[r, j] < s[r, j + 1], j, j + 1)
        hole += h; cnt += h > 0; up += at < last; last = at; log.append((q, at, h, lowside))
        e = at + H[:, i]; s[r, q] = e; s[r, np.where(w, j + 1, q)] = e
    return hole, s, cnt, up, log


def line(H, W, c=COLS, how="low"):
    h, s, m, up, _ = put(H, W, c, how); area = c * s.max(1); k = W.sum(1); n = H.shape[1]
    return {**flat("hole_pct", pct(ratio_band(h, area))), **flat("bottom_pct", pct(ratio_band(area - s.sum(1), area))), **flat("hole_per_wide", ratio_band(h, k)),
            **flat("wide_with_hole_pct", pct(ratio_band(m, k))), **flat("length", mean_band(s.max(1))), **flat("gap", mean_band(gap(s))), **flat("above_prev_pct", pct(mean_band(up / (n - 1))))}


def main():
    out = {"field_check": check_field()}; H = make_field(); W = pick(); A, B = put(H, W), put(H, W, how="hole"); area = lambda z, c=COLS: c * z[1].max(1)
    # ---- 主な値 ----
    out["main"] = {**line(H, W), "wide_per_set": [int(W.sum(1).min()), int(W.sum(1).max())], "plain_gap": float(gap(stack(H, by_low(H))[1]).mean())}
    out["smaller_hole"] = line(H, W, how="hole"); out["difference"] = flat("points", [100 * v for v in gap_band(B[0], area(B), A[0], area(A))])
    # ---- 列の数・枚数・置き方 ----
    col = [{"columns": c, "how": n, **line(H, W, c, k)} for c in (2, 3, 4, 5, 6) for k, n in HOW]
    count = [{"wide": k, "how": n, **line(H, pick(k), how=h)} for k in (1, 5, 10, 20, 30) for h, n in HOW]
    B2 = make_field(bend=2.0); V = pick(3, 30)
    rob = [{"setting": s, "how": n, **line(a, b, how=k)} for s, a, b in (("主な場（3列・100枚に10枚）", H, W), ("30枚に3枚", H[:, :30], V), ("低い枠が多い", B2, W)) for k, n in HOW]
    remake = [{"seed": s, "wide_seed": NO * 100 + i, "how": n, **line(make_field(s), pick(seed=NO * 100 + i), how=k)} for i, s in enumerate(REMAKE, 1) for k, n in HOW]
    out.update(by_columns=col, by_count=count, robust=rob, remake=remake)
    for n, v in (("by_columns", col), ("by_count", count), ("robust", rob), ("remake", remake)): write_csv(RES / f"{n}.csv", v)
    write_csv(DATA / "sets_hole.csv", [{"set": i + 1, "hole": int(A[0][i]), "bottom": int(area(A)[i] - A[1][i].sum()), "length": int(A[1][i].max()), "hole_small": int(B[0][i]), "length_small": int(B[1][i].max())} for i in range(SETS)])

    # ---- 図1：頭の14枚の見本（2列分の枠が3枚あり、2つの置き方で違いが出て、埋まらない所が見える大きさの並びで、いちばん先のもの） ----
    n = 14; ha, hb = (np.stack([x[2] for x in Z[4][:n]], 1) for Z in (A, B)); seen = lambda h: ((h == 0) | (h >= 60)).all(1)
    z = int(np.where((W[:, :n].sum(1) == 3) & ((ha > 0).sum(1) >= 2) & (hb.sum(1) > 0) & (hb.sum(1) < ha.sum(1)) & seen(ha) & seen(hb))[0][0]); out["example_set"] = z + 1; dump(out, "a3195_main.json")
    fig, axes = plt.subplots(1, 2, figsize=(9.6, 6)); rows = []
    for ax, Z, (k, name) in zip(axes, (A, B), HOW):
        tot = 0; low = 0; end = np.zeros(COLS)
        for i in range(n):
            q, at, h, side = (int(x[z]) for x in Z[4][i]); w = 2 if W[z, i] else 1; y = int(H[z, i]); end[q:q + w] = at + y; tot += h; low = max(low, at + y)
            ax.add_patch(Rectangle((q + .03, at), w - .06, y, facecolor=BLUE, alpha=.13, edgecolor="none", zorder=2)); ax.add_patch(Rectangle((q + .03, at + (8 if w == 2 else 0)), w - .06, y - (16 if w == 2 else 0), facecolor="none", edgecolor=INK, lw=2.4 if w == 2 else .7, zorder=3))
            ax.text(q + w / 2, at + y / 2, str(i + 1), ha="center", va="center", fontsize=10, zorder=4)
            if h: ax.add_patch(Rectangle((side + .03, at - h), .94, h, facecolor=LIGHT, edgecolor=INK, lw=.8, zorder=2.5)); ax.annotate(f"埋まらない所 {h}", (side + .5, at - h / 2), fontsize=8.5, ha="center", va="center", zorder=5)
            rows.append({"how": name, "frame": i + 1, "height": y, "columns_wide": w, "left_column": q + 1, "top": at, "hole": h})
        for j in range(COLS):
            if low > end[j]: ax.add_patch(Rectangle((j + .03, end[j]), .94, low - end[j], facecolor=LIGHT, edgecolor=INK, hatch="///", lw=.8, zorder=1))
        ax.set_xlim(0, 3); ax.set_ylim(2150, 0); ax.set_xticks([.5, 1.5, 2.5]); ax.set_xticklabels(["左の列", "真ん中の列", "右の列"], fontsize=9.5); ax.xaxis.tick_top(); ax.tick_params(length=0); ax.spines["bottom"].set_visible(False); ax.set_ylabel("画面の上からの高さ"); ax.set_xlabel(f"{name}に置く\n埋まらない高さの合計 {tot}", fontsize=10.5)
    write_csv(DATA / "example_set.csv", rows)
    hd = [Rectangle((0, 0), 1, 1, facecolor="white", edgecolor=INK, lw=2.4), Rectangle((0, 0), 1, 1, facecolor=LIGHT, edgecolor=INK), Rectangle((0, 0), 1, 1, facecolor=LIGHT, edgecolor=INK, hatch="///")]
    fig.legend(hd, ["太い縁：2列分の枠", "埋まらない所", "いちばん下に残る空き"], frameon=False, fontsize=9.5, ncol=3, loc="lower center", bbox_to_anchor=(.5, -.04)); fig.suptitle("2列分の枠の上に、埋まらない所が残る", y=.99, fontsize=12.5); fig.tight_layout()
    save(fig, "a3195_example.png", SRC + f"{z + 1}通り目の並びの頭の14枚。違いの出る並びを選んだ例。数字は並びの何枚目か", y=-0.06)

    # ---- 図2：列の数ごと、選び方ごと ----
    fig, ax = plt.subplots(figsize=(10, 4.7)); x = 0; tick = []; sub = []
    for c in (2, 3, 4, 5, 6):
        for r in [r for r in col if r["columns"] == c]:
            for s, k, hc in ((-.2, "hole_pct", None), (.2, "bottom_pct", "///")):
                ax.bar(x + s, r[k], width=.38, facecolor=LIGHT, edgecolor=INK, lw=.8, hatch=hc); ax.text(x + s, r[k + "_hi"] + .07, show(r[k], 2), ha="center", fontsize=8.6)
            tick.append(x); sub.append("上に" if r["how"] == HOW[0][1] else "小さく"); x += 1
        ax.text(x - 1.5, -.72, f"{c}列", ha="center", va="top", fontsize=11); x += .5
    ax.set_xticks(tick); ax.set_xticklabels(sub, fontsize=9.5); ax.set_ylim(0, 5.4); ax.set_ylabel("画面全体に占める割合（%）")
    ax.bar(0, 0, facecolor=LIGHT, edgecolor=INK, lw=.8, label="埋まらない所"); ax.bar(0, 0, facecolor=LIGHT, edgecolor=INK, lw=.8, hatch="///", label="いちばん下に残る空き"); ax.legend(frameon=False, fontsize=10, loc="upper right")
    ax.set_title("この場では列が多いほど埋まらない所は減り、下に残る空きは増える", fontsize=12.5)
    save(fig, "a3195_by_columns.png", SRC + "100枚に2列分の枠10枚。上に＝いちばん上に置ける場所、小さく＝埋まらない所の小さい場所に置く", y=-0.08)

    # ---- 図3：2列分の枠の枚数ごと ----
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.3)); q = [r for r in count if r["how"] == HOW[0][1]]; t = range(len(q))
    for ax, k, top, yl, nd, tt in ((axes[0], "hole_pct", 4.4, "画面全体に占める割合（%）", 2, "埋まらない所の割合"), (axes[1], "hole_per_wide", 106, "2列分の枠1枚あたりの埋まらない高さ", 1, "2列分の枠1枚あたり")):
        ax.bar(t, [r[k] for r in q], width=.62, facecolor=LIGHT, edgecolor=INK, lw=.8, yerr=err(q, k), ecolor=INK, error_kw={"elinewidth": 1}, label="埋まらない所")
        for i, r in enumerate(q): ax.text(i, r[k + "_hi"] + top * .012, show(r[k], nd), ha="center", fontsize=9.5)
        ax.set_xticks(t); ax.set_xticklabels([f"{r['wide']}枚" for r in q]); ax.set_ylim(0, top); ax.set_xlabel("100枚のうち2列分の枠の枚数"); ax.set_ylabel(yl); ax.set_title(tt, fontsize=11.5); ax.legend(frameon=False, fontsize=9.5, loc="upper left" if nd == 2 else "upper right")
    fig.suptitle("2列分の枠を増やしても、埋まらない所の割合は増え続けない", y=1.0, fontsize=12.5); fig.tight_layout()
    save(fig, "a3195_by_count.png", SRC + "3列、いちばん上に置ける場所に置く。細い線は値の幅（±1.96×標準誤差）")


if __name__ == "__main__":
    main()
