"""3192 画面の幅が変わって3列から4列になると、隣の列に並んで見えていた2枚の組の何%が、隣どうしでなくなるのか（段違いに並べる画面）

隣り合う列にあり、縦の重なりが低い方の枠の高さの半分以上の2枚を「並んで見える組」とし、列の数を変えたあとも残るかを数える。
なくなった組は、離れた列へ分かれた・隣のまま高さがずれた・同じ列に入った、に分ける。場面の種は使わない。
"""
import json
import numpy as np
import matplotlib.pyplot as plt
from common import (make_field, stack, mean_band, ratio_band, gap_band, q_inv, round_half_up, field_check, rounded, save, FIELD_EXPECTED,
                    PLACE, COLS, SETS, DATA, RES, BLUE, ORANGE, GREEN, INK)

SRC = "出典：作成者が置いた架空の枠の並び（乱数の種 3189）。"
REMAKE = (318901, 318902, 318903, 318904, 318905)      # 場を作り直すときの種
SHARE = .5                                             # 縦の重なりが、低い方の枠の高さのこの割合以上なら「並んで見える」
CHECK = 4000                                           # 確かめに使う並びの数（2枚の組を全部見るので重い）


def show(v, nd=1):
    """図の数字（四捨五入）"""
    return f"{round_half_up(round(v, 9), nd):,.{nd}f}"


def flat(name, m, k=1):
    """［値, 下, 上］を k 倍して csv の3列に広げる"""
    return {name: k * m[0], name + "_lo": k * m[1], name + "_hi": k * m[2]}


def write_csv(path, rows):
    ks = list(rows[0])
    with open(path, "w", encoding="utf-8") as h:
        h.write(",".join(ks) + "\n")
        for r in rows:
            h.write(",".join(f"{r[k]:.6f}" if isinstance(r[k], float) else str(r[k]) for k in ks) + "\n")


def check_field():
    """共通の場の確かめの値と照らす"""
    raw = field_check(); got = rounded(raw)
    return {"expected": FIELD_EXPECTED, "got": got, "got_raw": raw, "all_equal": got == FIELD_EXPECTED}


def err(rows, key):
    """棒や点に付ける幅の線（下と上の長さ）"""
    return np.maximum(np.array([[r[key] - r[key + "_lo"] for r in rows], [r[key + "_hi"] - r[key] for r in rows]]), 0)


def naive_columns(h, k, c):
    """1枚ずつ素朴に置く別の作り：枠の列と上の端"""
    s = [0] * c; C = []; T = []
    if k == "small":
        t = [0] * c; to = {}
        for i in sorted(range(len(h)), key=lambda i: (-h[i], i)):
            j = t.index(min(t)); to[i] = j; t[j] += h[i]
    for i, x in enumerate(h):
        j = i % c if k == "turn" else to[i] if k == "small" else s.index(min(s))
        C.append(j); T.append(s[j]); s[j] += x
    return C, T, s


def pairs(H, col, top, share=SHARE):
    """並んで見える組か［並び×組］と、列の番号の差。組は番号の若い方を先に並べ、1つの組を1回だけ数える"""
    i, j = np.triu_indices(H.shape[1], 1); h, t, c = (np.asarray(v, np.int32) for v in (H, top, col)); b = t + h
    ov = np.minimum(b[:, i], b[:, j]) - np.maximum(t[:, i], t[:, j]); e = np.abs(c[:, i] - c[:, j])
    return (e == 1) & (ov > 0) & (ov >= share * np.minimum(h[:, i], h[:, j])), e


def count(H, k="low", share=SHARE, c=3, d=4):
    """並びごとの［前の組、なくなった組、同じ列へ、離れた列へ、隣のまま高さがずれた、あとの組］。500通りずつ数える"""
    z = []
    for b in range(0, len(H), 500):
        h = H[b:b + 500]; A, B = PLACE[k](h, c), PLACE[k](h, d)
        p, q, e = pairs(h, A, stack(h, A, c)[0], share)[0], *pairs(h, B, stack(h, B, d)[0], share); g = p & ~q
        z.append(np.stack([v.sum(1) for v in (p, g, g & (e == 0), g & (e > 1), g & (e == 1), q)], 1))
    return np.concatenate(z)


def summary(z):
    return {**flat("lost_pct", ratio_band(z[:, 1], z[:, 0]), 100), **flat("pairs_before", mean_band(z[:, 0])), **flat("pairs_after", mean_band(z[:, 5])),
            **flat("apart_pct", ratio_band(z[:, 3], z[:, 1]), 100), **flat("shifted_pct", ratio_band(z[:, 4], z[:, 1]), 100), **flat("same_column_pct", ratio_band(z[:, 2], z[:, 1]), 100)}


def main():
    out = {"field_check": check_field()}; H = make_field(); Z = {k: count(H, k) for k in ("low", "turn", "small")}
    rules = [{"rule": k, **summary(Z[k])} for k in Z]; z = Z["low"]; v = 100 * z[:, 1] / z[:, 0]
    out["main"] = {**rules[0], "per_set": {f"q{q}": float(q_inv(v, q / 100)) for q in (10, 50, 90)}, **{f"{k}_minus_low": [100 * t for t in gap_band(Z[k][:, 1], Z[k][:, 0], z[:, 1], z[:, 0])] for k in ("turn", "small")}}
    X = H[:CHECK]; f = lambda n, *a, **k: {"setting": n, **summary(count(*a, **k))}
    line = [f(n, X, share=s) for n, s in (("少しでも重なる", 1e-9), ("4分の1以上", .25), ("半分以上（主）", .5), ("4分の3以上", .75), ("低い方の全部", .999999))]
    rob = [f(f"{n}枚", X[:, :n]) for n in (10, 30)] + [f(f"{c}列→{d}列", X, c=c, d=d) for c, d in ((2, 3), (4, 5), (3, 6), (4, 3))] + [f("低い枠が多い", make_field(bend=2.0)[:CHECK])]
    remake = [{"seed": s, **summary(count(make_field(s)))} for s in REMAKE]
    bad = 0
    for i in range(40):
        h = H[i].tolist(); P = []
        for c in (3, 4):
            C, T, _ = naive_columns(h, "low", c)
            P.append({(p, q) for p in range(100) for q in range(p + 1, 100) if abs(C[p] - C[q]) == 1 and min(T[p] + h[p], T[q] + h[q]) - max(T[p], T[q]) >= .5 * min(h[p], h[q])})
        bad += [len(P[0]), len(P[0] - P[1]), len(P[1])] != [int(z[i, j]) for j in (0, 1, 5)]
    out.update(by_rule=rules, by_line=line, robust=rob, remake=remake, naive_mismatch=bad)
    with open(RES / "a3192_main.json", "w", encoding="utf-8") as h: json.dump(out, h, ensure_ascii=False, indent=1)
    for n, t in (("by_rule", rules), ("by_line", line), ("robust", rob), ("remake", remake)): write_csv(RES / (n + ".csv"), t)
    write_csv(DATA / "sets_pairs.csv", [dict(zip(("set", "pairs_before", "lost", "lost_same_column", "lost_apart", "lost_shifted", "pairs_after"), [i + 1] + z[i].tolist())) for i in range(SETS)])

    # ---- 図1：なくなった組の内わけ（低い列へ入れる決まり） ----
    fig, ax = plt.subplots(figsize=(8.8, 3.3)); m = rules[0]; left = 0
    keep = 100 - m["lost_pct"]
    parts = [("離れた列へ分かれた", m["apart_pct"], dict(color=BLUE)), ("隣のまま高さがずれた", m["shifted_pct"], dict(color="white", edgecolor=BLUE, hatch="////")), ("同じ列に入った", m["same_column_pct"], dict(color="white", edgecolor=BLUE, lw=1.6))]
    for n, p, st in parts:
        w = p * m["lost_pct"] / 100; ax.barh(0, w, left=left, height=.5, label=n, **st)
        ax.text(left + w / 2, .33, show(w), ha="center", fontsize=10); left += w
    ax.barh(0, keep, left=left, height=.5, color="#eeeeee", label="4列でも並んで見える"); ax.text(left + keep / 2, 0, show(keep), ha="center", va="center", fontsize=11)
    ax.annotate("", (0, -.38), (m["lost_pct"], -.38), arrowprops=dict(arrowstyle="<->", color=INK)); ax.text(m["lost_pct"] / 2, -.55, f"なくなった組 {show(m['lost_pct'])}%", ha="center", fontsize=11)
    ax.set_xlim(0, 100); ax.set_ylim(-.65, .5); ax.set_yticks([]); ax.spines["left"].set_visible(False); ax.set_xlabel("3列で並んで見えていた組（%）"); ax.legend(frameon=False, ncol=4, fontsize=9, loc="lower center", bbox_to_anchor=(.5, 1.0))
    ax.set_title("なくなった組の多くは、離れた列へ分かれている", fontsize=12.5, pad=30); save(fig, "a3192_breakdown.png", SRC + "いちばん低い列へ入れる決まり、100枚、並び20,000通り", y=-0.05)

    # ---- 図2：3つの決まり ----
    fig, ax = plt.subplots(figsize=(8.2, 4.4)); names = {"low": "いちばん低い列へ\n入れる", "turn": "順番に入れる", "small": "差を小さくする"}; cs = {"low": BLUE, "turn": ORANGE, "small": GREEN}
    ax.bar(range(3), [r["lost_pct"] for r in rules], width=.55, color=[cs[r["rule"]] for r in rules], yerr=err(rules, "lost_pct"), ecolor=INK, error_kw={"elinewidth": 1})
    for i, r in enumerate(rules): ax.text(i, r["lost_pct"] + 1.5, show(r["lost_pct"]) + "%", ha="center")
    ax.legend([plt.Rectangle((0, 0), 1, 1, fc=cs[r["rule"]]) for r in rules], [names[r["rule"]].replace("\n", "") for r in rules], frameon=False, ncol=3, loc="upper center", fontsize=9.5)
    ax.set_xticks(range(3)); ax.set_xticklabels([names[r["rule"]] for r in rules]); ax.set_ylim(0, 118); ax.set_yticks(range(0, 101, 20)); ax.set_ylabel("隣どうしでなくなった組（%）"); ax.set_title("なくなる組の割合は、列の決め方で大きく違う", fontsize=12.5)
    save(fig, "a3192_by_rule.png", SRC + "3列→4列、100枚、並び20,000通り。細い線は値の幅（±1.96×標準誤差。棒の頭に隠れるほど狭い）")

    # ---- 図3：重なりの線・列の数・枚数 ----
    fig, axes = plt.subplots(1, 2, figsize=(10.4, 4.3), sharey=True); by = {r["setting"]: r for r in rob}; mid = line[2]
    for ax, rows, lab, tt in ((axes[0], line, ["少しでも", "4分の1\n以上", "半分以上\n（主）", "4分の3\n以上", "低い方の\n全部"], "縦の重なりの線を変える（3列→4列）"),
                              (axes[1], [by["2列→3列"], mid, by["4列→5列"], by["3列→6列"], by["4列→3列"]], ["2→3列", "3→4列\n（主）", "4→5列", "3→6列", "4→3列"], "列の数の変わり方を変える（半分以上）")):
        ax.bar(range(5), [r["lost_pct"] for r in rows], width=.6, color=BLUE, yerr=err(rows, "lost_pct"), ecolor=INK, error_kw={"elinewidth": 1}, label="いちばん低い列へ入れる")
        for i, r in enumerate(rows): ax.text(i, r["lost_pct_hi"] + 1.2, show(r["lost_pct"]), ha="center", fontsize=9.5)
        ax.set_xticks(range(5)); ax.set_xticklabels(lab, fontsize=9.5); ax.set_ylim(0, 80); ax.set_title(tt, fontsize=11.5)
    axes[0].set_ylabel("隣どうしでなくなった組（%）"); axes[0].legend(frameon=False, fontsize=9.5, loc="upper left"); fig.tight_layout()
    save(fig, "a3192_settings.png", SRC + "100枚、並び4,000通り（20,000通りで数えた主な値は56.7%）。細い線は値の幅（±1.96×標準誤差）")

    # ---- 図4：1通り目の最初の12枚の見本 ----
    fig, axes = plt.subplots(1, 2, figsize=(9.4, 5.6), sharey=True, gridspec_kw={"width_ratios": [3, 4]}); x = H[:1, :12]; W = {}
    for c in (3, 4): col = PLACE["low"](x, c); top = stack(x, col, c)[0]; P = np.zeros((12, 12), bool); P[np.triu_indices(12, 1)] = pairs(x, col, top)[0][0]; W[c] = col[0], top[0], P
    lost = int((W[3][2] & ~W[4][2]).sum())
    for ax, c in zip(axes, (3, 4)):
        col, top, p = W[c]; mid_y = top + x[0] / 2
        for i in range(12): ax.bar(col[i], x[0, i], bottom=top[i], width=.8, color=BLUE, alpha=.25, lw=0); ax.bar(col[i], x[0, i], bottom=top[i], width=.8, color="none", edgecolor=INK, lw=.9); ax.text(col[i] - .26, top[i] + 42, str(i + 1), ha="center", va="center", fontsize=11, zorder=6, bbox=dict(facecolor="#cadcf4", edgecolor="none", pad=.8))
        for i, j in zip(*np.where(p)):
            stay = W[7 - c][2][i, j]; ax.plot([col[i], col[j]], [mid_y[i], mid_y[j]], color=INK, lw=2.4 if stay else 1.3, ls="-" if stay else ":", marker="o", ms=4)
        ax.set_xticks(range(c)); ax.set_xticklabels([f"{i + 1}列目" for i in range(c)]); ax.spines["bottom"].set_visible(False); ax.tick_params(axis="x", length=0)
        ax.set_title(f"3列：並んで見える組は{int(p.sum())}組" if c == 3 else f"4列：{lost}組がなくなり、並んで見える組は{int(p.sum())}組", fontsize=11.5)
    axes[0].set_ylim(1330, 0); axes[0].set_ylabel("上からの位置（高さ）")
    L = plt.Line2D; fig.legend([L([], [], color=INK, lw=2.4, marker="o", ms=4), L([], [], color=INK, lw=1.3, ls=":", marker="o", ms=4)], ["3列でも4列でも並んで見える組", "片方だけで並んで見える組"], frameon=False, ncol=2, loc="lower center", bbox_to_anchor=(.5, -.02), fontsize=9.5)
    fig.subplots_adjust(bottom=.12); save(fig, "a3192_sample.png", SRC + "1通り目の並びの最初の12枚。数字は並びの番号", y=-0.03)


if __name__ == "__main__":
    main()
