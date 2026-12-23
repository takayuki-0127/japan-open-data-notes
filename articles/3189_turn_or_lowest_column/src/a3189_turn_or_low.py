"""3189 100枚の枠を3列に入れるとき、いちばん低い列へ入れる決まりは、順番に入れる決まりより、列の高さの差が何分の1になるのか（段違いに並べる画面）

同じ並びを2つの決まりで3列に入れ、列の差（いちばん高い列−いちばん低い列）の平均と、何倍違うかを数える。
枠の枚数・列の数・高さの置き方を変えた場合も数える。場面の種は使わない。
"""
import json
import numpy as np
import matplotlib.pyplot as plt
from common import (make_field, stack, gap, mean_band, boot_band, q_inv, round_half_up, field_check, rounded, save, FIELD_EXPECTED,
                    PLACE, COLS, SETS, HI, FRAMES_MAX, DATA, RES, BLUE, ORANGE, INK)

SRC = "出典：作成者が置いた架空の枠の並び（乱数の種 3189）。"
REMAKE = (318901, 318902, 318903, 318904, 318905)      # 場を作り直すときの種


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


def gaps(H, k, c=COLS):
    """並びごとの列の差"""
    return gap(stack(H, PLACE[k](H, c), c)[1])


def compare(H, c=COLS):
    """順番に入れるときと低い列へ入れるときの列の差、何倍か、低い列の方が差の小さい並びの割合"""
    a, b = gaps(H, "turn", c), gaps(H, "low", c)
    r = {**flat("turn_gap", mean_band(a)), **flat("low_gap", mean_band(b)), **flat("turn_over_low", boot_band(lambda x, y: x / y, a, b)),
         **flat("low_over_turn", boot_band(lambda x, y: y / x, a, b)), **flat("low_smaller_pct", mean_band(b < a), 100), "same_pct": float(100 * (b == a).mean())}
    for n, v in (("turn", a), ("low", b)):
        for q in (10, 50, 90): r[f"{n}_q{q}"] = int(q_inv(v, q / 100))
    return r, a, b


def main():
    out = {"field_check": check_field()}; H = make_field(); G = make_field(frames=FRAMES_MAX)
    out["main"], a, b = compare(H)
    out["main"].update(flat("turn_minus_low", mean_band(a - b)), low_gap_max=int(b.max()), low_over_400=int((b > HI).sum()))
    count = [{"frames": n, **compare(G[:, :n])[0]} for n in (3, 6, 10, 20, 30, 60, 99, 100, 150, 200)]
    cols = [{"setting": f"{c}列", "columns": c, **compare(H, c)[0]} for c in (2, 3, 4, 5, 6)]
    other = [{"setting": "低い枠が多い", "columns": 3, **compare(make_field(bend=2.0))[0]}, {"setting": "枠と枠の間10", "columns": 3, **compare(H + 10)[0]}]
    remake = [{"seed": s, **compare(make_field(s))[0]} for s in REMAKE]
    small = [{"frames": n, **flat("small_gap", mean_band(gaps(H[:, :n], "small")))} for n in (30, 99, 100)]
    bad = 0
    for x in H[:60]:
        for c in (2, 3, 6):
            for k in ("turn", "low"):
                bad += naive_columns(x.tolist(), k, c)[2] != stack(x[None], PLACE[k](x[None], c), c)[1][0].tolist()
    out.update(by_count=count, robust=cols + other, remake=remake, small_rule=small, naive_mismatch=bad)
    with open(RES / "a3189_main.json", "w", encoding="utf-8") as h: json.dump(out, h, ensure_ascii=False, indent=1)
    write_csv(RES / "by_count.csv", count); write_csv(RES / "robust.csv", cols + other); write_csv(RES / "remake.csv", remake); write_csv(RES / "small_rule.csv", small)
    write_csv(DATA / "sets_gap.csv", [{"set": i + 1, "turn_gap": int(a[i]), "low_gap": int(b[i])} for i in range(SETS)])

    # ---- 図1：枚数と列の差 ----
    fig, ax = plt.subplots(figsize=(8.6, 4.6)); line = [r for r in count if r["frames"] != 99]; t = [r["frames"] for r in line]
    for k, c, m, ls in (("turn", ORANGE, "o", "-"), ("low", BLUE, "s", "-")):
        ax.errorbar(t, [r[k + "_gap"] for r in line], yerr=err(line, k + "_gap"), color=c, marker=m, ms=5.5, lw=2, ls=ls, ecolor=INK, elinewidth=1, label="順番に入れる" if k == "turn" else "いちばん低い列へ入れる")
        for r in count:
            if r["frames"] in (10, 30, 60, 100, 200): ax.text(r["frames"], r[k + "_gap"] + (45 if k == "turn" else -85), show(r[k + "_gap"]), ha="right" if k == "turn" and r["frames"] > 10 else "center", fontsize=9)
    ax.set_xlim(0, 208); ax.set_ylim(0, 1380); ax.set_xlabel("枠の枚数（枚）"); ax.set_ylabel("列の差の平均（高さ）"); ax.legend(frameon=False, loc="upper left")
    ax.set_title("片方は枚数で開き、片方は193前後のまま")
    save(fig, "a3189_gap_by_count.png", SRC + "3列、並び20,000通りの平均。細い線は値の幅（±1.96×標準誤差。印に隠れる所もある）")

    # ---- 図2：並びごとの列の差 ----
    fig, ax = plt.subplots(figsize=(8.6, 4.4)); bins = np.arange(0, 2801, 50)
    ax.hist(b, bins=bins, color=BLUE, alpha=.85, label="いちばん低い列へ入れる"); ax.hist(a, bins=bins, color=ORANGE, alpha=.7, label="順番に入れる")
    ax.axvline(HI, color=INK, ls=":", lw=1.3); ax.text(HI + 15, ax.get_ylim()[1] * .9, "枠のいちばん高い高さ400", fontsize=9.5)
    ax.set_xlim(0, 2800); ax.set_xlabel("1つの並びの列の差（高さ、50刻み）"); ax.set_ylabel("並びの数（20,000通りのうち）"); ax.legend(frameon=False, loc="center right")
    ax.set_title("順番に入れると、並びによる振れも大きい")
    save(fig, "a3189_gap_per_set.png", SRC + f"100枚・3列。2,800を超える{int((a >= 2800).sum())}通りは図の外")

    # ---- 図3：列の数・低い枠が多い場 ----
    fig, ax = plt.subplots(figsize=(8.8, 4.4)); rows = cols + other[:1]; t = np.arange(len(rows))
    for k, c, d, n in (("turn", ORANGE, -.2, "順番に入れる"), ("low", BLUE, .2, "いちばん低い列へ入れる")):
        ax.bar(t + d, [r[k + "_gap"] for r in rows], width=.38, color=c, yerr=err(rows, k + "_gap"), ecolor=INK, error_kw={"elinewidth": 1}, label=n)
        for i, r in enumerate(rows): ax.text(i + d, r[k + "_gap_hi"] + 14, show(r[k + "_gap"]), ha="center", fontsize=8.8)
    ax.set_xticks(t); ax.set_xticklabels([f"{r['setting']}\n{show(r['turn_over_low'], 2)}倍" for r in rows[:-1]] + [f"低い枠が多い\n（3列）{show(rows[-1]['turn_over_low'], 2)}倍"])
    ax.set_ylim(0, 1230); ax.set_ylabel("列の差の平均（高さ）"); ax.legend(frameon=False, ncol=2, loc="upper left"); ax.set_title("列の数でも、何倍かは変わる（100枚）")
    save(fig, "a3189_gap_by_columns.png", SRC + "100枚、並び20,000通りの平均。「倍」は順番÷低い列。細い線は値の幅（±1.96×標準誤差）")

    # ---- 図4：1通り目の最初の10枚を並べた見本 ----
    fig, axes = plt.subplots(1, 2, figsize=(8.6, 5.4), sharey=True); x = H[:1, :10]
    for ax, k, c, n in ((axes[0], "turn", ORANGE, "順番に入れる"), (axes[1], "low", BLUE, "いちばん低い列へ入れる")):
        col = PLACE[k](x); top, s = stack(x, col)
        for i in range(10):
            ax.bar(col[0, i], x[0, i], bottom=top[0, i], width=.94, color=c, alpha=.35, lw=0); ax.bar(col[0, i], x[0, i], bottom=top[0, i], width=.94, color="none", edgecolor=INK, lw=1)
            ax.text(col[0, i], top[0, i] + (58 if any(0 < v - top[0, i] - 75 < 45 for v in (s.min(), s.max())) else 75), f"{i + 1}（{x[0, i]}）", ha="center", va="center", fontsize=9.5)
        for v in (s.min(), s.max()): ax.axhline(v, color=INK, ls=":", lw=1.2)
        ax.set_title(f"{n}\n列の差 {s.max() - s.min():,}", fontsize=11.5); ax.set_xticks(range(3)); ax.set_xticklabels(["左の列", "真ん中の列", "右の列"]); ax.spines["bottom"].set_visible(False); ax.tick_params(axis="x", length=0)
    axes[0].set_ylim(1300, 0); axes[0].set_ylabel("上からの位置（高さ）")
    out_s = "1通り目の並びの最初の10枚。数字は並びの番号、（　）は高さ。点線はいちばん高い列と低い列の下の端"
    save(fig, "a3189_sample.png", SRC + out_s)


if __name__ == "__main__":
    main()
