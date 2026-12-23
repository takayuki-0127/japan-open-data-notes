"""3191 列の差を小さくする決まりで30枚を並べた後に10枚を足して組み直すと、前からある枠の何%が別の列へ動くのか（段違いに並べる画面）

30枚の置き方と、10枚を足した40枚の置き方をくらべ、前からある30枚のうち左から何番目の列かが変わった枠を数える。
列の名前をいちばん合うように付けかえた値と、関係のない並びの置き方を当てた値を並べる。場面の種は使わない。
"""
import itertools
import json
import numpy as np
import matplotlib.pyplot as plt
from common import (make_field, by_low, by_small, stack, gap, mean_band, q_inv, round_half_up, field_check, rounded, save, FIELD_EXPECTED,
                    PLACE, COLS, SETS, FRAMES_MAX, DATA, RES, GREEN, GRAY, INK)

SRC = "出典：作成者が置いた架空の枠の並び（乱数の種 3189）。"
REMAKE = (318901, 318902, 318903, 318904, 318905)      # 場を作り直すときの種
OLD, ADD = 30, 10                                      # はじめの枚数と、足す枚数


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


def even_out(H, c=COLS):
    """確かめ用：差を小さくする決まりの置き方から、1枚を移すか2枚を入れかえるかして、差が縮まなくなるまで直す"""
    col = PLACE["small"](H, c).copy(); n = H.shape[1]
    for b in range(0, len(H), 500):
        h, k = H[b:b + 500], col[b:b + 500]; r = np.arange(len(h))
        for _ in range(60):
            s = stack(h, k, c)[1]; hi, lo = s.argmax(1), s.argmin(1); d = s.max(1) - s.min(1)
            A = np.where(k == hi[:, None], h, 10 ** 6); B = np.where(k == lo[:, None], h, 10 ** 7)
            B = np.concatenate([B, np.zeros((len(h), 1), np.int64)], 1)          # 最後の列＝入れかえずに移すだけ
            t = A[:, :, None] - B[:, None, :]; ok = (t > 0) & (t < d[:, None, None])
            v = np.where(ok, np.abs(2 * t - d[:, None, None]), 10 ** 8).reshape(len(h), -1); q = v.argmin(1); go = v[r, q] < 10 ** 8
            if not go.any(): break
            x, y = q // (n + 1), q % (n + 1); g = np.where(go)[0]; k[g, x[g]] = lo[g]; g = g[y[g] < n]; k[g, y[g]] = hi[g]
    return col


def moved(a, b, c=COLS):
    """a・b は同じ枠の列。並びごとの動いた枚数：付けかえない／列の名前をいちばん合うように付けかえる"""
    N, n = a.shape; M = np.bincount((np.arange(N)[:, None] * c * c + a * c + b).ravel(), minlength=N * c * c).reshape(N, c, c)
    fit = np.max([sum(M[:, i, p[i]] for i in range(c)) for p in itertools.permutations(range(c))], 0)
    return n - np.trace(M, axis1=1, axis2=2), n - fit


def compare(H, n=OLD, add=ADD, c=COLS, rule=by_small):
    """動いた割合（%）と、1つ隣の並びの置き方を当てたときの割合、組み直す前とあとの列の差"""
    a, b = rule(H[:, :n], c), rule(H[:, :n + add], c); x, y = moved(a, b[:, :n], c); u, v = moved(a, np.roll(a, 1, 0), c)
    r = {**flat("moved_pct", mean_band(x / n), 100), **flat("renamed_pct", mean_band(y / n), 100), **flat("other_pct", mean_band(u / n), 100), **flat("other_renamed_pct", mean_band(v / n), 100),
         **flat("other_minus_moved", mean_band((u - x) / n), 100), **flat("other_minus_renamed", mean_band((v - y) / n), 100),
         **flat("gap_before", mean_band(gap(stack(H[:, :n], a, c)[1]))), **flat("gap_after", mean_band(gap(stack(H[:, :n + add], b, c)[1])))}
    return r, x, y


def main():
    out = {"field_check": check_field()}; H = make_field(); G = make_field(frames=FRAMES_MAX)
    out["main"], x, y = compare(H); r = np.arange(SETS)
    for k, v in (("moved", x), ("renamed", y)): out["main"][k + "_frames"] = {"mean": float(v.mean()), **{f"q{q}": int(q_inv(v, q / 100)) for q in (10, 50, 90)}}
    out["main"]["sets_none_moved_pct"] = float(100 * (x == 0).mean()); out["main"]["sets_none_moved_renamed_pct"] = float(100 * (y == 0).mean())
    # 前の枠を動かさず、足した10枚だけを、そのときいちばん低い列へ入れる
    a = by_small(H[:, :OLD]); s = stack(H[:, :OLD], a)[1].copy()
    for i in range(OLD, OLD + ADD): j = s.argmin(1); s[r, j] += H[:, i]
    out["keep_and_append"] = flat("gap", mean_band(gap(s)))
    added = [{"added": d, **compare(H, OLD, d)[0]} for d in (1, 2, 3, 5, 6, 9, 10, 20, 30)]
    rob = [{"setting": f"もとが{n}枚", **compare(G, n)[0]} for n in (10, 60, 90)] + [{"setting": f"{c}列", **compare(H, c=c)[0]} for c in (2, 4)]
    rob += [{"setting": "低い枠が多い", **compare(make_field(bend=2.0))[0]}, {"setting": "さらに差を縮めた置き方（2000通り）", **compare(H[:2000], rule=even_out)[0]}]
    other = {k: compare(H[:2000], rule=PLACE[k])[0]["moved_pct"] for k in ("low", "turn")}
    remake = [{"seed": s, **compare(make_field(s))[0]} for s in REMAKE]
    bad = 0
    for i in range(60):
        p, q = naive_columns(H[i, :30].tolist(), "small", 3)[0], naive_columns(H[i, :40].tolist(), "small", 3)[0]
        bad += sum(p[j] != q[j] for j in range(30)) != x[i]; bad += min(sum(t[p[j]] != q[j] for j in range(30)) for t in itertools.permutations(range(3))) != y[i]
    out.update(by_added=added, robust=rob, other_rules_moved_pct=other, remake=remake, naive_mismatch=int(bad))
    with open(RES / "a3191_main.json", "w", encoding="utf-8") as h: json.dump(out, h, ensure_ascii=False, indent=1)
    for n, t in (("by_added", added), ("robust", rob), ("remake", remake)): write_csv(RES / (n + ".csv"), t)
    write_csv(DATA / "sets_moved.csv", [{"set": i + 1, "moved_frames": int(x[i]), "moved_frames_renamed": int(y[i])} for i in range(SETS)])
    m = out["main"]

    # ---- 図1：動いた割合と、関係のない置き方 ----
    fig, ax = plt.subplots(figsize=(8.4, 4.5)); t = np.arange(2); A = [m["moved_pct"], m["renamed_pct"]]; B = [m["other_pct"], m["other_renamed_pct"]]
    e = lambda ks: np.array([[m[k] - m[k + "_lo"] for k in ks], [m[k + "_hi"] - m[k] for k in ks]]); ek = {"ecolor": INK, "error_kw": {"elinewidth": 1}}
    ax.bar(t[0] - .2, A[0], width=.38, color=GREEN, yerr=e(["moved_pct"]), label="10枚を足して組み直す", **ek); ax.bar(t[1] - .2, A[1], width=.38, color="white", edgecolor=GREEN, lw=1.8, yerr=e(["renamed_pct"]), label="同じ（列の名前を付けかえる）", **ek)
    ax.bar(t + .2, B, width=.38, color=GRAY, yerr=e(["other_pct", "other_renamed_pct"]), label="関係のない置き方を当てる", **ek)
    for i in t: ax.text(i - .2, A[i] + 1.2, show(A[i]), ha="center"); ax.text(i + .2, B[i] + 1.2, show(B[i]), ha="center")
    ax.set_xticks(t); ax.set_xticklabels(["左から何番目かで比べる\n（付けかえない）", "列の名前をいちばん合うように\n付けかえて比べる"]); ax.set_ylim(0, 88); ax.set_ylabel("別の列になった枠（%）"); ax.legend(frameon=False, ncol=2, loc="upper center", fontsize=9.5)
    ax.set_title("組み直したあとの置き方は、関係のない置き方と大きくは変わらない", fontsize=12.5)
    save(fig, "a3191_moved.png", SRC + "30枚に10枚を足す、3列、並び20,000通り。関係のない置き方＝1つ隣の並びの30枚の置き方。細い線は値の幅（±1.96×標準誤差）", y=-0.03)

    # ---- 図2：足す枚数 ----
    fig, ax = plt.subplots(figsize=(8.6, 4.5)); t = [d["added"] for d in added]
    for k, n, f in (("moved_pct", "付けかえない", GREEN), ("renamed_pct", "列の名前を付けかえる", "white")):
        ax.errorbar(t, [d[k] for d in added], yerr=err(added, k), color=GREEN, marker="^", mfc=f, mec=GREEN, ms=7, lw=1.8, ls="-" if f == GREEN else "--", ecolor=INK, elinewidth=1, label=n)
        for d in added:
            low = d["added"] <= 3 and f == GREEN; end = d["added"] == 1 and f != GREEN      # 左の混み合う所は、数字を印の横に置く
            if d["added"] in (1, 3, 10, 20, 30): ax.text(d["added"] + (-.4 if low else .4 if end else 0), d[k] + (-1.2 if low else -3.4 if end else -5.2), show(d[k]), ha="right" if low else "left" if end else "center", fontsize=9)
    ax.axhline(200 / 3, color=GRAY, ls="-", lw=1.4, label="関係のない置き方（3分の2）"); ax.axhline(m["other_renamed_pct"], color=GRAY, ls="--", lw=1.4, label="関係のない置き方（付けかえる）")
    ax.set_xlim(-1, 31); ax.set_ylim(0, 80); ax.set_xlabel("30枚の後に足す枚数（枚）"); ax.set_ylabel("別の列へ動いた枠（%）"); ax.legend(frameon=False, loc="lower right", fontsize=9.5, ncol=2); ax.set_title("1枚足すだけで3分の1が動き、足すほど関係のない置き方に近づく", fontsize=12.5)
    save(fig, "a3191_by_added.png", SRC + "前からある30枚だけを数えた。3列、並び20,000通り。細い線は値の幅（±1.96×標準誤差。印に隠れる所が多い）")

    # ---- 図3：1通り目の見本 ----
    fig, axes = plt.subplots(1, 2, figsize=(8.8, 7.6), sharey=True); a, b = by_small(H[:1, :30]), by_small(H[:1, :40])
    for ax, n, col in ((axes[0], 30, a), (axes[1], 40, b)):
        top, s = stack(H[:1, :n], col)
        for i in range(n):
            new, mv = i >= 30, n == 40 and i < 30 and a[0, i] != b[0, i]; q = col[0, i], H[0, i]
            ax.bar(*q, bottom=top[0, i], width=.94, color="white" if new else GREEN, alpha=.75 if mv else .22, lw=0); ax.bar(*q, bottom=top[0, i], width=.9 if new else .94, color="none", edgecolor=INK, lw=2.4 if new else .8)
            ax.text(col[0, i], top[0, i] + H[0, i] / 2, str(i + 1), ha="center", va="center", fontsize=9.5)
        ax.set_xticks(range(3)); ax.set_xticklabels(["左の列", "真ん中の列", "右の列"]); ax.spines["bottom"].set_visible(False); ax.tick_params(axis="x", length=0)
        ax.set_title("30枚を並べたところ" if n == 30 else f"10枚を足して組み直したところ\n前からある30枚のうち{int(x[0])}枚が別の列へ", fontsize=11.5)
    axes[0].set_ylim(stack(H[:1, :40], b)[1].max() + 40, 0); axes[0].set_ylabel("上からの位置（高さ）")
    P = plt.Rectangle; fig.legend([P((0, 0), 1, 1, fc=GREEN, alpha=.75, ec=INK), P((0, 0), 1, 1, fc=GREEN, alpha=.22, ec=INK), P((0, 0), 1, 1, fc="white", ec=INK, lw=2.4)], ["別の列へ動いた枠", "同じ列の枠（左は30枚のとき）", "足した10枚"], frameon=False, ncol=3, loc="lower center", bbox_to_anchor=(.5, .01), fontsize=9.5)
    fig.subplots_adjust(bottom=.1); save(fig, "a3191_sample.png", SRC + "1通り目の並び。数字は並びの番号", y=0)


if __name__ == "__main__":
    main()
