"""3190 並びの順で後の枠が、すぐ前の枠より上の高さに来る割合は、順番に入れる決まりと、列の差を小さくする決まりとで、それぞれ何%なのか（段違いに並べる画面）

続く2枚の組のうち、後の枠の上の端が前の枠の上の端より上にある組を数える。同じ高さは数えない。
枠の枚数・画面の中の場所・戻る高さ・列の数・高さの置き方を変えた場合も数える。場面の種は使わない。
"""
import json
import numpy as np
import matplotlib.pyplot as plt
from common import (make_field, stack, gap, mean_band, gap_band, q_inv, round_half_up, field_check, rounded, save, FIELD_EXPECTED,
                    PLACE, COLS, SETS, FRAMES_MAX, DATA, RES, ORANGE, GREEN, INK)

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


def tops(H, k, c=COLS):
    return stack(H, PLACE[k](H, c), c)[0]


def above(top, far=0):
    """後の枠が、すぐ前の枠より far を超えて上にある組か［並び×組］"""
    return top[:, 1:] < top[:, :-1] - far


def compare(H, c=COLS, far=0):
    """順番・差を小さく の、上へ戻る組の割合（%）と、その差（差を小さく−順番、ポイント）"""
    a, b = (above(tops(H, k, c), far).sum(1) for k in ("turn", "small")); n = np.full(len(H), H.shape[1] - 1)
    return {**flat("turn_pct", mean_band(a / n), 100), **flat("small_pct", mean_band(b / n), 100), **flat("small_minus_turn", gap_band(b, n, a, n), 100)}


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


def main():
    out = {"field_check": check_field()}; H = make_field(); G = make_field(frames=FRAMES_MAX); T = {k: tops(H, k) for k in PLACE}
    D = {k: above(T[k]) for k in PLACE}; out["main"] = compare(H)
    out["main"]["low_pct"] = float(100 * D["low"].mean())                        # 作りどおり0
    for k in ("turn", "small"):
        v = 100 * D[k].mean(1); up = (T[k][:, :-1] - T[k][:, 1:])[D[k]]
        out["main"][k + "_per_set"] = {f"q{q}": float(q_inv(v, q / 100)) for q in (10, 50, 90)}
        out["main"][k + "_back_height"] = {"mean": float(up.mean()), **{f"q{q}": int(q_inv(up, q / 100)) for q in (10, 50, 90)}}
    out["main"]["turn_larger_sets_pct"] = float(100 * (D["turn"].sum(1) > D["small"].sum(1)).mean())
    count = [{"frames": n, **compare(G[:, :n])} for n in (6, 10, 15, 20, 25, 30, 60, 100, 200)]
    cross = [{"frames": n, **compare(G[:, :n])} for n in range(4, 41)]
    place = [{"first_pair": i + 1, "last_pair": min(i + 10, 99), **flat("turn_pct", mean_band(D["turn"][:, i:i + 10].mean(1)), 100), **flat("small_pct", mean_band(D["small"][:, i:i + 10].mean(1)), 100)} for i in range(0, 99, 10)]
    far = [{"over": f, **compare(H, far=f)} for f in (0, 50, 100, 200, 300, 400, 600)]
    rob = [{"setting": f"{c}列", **compare(H, c)} for c in (2, 3, 4, 5, 6)] + [{"setting": "低い枠が多い", **compare(make_field(bend=2.0))}]
    rob10 = [{"setting": f"{c}列・10枚", **compare(H[:, :10], c)} for c in (2, 4, 6)] + [{"setting": "低い枠が多い・10枚", **compare(make_field(bend=2.0)[:, :10])}]
    remake = []
    for s in REMAKE:
        X = make_field(s); remake.append({"seed": s, **compare(X), **{k + "_10": v for k, v in compare(X[:, :10]).items()}})
    X = H[:2000]; col = even_out(X); t, s = stack(X, col)
    out["even_out"] = {"sets": 2000, **flat("pct", mean_band(above(t).mean(1)), 100), "gap_before": float(gap(stack(X, PLACE["small"](X))[1]).mean()), "gap_after": float(gap(s).mean()), "small_pct_same_sets": float(100 * D["small"][:2000].mean())}
    bad = 0
    for i in range(60):
        for k in PLACE:
            t = naive_columns(H[i].tolist(), k, 3)[1]; bad += sum(t[j + 1] < t[j] for j in range(99)) != int(D[k][i].sum())
    out.update(by_count=count, cross=cross, by_place=place, by_height=far, robust=rob + rob10, remake=remake, naive_mismatch=bad)
    with open(RES / "a3190_main.json", "w", encoding="utf-8") as h: json.dump(out, h, ensure_ascii=False, indent=1)
    for n, r in (("by_count", count), ("by_count_4_to_40", cross), ("by_place", place), ("by_height", far), ("robust", rob + rob10), ("remake", remake)): write_csv(RES / (n + ".csv"), r)
    write_csv(DATA / "sets_back_pairs.csv", [{"set": i + 1, "turn_pairs": int(D["turn"][i].sum()), "small_pairs": int(D["small"][i].sum())} for i in range(SETS)])

    # ---- 図1・2：枚数／画面の中の場所 ----
    def lines(rows, t, name, xl, title, note, lab, xt=None):
        fig, ax = plt.subplots(figsize=(8.6, 4.5))
        for k, c, m, n in (("turn", ORANGE, "o", "順番に入れる"), ("small", GREEN, "^", "差を小さくする")):
            ax.errorbar(t, [r[k + "_pct"] for r in rows], yerr=err(rows, k + "_pct"), color=c, marker=m, ms=6, lw=2, ecolor=INK, elinewidth=1, label=n)
            o = "small" if k == "turn" else "turn"
            for i in lab:
                v = rows[i][k + "_pct"]; near = not xt and t[i] == 10         # 10枚の所は線が混み合うので、数字を外へ寄せる
                ax.text(t[i] + (3 if near and k == "turn" else -2 if near else 0), v + ((3.4 if k == "small" else -.9) if near else 1.3 if v > rows[i][o + "_pct"] else -2.9), show(v), ha="left" if near and k == "turn" else "center", fontsize=9)
        ax.set_ylim(0, 55); ax.set_ylabel("すぐ前の枠より上に来る組（%）"); ax.set_xlabel(xl); ax.legend(frameon=False, loc="lower right"); ax.set_title(title, fontsize=12.5)
        if xt: ax.set_xticks(t); ax.set_xticklabels(xt, fontsize=9)
        save(fig, name, SRC + note)
    sub = [r for r in cross if r["frames"] >= 6 and r["frames"] % 3 == 0 and r["frames"] <= 30] + [r for r in count if r["frames"] in (10, 60, 100, 200)]
    sub = sorted({r["frames"]: r for r in sub}.values(), key=lambda r: r["frames"]); fr = [r["frames"] for r in sub]
    lines(sub, fr, "a3190_by_count.png", "枠の枚数（枚）", "3列では、10枚なら順番の方が少なく、100枚なら順番の方が多い", "3列、並び20,000通り。細い線は値の幅（±1.96×標準誤差。印に隠れる所もある）。いちばん低い列へ入れる決まりはいつも0%", [fr.index(n) for n in (10, 30, 60, 100, 200)])
    lines(place, list(range(10)), "a3190_by_place.png", "続く2枚の組（前から何組目か）", "順番に入れると、上へ戻る組は頭の10組で少なく、その先で多い", "100枚・3列、並び20,000通り。細い線は値の幅（±1.96×標準誤差。印に隠れる所もある）", range(10), [f"{r['first_pair']}〜{r['last_pair']}" for r in place])

    # ---- 図3：どれだけ上へ戻ったら数えるか ----
    fig, ax = plt.subplots(figsize=(8.6, 4.4)); rows = [r for r in far if r["over"] in (0, 100, 200, 400, 600)]; t = np.arange(len(rows))
    for k, c, d, n in (("turn", ORANGE, -.2, "順番に入れる"), ("small", GREEN, .2, "差を小さくする")):
        ax.bar(t + d, [r[k + "_pct"] for r in rows], width=.38, color=c, yerr=err(rows, k + "_pct"), ecolor=INK, error_kw={"elinewidth": 1}, label=n)
        for i, r in enumerate(rows): ax.text(i + d, r[k + "_pct_hi"] + .7, show(r[k + "_pct"]), ha="center", fontsize=9)
    ax.set_xticks(t); ax.set_xticklabels(["少しでも上"] + [f"{r['over']}を超えて上" for r in rows[1:]]); ax.set_ylim(0, 49); ax.set_ylabel("続く2枚の組のうち（%）"); ax.legend(frameon=False)
    ax.set_title("大きく戻る組だけを数えると、差を小さくする方が多い", fontsize=12.5); save(fig, "a3190_by_height.png", SRC + "100枚・3列、並び20,000通り。横軸は、前の枠の上の端から後の枠の上の端までの高さ。細い線は値の幅（±1.96×標準誤差）", y=-0.03)

    # ---- 図4：1通り目の最初の10枚の見本 ----
    fig, axes = plt.subplots(1, 2, figsize=(8.6, 5.6), sharey=True); x = H[:1, :10]
    for ax, k, c, n in ((axes[0], "turn", ORANGE, "順番に入れる"), (axes[1], "small", GREEN, "差を小さくする")):
        col = PLACE[k](x); top, s = stack(x, col); back = [False] + above(top)[0].tolist()
        for i in range(10):
            ax.bar(col[0, i], x[0, i], bottom=top[0, i], width=.94, color=c, alpha=.35, lw=0); ax.bar(col[0, i], x[0, i], bottom=top[0, i], width=.94, color="none", edgecolor=INK, lw=.9)
            ax.text(col[0, i], top[0, i] + x[0, i] / 2, f"{i + 1}{'  ↑' if back[i] else ''}", ha="center", va="center", fontsize=13, fontweight="bold" if back[i] else "normal")
        ax.set_title(f"{n}\n9組のうち{sum(back)}組で上へ戻る", fontsize=11.5); ax.set_xticks(range(3)); ax.set_xticklabels(["左の列", "真ん中の列", "右の列"]); ax.spines["bottom"].set_visible(False); ax.tick_params(axis="x", length=0)
    axes[0].set_ylim(1300, 0); axes[0].set_ylabel("上からの位置（高さ）")
    save(fig, "a3190_sample.png", SRC + "1通り目の並びの最初の10枚だけを置いたもの。数字は並びの番号、↑はすぐ前の番号の枠より上に来た枠")


if __name__ == "__main__":
    main()
