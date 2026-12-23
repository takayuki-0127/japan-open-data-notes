"""3116 余りの2乗の合計のかわりに3乗の合計をいちばん小さくすると、区切りの変わる段落は何%で、ひどい行の割合は動くか（行の折り返し）

同じ段落を2乗と3乗で分け直して比べる。変わった段落のうち、2乗の合計が同点の分け方へ移っただけの分も分けて数える。
"""
import json
import numpy as np
import matplotlib.pyplot as plt
from common import (make_field, wrap_whole, lines_of, body, loose, mean_band, ratio_band, gap_band, round_half_up, field_check, rounded, save,
                    FIELD_EXPECTED, SHORT, WIDTH, DATA, RES, BLUE, PURPLE, INK)

NO = 3116
REMAKE = (310501, 310502, 310503, 310504, 310505)      # 場を作り直すときの種
SRC = f"出典：作成者が置いた架空のデータ（記事{NO}）。"
plt.rcParams["hatch.linewidth"] = .8


def show(v, nd=2):
    """図の数字（四捨五入）"""
    return f"{round_half_up(round(v, 9), nd):.{nd}f}"


def signed(v, nd=2):
    return ("＋" if v > 0 else "−" if v < 0 else "") + show(abs(v), nd)


def pct(v):
    """段落ごとの当たり外れの［%, 幅の下, 幅の上］"""
    return [100 * z for z in mean_band(v)]


def pc(t):
    return [100 * z for z in t]


def total(T, p):
    """最後の行を除く余りの p 乗の合計（段落ごと）"""
    return (np.maximum(T["room"], 0).astype(float) ** p * body(T)).sum(1)


def worst(T):
    return np.where(body(T), T["room"], -1).max(1)


def wrap_points(L, w, points):
    """段落全体で決める（同点なら前の行に語を多く）。余り s 字の行の点を整数の表 points[s] で与える。
    1.5乗は小数になり、足す順のわずかな丸めで同点が同点でなくなるので、整数の点にして数える"""
    N, n = L.shape; c = np.concatenate([np.zeros((N, 1), np.int64), np.cumsum(L + 1, 1)], 1); big = 1 << 60; r = np.arange(N)
    best = np.full((N, n + 1), big); best[:, n] = 0; to = np.zeros((N, n), np.int64)
    for i in range(n - 1, -1, -1):
        for j in range(i + 1, min(n, i + (w + 1) // 2) + 1):
            s = w - (c[:, j] - c[:, i] - 1); v = (0 if j == n else points[np.maximum(s, 0)]) + best[:, j]; t = (s >= 0) & (v <= best[:, i])
            best[:, i] = np.where(t, v, best[:, i]); to[:, i] = np.where(t, j, to[:, i])
    st = np.zeros((N, n + 1), bool); at = np.zeros(N, np.int64)
    while (at < n).any():
        st[r, at] = True; at = np.where(at < n, to[r, np.minimum(at, n - 1)], n)
    return st[:, :n]


def points(p, w=WIDTH):
    """余り0〜w 字の p 乗を10億倍して整数に丸めた点"""
    return np.round(np.arange(w + 1.) ** p * 1e9).astype(np.int64)


def compare(L, w=WIDTH, p=3, tie="front", tie_new=None, base=None):
    """2乗で決めた分け方（base に渡せば使い回す）と、p 乗で決めた分け方（tie_new なら同点の決め方も替える）を比べる"""
    x = wrap_whole(L, w, tie=tie) if base is None else base; y = wrap_points(L, w, points(p, w)) if p == 1.5 else wrap_whole(L, w, p, tie=tie_new or tie)
    a, b = lines_of(L, x, w), lines_of(L, y, w); u = (x != y).any(1)
    near = lambda s, t: np.abs(s - t) <= 1e-9 * np.maximum(s, 1); s2, t2, sp, tp = total(a, 2), total(b, 2), total(a, p), total(b, p); same = u & near(s2, t2)
    A, B = loose(a, w), loose(b, w); d = B[0] - A[0]
    r = {"changed": pct(u), "loose_square": pc(ratio_band(*A)), "loose_new": pc(ratio_band(*B)), "gap": pc(gap_band(*B, *A)), "gap_third": pc(gap_band(*loose(b, w, 1 / 3), *loose(a, w, 1 / 3))),
         "worst_gap": list(mean_band(worst(b) - worst(a))), "fewer": pct(d < 0), "more": pct(d > 0), "same_square_total": pct(same), "same_square_total_of_changed_pct": pc(ratio_band(same, u)),
         "same_new_total": pct(u & near(sp, tp)), "really_split": pct(u & (t2 > s2) & ~near(s2, t2) & (tp < sp) & ~near(sp, tp)), "line_count_changed": int((a["m"] != b["m"]).sum())}
    return r, u, a, b


def write_csv(path, rows):
    ks = list(rows[0])
    with open(path, "w", encoding="utf-8") as h:
        h.write(",".join(ks) + "\n")
        for r in rows:
            h.write(",".join(f"{r[k]:.6f}" if isinstance(r[k], float) else str(r[k]) for k in ks) + "\n")


def main():
    raw = field_check(); got = rounded(raw)
    out = {"field_check": {"expected": FIELD_EXPECTED, "got": got, "got_raw": raw, "all_equal": got == FIELD_EXPECTED}}
    L, _ = make_field(); X = wrap_whole(L); M, u, a, b = compare(L, base=X); out["main"] = M
    A, B = loose(a), loose(b); out["changed_only"] = {"loose_square": pc(ratio_band(A[0][u], A[1][u])), "loose_new": pc(ratio_band(B[0][u], B[1][u])), "gap": pc(gap_band(B[0][u], B[1][u], A[0][u], A[1][u]))}
    out["tie_only"] = compare(L, p=2, tie_new="back", base=X)[0]        # 2乗のまま、同点の決め方だけを逆にする
    P = {p: compare(L, p=p, base=X)[0] for p in (1.5, 4, 10)}; P[3] = M; out["powers"] = {str(p): P[p] for p in (1.5, 3, 4, 10)}
    z = wrap_whole(L, WIDTH, 1.5)                               # 小数のまま足したときの1.5乗（同点が丸めで崩れる）
    out["power_1.5_decimals"] = {"changed": pct((z != X).any(1)), "loose_new": pc(ratio_band(*loose(lines_of(L, z)))), "points_square_differ": int((wrap_points(L, WIDTH, points(2)) != X).any(1).sum())}
    W = {w: compare(L, w)[0] for w in (20, 40)}; W[WIDTH] = M; out["widths"] = {str(w): W[w] for w in (20, 30, 40)}
    S = compare(make_field(share=SHORT)[0])[0]; out["short_words"] = S
    N = {n: compare(make_field(words=n)[0])[0] for n in (40, 160)}; out["words"] = {str(n): v for n, v in N.items()}
    out["tie_back"] = compare(L, tie="back")[0]; out["remake"] = []
    for s in REMAKE:
        K = make_field(s)[0]; Y = wrap_whole(K); e, f, t = compare(K, base=Y)[0], compare(K, 20)[0], compare(K, p=10, base=Y)[0]
        out["remake"].append({"seed": s, "changed": e["changed"][0], "gap": e["gap"][0], "same_of_changed": e["same_square_total_of_changed_pct"][0], "really_split": e["really_split"][0], "gap_width20": f["gap"][0], "gap_power10": t["gap"][0]})
    out["remake_range"] = {k: [min(r[k] for r in out["remake"]), max(r[k] for r in out["remake"])] for k in out["remake"][0] if k != "seed"}
    top = int(max(a["room"][body(a)].max(), b["room"][body(b)].max())); n2, n3 = (np.bincount(T["room"][body(T)], minlength=top + 1) for T in (a, b))
    rooms = [{"room": i, "square_lines": int(n2[i]), "cube_lines": int(n3[i]), "gap_per_10000_lines": float(1e4 * (n3[i] / n3.sum() - n2[i] / n2.sum()))} for i in range(top + 1)]; out["rooms"] = rooms
    (RES / f"a{NO}_main.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    flat = lambda n, m: {n: m[0], n + "_lo": m[1], n + "_hi": m[2]}
    rows = [("main", M), ("power_1.5", P[1.5]), ("power_4", P[4]), ("power_10", P[10]), ("width_20", W[20]), ("width_40", W[40]), ("short_words", S), ("words_40", N[40]), ("words_160", N[160]), ("tie_back", out["tie_back"]), ("square_tie_only", out["tie_only"])]
    write_csv(RES / "cases.csv", [{"case": k, **flat("changed_pct", v["changed"]), **flat("gap_points", v["gap"]), **flat("gap_third_points", v["gap_third"]), **flat("worst_gap_chars", v["worst_gap"]), **flat("same_square_total_of_changed_pct", v["same_square_total_of_changed_pct"]), **flat("really_split_pct", v["really_split"])} for k, v in rows])
    write_csv(DATA / "room_counts.csv", rooms)

    # ---- 図1：区切りの変わる段落 ----
    fig, ax = plt.subplots(figsize=(8.8, 4.6)); t = out["tie_only"]["changed"]; s, c = M["same_square_total"][0], M["changed"]
    ax.barh(1, c[0] - s, height=.5, color=PURPLE, label="3乗に替えた：2乗の合計も変わる"); ax.barh(1, s, left=c[0] - s, height=.5, color="white", edgecolor=PURPLE, hatch="///", lw=1.2, label="3乗に替えた：2乗の合計が同点の別の分け方へ移っただけ")
    ax.barh(0, t[0], height=.5, color="white", edgecolor=BLUE, lw=1.6, label="2乗のまま、同点の決め方だけを逆にした")
    for y, v in ((1, c), (0, t)): ax.plot(v[1:], [y, y], color=INK, lw=1.4); ax.text(v[2] + .8, y, show(v[0]) + "%", va="center", fontsize=11)
    ax.text(c[2] + 7, 1, f"（うち同点の分 {show(M['same_square_total_of_changed_pct'][0], 1)}%）", va="center", fontsize=10)
    ax.set_yticks((1, 0)); ax.set_yticklabels(("2乗を3乗に\n替える", "同点の決め方\nだけ替える")); ax.set_xlim(0, 60); ax.set_ylim(-.5, 2.35); ax.set_xlabel("行の区切りが変わる段落の割合（%）"); ax.legend(frameon=False, loc="upper right", fontsize=9.5)
    ax.set_title("3乗に替えるより、同点の決め方を替える方が多くの段落で区切りが変わる")
    save(fig, f"a{NO}_changed.png", SRC + "幅30字、1本80語。細い横線は95%の幅", y=-.03)

    # ---- 図2：ひどい行の動き ----
    fig, axs = plt.subplots(1, 2, figsize=(11, 4.9), sharey=True, gridspec_kw={"width_ratios": (4, 6)})
    left = [(str(p) + "乗", P[p]) for p in (1.5, 3, 4, 10)]; right = [("幅20字", W[20]), ("幅30字\n（主な場）", M), ("幅40字", W[40]), ("短い語\nが多い", S), ("1本\n40語", N[40]), ("1本\n160語", N[160])]
    for ax, g, xl in zip(axs, (left, right), ("何乗で決めるか（幅30字）", "置き方（3乗で決める）")):
        for i, (nm, v) in enumerate(g):
            z = v["gap"]; ax.bar(i, z[0], width=.58, color=PURPLE, label="2乗で決めたときとの差" if i == 0 else None); ax.plot([i, i], z[1:], color=INK, lw=1.4)
            ax.text(i, z[2] + .012 if z[0] > 0 else z[1] - .012, signed(z[0], 3), ha="center", va="bottom" if z[0] > 0 else "top", fontsize=9.5)
        ax.axhline(0, color=INK, ls=":", lw=1.2); ax.set_xticks(range(len(g))); ax.set_xticklabels([n for n, _ in g], fontsize=9.5); ax.set_xlabel(xl); ax.set_ylim(-.22, .58)
    axs[0].set_ylabel("ひどい行の割合の差（ポイント）"); axs[1].legend(frameon=False, loc="upper right", fontsize=10)
    fig.suptitle("幅30字の3乗ではわずかに減るが、幅20字や10乗では逆に増える", fontsize=13, y=.98); fig.subplots_adjust(wspace=.06)
    save(fig, f"a{NO}_loose_gap.png", SRC + "ひどい行は、余りが幅の4分の1を超える行。細い縦線は95%の幅", y=-.05)

    # ---- 図3：余りの字数ごとの増え減り ----
    fig, ax = plt.subplots(figsize=(8.8, 4.8)); g = [r["gap_per_10000_lines"] for r in rooms]
    ax.bar(range(top + 1), g, width=.66, color=PURPLE, label="3乗で決めたとき−2乗で決めたとき")
    for i, v in enumerate(g): ax.text(i, v + (.6 if v >= 0 else -.6), signed(v, 1), ha="center", va="bottom" if v >= 0 else "top", fontsize=9)
    ax.axhline(0, color=INK, lw=.8); lim = max(map(abs, g)) * 1.3; ax.set_ylim(-lim, lim); ax.set_xticks(range(top + 1)); ax.set_xlabel("行の余り（字）"); ax.set_ylabel("1万行あたりの行の数の差")
    ax.axvline(7.5, color=INK, ls=":", lw=1.4); ax.text(7.6, lim * .93, "ここから右がひどい行", fontsize=9.5, va="top"); ax.legend(frameon=False, loc="lower left", fontsize=10)
    ax.set_title("3乗にすると、余りの大きい行が減り、中くらいの行が増える")
    save(fig, f"a{NO}_by_room.png", SRC + "幅30字、1本80語。最後の行は除く", y=-.03)
    print("all_equal", out["field_check"]["all_equal"])


if __name__ == "__main__":
    main()
