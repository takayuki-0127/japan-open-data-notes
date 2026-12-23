"""3113 右端をそろえた段落で、語の間の空きが上下の行で5行以上続けて重なる段落は何%か（行の折り返し）

行の余りを語の間に同じだけ分けて右端をそろえ、上の行の空きと横に1字以上重なる空きが何行続くかを数える。
"""
import json
import numpy as np
import matplotlib.pyplot as plt
from common import (make_field, wrap_front, wrap_whole, lines_of, body, mean_band, ratio_band, round_half_up, field_check, rounded, save,
                    FIELD_EXPECTED, FIELD_SEED, SHORT, WIDTH, DATA, RES, BLUE, ORANGE, GRAY, INK)

NO = 3113
ROWS = 5                                    # 何行以上続いたら数えるか
NEED = 1.0                                  # 上下の空きが横に何字以上重なれば「続く」とするか
REMAKE = (310501, 310502, 310503, 310504, 310505)      # 場を作り直すときの種
STEP = 4000                                 # 一度に数える段落の本数（メモリを抑えるため。答えは変わらない）
SRC = f"出典：作成者が置いた架空のデータ（記事{NO}）。"
WAYS = (("front", "前から詰める", ORANGE, wrap_front), ("whole", "段落全体で決める", BLUE, wrap_whole))


def show(v, nd=2):
    """図の数字（四捨五入）"""
    return f"{round_half_up(round(v, 9), nd):.{nd}f}"


def pct(v):
    """段落ごとの当たり外れの［%, 幅の下, 幅の上］"""
    return [100 * z for z in mean_band(v)]


def spaces(L, st, w, justify=True):
    """語の後ろの空きの、左端と右端の位置［段落×行×空き］（ない所は重ならない値）。最後の行は除く"""
    N, n = L.shape; g = np.cumsum(st, 1) - 1; T = lines_of(L, st, w); top = T["k"].shape[1]; b = body(T)
    k = np.take_along_axis(T["k"], g, 1); room = np.take_along_axis(T["room"], g, 1)
    gap = 1 + np.where(k > 1, room / np.maximum(k - 1, 1), 0) if justify else np.ones(L.shape)
    first = np.maximum.accumulate(np.where(st, np.arange(n), 0), 1); j = np.arange(n) - first
    c = np.concatenate([np.zeros((N, 1), int), np.cumsum(L, 1)], 1)
    end = c[:, 1:] - np.take_along_axis(c, first, 1) + j * gap                  # 語の後ろの位置
    A = np.full((N, top, int(T["k"].max())), 1e6); B = -A
    r, q = np.nonzero((j < k - 1) & np.take_along_axis(b, g, 1))
    A[r, g[r, q], j[r, q]] = end[r, q]; B[r, g[r, q], j[r, q]] = end[r, q] + gap[r, q]
    return A, B


def runs(A, B, need=NEED):
    """空きごとに、そこまで何行続いているか［段落×行×空き］"""
    out = np.zeros(A.shape, int); out[:, 0] = B[:, 0] > 0
    for i in range(1, A.shape[1]):
        over = np.minimum(B[:, i, :, None], B[:, i - 1, None, :]) - np.maximum(A[:, i, :, None], A[:, i - 1, None, :])
        out[:, i] = np.where(B[:, i] > 0, np.where(over >= need - 1e-9, out[:, i - 1][:, None, :], 0).max(2) + 1, 0)
    return out


def longest(L, fn, w=WIDTH, need=NEED, justify=True, **kw):
    """段落ごとの、続く行の数の最大"""
    return np.concatenate([runs(*spaces(M, fn(M, w, **kw), w, justify), need).max((1, 2)) for M in (L[i:i + STEP] for i in range(0, len(L), STEP))])


def by_hand(L, fn, paras=60, w=WIDTH, need=NEED):
    """1本ずつ素朴に数え直した、続く行の数の最大（照らし合わせ用）"""
    out = []
    for l, s in zip(L[:paras], fn(L[:paras], w)):
        rows = []
        for q in np.split(l, np.nonzero(s)[0][1:])[:-1]:
            g = 1 + (w - q.sum() - len(q) + 1) / (len(q) - 1) if len(q) > 1 else 0; at = 0; row = []
            for z in q[:-1]:
                at += z; row.append((at, at + g)); at += g
            rows.append(row)
        def go(r, a, b):
            return 1 + max([go(r + 1, c, d) for c, d in (rows[r + 1] if r + 1 < len(rows) else []) if min(b, d) - max(a, c) >= need - 1e-9] + [0])
        out.append(max(go(r, a, b) for r in range(len(rows)) for a, b in rows[r]))
    return np.array(out)


def pair(L, rows=ROWS, **kw):
    """2つの決め方の、rows 行以上続く段落の割合と、同じ段落どうしの差"""
    x, y = (longest(L, w[3], **kw) for w in WAYS)
    return x, y, two(x, y, rows)


def two(x, y, rows=ROWS):
    a, b = x >= rows, y >= rows
    return {"front": pct(a), "whole": pct(b), "gap": pct(b * 1. - a), "only_front": pct(a & ~b), "only_whole": pct(b & ~a)}


def one_word(L, w):
    """最後の行を除く行のうち、1語だけで空きのない行の割合（%）"""
    r = {}
    for nm, _, _, fn in WAYS:
        T = lines_of(L, fn(L, w), w); o = body(T); r[nm] = [100 * z for z in ratio_band((o & (T["k"] == 1)).sum(1), o.sum(1))]
    return r


def write_csv(path, rows):
    ks = list(rows[0])
    with open(path, "w", encoding="utf-8") as h:
        h.write(",".join(ks) + "\n")
        for r in rows:
            h.write(",".join(f"{r[k]:.6f}" if isinstance(r[k], float) else str(r[k]) for k in ks) + "\n")


def draw(ax, l, s, w, col):
    """1本の段落を右端をそろえて描き、いちばん長く続く空きの並びを塗る"""
    A, B = (z[0] for z in spaces(l[None], s[None], w)); R = runs(A[None], B[None])[0]; path = {}
    r, q = np.unravel_index(R.argmax(), R.shape)
    while True:
        path[r] = q
        if R[r, q] == 1: break
        over = np.minimum(B[r, q], B[r - 1]) - np.maximum(A[r, q], A[r - 1])
        q = int(np.nonzero((over >= NEED - 1e-9) & (R[r - 1] == R[r, q] - 1))[0][0]); r -= 1
    ls = np.split(l, np.nonzero(s)[0][1:])
    for i, z in enumerate(ls):
        g = 1 + ((w - z.sum() - len(z) + 1) / (len(z) - 1) if len(z) > 1 and i < len(ls) - 1 else 0); at = 0
        for t in z:
            ax.add_patch(plt.Rectangle((at, i + .14), t, .72, color=GRAY, lw=0)); at += t + g
        if i in path:
            ax.add_patch(plt.Rectangle((A[i, path[i]], i), B[i, path[i]] - A[i, path[i]], 1, color=col, lw=0))
    ax.plot((w, w), (0, len(ls)), color=INK, lw=1); ax.set_xlim(0, w + .3); ax.set_ylim(len(ls), 0); ax.set_yticks(np.array((1, 5, 10, 15, 20)) - .5); ax.set_yticklabels((1, 5, 10, 15, 20))
    ax.set_xlabel("行の頭からの字数"); return int(R.max())


def main():
    raw = field_check(); got = rounded(raw)
    out = {"field_check": {"expected": FIELD_EXPECTED, "got": got, "got_raw": raw, "all_equal": got == FIELD_EXPECTED}}
    L, _ = make_field(); x, y, M = pair(L)
    out["main"] = M; out["by_rows"] = {str(c): two(x, y, c) for c in (3, 4, 5, 6, 7, 8, 10)}
    out["longest_mean"] = {"front": list(mean_band(x)), "whole": list(mean_band(y)), "gap": list(mean_band(y - x))}
    out["longest_same_pct"] = pct(x == y); out["longest_less_pct"] = pct(y < x); out["longest_more_pct"] = pct(y > x)
    out["by_hand"] = {"paras": 60, "differ": {w[0]: int((by_hand(L, w[3]) != z[:60]).sum()) for w, z in zip(WAYS, (x, y))}}
    cases = {"main": M}; wide = {}
    for w in (20, 22, 25, 40, 60):
        a, b, wide[w] = pair(L, w=w); cases[f"width_{w}"] = wide[w]
        if w == 20: out["width20_by_rows"] = {str(c): two(a, b, c) for c in (3, 4, 5, 6, 7, 8, 10)}
    out["one_word_lines"] = {str(w): one_word(L, w) for w in (20, 22, 25, 30)}
    cases["gap_stays_1"] = pair(L, justify=False)[2]
    for q in (.5, 1.5, 2.): cases[f"overlap_{q}"] = pair(L, need=q)[2]
    for nm, kw in (("short_words", dict(share=SHORT)), ("words_40", dict(words=40)), ("words_160", dict(words=160))): cases[nm] = pair(make_field(**kw)[0])[2]
    cases["short_words_width_20"] = pair(make_field(share=SHORT)[0], w=20)[2]
    cases["tie_back"] = two(x, longest(L, wrap_whole, tie="back"))
    out["cases"] = cases; out["remake"] = []
    for s in REMAKE:
        A = make_field(s)[0]; e, f = pair(A)[2], pair(A, w=20)[2]
        out["remake"].append({"seed": s, **{k: e[k][0] for k in ("front", "whole", "gap")}, **{"width20_" + k: f[k][0] for k in ("front", "whole", "gap")}})
    out["remake_range"] = {k: [min(r[k] for r in out["remake"]), max(r[k] for r in out["remake"])] for k in out["remake"][0] if k != "seed"}
    pick = int(np.nonzero((x == 7) & (y == 4))[0][0]); out["drawn"] = {"para": pick + 1, "front": 7, "whole": 4}
    (RES / f"a{NO}_main.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    write_csv(RES / "cases.csv", [{"case": k, **{f"{a}{s}": v[a][i] for a in ("front", "whole", "gap") for i, s in enumerate(("_pct" if a != "gap" else "_points", "_lo", "_hi"))}} for k, v in cases.items()])
    write_csv(DATA / "longest_run.csv", [{"rows": i, "front_paras": int((x == i).sum()), "whole_paras": int((y == i).sum())} for i in range(1, int(max(x.max(), y.max())) + 1)])

    # ---- 図1：何行以上で数えるか ----
    fig, ax = plt.subplots(figsize=(8.6, 4.9)); keys = (3, 4, 5, 6, 7, 8)
    for d, (nm, lb, col, _) in zip((-.2, .2), WAYS):
        for i, c in enumerate(keys):
            b = out["by_rows"][str(c)][nm]; ax.bar(i + d, b[0], width=.38, color=col, label=lb if i == 0 else None); ax.plot([i + d] * 2, b[1:], color=INK, lw=1.3)
            ax.text(i + d, b[2] + 1.2, show(b[0], 1), ha="center", fontsize=9.5)
    ax.set_xticks(range(len(keys))); ax.set_xticklabels([f"{c}行以上" for c in keys]); ax.set_ylim(0, 112); ax.set_ylabel("そこまで続く空きのある段落の割合（%）")
    ax.set_xlabel("空きが続く行の数"); ax.legend(frameon=False, loc="upper right"); ax.set_title("幅30字では、全体で決める方が空きの続く段落が少ない")
    save(fig, f"a{NO}_by_rows.png", SRC + "幅30字、1本80語、重なり1字以上。細い縦線は95%の幅", y=-.03)

    # ---- 図2：幅を変える ----
    fig, ax = plt.subplots(figsize=(8.6, 4.9)); ws = (20, 22, 25, 30, 40, 60)
    for d, (nm, lb, col, _) in zip((-.2, .2), WAYS):
        for i, w in enumerate(ws):
            b = (M if w == WIDTH else wide[w])[nm]; ax.bar(i + d, b[0], width=.38, color=col, label=lb if i == 0 else None); ax.plot([i + d] * 2, b[1:], color=INK, lw=1.3)
            ax.text(i + d, b[2] + 1, show(b[0], 1), ha="center", fontsize=9.5)
    ax.set_xticks(range(len(ws))); ax.set_xticklabels([f"{w}字" for w in ws]); ax.set_ylim(0, 108); ax.set_xlabel("行の幅"); ax.set_ylabel(f"{ROWS}行以上続く空きのある段落の割合（%）")
    ax.legend(frameon=False, loc="upper right"); ax.set_title("幅20字・22字では向きが逆になり、全体で決める方が多い")
    save(fig, f"a{NO}_by_width.png", SRC + "1本80語、重なり1字以上。細い縦線は95%の幅", y=-.03)

    # ---- 図3：1本の段落の見本 ----
    fig, axs = plt.subplots(1, 2, figsize=(10.6, 6.2), sharey=False)
    for ax, (nm, lb, col, fn) in zip(axs, WAYS):
        k = draw(ax, L[pick], fn(L[pick:pick + 1])[0], WIDTH, col); assert k == out["drawn"][nm]
        ax.set_title(f"{lb}：いちばん長く続く空きは{k}行", fontsize=11.5)
    axs[0].set_ylabel("行の番号")
    fig.legend([plt.Rectangle((0, 0), 1, 1, color=c) for c in (GRAY, ORANGE, BLUE)], ["語", "続く空き（前から詰める）", "続く空き（段落全体で決める）"], frameon=False, ncol=3, loc="upper center", bbox_to_anchor=(.5, .97), fontsize=10)
    fig.suptitle("同じ80語の段落でも、空きの続き方は決め方で変わる", y=1.0, fontsize=13); fig.subplots_adjust(top=.86, wspace=.12)
    save(fig, f"a{NO}_one_paragraph.png", SRC + f"{pick + 1}本目の段落。前からで7行、全体で4行になる段落のうち、番号がいちばん前のもの。最後の行はそろえず、数にも入れない", y=.03)
    print("all_equal", out["field_check"]["all_equal"])


if __name__ == "__main__":
    main()
