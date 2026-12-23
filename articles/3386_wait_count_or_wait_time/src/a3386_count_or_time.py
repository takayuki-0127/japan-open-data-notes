"""3386 場面の長さが1〜4とばらつくとき、待つ回の少ない順は、待つ時間の少ない順より、待つ時間が何%長いのか？（撮影の順番）

共通の場（場の種3381）の出番の表1,000通り。場面ごとに長さ1・2・3・4を同じ割合で置き、待つ場面の長さの合計を待つ時間とする。
待つ回で決めた順と、待つ時間で決めた順とで、待つ時間を比べる。
"""
import json
import numpy as np
from common import *

NO = 3386
SRC = "出典：作成者が置いた架空のデータ（記事3386。場の乱数の種 3381）"
CHECK = 300                              # 長さの置き方を変える確かめに使う表の数
NAMES = "ABCDEFGH"
REMAKE = range(338101, 338106)           # 出番の表を作り直す種（5通り）


def rng(*s):
    return np.random.default_rng([NO, *s])


def wcsv(path, rows):
    with open(path, "w", encoding="utf-8") as f:
        ks = list(rows[0]); f.write(",".join(ks) + "\n")
        for x in rows:
            f.write(",".join(f"{x[k]:.6f}" if isinstance(x[k], float) else str(x[k]) for k in ks) + "\n")


def lab(v, nd=2):
    """図の数字：四捨五入で小数 nd 桁"""
    return f"{round_half_up(v, nd):.{nd}f}"


def span(rows, key):
    v = [r[key][0] if isinstance(r[key], (list, tuple)) else r[key] for r in rows]; return [min(v), max(v)]


def table_panel(ax, m, order, title, width=None, block=0):
    """1つの出番の表を、撮る順に並べて描く。黒＝出番、水色＝待つ回、白＝最初の出番より前と最後の出番より後。
    block を渡すと、その場面数ごとにすき間を空ける"""
    x = m[order]; w = waiting(x[:, None])[:, 0]; wd = np.ones(len(x)) if width is None else width[order]; left = np.r_[0, np.cumsum(wd)[:-1]]
    if block:
        left = left + .4 * (np.arange(len(x)) // block)
    for i in range(len(x)):
        for p in range(PEOPLE):
            c = INK if x[i] >> p & 1 else LIGHT if w[i] >> p & 1 else "white"
            ax.add_patch(plt.Rectangle((left[i], p), wd[i], 1, fc=c, ec=GRAY, lw=.6))
    ax.set_xlim(-.03, left[-1] + wd[-1] + .03); ax.set_ylim(PEOPLE + .03, -.03); ax.set_yticks(np.arange(PEOPLE) + .5); ax.set_yticklabels(list(NAMES))
    ax.set_xticks(left + wd / 2); ax.set_xticklabels([int(s) + 1 for s in order], fontsize=8.5); ax.tick_params(length=0); ax.set_title(title, fontsize=11.5, loc="left")
    for s in ax.spines.values():
        s.set_visible(False)
    return left, wd


def table_key(fig, y=.0):
    fig.legend(handles=[plt.Rectangle((0, 0), 1, 1, fc=INK, label="出番"), plt.Rectangle((0, 0), 1, 1, fc=LIGHT, ec=GRAY, label="待つ回"), plt.Rectangle((0, 0), 1, 1, fc="white", ec=GRAY, label="最初の出番より前・最後の出番より後")],
               loc="lower center", ncol=3, frameon=False, fontsize=9.5, bbox_to_anchor=(.5, y))


def start():
    got = rounded(field_check()); ok = got == FIELD_EXPECTED; print("共通の場の確かめ", ok, flush=True)
    M = make_field(); P, w = base_orders(M)
    return {"field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": ok}}, M, P, w


def write(out):
    with open(RES / f"a{NO}_main.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)


def longer(x, y):
    return 100 * (x / y - 1)


def wait_time(X, D):
    """待つ時間の8人の合計［表］。D は撮る順に並べた場面の長さ"""
    return (np.bitwise_count(waiting(X)) * D).sum(0, dtype=np.int64)


def pack(M, D):
    """だれが出るか（下の8桁）と場面の長さ（その上）を1つの整数にまとめる。入れかえのときに長さもいっしょに動く"""
    return M.astype(np.uint16) | D.astype(np.uint16) << 8


def packed(X):
    """まとめた整数から、待つ回の合計と待つ時間の合計［表］"""
    n = np.bitwise_count(waiting(X.astype(np.uint8))); return n.sum(0, dtype=np.uint8).astype(np.int64), (n * (X >> 8).astype(np.uint8)).sum(0, dtype=np.uint16).astype(np.int64)


def by_time(X):
    return packed(X)[1]


def count_then_time(X):
    n, t = packed(X); return n * 10000 + t


def compare(M, P, w, D, seed, *tag):
    """長さ D［場面×表］のとき：a＝待つ回で決めた順、b＝待つ時間で決めた順、u＝待つ回が同じ順の中で時間の短い順、の待つ時間"""
    a = wait_time(take(M, P), take(D, P)); N = pack(M, D); Q, b = swap_search(N, rng(seed, 1, *tag), by_time, begin=[P]); V, u = swap_search(N, rng(seed, 2, *tag), count_then_time, begin=[P])
    assert (b == wait_time(take(M, Q), take(D, Q))).all()
    n = total_wait(take(M, Q)); vw = u // 10000; u = u % 10000
    r = {"by_count": mean_band(a), "by_time": mean_band(b), "longer_pct": boot_band(longer, a, b), "tie": mean_band(u), "tie_longer_pct": boot_band(longer, u, b),
         "count_by_count": mean_band(w), "count_by_time": mean_band(n), "count_more": mean_band(n - w), "count_tie": float(vw.mean()),
         "same_time_pct": 100 * float((a == b).mean()), "tie_same_time_pct": 100 * float((u == b).mean())}
    return r, Q, a, b, u


def main():
    out, M, P, w = start(); D = rng(FIELD_SEED, 0).integers(1, 5, M.shape); r, Q, a, b, u = compare(M, P, w, D, FIELD_SEED)
    wt, wq = (np.bitwise_count(waiting(take(M, Z))).astype(np.int64) for Z in (P, Q)); dp, dq = np.take_along_axis(D, P, 0), np.take_along_axis(D, Q, 0)
    r["length_per_wait"] = [ratio_band((wt * dp).sum(0), wt.sum(0)), ratio_band((wq * dq).sum(0), wq.sum(0))]
    q = longer(a, np.maximum(b, 1)); r["per_table_pct_q10_q50_q90"] = [float(q_inv(q, z)) for z in (.1, .5, .9)]; r["gap_time"] = mean_band(a - b)
    r["share_of_gap_by_tie_pct"] = boot_band(lambda x, y, z: 100 * (x - z) / (x - y), a, b, u)
    out["main"] = r; print(r, flush=True)
    by = []
    for L in range(1, 5):
        by.append({"length": L, "scenes_pct": 100 * float((D == L).mean()), "waits_by_count": float((wt * (dp == L)).sum(0).mean()), "waits_by_time": float((wq * (dq == L)).sum(0).mean())})
    out["by_length"] = by; wcsv(DATA / "by_length.csv", by)
    e = np.array([least_wait(M[:, i], D[:, i]) for i in range(60)]); out["true_least"] = {"tables": 60, "least": float(e.mean()), "swap": float(b[:60].mean()), "same_pct": 100 * float((e == b[:60]).mean()), "worst": int((b[:60] - e).max())}
    print(out["true_least"], flush=True)
    out["remake"] = []
    for s in REMAKE:
        A = make_field(s); B, v = base_orders(A, s); out["remake"].append({"seed": s, **compare(A, B, v, rng(s, 0).integers(1, 5, A.shape), s)[0]})
    out["remake_range"] = {k: span(out["remake"], k) for k in ("by_count", "by_time", "longer_pct", "tie_longer_pct", "count_more")}; print(out["remake_range"], flush=True)
    m, p, v = M[:, :CHECK], P[:, :CHECK], w[:CHECK]; g = lambda: rng(FIELD_SEED, 3); rows = []
    for i, (n, d) in enumerate((("1〜4（主な置き方）", D[:, :CHECK]), ("1〜2", g().integers(1, 3, m.shape)), ("1〜8", g().integers(1, 9, m.shape)), ("8割が1、2割が8", np.where(g().random(m.shape) < .2, 8, 1)),
                                ("1〜4、出る人が多い場面ほど長い", np.minimum(4, np.bitwise_count(m).astype(np.int64))))):
        x = compare(m, p, v, d, FIELD_SEED, i)[0]; k = x["longer_pct"]; t = x["tie_longer_pct"]
        rows.append({"lengths": n, "by_count": x["by_count"][0], "by_time": x["by_time"][0], "longer_pct": k[0], "low": k[1], "high": k[2], "tie_longer_pct": t[0], "tie_low": t[1], "tie_high": t[2], "count_more": x["count_more"][0], "same_time_pct": x["same_time_pct"]}); print(rows[-1], flush=True)
    out["cases"] = rows; wcsv(RES / "cases.csv", rows)
    wcsv(DATA / "per_table.csv", [{"table": i + 1, "time_by_count": int(x), "time_tie": int(y), "time_by_time": int(z)} for i, (x, y, z) in enumerate(zip(a, u, b))])
    wcsv(DATA / "first_table.csv", [{"scene": s + 1, "people": "".join(NAMES[k] for k in range(8) if M[s, 0] >> k & 1), "length": int(D[s, 0]), "at_by_count": int(np.flatnonzero(P[:, 0] == s)[0]) + 1, "at_by_time": int(np.flatnonzero(Q[:, 0] == s)[0]) + 1} for s in range(20)])
    write(out)

    # ---- 図1：1つ目の表の見本 ----
    fig, axs = plt.subplots(2, 1, figsize=(10.4, 6.6)); fig.subplots_adjust(hspace=.42, bottom=.13); nq = int(total_wait(take(M, Q))[0])
    for ax, o, t in ((axs[0], P[:, 0], f"待つ回で決めた順：待つ回 {w[0]}回、待つ時間 {a[0]}"), (axs[1], Q[:, 0], f"待つ時間で決めた順：待つ回 {nq}回、待つ時間 {b[0]}")):
        table_panel(ax, M[:, 0], o, t, D[:, 0]); ax.text(-.4, 8.55, "場面", ha="right", va="center", fontsize=9)
    table_key(fig); save(fig, f"a{NO}_first_table.png", SRC + "。1つ目の表。横幅が場面の長さ（1〜4）")

    # ---- 図2：待つ時間 ----
    fig, ax = plt.subplots(figsize=(8.2, 4.7))
    z = [("待つ回で決めた順", r["by_count"], BLUE, "", BLUE), ("待つ回が同じ順の中で\n時間の短いものを選ぶ", r["tie"], "white", "////", BLUE), ("待つ時間で決めた順", r["by_time"], BROWN, "", BROWN)]
    for i, (n, k, c, h, e) in enumerate(z):
        ax.bar(i, k[0], .58, color=c, hatch=h, ec=e); ax.plot([i, i], k[1:], color=INK, lw=1.4); ax.text(i, k[2] + 1, lab(k[0]), ha="center")
    ax.set_xticks(range(3)); ax.set_xticklabels([n for n, *_ in z]); ax.set_ylim(0, 67); ax.set_ylabel("待つ時間の合計（8人分、表の平均）")
    ax.set_title(f"待つ回で決めると{lab(r['longer_pct'][0])}%長い。拾い方だけで{lab(r['tie_longer_pct'][0])}%に縮む"); save(fig, f"a{NO}_wait_time.png", SRC + "。長さ1〜4、1,000通りの平均。黒い線は平均の幅")

    # ---- 図3：長さの置き方 ----
    fig, ax = plt.subplots(figsize=(9.2, 5.2))
    for i, x in enumerate(rows):
        for j, (k, lo, hi, c, h, n) in enumerate((("longer_pct", "low", "high", BLUE, "", "待つ回で決めた順"), ("tie_longer_pct", "tie_low", "tie_high", "white", "////", "待つ回が同じ順の中で時間の短いものを選ぶ"))):
            y = i + (j - .5) * .38; ax.barh(y, x[k], .36, color=c, hatch=h, ec=BLUE, label=n if i == 0 else None); ax.plot([x[lo], x[hi]], [y, y], color=INK, lw=1.4); ax.text(x[hi] + .6, y, f"{lab(x[k])}%", va="center", fontsize=9.5)
    ax.set_yticks(range(len(rows))); ax.set_yticklabels([x["lengths"].replace("、出る", "\n出る") for x in rows]); ax.invert_yaxis(); ax.set_xlim(0, max(x["high"] for x in rows) * 1.18); ax.set_xlabel("待つ時間で決めた順より、待つ時間が何%長いか")
    ax.legend(frameon=False, loc="lower center", bbox_to_anchor=(.42, -.27), ncol=2, fontsize=9.5); ax.set_title("差の大きさは、場面の長さの置き方しだい"); save(fig, f"a{NO}_lengths.png", SRC + f"。{CHECK}通りの表で数えた確かめ。黒い線は幅", y=-.09)


if __name__ == "__main__":
    main()
