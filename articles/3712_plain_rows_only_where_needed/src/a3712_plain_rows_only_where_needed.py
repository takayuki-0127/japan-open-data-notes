"""3712 縦糸が5目続けて浮きそうになった所だけに平織りの段を足すと、40段に平均何段足せば済み、1段ごとにはさむときの何%の段数で済むのか？

共通の場（場の種3705）の乱数で、奇数番の縦糸を枠1・3、偶数番を枠2・4に通した布10,000枚を作り、前から順に織りながら、要る所にだけ平織りの段を足す。
足し方を全部調べた最少の段数、許す長さを変えた値、決まりを1つ変えた場、作り直し5通りも数える。
"""
import csv, json, time
from matplotlib.colors import ListedColormap
from matplotlib.patches import Rectangle, Patch
from common import *

SRC = "出典：作成者が置いた架空の布（記事3712。布の乱数の種 3705）"
MODES = {"②続けて同じ踏み方でよい": dict(pick="free"), "④上げる枠を1〜3つから": dict(sizes=(1, 2, 3)), "⑤80本×柄80段": dict(ends=80, picks=80)}
REMAKE = [FIELD_SEED * 100 + k for k in range(1, 6)]
WARP, WEFT = KINDS[:2], KINDS[2:]
CAP = LONG - 1                                              # 許す長さ：4目まで
TABBY = np.array([[1, 0, 1, 0], [0, 1, 0, 1]], bool)       # 平織りの段：枠1・3を上げる段と、枠2・4を上げる段


def wcsv(path, rows):
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, lineterminator="\n"); ks = list(rows[0]); w.writerow(ks)
        for x in rows:
            w.writerow([f"{x[k]:.6f}" if isinstance(x[k], float) else x[k] for k in ks])


def lo_hi(v):
    return [float(min(v)), float(max(v))]


def boxes(ax, c, warp=True, weft=True, least=LONG):
    """長い浮きを囲む"""
    def runs(line):
        s = 0
        for i in range(1, len(line) + 1):
            if i == len(line) or line[i] != line[s]:
                if i - s >= least: yield s, i - s
                s = i
    if warp:
        for j in range(c.shape[1]):
            for s, n in runs(c[:, j]): ax.add_patch(Rectangle((j - .4, s - .4), .8, n - .2, fill=False, ec=BROWN, lw=1.6))
    if weft:
        for i in range(c.shape[0]):
            for s, n in runs(c[i]): ax.add_patch(Rectangle((s - .4, i - .4), n - .2, .8, fill=False, ec=BROWN, lw=1.6, ls=(0, (2, 1))))


def cloth_ax(ax, c, title):
    ax.imshow(c, cmap=ListedColormap(["white", INK]), vmin=0, vmax=1, interpolation="nearest")
    n, m = c.shape
    ax.vlines(np.arange(-.5, m), -.5, n - .5, color=GRAY, lw=.3); ax.hlines(np.arange(-.5, n), -.5, m - .5, color=GRAY, lw=.3)
    ax.add_patch(Rectangle((-.5, -.5), m, n, fill=False, ec=GRAY, lw=1))
    ax.set_xticks([k for k in range(4, c.shape[1], 5)]); ax.set_xticklabels([k + 1 for k in range(4, c.shape[1], 5)], fontsize=8)
    ax.set_yticks([k for k in range(4, c.shape[0], 5)]); ax.set_yticklabels([k + 1 for k in range(4, c.shape[0], 5)], fontsize=8)
    for s in ax.spines.values(): s.set_visible(False)
    ax.set_title(title, fontsize=10.5)


def parts(seed=FIELD_SEED, ends=ENDS, picks=PICKS, pick="no", sizes=(2,)):
    """奇数番の縦糸は枠1・3から、偶数番は枠2・4から半々で選ぶ"""
    u, v = draw_field(seed); t = lift_table(4, sizes)
    return np.arange(ends) % 2 + 2 * (u[:, :ends] < .5), t[(pick_no_repeat if pick == "no" else pick_free)(v[:, :picks], len(t))]


def lay(side, run, row):
    """1段織ったあとの、枠ごとの側と続いた目数"""
    return row, np.where(side == row, run + 1, 1)


def stuck(side, run, cap):
    """次にどちらの平織りの段を入れても cap 目を超える枠が出る"""
    top = run >= cap
    return np.logical_and.reduce([(top & (side == t)).any(1) for t in TABBY])


def guard(lifts, cap=CAP, keep=False):
    """前から順に織り、次の段で cap 目を超える所と、止められなくなる所の前にだけ平織りの段を足す。
    返り値は、足した段数、行き止まりを避けるためだけに足した段数、keep なら段の並びと平織りの段の印"""
    n, p, _ = lifts.shape; side = np.zeros((n, 4), bool); run = np.zeros((n, 4), int); added = np.zeros(n, int); early = np.zeros(n, int)
    rows = [[] for _ in range(n)] if keep else None; mark = [[] for _ in range(n)] if keep else None
    for i in range(p):
        for _ in range(4):
            s, r = lay(side, run, lifts[:, i]); over = (r > cap).any(1); bad = over | stuck(s, r, cap)
            if not bad.any(): break
            best = np.full(n, 10**6); pick = np.zeros(n, int)
            for k, t in enumerate(TABBY):
                s2, r2 = lay(side, run, t[None]); score = 10**4 * (r2 > cap).any(1) + 10**3 * stuck(s2, r2, cap) + 10 * r2.max(1) + r2.sum(1) / 10
                pick = np.where(score < best, k, pick); best = np.minimum(score, best)
            t = TABBY[pick]; s2, r2 = lay(side, run, t); side = np.where(bad[:, None], s2, side); run = np.where(bad[:, None], r2, run)
            assert (run <= cap).all(); added += bad; early += bad & ~over
            if keep:
                for q in np.flatnonzero(bad): rows[q].append(t[q]); mark[q].append(True)
        else: raise RuntimeError("止められない")
        side, run = lay(side, run, lifts[:, i]); assert (run <= cap).all()
        if keep:
            for q in range(n): rows[q].append(lifts[q, i]); mark[q].append(False)
    return (added, early, rows, mark) if keep else (added, early)


def least(lift, cap=CAP):
    """足す段数のいちばん少ない場合（1つの段の前に入れる平織りの段は0〜2つ。全部の入れ方を調べる）"""
    adds = [(), (0,), (1,), (0, 1), (1, 0)]; T = [tuple(map(int, t)) for t in TABBY]; st = {((0,) * 4, (0,) * 4): 0}
    for row in lift.astype(int):
        nx = {}
        for (s, r), c in st.items():
            for a in adds:
                s1, r1, ok = s, r, True
                for x in [T[k] for k in a] + [tuple(row)]:
                    r1 = tuple(b + 1 if p == q else 1 for b, p, q in zip(r1, s1, x)); s1 = x
                    if max(r1) > cap: ok = False; break
                if ok and nx.get((s1, r1), 99) > c + len(a): nx[(s1, r1)] = c + len(a)
        st = nx
    return min(st.values())


def fewest(L, a, n=1000):
    m = np.array([least(L[q]) for q in range(n)]); d = a[:n] - m; assert d.min() >= 0
    return m, {"cloths": n, "fewest": mean_band(m), "in_order": mean_band(a[:n]), "diff": mean_band(d), "same_pct": mean_band(100 * (d == 0)), "diff_max": int(d.max())}


def main():
    t0 = time.time(); got = rounded(field_check())
    out = {"field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}}
    assert got == FIELD_EXPECTED
    th, L = parts(); a, early, rows, mark = guard(L, keep=True); H0 = float_hist(weave(th, L)); need = count_long(H0, kinds=WARP)
    out["main"] = {"added": mean_band(a), "pct_of_every1": mean_band(100 * a / PICKS), "none_pct": mean_band(100 * (a == 0)), "quantiles": [int(q_inv(a, q)) for q in (.1, .5, .9)], "max": int(a.max()),
                   "counts": {str(k): int((a == k).sum()) for k in range(a.max() + 1)}, "early_mean": float(early.mean()), "no_long_warp_pct": float(100 * (need == 0).mean()),
                   "added_though_no_long_pct": float(100 * ((need == 0) & (a > 0)).mean()), "long_warp_before": float(need.mean()),
                   "formula_long_warp_before": ENDS * .4 ** (LONG - 1) * (1 + (PICKS - LONG) * .6)}     # 次の段も同じ側にいる割合は、違う踏み方5通りのうち2通り
    # 足した後の布を織って、縦糸と横糸の浮きを数え直す（同じ段数の布をまとめて、10,000枚全部）
    wa, we = np.zeros(RUNS, int), np.zeros(RUNS, int)
    for k in range(a.max() + 1):
        q = np.flatnonzero(a == k)
        if len(q):
            h = float_hist(weave(th[q], np.array([rows[z] for z in q]))); wa[q] = longest(h, WARP); we[q] = longest(h, WEFT)
    b0, f0 = longest(H0, WARP), longest(H0, WEFT)
    out["woven"] = {"warp_before": mean_band(b0), "warp_after": mean_band(wa), "warp_after_max": int(wa.max()), "weft_before": mean_band(f0), "weft_after": mean_band(we), "weft_same_all": bool((f0 == we).all())}
    print("main", round(time.time() - t0, 1), flush=True)
    m, out["fewest"] = fewest(L, a); th2, L2 = parts(REMAKE[0]); out["fewest_other_seed"] = {"seed": REMAKE[0], **fewest(L2, guard(L2)[0])[1]}
    print("least", round(time.time() - t0, 1), flush=True)
    caps = []
    for cap in (2, 3, 4, 5, 6):
        z = a if cap == CAP else guard(L, cap)[0]; v = mean_band(z); caps.append({"allowed": cap, "added_mean": v[0], "added_band_low": v[1], "added_band_high": v[2], "pct_of_every1": 100 * v[0] / PICKS, "none_pct": float(100 * (z == 0).mean()), "added_max": int(z.max())})
    out["by_allowed"] = caps
    # 決まった間隔ではさむときと、同じ長さで比べる：2n+1目まで許すとき、n段ごとにはさめば必ず足りる
    out["same_length"] = [{"allowed": c, "every": e, "regular_rows": PICKS // e, "added_mean": x["added_mean"], "pct": 100 * x["added_mean"] / (PICKS // e)} for c, e in ((3, 1), (5, 2)) for x in caps if x["allowed"] == c]
    cases = [{"case": "主な場", "pattern_rows": PICKS, "added_mean": float(a.mean()), "pct_of_every1": float(100 * a.mean() / PICKS), "none_pct": float(100 * (a == 0).mean())}]
    for name, k in MODES.items():
        l_ = parts(**k)[1]; z = guard(l_)[0]; p = l_.shape[1]; cases.append({"case": name, "pattern_rows": p, "added_mean": float(z.mean()), "pct_of_every1": float(100 * z.mean() / p), "none_pct": float(100 * (z == 0).mean())})
    out["cases"] = cases; rm = []
    for s in REMAKE:
        l_ = parts(s)[1]; z = guard(l_)[0]; y = guard(l_, 3)[0]; rm.append({"seed": s, "added_mean": float(z.mean()), "pct_of_every1": float(100 * z.mean() / PICKS), "none_pct": float(100 * (z == 0).mean()), "added_mean_allow3": float(y.mean()), "pct_allow3": float(100 * y.mean() / PICKS)})
    out["remake"] = {"runs": rm, "range": {k: lo_hi([x[k] for x in rm]) for k in rm[0] if k != "seed"}}
    json.dump(out, open(RES / "a3712_main.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    wcsv(RES / "by_allowed.csv", caps); wcsv(RES / "cases.csv", cases); wcsv(RES / "remake.csv", rm)
    wcsv(DATA / "cloths.csv", [{"cloth": n + 1, "added": int(a[n]), "fewest": int(m[n]) if n < len(m) else "", "warp_longest_before": int(b0[n]), "warp_longest_after": int(wa[n]), "weft_longest": int(f0[n])} for n in range(RUNS)])
    print("cases", round(time.time() - t0, 1), flush=True)

    # 図1：見本の布（1枚目）
    n = 0 if a[0] else int(np.flatnonzero(a)[0]); A = weave(th[n:n + 1], L[n:n + 1])[0]; B = weave(th[n:n + 1], np.array(rows[n])[None])[0]
    fig, ax = plt.subplots(1, 2, figsize=(11, 6.6))
    for x, c, t_ in ((ax[0], A, f"足す前：縦糸の最長 {b0[n]}目・40段"), (ax[1], B, f"足した後：縦糸の最長 {wa[n]}目・{len(B)}段")):
        cloth_ax(x, c, t_); boxes(x, c, weft=False); x.set_ylim(len(B) - .5, -.5); x.set_xlabel("縦糸（本目）", fontsize=9); x.set_ylabel("段（段目）", fontsize=9)
        x.set_yticks(range(4, len(c), 5)); x.set_yticklabels(range(5, len(c) + 1, 5), fontsize=8)
    for i in np.flatnonzero(mark[n]): ax[1].plot([ENDS - .1, ENDS + 1.2], [i, i], color=ORANGE, lw=3, clip_on=False)
    ax[1].set_xlim(-.5, ENDS - .5)
    fig.legend(handles=[Patch(fc=INK, ec=GRAY, label="縦糸が表の目"), Patch(fc="white", ec=GRAY, label="横糸が表の目"), Patch(fc="white", ec=BROWN, lw=1.6, label="5目以上の縦糸の浮き"), Patch(fc=ORANGE, label="右の印：足した平織りの段")],
               loc="lower center", ncol=4, frameon=False, fontsize=9, bbox_to_anchor=(.5, -.01))
    fig.suptitle(f"{n + 1}枚目の布：要る所にだけ{a[n]}段を足す", fontsize=12); fig.tight_layout(rect=(0, .03, 1, 1)); save(fig, "a3712_cloth.png", SRC)

    # 図2：足した段数の分布（始めの1,000枚。前から順と、最少）
    fig, ax = plt.subplots(figsize=(8.4, 4.4)); k = np.arange(max(a[:1000].max(), m.max()) + 1); p = np.bincount(a[:1000], minlength=len(k)) / 10; q = np.bincount(m, minlength=len(k)) / 10
    ax.bar(k - .2, p, .38, color=ORANGE, label=f"前から順に足す（平均{round_half_up(a[:1000].mean(), 3)}段）"); ax.bar(k + .2, q, .38, color="white", edgecolor=ORANGE, lw=1.6, label=f"全部の足し方の中の最少（平均{round_half_up(m.mean(), 3)}段）")
    ax.set_xticks(k); ax.set_xlabel("足した平織りの段（40段の布1枚あたり）"); ax.set_ylabel("布の割合（%）"); ax.legend(frameon=False, fontsize=9.5); ax.set_title("前から順に足すやり方は、最少よりわずかに多い", fontsize=12)
    save(fig, "a3712_fewest.png", SRC + "。始めの1,000枚")

    # 図3：許す長さ
    fig, ax = plt.subplots(figsize=(8.4, 4.4)); x = [c["allowed"] for c in caps]; v = [c["added_mean"] for c in caps]
    ax.bar(x, v, .55, color=ORANGE, label="要る所にだけ足す"); ax.plot([1, 6.5], [40, 40], color=INK, ls="--", lw=1.2, label="1段ごとにはさむ（40段。最長は3目）"); ax.plot([1, 6.5], [20, 20], color=GRAY, ls="--", lw=1.2, label="2段ごとにはさむ（20段。最長は5目まで）")
    for xx, vv in zip(x, v): ax.text(xx, vv + .7, f"{vv:.2f}段", ha="center", fontsize=9.5)
    ax.set_xlim(1.4, 6.6); ax.set_ylim(0, 45); ax.set_xticks(x); ax.set_xticklabels([f"{c}目まで" + ("\n（主な場）" if c == CAP else "") for c in x]); ax.set_xlabel("許す縦糸の浮きの長さ"); ax.set_ylabel("足した平織りの段（1枚あたり）")
    ax.legend(frameon=False, fontsize=9, loc="upper right", bbox_to_anchor=(1, .86)); ax.set_title("許す長さを短くするほど、足す段は急に増える", fontsize=12); save(fig, "a3712_by_allowed.png", SRC)
    print("done", round(time.time() - t0, 1), round(time.process_time(), 1), "cloth", n + 1)


if __name__ == "__main__":
    main()
