"""3711 平織りの段を1段ごと・2段ごと・4段ごとにはさむと、いちばん長い縦糸の浮きは何目から何目ずつに変わり、横糸の浮きも短くなるのか？

共通の場（場の種3705）の乱数で、奇数番の縦糸を枠1・3、偶数番を枠2・4に通した布10,000枚を作り、柄の40段の間に平織りの段を決まった間隔ではさむ。
3段・5段・8段・10段ごと、布の段数をそろえた場合、決まりを1つ変えた場、作り直し5通りも数える。
"""
import csv, json, time
from matplotlib.colors import ListedColormap
from matplotlib.patches import Rectangle, Patch
from matplotlib.lines import Line2D
from common import *

SRC = "出典：作成者が置いた架空の布（記事3711。布の乱数の種 3705）"
MODES = {"②続けて同じ踏み方でよい": dict(pick="free"), "③枠に順に通す": dict(straight=True), "④上げる枠を1〜3つから": dict(sizes=(1, 2, 3)), "⑤80本×柄80段": dict(ends=80, picks=80)}
REMAKE = [FIELD_SEED * 100 + k for k in range(1, 6)]
WARP, WEFT = KINDS[:2], KINDS[2:]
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


def parts(seed=FIELD_SEED, ends=ENDS, picks=PICKS, pick="no", sizes=(2,), straight=False):
    """奇数番の縦糸は枠1・3から、偶数番は枠2・4から半々で選ぶ"""
    u, v = draw_field(seed); t = lift_table(4, sizes)
    th = np.repeat((np.arange(ends) % 4)[None], RUNS, 0) if straight else np.arange(ends) % 2 + 2 * (u[:, :ends] < .5)
    return th, t[(pick_no_repeat if pick == "no" else pick_free)(v[:, :picks], len(t))]


def insert(lifts, every, same=False):
    """柄の段 every 段ごとに平織りの段を1つはさむ。same でなければ、2つの平織りの段を交互に使う"""
    if not every: return lifts
    rows = []; k = 0
    for i in range(lifts.shape[1]):
        rows.append(lifts[:, i])
        if (i + 1) % every == 0: rows.append(np.repeat(TABBY[0 if same else k % 2][None], len(lifts), 0)); k += 1
    return np.stack(rows, 1)


def expect_long(every, picks=PICKS, ends=ENDS, least=LONG, stay=2 / 5):
    """縦糸の least 目以上の浮きの数の見込み（式の値）：1本の縦糸の、いまの側と続いた目数の割合を1段ずつ進める"""
    kinds = []; k = 0
    for i in range(picks):
        kinds.append("柄")
        if every and (i + 1) % every == 0: kinds.append(k % 2); k += 1
    P = np.zeros((2, 2, 200)); total = 0      # [前の柄の段の側, いまの側, 続いた目数]。踏み方は、間に平織りの段があっても前の柄の段と違う
    for r, kind in enumerate(kinds):
        Q = np.zeros_like(P)
        for p in (0, 1):
            for new in (0, 1):
                if r == 0: Q[new, new, 1] = .5; continue
                w = (stay if new == p else 1 - stay) if kind == "柄" else float(new == kind); q = new if kind == "柄" else p
                Q[q, new, 1:] += w * P[p, new, :-1]; Q[q, new, 1] += w * P[p, 1 - new].sum()
        P = Q; total += P[:, :, least].sum()
    return float(ends * total)


def measure(th, L, weft=True):
    """weft が False なら縦糸だけを数える"""
    c = weave(th, L); h = float_hist(c) if weft else dict(zip(WARP, run_hist(c.transpose(0, 2, 1)))); a = longest(h, WARP)
    return {"rows": L.shape[1], "warp": a, "weft": longest(h, WEFT) if weft else None, "long_warp": count_long(h, kinds=WARP), "pct7": 100 * (a >= 7)}


def line(name, m, base=None):
    r = {"case": name, "rows": m["rows"]}
    for k in ("warp", "weft", "long_warp"):
        r[k + "_mean"], r[k + "_band_low"], r[k + "_band_high"] = mean_band(m[k])
    r.update(warp_max=int(m["warp"].max()), long_warp_per_1000=float(m["long_warp"].mean() / (ENDS * m["rows"]) * 1000), pct_warp_7up=float(m["pct7"].mean()))
    if base is not None:
        d = m["warp"] - base["warp"]; r["diff_mean"], r["diff_band_low"], r["diff_band_high"] = mean_band(d)
        r.update(longer_pct=float(100 * (d > 0).mean()), shorter_pct=float(100 * (d < 0).mean()))
    return r


def main():
    t0 = time.time(); got = rounded(field_check())
    out = {"field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}}
    assert got == FIELD_EXPECTED
    th, L = parts(); EV = (0, 1, 2, 3, 4, 5, 8, 10); M = {e: measure(th, insert(L, e)) for e in EV}; b = M[0]
    rows = []
    for e in EV:
        r = line(f"{e}段ごと" if e else "はさまない", M[e], b); r["formula_long_warp"] = expect_long(e); r["limit_warp"] = 2 * e + 1 if e else ""; rows.append(r)
    out["by_every"] = rows
    out["long_warp_diff"] = {str(e): mean_band(M[e]["long_warp"] - b["long_warp"]) for e in EV[1:]}
    out["weft_same_all"] = all(np.array_equal(M[e]["weft"], b["weft"]) for e in EV)
    print("main", round(time.time() - t0, 1), flush=True)
    # 段数をそろえる：平織りの段を足す代わりに、柄の段だけで同じ段数まで織る
    same = []
    for e, p in ((1, 80), (2, 60), (4, 50)):
        m = measure(*parts(picks=p), weft=False); d = M[e]["warp"] - m["warp"]
        same.append({"rows": p, "every": e, "pattern_only": float(m["warp"].mean()), "with_plain": float(M[e]["warp"].mean()), **dict(zip(("diff_mean", "diff_band_low", "diff_band_high"), mean_band(d))),
                     "long_warp_pattern_only": float(m["long_warp"].mean()), "long_warp_with_plain": float(M[e]["long_warp"].mean())})
    out["same_rows"] = same
    m = measure(th, insert(L[:, :20], 1)); out["total40_20plus20"] = line("柄20段＋平織り20段", m)
    m = measure(th, insert(L, 1, True)); out["same_plain_row_every1"] = line("同じ平織りの段だけを1段ごと", m, b)
    m = measure(th, insert(L, 4, True)); out["same_plain_row_every4"] = line("同じ平織りの段だけを4段ごと", m, b)
    cases = []
    for name, k in {"主な場": {}, **MODES}.items():
        t_, l_ = (th, L) if not k else parts(**k); base = b if not k else measure(t_, l_); r = {"case": name, "none": float(base["warp"].mean())}
        for e in (1, 2, 3, 4, 5):
            x = M[e] if not k else measure(t_, insert(l_, e), weft=False); r[f"every{e}"] = float(x["warp"].mean())
            r[f"diff{e}"], r[f"diff{e}_band_low"], r[f"diff{e}_band_high"] = mean_band(x["warp"] - base["warp"])
        r["weft"] = float(base["weft"].mean()); cases.append(r); print(name, round(time.time() - t0, 1), flush=True)
    out["cases"] = cases
    rm = []
    for s in REMAKE:
        t_, l_ = parts(s); base = measure(t_, l_); r = {"seed": s, "none": float(base["warp"].mean()), "weft": float(base["weft"].mean())}
        for e in (1, 2, 3, 4, 5): x = measure(t_, insert(l_, e), weft=False); r[f"every{e}"] = float(x["warp"].mean()); r[f"diff{e}"] = r[f"every{e}"] - r["none"]
        rm.append(r)
    out["remake"] = {"runs": rm, "range": {k: lo_hi([x[k] for x in rm]) for k in rm[0] if k != "seed"}}
    json.dump(out, open(RES / "a3711_main.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    wcsv(RES / "by_every.csv", rows); wcsv(RES / "same_rows.csv", same); wcsv(RES / "cases.csv", cases); wcsv(RES / "remake.csv", rm)
    wcsv(DATA / "cloths.csv", [{"cloth": n + 1, "weft_longest": int(b["weft"][n]), **{f"warp_longest_{'none' if not e else 'every' + str(e)}": int(M[e]["warp"][n]) for e in EV}} for n in range(RUNS)])

    # 図1：見本の布
    ok = (M[1]["warp"] < b["warp"]) & (M[2]["warp"] < b["warp"]) & (M[4]["warp"] > b["warp"]); n = int(np.flatnonzero(ok)[0])
    fig, ax = plt.subplots(1, 4, figsize=(12.5, 8.2))
    for q, e in enumerate((0, 1, 2, 4)):
        c = weave(th[n:n + 1], insert(L[n:n + 1], e))[0]; cloth_ax(ax[q], c[:, :20], f"{'はさまない' if not e else str(e) + '段ごと'}\n最長 {int(M[e]['warp'][n])}目・{len(c)}段")
        boxes(ax[q], c[:, :20], weft=False); ax[q].set_ylim(79.5, -.5)
        if e:
            for i in range(e, len(c), e + 1): ax[q].plot([19.9, 21.2], [i, i], color=ORANGE, lw=2.4, clip_on=False)
        ax[q].set_xlim(-.5, 19.5); ax[q].set_xticks([])
        ax[q].set_yticks(range(9, len(c), 10)); ax[q].set_yticklabels(range(10, len(c) + 1, 10), fontsize=8)
    ax[0].set_ylabel("段（段目）", fontsize=9)
    fig.legend(handles=[Patch(fc=INK, ec=GRAY, label="縦糸が表の目"), Patch(fc="white", ec=GRAY, label="横糸が表の目"), Patch(fc="white", ec=BROWN, lw=1.6, label="5目以上の縦糸の浮き"), Patch(fc=ORANGE, label="右の印：はさんだ平織りの段")],
               loc="lower center", ncol=4, frameon=False, fontsize=9, bbox_to_anchor=(.5, -.01))
    fig.suptitle(f"{n + 1}枚目の布の、始めの20本（1段ごと・2段ごとで縮み、4段ごとで伸びる、最初の番号。最長は40本全部の値）", fontsize=11.5)
    fig.tight_layout(rect=(0, .025, 1, 1)); save(fig, "a3711_cloth.png", SRC)

    # 図2：間隔ごとの、縦糸と横糸
    fig, ax = plt.subplots(figsize=(8.8, 4.6)); x = np.arange(len(EV)); lab = ["はさま\nない"] + [f"{e}段\nごと" for e in EV[1:]]
    ax.bar(x, [r["warp_mean"] for r in rows], color=[BLUE] + [ORANGE] * 7, width=.6)
    for xx, r in zip(x, rows): ax.text(xx, r["warp_mean"] - .8, f"{r['warp_mean']:.2f}", ha="center", fontsize=9.5, color="white")
    ax.axhline(rows[0]["warp_mean"], color=BLUE, lw=1, ls="--"); ax.plot(x, [r["weft_mean"] for r in rows], "s", mfc="white", mec=INK, ms=7)
    ax.set_xticks(x); ax.set_xticklabels(lab); ax.set_ylim(0, 8.6); ax.set_ylabel("いちばん長い浮きの平均（目）"); ax.set_xlabel("平織りの段をはさむ間隔")
    ax.legend(handles=[Patch(fc=BLUE, label="縦糸（はさまない）"), Patch(fc=ORANGE, label="縦糸（はさむ）"), Line2D([], [], color=BLUE, ls="--", lw=1, label="縦糸のはさまない値"), Line2D([], [], marker="s", mfc="white", mec=INK, ls="", label="横糸（どの間隔でも同じ）")],
              frameon=False, fontsize=9, ncol=2, loc="upper left")
    ax.set_title("縦糸は間隔しだいで縮みも伸びもし、横糸は変わらない", fontsize=12); save(fig, "a3711_by_every.png", SRC)

    # 図3：はさまないときとの差
    fig, ax = plt.subplots(1, 2, figsize=(12, 4.4), gridspec_kw={"width_ratios": [1.5, 1]}); y = np.arange(len(cases))[::-1]
    d = [r["diff4"] for r in cases]; lo = [r["diff4"] - r["diff4_band_low"] for r in cases]
    ax[0].barh(y, d, xerr=lo, color=[ORANGE] + [GRAY] * 4, height=.55, error_kw=dict(ecolor=INK, capsize=3, lw=1)); ax[0].axvline(0, color=INK, lw=.8)
    for yy, v, h_ in zip(y, d, lo): ax[0].text(v + (h_ + .01) * (1 if v > 0 else -1), yy, f"{v:+.4f}", va="center", ha="left" if v > 0 else "right", fontsize=9)
    ax[0].set_yticks(y); ax[0].set_yticklabels([r["case"] for r in cases], fontsize=9.5); ax[0].set_xlim(-.42, .32); ax[0].set_xlabel("4段ごと − はさまない（目）"); ax[0].set_title("4段ごとで伸びるかは、決まりで変わる", fontsize=12)
    ax[0].legend(handles=[Patch(fc=ORANGE, label="主な場"), Patch(fc=GRAY, label="決まりを変えた場")], frameon=False, fontsize=8.5, loc="lower right")
    x = np.arange(3)
    ax[1].bar(x - .19, [r["pattern_only"] for r in same], .36, color=BLUE, label="柄の段だけで同じ段数"); ax[1].bar(x + .19, [r["with_plain"] for r in same], .36, color=ORANGE, label="柄40段＋平織りの段")
    for xx, r in zip(x, same): ax[1].text(xx - .19, r["pattern_only"] + .1, f"{r['pattern_only']:.2f}", ha="center", fontsize=9); ax[1].text(xx + .19, r["with_plain"] + .1, f"{r['with_plain']:.2f}", ha="center", fontsize=9)
    ax[1].set_xticks(x); ax[1].set_xticklabels([f"{r['rows']}段\n（{r['every']}段ごと）" for r in same]); ax[1].set_ylim(0, 9.5); ax[1].set_ylabel("いちばん長い縦糸の浮き（目）"); ax[1].legend(frameon=False, fontsize=8.5, loc="upper left"); ax[1].set_title("布の段数をそろえた比べ", fontsize=12)
    fig.tight_layout(); save(fig, "a3711_opposite.png", SRC + "。縦糸だけ。左の線は平均±1.96×標準誤差")
    print("done", round(time.time() - t0, 1), round(time.process_time(), 1), "cloth", n + 1)


if __name__ == "__main__":
    main()
