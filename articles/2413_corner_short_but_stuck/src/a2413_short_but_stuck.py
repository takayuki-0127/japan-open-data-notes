"""2413 長さが2つの通路の幅の合計より短いのに角を曲がれない物は、5,000個のうち何個あるのか？（曲がり角の搬入）

企画135の共通の場（場の種2409）の物5,000個を、基準の角（入る1.0m・先1.4m・直角）で平らに回す。
数える量＝長さ L が通路の幅の合計 a＋b（2.4m）より短く、かつ L＞lmax(a, b, w) で曲がれない物の個数。
確かめ：場を作り直す（make_field(seed=241301〜241305)）、角の幅の組を3通り、傾けてよい場合。
"""
import json
import time
import numpy as np
import matplotlib.pyplot as plt
from common import (make_field, lmax, stick_formula, pass_tilt, field_check, FIELD_EXPECTED, A_IN, B_OUT,
                    RES, DATA, save, BLUE, ORANGE, GRAY, INK, LIGHT, GREEN)

NO = 2413
SRC = f"出典：作成者が置いた架空のデータ（記事{NO}）。企画135の共通の場（乱数 seed 2409）"


def count(L, w, t, a, b, tilt=False):
    lm = lmax(a, b, w)
    ok = pass_tilt(L, w, t, a, b) if tilt else (L <= lm)
    short = L < a + b
    sf = short & ~ok
    fit = w <= min(a, b)
    return {"a": a, "b": b, "sum_ab": a + b, "tilt": tilt, "short_n": int(short.sum()), "short_fail_n": int(sf.sum()),
            "short_fail_pct": float(sf.sum() / short.sum() * 100), "pass_n": int(ok.sum()),
            "w_too_wide_n": int((w > min(a, b)).sum()), "short_fail_too_wide_n": int((sf & (w > min(a, b))).sum()),
            "short_fail_pct_of_all": float(sf.sum() / len(L) * 100), "w_star": w_star(a, b, a + b),
            # 幅が狭い方の通路以下で、通路に入れる物だけで数え直す（入れない物を分ける）
            "short_fit_n": int((short & fit).sum()), "short_fail_fit_n": int((sf & fit).sum()),
            "short_fail_fit_pct": float((sf & fit).sum() / (short & fit).sum() * 100)}, sf, lm


def w_star(a, b, target):
    """lmax(a, b, w) が target と等しくなる幅（二分法。lmax は w が大きいほど短い）"""
    lo, hi = 0.0, min(a, b)
    for _ in range(60):
        m = (lo + hi) / 2
        if float(lmax(a, b, m)) >= target: lo = m
        else: hi = m
    return (lo + hi) / 2


def main():
    t0 = time.time()
    got = field_check()
    out = {"field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}}
    L, w, t = make_field()
    m, sf, lm = count(L, w, t, A_IN, B_OUT)
    m["stick_grid"] = float(lmax(A_IN, B_OUT, 0.0)); m["stick_formula"] = stick_formula(A_IN, B_OUT)
    ws = m["w_star"]  # これより幅の広い物は、長さ2.4m 未満でも曲がれない長さがある
    m["lmax_w_min"] = float(lmax(A_IN, B_OUT, 0.3)); m["lmax_w_max"] = float(lmax(A_IN, B_OUT, 1.0))
    # 曲がれない物の、長さ・上限との差
    m["stuck_L_min"] = float(L[sf].min()); m["stuck_L_max"] = float(L[sf].max())
    m["stuck_w_min"] = float(w[sf].min())
    m["stuck_over_mean"] = float((L[sf] - lm[sf]).mean())
    m["stuck_over_q50"] = float(np.quantile(L[sf] - lm[sf], 0.5, method="inverted_cdf"))
    m["short_pass_n"] = m["short_n"] - m["short_fail_n"]
    m["long_n"] = int((L >= A_IN + B_OUT).sum()); m["long_pass_n"] = int(((L >= A_IN + B_OUT) & (L <= lm)).sum())
    # 作りの判定は物を曲がる角度いっぱいまで回す。長さが先の通路の幅以下・幅が入る通路の幅以下の物は、
    # 回さずに角の所で横へずらせば先の通路へ移れる（向きはそのまま）。曲がれないとした物のうちその物の数
    slide = (L <= B_OUT) & (w <= A_IN)
    m["stuck_slide_ok_n"] = int((sf & slide).sum())
    m["stuck_excl_slide_n"] = int((sf & ~slide).sum())
    m["stuck_slide_ok_L_min"] = float(L[sf & slide].min()); m["stuck_slide_ok_w_min"] = float(w[sf & slide].min())
    out["main"] = m

    # 幅で分けた表（0.3〜1.0m を0.1m ずつ。最後の区分は1.0m を含む）
    rows = []
    edges = np.round(np.arange(0.3, 1.01, 0.1), 2)
    for i in range(len(edges) - 1):
        lo, hi = edges[i], edges[i + 1]
        sel = (w >= lo - 1e-9) & ((w < hi - 1e-9) if i < len(edges) - 2 else (w <= hi + 1e-9))
        sh = sel & (L < A_IN + B_OUT)
        rows.append({"w_from": float(lo), "w_to": float(hi), "n": int(sel.sum()), "short_n": int(sh.sum()),
                     "short_fail_n": int((sh & sf).sum()),
                     "short_fail_pct": float((sh & sf).sum() / sh.sum() * 100) if sh.sum() else 0.0,
                     "lmax_at_w_from": float(lmax(A_IN, B_OUT, lo)), "lmax_at_w_to": float(lmax(A_IN, B_OUT, hi))})
    out["by_width"] = rows

    # 確かめ：場を作り直す・角の幅の組・傾けてよい
    rob = [dict(variant="共通の場（場の種2409、1.0m→1.4m、平ら）", **m_sub(m))]
    for k in range(1, 6):
        s = NO * 100 + k
        Lk, wk, tk = make_field(seed=s)
        r, _, _ = count(Lk, wk, tk, A_IN, B_OUT)
        rob.append(dict(variant=f"場の種{s}", **m_sub(r)))
    for a, b in [(1.2, 1.2), (0.9, 1.5), (0.8, 1.8)]:
        r, _, _ = count(L, w, t, a, b)
        rob.append(dict(variant=f"角の幅 {a:g}m→{b:g}m", **m_sub(r)))
    r, sft, _ = count(L, w, t, A_IN, B_OUT, tilt=True)
    rob.append(dict(variant="傾けてよい（天井2.4m）", **m_sub(r)))
    out["robust"] = rob
    out["tilt_stuck_also_flat_stuck"] = int((sft & sf).sum())

    # 書き出し
    with open(RES / f"a{NO}_main.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    wcsv(RES / "by_width.csv", rows)
    wcsv(RES / "robust.csv", rob)
    curve = [{"w": round(x, 2), "lmax": float(lmax(A_IN, B_OUT, x))} for x in np.round(np.arange(0, 1.001, 0.01), 2)]
    wcsv(DATA / "lmax_by_width.csv", curve)
    with open(DATA / "objects_short_stuck.csv", "w", encoding="utf-8") as f:
        f.write("id,L,w,lmax,short,stuck\n")
        for i in range(len(L)):
            f.write(f"B{i + 1:04d},{L[i]:.2f},{w[i]:.2f},{lm[i]:.6f},{int(L[i] < A_IN + B_OUT)},{int(sf[i])}\n")

    # 図1：長さと幅の散らばり
    fig, ax = plt.subplots(figsize=(8, 5))
    other = ~sf
    ax.scatter(w[other], L[other], s=3, color=LIGHT, label="それ以外", rasterized=True)
    ax.scatter(w[sf], L[sf], s=5, color=ORANGE, label=f"2.4m より短いのに曲がれない（{m['short_fail_n']:,}個）", rasterized=True)
    xs = np.array([c["w"] for c in curve]); ys = np.array([c["lmax"] for c in curve])
    ax.plot(xs, ys, color=BLUE, lw=2, label="平らに回して通れる長さの上限")
    ax.axhline(A_IN + B_OUT, color=INK, ls="--", lw=1)
    ax.text(0.02, A_IN + B_OUT + 0.04, "通路の幅の合計 2.4m", fontsize=9, color=INK)
    ax.axvline(ws, color=GRAY, ls=":", lw=1)
    ax.text(ws + 0.01, 3.75, f"幅{ws:.3f}m", fontsize=8.5, color=INK, bbox=dict(facecolor="white", edgecolor="none", pad=1.5))
    ax.set_xlim(0, 1.02); ax.set_ylim(0.9, 4.1)
    ax.set_xlabel("物の幅 w（m）"); ax.set_ylabel("物の長さ L（m）")
    ax.legend(frameon=False, fontsize=8.5, loc="lower left")
    ax.set_title("合計2.4m より短くても、幅のある物は上限の線より上で止まる", fontsize=12)
    save(fig, f"a{NO}_scatter_L_w.png", SRC + "。基準の角（1.0m→1.4m、直角）、平らに回す")

    # 図2：幅の区分ごと
    fig, ax = plt.subplots(figsize=(8.5, 4.3))
    x = np.arange(len(rows))
    sn = [r["short_n"] for r in rows]; fn = [r["short_fail_n"] for r in rows]
    ax.bar(x, sn, color=LIGHT, width=0.65, label="長さ2.4m 未満の物")
    ax.bar(x, fn, color=ORANGE, width=0.65, label="そのうち曲がれない物")
    for xi, r in zip(x, rows):
        ax.text(xi, r["short_n"] + 6, f"{r['short_fail_n']}個\n{r['short_fail_pct']:.1f}%", ha="center", fontsize=8)
    ax.set_xticks(x); ax.set_xticklabels([f"{r['w_from']:.1f}〜\n{r['w_to']:.1f}m" for r in rows], fontsize=9)
    ax.set_xlabel("物の幅の区分"); ax.set_ylabel("物の数（個）"); ax.set_ylim(0, max(sn) * 1.3)
    ax.legend(frameon=False, fontsize=9, loc="upper left")
    ax.set_title("幅の広い区分ほど、合計より短い物のうち曲がれない物が多い", fontsize=12)
    save(fig, f"a{NO}_by_width.png", SRC + "。最後の区分は幅1.0m を含む", y=-0.05)

    # 図3：確かめ
    fig, ax = plt.subplots(figsize=(8.5, 4.6))
    y = np.arange(len(rob))[::-1]
    v = [r["short_fail_pct"] for r in rob]
    col = [BLUE] + [LIGHT] * 5 + [GREEN] * 3 + [ORANGE]
    ax.barh(y, v, color=col, height=0.6)
    for yi, r in zip(y, rob):
        lab = f"{r['short_fail_pct']:.2f}%（{r['short_fail_n']:,}/{r['short_n']:,}個）"
        if r["short_fail_too_wide_n"]:
            lab += f"\nうち幅が通路より広く入れない物 {r['short_fail_too_wide_n']:,}個"
        ax.text(r["short_fail_pct"] + 0.4, yi, lab, va="center", fontsize=8.5 if not r["short_fail_too_wide_n"] else 7.5)
    ax.set_yticks(y); ax.set_yticklabels([r["variant"] for r in rob], fontsize=8.5)
    ax.set_xlim(0, max(v) * 1.45)
    ax.set_xlabel("長さが通路の幅の合計より短い物のうち、曲がれない物の割合（%）")
    ax.set_title("置き方を変えた確かめ", fontsize=12)
    save(fig, f"a{NO}_checks.png", SRC + "。角の幅の組では合計（a＋b）より短い物を数えた")
    print("done", round(time.time() - t0, 2))


def m_sub(r):
    keys = ["a", "b", "sum_ab", "tilt", "short_n", "short_fail_n", "short_fail_pct", "pass_n", "w_too_wide_n", "short_fail_too_wide_n", "w_star",
            "short_fit_n", "short_fail_fit_n", "short_fail_fit_pct"]
    return {k: r[k] for k in keys}


def wcsv(path, rows):
    with open(path, "w", encoding="utf-8") as f:
        ks = list(rows[0].keys()); f.write(",".join(ks) + "\n")
        for x in rows:
            f.write(",".join(f"{x[k]:.6f}" if isinstance(x[k], float) else str(x[k]) for k in ks) + "\n")


if __name__ == "__main__":
    main()
