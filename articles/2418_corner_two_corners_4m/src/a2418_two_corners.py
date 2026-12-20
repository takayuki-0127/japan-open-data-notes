"""2418 曲がり角が4m離れて2つ続く通路では、1つめの角を通れる物のうち何%が2つめの角で通れないのか？（曲がり角の搬入）

企画135の共通の場（場の種2409）。1つめの角＝基準の角（1.0m → 1.4m、直角）、先の通路（1.4m）を4m 進んで
2つめの角（1.4m → 0.9m、直角）。平らに回す。物は4m 以下なので、1つめの角を回り終えてから2つめの角にかかると置き、
角ごとに別々に確かめる（共通の場の決まり）。
数える量＝1つめを通れる物のうち、2つめで通れない物の割合。
この場面は場面の乱数を使わない（場面の種2418は使わない）。場を作り直す確かめは make_field(seed=241801〜241805)。
"""
import json
import time
import numpy as np
import matplotlib.pyplot as plt
from common import (make_field, lmax, pass_tilt, field_check, FIELD_EXPECTED, A_IN, B_OUT, C_OUT2, GAP2,
                    RES, DATA, save, BLUE, ORANGE, GRAY, GREEN, INK, LIGHT)

SRC = "出典：作成者が置いた架空のデータ（記事2418）。企画135の共通の場、乱数 seed 2409"


def wcsv(path, rows):
    with open(path, "w", encoding="utf-8") as f:
        ks = list(rows[0].keys()); f.write(",".join(ks) + "\n")
        for x in rows:
            f.write(",".join(f"{x[k]:.6f}" if isinstance(x[k], float) else str(x[k]) for k in ks) + "\n")


def two_corners(L, w, t, c_out=C_OUT2, tilt=False):
    """1つめ（A_IN→B_OUT）と2つめ（B_OUT→c_out）を別々に確かめる"""
    if tilt:
        p1 = pass_tilt(L, w, t, A_IN, B_OUT); p2 = pass_tilt(L, w, t, B_OUT, c_out)
    else:
        p1 = L <= lmax(A_IN, B_OUT, w); p2 = L <= lmax(B_OUT, c_out, w)
    f2 = p1 & ~p2
    wide = w > min(B_OUT, c_out)
    return p1, p2, {
        "c_out": c_out, "tilt": tilt, "pass1": int(p1.sum()), "pass_both": int((p1 & p2).sum()),
        "fail2_given1": int(f2.sum()), "fail2_given1_pct": float(100 * f2.sum() / p1.sum()),
        "fail2_by_width": int((f2 & wide).sum()), "fail2_by_length": int((f2 & ~wide).sum()),
        "pass2_not1": int((p2 & ~p1).sum()), "pass2": int(p2.sum()),
        # 幅が2つめの先に入る物（幅 ≤ 先の幅）だけで見た、長さで止まる割合
        "pass1_fit": int((p1 & ~wide).sum()),
        "fail2_by_length_pct_of_pass1_fit": float(100 * (f2 & ~wide).sum() / (p1 & ~wide).sum()),
    }


def main():
    t0 = time.time()
    got = field_check()
    out = {"field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}}
    L, w, t = make_field()
    assert L.max() <= GAP2  # 物はどれも4m 以下（角を別々に確かめる作りの前提）

    p1, p2, m = two_corners(L, w, t)
    m["L_max"] = float(L.max()); m["gap_m"] = GAP2
    # 上限の比べ（幅0〜0.9m）
    wg = np.round(np.arange(0.0, 0.901, 0.01), 2)
    l1 = lmax(A_IN, B_OUT, wg); l2 = lmax(B_OUT, C_OUT2, wg)
    m["lmax2_minus_lmax1_max_w0_09"] = float((l2 - l1).max())
    m["stick1"] = float(l1[0]); m["stick2"] = float(l2[0])
    m["w04_1"] = float(lmax(A_IN, B_OUT, 0.4)); m["w04_2"] = float(lmax(B_OUT, C_OUT2, 0.4))
    mk = (w >= 0.9 - 1e-9) & p1 & p2
    m["pass_both_w09plus_n"] = int(mk.sum()); m["pass_both_w09plus_widths"] = [float(v) for v in np.unique(w[mk])]
    out["main"] = m
    print("main", round(time.time() - t0, 2))

    # 幅で分けた表
    by_w = []
    edges = np.round(np.arange(0.3, 1.01, 0.1), 2)
    f2 = p1 & ~p2
    for lo, hi in zip(edges[:-1], edges[1:]):
        mk = (w >= lo - 1e-9) & ((w < hi - 1e-9) if hi < 1.0 else (w <= hi + 1e-9))
        by_w.append({"w_from": float(lo), "w_to": float(hi), "n": int(mk.sum()), "pass1": int((p1 & mk).sum()),
                     "pass_both": int((p1 & p2 & mk).sum()), "fail2_given1": int((f2 & mk).sum()),
                     "fail2_given1_pct": float(100 * (f2 & mk).sum() / max((p1 & mk).sum(), 1))})
    out["by_width_bin"] = by_w

    # 確かめ：2つめの先の幅、傾けてよい場合、場の種
    rob = []
    for c in [0.8, 0.9, 1.0, 1.2]:
        rob.append({"variant": f"2つめの先の幅{c:.1f}m", **two_corners(L, w, t, c_out=c)[2]})
    rob.append({"variant": "傾けてよい（天井2.4m、2つめの先0.9m）", **two_corners(L, w, t, tilt=True)[2]})
    out["robust"] = rob
    seeds = []
    for k in range(1, 6):
        Lk, wk, tk = make_field(seed=2418 * 100 + k)
        seeds.append({"seed": 2418 * 100 + k, **two_corners(Lk, wk, tk)[2]})
    out["seeds"] = seeds
    out["seeds_fail2_pct_min"] = min(s["fail2_given1_pct"] for s in seeds)
    out["seeds_fail2_pct_max"] = max(s["fail2_given1_pct"] for s in seeds)
    sec = round(time.time() - t0, 2)

    # ---- 書き出し ----
    with open(RES / "a2418_main.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    wcsv(RES / "by_width_bin.csv", by_w)
    wcsv(RES / "robust.csv", [{k: v for k, v in r.items() if k != "tilt"} for r in rob])
    wcsv(RES / "seeds.csv", [{k: v for k, v in r.items() if k != "tilt"} for r in seeds])
    wcsv(DATA / "lmax_by_width.csv", [{"w": float(a), "lmax_corner1": float(b), "lmax_corner2": float(c)}
                                      for a, b, c in zip(wg, l1, l2)])

    # ---- 図1：幅ごとの上限（2つの角）と物 ----
    fig, ax = plt.subplots(figsize=(8.5, 4.8))
    ax.scatter(w[p1 & p2], L[p1 & p2], s=3, color=GRAY, alpha=0.6, label=f"両方の角を通れる（{int((p1 & p2).sum()):,}個）")
    ax.scatter(w[f2], L[f2], s=5, color=ORANGE, alpha=0.9, label=f"1つめは通れるが2つめで通れない（{int(f2.sum())}個）")
    ax.plot(wg, l1, color=BLUE, lw=2, label="1つめの角の上限（1.0m→1.4m）")
    ax.plot(wg, l2, color=INK, lw=2, ls="--", label="2つめの角の上限（1.4m→0.9m）")
    ax.axvline(0.9, color=GRAY, lw=0.8, ls=":")
    ax.text(0.905, 3.7, "幅0.9m\n（2つめの先の\n通路の幅）", fontsize=8.5, color=INK, va="top")
    ax.set_xlim(0.28, 1.02); ax.set_ylim(0.9, 4.1)
    ax.set_xlabel("物の幅 w（m）"); ax.set_ylabel("物の長さ L（m）")
    ax.legend(frameon=False, fontsize=8.5, loc="upper right", bbox_to_anchor=(0.86, 1.0))
    ax.set_title("2つめの角の上限は、どの幅でも1つめより短い（平らに回す）")
    save(fig, "a2418_lmax_two_corners.png", SRC + "。1つめの角で通れない物は描いていない")

    # ---- 図2：幅で分けた、1つめを通れる物の行き先 ----
    fig, ax = plt.subplots(figsize=(8.5, 4.2))
    x = np.arange(len(by_w))
    a_ = [r["pass_both"] for r in by_w]; b_ = [r["fail2_given1"] for r in by_w]
    ax.bar(x, a_, color=GRAY, width=0.6, label="両方の角を通れる")
    ax.bar(x, b_, bottom=a_, color=ORANGE, width=0.6, label="2つめで通れない")
    for xi, r in zip(x, by_w):
        ax.text(xi, r["pass1"] + 5, f"{r['fail2_given1_pct']:.1f}%", ha="center", fontsize=8.5)
    ax.set_xticks(x); ax.set_xticklabels([f"{r['w_from']:.1f}〜{r['w_to']:.1f}" for r in by_w], fontsize=9)
    ax.set_xlabel("物の幅（m）"); ax.set_ylabel("1つめの角を通れる物の数")
    ax.set_ylim(0, max(r["pass1"] for r in by_w) * 1.18)
    ax.legend(frameon=False, fontsize=9)
    ax.set_title("幅の広い物ほど、2つめの角で止まる割合が大きい")
    save(fig, "a2418_by_width.png", SRC + "。棒の上の数字は、1つめを通れる物のうち2つめで通れない割合")

    # ---- 図3：置き方を変えた確かめ ----
    fig, ax = plt.subplots(figsize=(8.5, 4.2))
    labs = [r["variant"].replace("（", "\n（") for r in rob]
    v = [r["fail2_given1_pct"] for r in rob]
    cols = [ORANGE if "0.9m" in r["variant"] and not r["tilt"] else (GREEN if r["tilt"] else LIGHT) for r in rob]
    ax.bar(np.arange(len(rob)), v, color=cols, width=0.6)
    for i, (vv, r) in enumerate(zip(v, rob)):
        ax.text(i, vv + 0.6, f"{vv:.3f}%\n（{r['fail2_given1']}/{r['pass1']:,}）", ha="center", fontsize=8.5)
    ax.set_xticks(np.arange(len(rob))); ax.set_xticklabels(labs, fontsize=8.5)
    ax.set_ylim(0, max(v) * 1.3); ax.set_ylabel("1つめを通れる物のうち2つめで通れない割合（%）")
    ax.set_title("2つめの先の幅を変える・傾けてよいとする")
    save(fig, "a2418_variants.png", SRC + "。2つめの先の幅1.0m は1つめの角（1.0m・1.4m）を入れかえた組")
    print("done", sec)


if __name__ == "__main__":
    main()
