"""2907 欲しい品の数が多い人ほど早く並ぶと置くと、でたらめに並ぶときより、列の後ろの人が買える割合は何ポイント下がるのか？（物販の個数制限）

共通の場（乱数の種 2901）の500回の催しを使う。上限は1つの品につき1人3個。
同じ3,000人を、早さの点（0.5×欲しい品の数＋左右対称の山の形の乱数、ばらつき1）の大きい順に並べ直し、でたらめの並びと比べる。
乱数は場面の種 [2907, 4]。後ろの人＝1,501〜3,000番目。買える割合＝そのうち何か1つでも買えた人の割合。
下がりを「後ろ半分にいる人が入れかわった分」と「同じ品の数の人どうしで下がった分」に分ける。
"""
import json
import time
import numpy as np
import matplotlib.pyplot as plt
from common import (make_field, buy, got_any, mean_band, q_inv, round_half_up, field_check, rounded, FIELD_EXPECTED,
                    STOCK, RES, DATA, save, BLUE, ORANGE, GRAY, INK, LIGHT, GREEN)

SRC = "出典：作成者が置いた架空の催しの物販（乱数の種 2901・2907、催し500回）"
HALF = 1500


def early_order(kinds, w=.5):
    """早さの点＝w×欲しい品の数＋山の形の乱数。大きい順に並べた人の番号［回×人］"""
    z = np.random.default_rng([2907, 4]).standard_normal(kinds.shape)
    return np.argsort(-(w * kinds + z), 1, kind="stable"), z


def reorder(x, o):
    return np.take_along_axis(x, o if x.ndim == 2 else o[:, :, None], 1)


def back(a):
    return a[:, HALF:].mean(1)


def band(v, k=100.0):
    m, lo, hi = mean_band(v); return {"mean": k * m, "lo": k * lo, "hi": k * hi}


def flat(**v):
    """催しごとの値の平均と幅（%）を、csv に並べる形にする"""
    return {k if e == "mean" else f"{k}_{e}": x for k, a in v.items() for e, x in band(a).items()}


def one_by_one(want, score, limit):
    """別の作り：早さの点の大きい人から1人ずつ買う。返り値：買えた数［もとの番号の人×品］"""
    left = [int(x) for x in STOCK]; got = np.zeros(want.shape, int)
    for n in sorted(range(len(want)), key=lambda j: -score[j]):
        for i in range(10):
            b = min(int(want[n, i]), limit, left[i]); got[n, i] = b; left[i] -= b
    return got


def hu(v, nd=2):
    """図に書く数字（四捨五入）"""
    return f"{round_half_up(v, nd):,.{nd}f}"


def main():
    t0 = time.time(); got = rounded(field_check())
    out = {"field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}}
    F = make_field(); W, K = F["want"], F["kinds"]; del F
    o, z = early_order(K); W2, K2 = reorder(W, o), reorder(K, o)
    a, b = got_any(buy(W, 3)), got_any(buy(W2, 3)); d = back(a) - back(b)

    # ---- 主な値と、下がりの分け方 ----
    Ka, Kb = K[:, HALF:], K2[:, HALF:]; A, B = a[:, HALF:], b[:, HALF:]
    rate = np.array([A[Ka == k].mean() for k in range(1, 6)])                  # でたらめのときの、品の数ごとの割合（500回をまとめた値）
    share = np.stack([(Kb == k).mean(1) for k in range(1, 6)], 1); mid = share @ rate
    out["main"] = {"random_pct": band(back(a)), "early_pct": band(back(b)), "drop_points": band(d), "drop_one_event_q10_q90": [100 * float(x) for x in q_inv(d, [.1, .9])],
                   "part_people_changed": band(back(a) - mid), "part_same_kinds": band(mid - back(b)),
                   "front_random_pct": band(a[:, :HALF].mean(1)), "front_early_pct": band(b[:, :HALF].mean(1)),
                   "all_random_pct": band(a.mean(1)), "all_early_pct": band(b.mean(1)), "all_drop_points": band(a.mean(1) - b.mean(1)),
                   "back_kinds_random": band(Ka.mean(1), 1), "back_kinds_early": band(Kb.mean(1), 1)}
    rows = []
    for k in range(1, 6):
        ha, hb = Ka == k, Kb == k; x, y = (A & ha).sum(1) / ha.sum(1), (B & hb).sum(1) / hb.sum(1); m = band(x - y)
        pos = lambda KK: float((np.nonzero(KK == k)[1] + HALF + 1).mean())
        rows.append({"kinds": k, **flat(share_random_pct=ha.mean(1), share_early_pct=hb.mean(1), random_pct=x, early_pct=y),
                     "drop_points": m["mean"], "drop_lo": m["lo"], "drop_hi": m["hi"], "zero_in_band": bool(m["lo"] <= 0 <= m["hi"]),
                     "mean_place_random": pos(Ka), "mean_place_early": pos(Kb)})
    out["by_kinds_back_half"] = rows

    # ---- 別の作りとの照らし合わせ（最初の3回） ----
    g2 = buy(W2, 3); ok = True
    for r in range(3):
        ok &= bool((one_by_one(W[r], .5 * K[r] + z[r], 3)[o[r]] == g2[r]).all())
    out["one_by_one_check"] = {"events": 3, "all_equal": ok}; del g2

    # ---- 効きと上限を変える ----
    var = []
    for w in (0, .25, .5, 1.0, 3.0):
        b2 = b if w == .5 else got_any(buy(reorder(W, early_order(K, w)[0]), 3)); t = band(back(a) - back(b2)); u = band(a.mean(1) - b2.mean(1))
        var.append({"limit": "3個", "effect": w, **flat(random_pct=back(a), early_pct=back(b2)), "drop_points": t["mean"], "drop_lo": t["lo"], "drop_hi": t["hi"], "all_drop_points": u["mean"]})
    for nm, L in (("なし", None), ("5個", 5), ("1個", 1)):
        x, y = got_any(buy(W, L)), got_any(buy(W2, L)); t = band(back(x) - back(y)); u = band(x.mean(1) - y.mean(1))
        var.append({"limit": nm, "effect": .5, **flat(random_pct=back(x), early_pct=back(y)), "drop_points": t["mean"], "drop_lo": t["lo"], "drop_hi": t["hi"], "all_drop_points": u["mean"]})
    out["variants"] = var

    # ---- 書き出し ----
    json.dump(out, open(RES / "a2907_main.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    def wcsv(path, rs):
        with open(path, "w", encoding="utf-8") as f:
            ks = list(rs[0]); f.write(",".join(ks) + "\n")
            for x in rs: f.write(",".join(f"{x[k]:.6f}" if isinstance(x[k], float) else str(x[k]) for k in ks) + "\n")
    wcsv(RES / "by_kinds.csv", rows); wcsv(RES / "variants.csv", var)
    wcsv(DATA / "runs_back_half.csv", [{"run": r + 1, "random_pct": 100 * float(back(a)[r]), "early_pct": 100 * float(back(b)[r])} for r in range(len(a))])
    pa, pb = (100 * x.reshape(len(x), 30, 100).mean((0, 2)) for x in (a, b))
    wcsv(DATA / "bought_by_place_in_line.csv", [{"from": 100 * j + 1, "to": 100 * j + 100, "random_pct": float(pa[j]), "early_pct": float(pb[j])} for j in range(30)])

    # ---- 図1：列の場所ごと ----
    fig, ax = plt.subplots(figsize=(8.5, 4.5)); x = np.arange(30) * 100 + 50; ax.axvspan(1500, 3000, color="#f3f2ee", zorder=0)
    ax.plot(x, pa, color=BLUE, lw=2, label="でたらめに並ぶ"); ax.plot(x, pb, color=ORANGE, lw=2, label="欲しい品の数が多い人ほど早く並ぶ")
    ax.text(2250, 101, "後ろ半分", ha="center", color=INK, fontsize=10); ax.set_ylim(0, 108); ax.set_xlim(0, 3000)
    ax.set_xlabel("列の番号（100人ごと）"); ax.set_ylabel("何か1つでも買えた人の割合（%）"); ax.legend(frameon=False, loc="lower left"); ax.set_title("早く並ぶ人がかたよると、後ろの人が買える割合は下がる")
    save(fig, "a2907_by_place.png", SRC + "。上限3個（1つの品につき1人の個数）、500回の平均")

    # ---- 図2：下がりの分け方 ----
    m = out["main"]; fig, ax = plt.subplots(figsize=(8.5, 4.5)); r0, m0, e0 = m["random_pct"]["mean"], 100 * float(mid.mean()), m["early_pct"]["mean"]
    ax.bar([0, 3], [r0, e0], color=[BLUE, ORANGE], width=.6); ax.bar([1], [r0 - m0], bottom=[m0], color=GRAY, width=.6); ax.bar([2], [m0 - e0], bottom=[e0], color="#f5b89d", width=.6)
    ax.plot([.3, .7], [r0, r0], color=GRAY, lw=1); ax.plot([1.3, 1.7], [m0, m0], color=GRAY, lw=1); ax.plot([2.3, 2.7], [e0, e0], color=GRAY, lw=1)
    for i, y, s in ((0, r0 + 1.5, f"{hu(r0)}%"), (3, e0 + 1.5, f"{hu(e0)}%"), (1, r0 + 1.5, f"−{hu(r0 - m0)}ポイント"), (2, m0 + 1.5, f"−{hu(m0 - e0)}ポイント")): ax.text(i, y, s, ha="center")
    ax.set_xticks(range(4)); ax.set_xticklabels(["でたらめに\n並ぶ", "後ろ半分にいる人が\n入れかわった分", "同じ品の数の人\nどうしで下がった分", "品の数が多い人\nほど早く並ぶ"]); ax.set_ylim(0, 80)
    ax.set_ylabel("後ろ半分で何か買えた人の割合（%）"); ax.set_title("下がりの半分あまりは、後ろ半分にいる人が入れかわった分")
    save(fig, "a2907_split.png", SRC + "。上限3個（1つの品につき1人の個数）、500回の平均", y=-.03)

    # ---- 図3：欲しい品の数ごと ----
    fig, ax = plt.subplots(figsize=(8.5, 4.5)); x = np.arange(1, 6); y = np.array([r["drop_points"] for r in rows]); e = np.array([r["drop_hi"] - r["drop_points"] for r in rows])
    ax.bar(x, y, color=[GRAY if r["zero_in_band"] else ORANGE if r["drop_points"] > 0 else BLUE for r in rows], width=.55); ax.errorbar(x, y, yerr=e, fmt="none", ecolor=INK, capsize=4, lw=1.2); ax.axhline(0, color=INK, lw=.8)
    for r, xx, yy, ee in zip(rows, x, y, e):
        s = "幅に0が入る\n（言えない）" if r["zero_in_band"] else hu(yy).replace("-", "−"); up = yy > 0 or r["zero_in_band"]
        ax.text(xx, (max(yy, 0) + ee + .25) if up else yy - ee - .25, s, ha="center", va="bottom" if up else "top", fontsize=10)
    ax.set_xticks(x); ax.set_xticklabels([f"{k}種" for k in x]); ax.set_ylim(-3, 10.2); ax.set_xlabel("欲しい品の数"); ax.set_ylabel("買えた割合の下がり（ポイント）")
    ax.set_title("後ろ半分の、同じ品の数の人どうしで比べた下がり")
    save(fig, "a2907_by_kinds.png", SRC + "。上限3個（1つの品につき1人の個数）。マイナスは上がったこと、縦の線は95%の幅")
    print("done", round(time.time() - t0, 1))


if __name__ == "__main__":
    main()
