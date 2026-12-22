"""2980 別の窓口に並んでしまう人が5%いて並び直すと、待ちの平均は何分延びるのか？（受付の窓口）

共通の場（場の種2973）で、5%の人が別の窓口に並び、前まで来て10秒で違うと分かり、正しい窓口の最後に並び直す。
だれが間違えるか・どの窓口に並ぶかは場面の乱数 [2980, 4]。待ち＝来てから、正しい窓口で受付が始まるまで。
"""
import heapq
import json
import numpy as np
import matplotlib.pyplot as plt
from common import *

SRC = "出典：作成者が置いた架空の催しの受付（記事2980、乱数の種 2973・2980）"
M = 60.0


def band(v):
    """催しごとの値：平均、平均の幅（±1.96×標準偏差÷√回数）、1回の催しの振れ（10%点〜90%点）"""
    m, lo, hi = mean_band(v)
    return {"mean": m, "lo": lo, "hi": hi, "q10": float(q_inv(v, .1)), "q90": float(q_inv(v, .9))}


def rband(fn, *cols):
    """1,000回の平均どうしの割り算と、催しを束にした引き直しの幅"""
    m, lo, hi = boot_band(fn, *cols)
    return {"mean": m, "lo": lo, "hi": hi}


def wcsv(folder, name, rows):
    ks = list(rows[0])
    with open(folder / name, "w", encoding="utf-8") as f:
        f.write(",".join(ks) + "\n")
        for r in rows:
            f.write(",".join(f"{r[k]:.6f}" if isinstance(r[k], float) else str(r[k]) for k in ks) + "\n")


def flat(name, **bands):
    """幅つきの値を、csv の1行に平らに並べる"""
    r = {"setting": name}
    for k, b in bands.items():
        for z in ("mean", "lo", "hi"):
            r[f"{k}_{z}"] = b[z]
    return r


def err(b):
    return [[b["mean"] - b["lo"]], [b["hi"] - b["mean"]]]


def finish(out, name):
    with open(RES / name, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)


def checked():
    got = rounded(field_check())
    assert got == FIELD_EXPECTED
    return {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}


def run_once(arr, own, first, svc, k, check):
    """1回の催しを、窓口に着いた順に追う。返り値：待ち（秒）と、違うと分かって並び直した時刻までの長さ（秒、間違えていない人は0）"""
    free = [0.0] * k; n = len(arr); wait = [0.0] * n; lost = [0.0] * n
    q = [(arr[i], i, first[i], first[i] != own[i]) for i in range(n)]; heapq.heapify(q)
    while q:
        t, i, w, bad = heapq.heappop(q); st = t if t > free[w] else free[w]
        if bad:
            free[w] = st + check; lost[i] = st + check - arr[i]; heapq.heappush(q, (st + check, i, own[i], False))
        else:
            wait[i] = st - arr[i]; free[w] = st + svc[i]
    return wait, lost


def run_all(F, own, k, share, check):
    own = own.astype(int); g = np.random.default_rng([2980, 4]); bad = g.random(own.shape) < share
    to = (own + 1 + np.minimum((g.random(own.shape) * (k - 1)).astype(int), k - 2)) % k
    first = np.where(bad, to, own)
    R = [run_once(a.tolist(), o.tolist(), f.tolist(), s.tolist(), k, check) for a, o, f, s in zip(F["arr"], own, first, F["svc"])]
    return np.array([x[0] for x in R]), np.array([x[1] for x in R]), bad


def part(W, m):
    """m に入る人だけの、催しごとの待ちの平均（分）"""
    return (W * m).sum(1) / m.sum(1) / M


def summary(F, own, k, share, check, w0):
    W, lost, bad = run_all(F, own, k, share, check); d = (W - w0).mean(1) / M; D = W - w0
    return {"before": band(w0.mean(1) / M), "after": band(W.mean(1) / M), "longer": band(d),
            "wrong_before": band(part(w0, bad)), "wrong_after": band(part(W, bad)), "wrong_longer": band(part(W, bad) - part(w0, bad)),
            "others_before": band(part(w0, ~bad)), "others_after": band(part(W, ~bad)), "others_longer": band(part(W, ~bad) - part(w0, ~bad)),
            "until_found": band(part(lost, bad)), "after_found": band(part(W - lost, bad)), "max_before": band(w0.max(1) / M), "max_after": band(W.max(1) / M), "max_longer": band((W.max(1) - w0.max(1)) / M),
            "wrong_people": band(bad.sum(1)), "wrong_part_pct": rband(lambda x, y: 100 * x / y, (D * bad).sum(1), D.sum(1))}, d


def main():
    out = {"field_check": checked()}
    F = make_field(); row = F["row"]; w0 = serve_lines(F["arr"], row, F["svc"], 10)[0]
    # 間違える人がいないとき、1人ずつ追う作りが窓口ごとの作りと同じになるか
    z = run_all({k: v[:60] for k, v in F.items()}, row[:60], 10, 0., 10.)[0]
    out["no_mistake_max_gap_sec"] = float(abs(z - w0[:60]).max())
    A, d = summary(F, row, 10, .05, 10., w0); out["main"] = A

    var = []
    def add(name, B, **kw): var.append({**flat(name, **B), **kw})
    add("主な場（5%・10秒・窓口10）", A, share_pct=5, check_sec=10)
    S = {}
    for q, c in ((.05, 0.), (.05, 20.), (.1, 10.), (.2, 10.)):
        S[q, c] = summary(F, row, 10, q, c, w0)[0]; add(f"{round(q * 100)}%・{c:.0f}秒・窓口10", S[q, c], share_pct=round(q * 100), check_sec=int(c))
    r6 = best_cut(6)[row]; add("5%・10秒・頭の音で窓口6", summary(F, r6, 6, .05, 10., serve_lines(F["arr"], r6, F["svc"], 6)[0])[0], share_pct=5, check_sec=10)
    dg = F["num"] % 10; add("5%・10秒・下1桁で窓口10", summary(F, dg, 10, .05, 10., serve_lines(F["arr"], dg, F["svc"], 10)[0])[0], share_pct=5, check_sec=10)
    out["variants"] = var; wcsv(RES, "variants.csv", var)

    remade = []
    for sd in (298001, 298002, 298003):
        G = make_field(sd); B, _ = summary(G, G["row"], 10, .05, 10., serve_lines(G["arr"], G["row"], G["svc"], 10)[0])
        remade.append({"seed": sd, **{k: x for k, x in flat("", longer=B["longer"], wrong_longer=B["wrong_longer"], others_longer=B["others_longer"], wrong_part_pct=B["wrong_part_pct"]).items() if k != "setting"}})
    out["remade_fields"] = remade; wcsv(RES, "remade_fields.csv", remade)
    wcsv(DATA, "longer_per_run.csv", [{"run": i + 1, "longer_min": float(x)} for i, x in enumerate(d)])
    finish(out, "a2980_main.json")

    # ---- 図 ----
    fig, ax = plt.subplots(figsize=(8, 4.4))
    for k, (key, lb) in enumerate((("longer", "全員\n（2,000人）"), ("wrong_longer", "間違えた人\n（約5%）"), ("others_longer", "間違えていない人\n（約95%）"))):
        b = A[key]; ax.bar(k, b["mean"], .55, color=PURPLE, hatch="//", edgecolor="white", label="間違えて並び直す人が5%いるとき" if k == 0 else None); ax.errorbar(k, b["mean"], err(b), color=INK, capsize=4, lw=1.2)
        ax.text(k, b["hi"] + .07, f"+{round_half_up(b['mean'], 3):.3f}分", ha="center", fontsize=11)
    ax.set_xticks(range(3)); ax.set_xticklabels(["全員\n（2,000人）", "間違えた人\n（約5%）", "間違えていない人\n（約95%）"]); ax.set_ylim(0, 3.4)
    ax.set_ylabel("待ちの平均の延び（分）"); ax.legend(frameon=False, loc="upper right", fontsize=9.5); ax.set_title("全員の平均では小さい延びが、間違えた人に集まっている")
    save(fig, "a2980_longer_by_group.png", SRC + "。間違える人がいないときの同じ人の待ちとの差。黒い線は平均の幅")

    fig, ax = plt.subplots(figsize=(8, 4.4)); L = [A, S[.1, 10.], S[.2, 10.]]; ys = [b["after"]["mean"] for b in L]; y0 = A["before"]["mean"]
    ax.axhline(y0, color=BLUE, lw=2, label="間違える人がいない"); ax.plot([0, 5, 10, 20], [y0] + ys, color=PURPLE, ls="--", lw=2, zorder=1)
    ax.plot([5, 10, 20], ys, "s", color=PURPLE, ms=8, label="間違えて並び直す人がいる")
    ax.errorbar([5, 10, 20], ys, [[b["after"]["mean"] - b["after"]["lo"] for b in L], [b["after"]["hi"] - b["after"]["mean"] for b in L]], fmt="none", ecolor=INK, capsize=4, lw=1.2)
    for a, b in zip((5, 10, 20), L): ax.text(a, b["after"]["mean"] + .13, f"{round_half_up(b['after']['mean'], 2):.2f}分\n（+{round_half_up(b['longer']['mean'], 2):.2f}分）", ha="center", va="bottom", fontsize=10)
    ax.text(.2, y0 - .1, f"{round_half_up(y0, 2):.2f}分", va="top", fontsize=10); ax.set_xticks([0, 5, 10, 20]); ax.set_xticklabels(["0%", "5%", "10%", "20%"]); ax.set_xlim(-.6, 22); ax.set_ylim(0, 5.2)
    ax.set_xlabel("間違える人の割合"); ax.set_ylabel("待ちの平均（分）"); ax.legend(frameon=False, loc="lower right", fontsize=9.5); ax.set_title("待ちの平均の延びは、間違える人の割合にほぼ比例する")
    save(fig, "a2980_by_share.png", SRC + "。違うと分かるまで10秒、窓口10、1,000回の平均。黒い線は平均の幅")

    fig, axes = plt.subplots(1, 2, figsize=(9, 4.2), sharey=True); T = [S[.05, 0.], A, S[.05, 20.]]
    for ax, key, tt in ((axes[0], "longer", "全員"), (axes[1], "others_longer", "間違えていない人")):
        for k, b in enumerate(T):
            q = b[key]; ax.bar(k, q["mean"], .55, color=PURPLE, hatch="//", edgecolor="white", label="間違える人が5%いるとき" if k == 0 else None); ax.errorbar(k, q["mean"], err(q), color=INK, capsize=4, lw=1.2)
            v = round_half_up(q["mean"], 3); ax.text(k, q["hi"] + .012 if v > 0 else q["lo"] - .012, f"{v:+.3f}分".replace("-", "−"), ha="center", va="bottom" if v > 0 else "top", fontsize=10)
        ax.axhline(0, color=INK, lw=1, ls=":"); ax.set_xticks(range(3)); ax.set_xticklabels(["0秒", "10秒", "20秒"]); ax.set_xlabel("前まで来て、違うと分かるまで"); ax.set_title(tt, fontsize=12)
    axes[0].set_ylabel("待ちの平均の延び（分）"); axes[0].set_ylim(-.13, .46); axes[0].legend(frameon=False, loc="upper left", fontsize=9.5)
    fig.suptitle("分かるまでの時間が0なら、間違えていない人はわずかに短くなる", y=1.02)
    save(fig, "a2980_by_check_sec.png", SRC + "。窓口10、1,000回の平均。黒い線は平均の幅", y=-.04)


if __name__ == "__main__":
    main()
