"""2848 1つの関門で締め時刻の前後5分に通る人は何人で、締め時刻を5分ずらすと止められる人は何人動くのか？（関門の時刻）

共通の場（乱数の種2841、催し200回）。1つの関門の締め時刻だけを5分遅く・早くし、その関門で止められる人と、
途中で止められる人の合計（関門1〜5）の動きを、同じ人の進み方で数える。作り直しは種 284801〜284803。
"""
import json
import time
import numpy as np
import matplotlib.pyplot as plt
import common as c

R = c.round_half_up
SRC = "出典：作成者が置いた架空の長い距離の催し（記事2848、共通の場の乱数の種 2841）"
POS, CLOSE = c.base_setting()
N, EV = c.N_ENTRY, c.N_EVENT


def st(x, nd=4):
    """催しごとの値の平均・平均の標準誤差・10%点・90%点・最小・最大"""
    x = np.asarray(x, dtype=float)
    return {"mean": R(x.mean() + 0.0, nd), "se": R(x.std(ddof=1) / np.sqrt(len(x)), nd), "q10": R(c.q_inv(x, .1), nd),
            "q90": R(c.q_inv(x, .9), nd), "min": R(x.min() + 0.0, nd), "max": R(x.max(), nd)}


def wcsv(path, rows):
    ks = list(rows[0].keys())
    with open(path, "w", encoding="utf-8") as f:
        f.write(",".join(ks) + "\n")
        for x in rows:
            f.write(",".join(str(x[k]) for k in ks) + "\n")


def whisk(ax, x, s, horizontal=False, color=None):
    """10%点〜90%点のひげ"""
    lo, hi = s["mean"] - s["q10"], s["q90"] - s["mean"]
    k = {"xerr" if horizontal else "yerr": [[max(lo, 0)], [max(hi, 0)]]}
    a = (s["mean"], x) if horizontal else (x, s["mean"])
    ax.errorbar(*a, **k, color=color or c.INK, capsize=3, lw=1.2, fmt="none")


def head(t0):
    got = c.field_check()
    assert got == c.FIELD_EXPECTED
    print("field ok", round(time.time() - t0, 1), flush=True)
    return {"field_check": {"expected": c.FIELD_EXPECTED, "got": got, "all_equal": got == c.FIELD_EXPECTED}}

MIN = np.arange(-10, 11)
KEYS = ["before", "after", "later_gate", "later_mid", "later_late", "later_finish", "earlier_gate", "earlier_mid", "earlier_late", "earlier_finish"]


def counts(T, close):
    return np.bincount(c.judge(T, close), minlength=7)


def shifted(g, sec):
    cl = CLOSE.copy(); cl[g] += sec
    return cl


def table(kw, w=300, seed=c.FIELD_SEED, ev=EV, extra=None):
    a = np.zeros((ev, 5, len(KEYS)))
    for r in range(ev):
        T = c.pass_times(c.draw(r, seed=seed), POS, **kw); s = c.judge(T, CLOSE); n0 = np.bincount(s, minlength=7)
        for g in range(5):
            b = T[g] - CLOSE[g]; arr = s >= g; row = [(arr & (b > -w) & (b <= 0)).sum(), (arr & (b > 0) & (b <= w)).sum()]
            for sh in (w, -w):
                d = counts(T, shifted(g, sh)) - n0; row += [d[g], d[:5].sum(), d[5], d[6]]
            a[r, g] = row
        if extra is not None:
            extra(T, s, n0, r)
    return a


def pack(a):
    return [{"gate": g + 1, **{k: st(a[:, g, i]) for i, k in enumerate(KEYS)}} for g in range(5)]


def main():
    t0 = time.time(); out = head(t0)
    dest = np.zeros((EV, 7)); orig = np.zeros((EV, 7)); curve = np.zeros((EV, len(MIN), 3)); allg = np.zeros((EV, 2, 7)); catch = np.zeros((EV, 4)); sec2 = np.zeros((EV, 2)); mins = np.zeros((EV, 20, 2)); same = np.zeros(EV, bool)

    def extra(T, s, n0, r):
        b = T[0] - CLOSE[0]; near_a = (b > 0) & (b <= 300); near_b = (b > -300) & (b <= 0)
        # 5分遅くして新しく関門1を通れた人が、そのあとどこで終わるか／5分早くして新しく止められた人は、もとはどこで終わっていたか
        dest[r] = np.bincount(c.judge(T, shifted(0, 300))[near_a], minlength=7); orig[r] = np.bincount(s[near_b], minlength=7)
        for i, m in enumerate(MIN):
            d = counts(T, shifted(0, int(m) * 60)) - n0; curve[r, i] = d[0], d[:5].sum(), d[6]
        for i, m in enumerate((300, -300)):           # 関門1〜5の締めを全部ずらす（ゴールは同じ）
            cl = CLOSE.copy(); cl[:5] += m; allg[r, i] = counts(T, cl) - n0
        ok2 = T[1] <= CLOSE[1]; catch[r] = (near_a & ok2).sum(), near_a.sum(), (near_b & ok2).sum(), near_b.sum()
        leg = (T[1] - T[0]) / 60 / (POS[1] - POS[0]); sec2[r] = leg[near_a].mean(), leg[near_b].mean()
        k = np.floor((b - 1) / 60).astype(int) + 10   # 締めの前後10分を1分ごと（0秒は前に入る）
        for i in range(20):
            z = k == i; mins[r, i] = z.sum(), (z & (T[1:5] <= CLOSE[1:5, None]).all(0)).sum()
        # 作りどおりの確かめ：後ろの関門を全部通れる人の数＝合計の動き
        rest = (T[1:5] <= CLOSE[1:5, None]).all(0)
        same[r] = (near_a & rest).sum() == -curve[r, 15, 1] and (near_b & rest).sum() == curve[r, 5, 1]

    A = table({}, extra=extra); out["main"] = pack(A); G1 = out["main"][0]
    out["checks"] = {"later_gate_equals_after": bool((A[:, :, 2] == -A[:, :, 1]).all()), "earlier_gate_equals_before": bool((A[:, :, 6] == A[:, :, 0]).all()), "mid_change_equals_people_who_pass_gates2to5": bool(same.all())}
    pct = lambda v: [R(x / v.sum() * 100, 4) for x in v.mean(0) * len(v)]
    b, f = A[:, 0, 0], A[:, 0, 1]
    out["gate1_both"] = {"before_plus_after": st(b + f), "ratio_before_after": R(b.sum() / f.sum(), 4)}
    out["gate1_later_dest"] = {"n": [R(x, 4) for x in dest.mean(0)], "pct": pct(dest)}
    out["gate1_earlier_orig"] = {"n": [R(x, 4) for x in orig.mean(0)], "pct": pct(orig)}
    mb, ma = A[:, 0, 7], -A[:, 0, 3]
    out["gate1_asymmetry"] = {"mid_change_ratio": R(mb.sum() / ma.sum(), 4), "size_diff": st(mb - ma), "people_ratio": R(b.sum() / f.sum(), 4),
                              "later_share_moving_mid_pct": R(ma.sum() / f.sum() * 100, 4), "later_share_event": st(ma / f * 100), "earlier_share_moving_mid_pct": R(mb.sum() / b.sum() * 100, 4), "earlier_share_event": st(mb / b * 100),
                              "share_ratio": R((mb.sum() / b.sum()) / (ma.sum() / f.sum()), 4)}
    out["gate2_pass"] = {"after_group_pct": R(catch[:, 0].sum() / catch[:, 1].sum() * 100, 4), "before_group_pct": R(catch[:, 2].sum() / catch[:, 3].sum() * 100, 4),
                         "after_group_leg2_min_per_km": R(sec2[:, 0].mean(), 4), "before_group_leg2_min_per_km": R(sec2[:, 1].mean(), 4)}
    out["all_gates_shift"] = {nm: {"mid": st(allg[:, i, :5].sum(1)), "late": st(allg[:, i, 5]), "finish": st(allg[:, i, 6])} for i, nm in enumerate(("later", "earlier"))}
    out["gate1_curve"] = [{"shift_min": int(m), "gate1": st(curve[:, i, 0]), "mid": st(curve[:, i, 1]), "finish": st(curve[:, i, 2])} for i, m in enumerate(MIN)]
    out["gate1_by_minute"] = [{"from_min": i - 10, "to_min": i - 9, "n": R(mins[:, i, 0].mean(), 4), "pass_rest_n": R(mins[:, i, 1].mean(), 4), "pass_rest_pct": R(mins[:, i, 1].sum() / mins[:, i, 0].sum() * 100, 4)} for i in range(20)]
    print("main", round(time.time() - t0, 1), flush=True)
    rob = []
    for nm, kw, w in [("5分（主な比べ）", None, 300), ("2分", {}, 120), ("10分", {}, 600), ("5分・遅くなる人4割", {"slow_share": .4}, 300), ("5分・1kmごとの上下2%", {"walk_sd": .02}, 300)]:
        v = out["main"] if kw is None else pack(table(kw, w))
        for x in v:
            rob.append({"variant": nm, "gate": x["gate"], "before": x["before"]["mean"], "after": x["after"]["mean"], **{f"{k}_{q}": x[k][q] for k in ("later_mid", "earlier_mid") for q in ("mean", "se", "q10", "q90")}, "later_finish": x["later_finish"]["mean"], "earlier_finish": x["earlier_finish"]["mean"]})
        print(nm, round(time.time() - t0, 1), flush=True)
    out["robust"] = rob; out["remake"] = []
    for k in (1, 2, 3):
        x = pack(table({}, seed=284800 + k, ev=100))[0]; out["remake"].append({"seed": 284800 + k, "events": 100, **{q: x[q]["mean"] for q in ("before", "after", "later_mid", "earlier_mid")}})
    json.dump(out, open(c.RES / "a2848_main.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    wcsv(c.RES / "robust.csv", rob)
    wcsv(c.DATA / "gate1_curve.csv", [{"shift_min": x["shift_min"], **{f"{k}_{q}": x[k][q] for k in ("gate1", "mid", "finish") for q in ("mean", "q10", "q90")}} for x in out["gate1_curve"]])
    wcsv(c.DATA / "gate1_by_minute.csv", out["gate1_by_minute"])
    wcsv(c.DATA / "events_gate1.csv", [{"event": r + 1, **{k: int(A[r, 0, i]) for i, k in enumerate(KEYS)}} for r in range(EV)])
    save = lambda f_, n, t: c.save(f_, n, SRC + t, y=-.03); sg = lambda v, d=1: ("+" if v > 0 else "−" if v < 0 else "") + f"{abs(R(v, d)):,}"

    # 図1：関門1と合計の動き
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.4), sharey=True)
    for ax, k, tt in zip(axes, ("later", "earlier"), ("関門1の締めを5分遅くする", "関門1の締めを5分早くする")):
        for i, (q, col) in enumerate((("gate", c.LIGHT), ("mid", c.BLUE), ("finish", c.GREEN))):
            s = G1[f"{k}_{q}"]; ax.bar(i, s["mean"], .6, color=col); whisk(ax, i, s); v = s["mean"]
            ax.text(i, s["q90"] + 12 if v > 0 else s["q10"] - 12, sg(v, 3) + "人", ha="center", va="bottom" if v > 0 else "top", fontsize=9.5)
        ax.axhline(0, color=c.INK, lw=.8); ax.set_xticks(range(3)); ax.set_xticklabels(["関門1で\n止められる人", "途中で止められる\n人の合計", "間に合う人"], fontsize=9.5); ax.set_title(tt, fontsize=12)
    axes[0].set_ylim(-430, 560); axes[0].set_ylabel("人数の動き（人）"); fig.suptitle("どの関門も一定の速さで締めるこの場では、遅くしても合計はほとんど減らず、早くすると大きく増える", y=1.0); fig.tight_layout()
    save(fig, "a2848_later_vs_earlier.png", "。棒は200回の平均、ひげは催しごとの値の10%点〜90%点")

    # 図2：新しく通れた人・新しく止められた人の行き先
    fig, ax = plt.subplots(figsize=(9.6, 3.4)); cols = {1: "#f6b79c", 2: "#f0976f", 3: c.ORANGE, 4: "#b94a1f", 5: c.GREEN, 6: c.LIGHT}; labs = {1: "関門2で止まる", 2: "関門3で止まる", 3: "関門4で止まる", 4: "関門5で止まる", 5: "ゴールに遅れる", 6: "ゴールに間に合う"}
    left = np.zeros(2)
    for j in (1, 2, 3, 4, 5, 6):
        v = np.array([out["gate1_later_dest"]["pct"][j], out["gate1_earlier_orig"]["pct"][j]]); ax.barh([0, 1], v, .55, left=left, color=cols[j], label=labs[j])
        for i in (0, 1):
            if v[i] > 3: ax.text(left[i] + v[i] / 2, i, f"{R(v[i], 1)}", ha="center", va="center", fontsize=9, color="white" if j == 4 else c.INK)
        left += v
    ax.set_yticks([0, 1]); ax.set_yticklabels([f"5分遅くして新しく関門1を\n通れた{R(G1['after']['mean'], 1)}人のその後", f"5分早くして新しく止められた\n{R(G1['before']['mean'], 1)}人の、ずらす前の終わり方"], fontsize=9); ax.invert_yaxis(); ax.set_xlim(0, 100); ax.set_xlabel("割合（%）")
    ax.legend(frameon=False, ncol=3, fontsize=8.5, loc="upper center", bbox_to_anchor=(.4, -.22)); ax.set_title("動いた人が、後ろの関門を通れる人かどうかが違う")
    c.save(fig, "a2848_where_they_end.png", SRC + "。200回の人数を足した割合。3%以下は数字を省いた", y=-.25)

    # 図3：ずらす分を1分ごとに
    fig, ax = plt.subplots(figsize=(8.8, 4.5))
    for k, col, lab in (("gate1", c.GRAY, "関門1で止められる人"), ("mid", c.BLUE, "途中で止められる人の合計（関門1〜5）")):
        q = out["gate1_curve"]; ax.fill_between(MIN, [x[k]["q10"] for x in q], [x[k]["q90"] for x in q], color=col, alpha=.2, lw=0); ax.plot(MIN, [x[k]["mean"] for x in q], "o-", ms=4, color=col, label=lab)
    ax.axhline(0, color=c.INK, lw=.8); ax.axvline(0, color=c.INK, lw=.8); ax.set_xticks(MIN[::2]); ax.set_xticklabels([f"{abs(m)}分早く" if m < 0 else (f"{m}分遅く" if m else "0") for m in MIN[::2]], fontsize=8.5)
    ax.set_ylabel("ずらす前からの動き（人）"); ax.legend(frameon=False); ax.set_title("合計は、早くする側では大きく増え、遅くする側では動きが止まる")
    save(fig, "a2848_shift_curve.png", "。線は200回の平均、帯は催しごとの値の10%点〜90%点")
    print("done", round(time.time() - t0, 1))


if __name__ == "__main__":
    main()
