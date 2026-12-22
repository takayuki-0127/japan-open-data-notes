"""2846 関門で止められた人を除いてゴールのタイムを平均すると、全員がゴールまで行ったときの平均より何分速く見えるのか？（関門の時刻）

共通の場（乱数の種2841、催し200回）。関門1〜5で止められた人を除き、ゴールに遅れた人は入れた平均を、
関門がなく全員が最後まで行ったとしたときの平均と、催しごとに比べる。作り直しは種 284601〜284603。
"""
import json
import time
import numpy as np
import matplotlib.pyplot as plt
import common as c

R = c.round_half_up
SRC = "出典：作成者が置いた架空の長い距離の催し（記事2846、共通の場の乱数の種 2841）"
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

COLS = ["all", "kept", "in_time", "stopped", "med_all", "med_kept", "stopped_n", "late_n", "goal_line_only", "over_limit_n", "stopped_would_make_n"]
EDGE = np.arange(120, 901, 10)


def table(kw, close=CLOSE, seed=c.FIELD_SEED, ev=EV, hist=None):
    a = []
    for r in range(ev):
        T = c.pass_times(c.draw(r, seed=seed), POS, **kw); s = c.judge(T, close); g = T[-1] / 60; kept = s >= 5; ok = T[-1] <= close[-1]
        a.append([g.mean(), g[kept].mean(), g[s == 6].mean(), g[s < 5].mean(), np.median(g), np.median(g[kept]), (~kept).sum(), (s == 5).sum(),
                  g[ok].mean(), (~ok).sum(), (~kept & ok).sum()])
        if hist is not None:
            for i, sel in enumerate((s == 6, s == 5, s < 5)):
                hist[i] += np.histogram(g[sel], bins=EDGE)[0]
    return np.array(a)


def pack(a):
    q = {k: a[:, i] for i, k in enumerate(COLS)}
    return {"mean": {k: R(v.mean(), 4) for k, v in q.items()}, "diff_kept": st(q["all"] - q["kept"]), "diff_kept_pct": st((1 - q["kept"] / q["all"]) * 100),
            "diff_in_time": st(q["all"] - q["in_time"]), "diff_median": st(q["med_all"] - q["med_kept"]), "diff_goal_line_only": st(q["all"] - q["goal_line_only"])}


def main():
    t0 = time.time(); out = head(t0); H = np.zeros((3, len(EDGE) - 1))
    lim = lambda h: c.flat_close(POS, limit_min=h * 60)
    A = table({}, hist=H); out["main"] = pack(A); q = {k: A[:, i] for i, k in enumerate(COLS)}
    share = q["stopped_n"] / N
    out["identity"] = {"text": "差＝止められた人の割合×（止められた人が最後まで行ったときの平均−残った人の平均）", "stopped_share_pct": R(share.mean() * 100, 4),
                       "gap_stopped_minus_kept_min": st(q["stopped"] - q["kept"]), "holds_within_1e-9": float(f"{np.abs(q['all'] - q['kept'] - share * (q['stopped'] - q['kept'])).max():.1e}") < 1e-9}
    out["kept_over_limit"] = {"late_n": st(q["late_n"]), "late_share_of_kept_pct": R((q["late_n"] / (N - q["stopped_n"])).mean() * 100, 4),
                              "over_limit_all_n": st(q["over_limit_n"]), "late_share_of_over_limit_pct": R(q["late_n"].sum() / q["over_limit_n"].sum() * 100, 4), "stopped_would_make_n": st(q["stopped_would_make_n"])}
    out["gates_vs_goal_line"] = {"gates_diff": out["main"]["diff_kept"], "goal_line_only_diff": out["main"]["diff_goal_line_only"], "goal_line_minus_gates": st(q["kept"] - q["goal_line_only"])}
    print("main", round(time.time() - t0, 1), flush=True)

    conds = [("主な比べ", None, None), ("遅くなる人0", {"slow_share": 0}, CLOSE), ("遅くなる人4割", {"slow_share": .4}, CLOSE), ("ばらつき0.216", {"pace_sig": .216}, CLOSE),
             ("制限時間5.5時間", {}, lim(5.5)), ("制限時間6.5時間", {}, lim(6.5)), ("全員の1kmの時間が5%長い", {"pace_mean": 7.35}, CLOSE)]
    rob = []; full = {}
    for nm, kw, cl in conds:
        a = A if kw is None else table(kw, cl); v = full[nm] = pack(a); m = v["mean"]; d = v["diff_kept"]
        rob.append({"variant": nm, "all_min": m["all"], "kept_min": m["kept"], "diff_min": d["mean"], "se": d["se"], "q10": d["q10"], "q90": d["q90"], "diff_in_time_min": v["diff_in_time"]["mean"], "diff_median_min": v["diff_median"]["mean"], "stopped_n": m["stopped_n"], "late_n": m["late_n"]})
        if "5%" in nm:
            out["pace_plus5pct"] = {"all_from_to": [out["main"]["mean"]["all"], m["all"]], "kept_from_to": [out["main"]["mean"]["kept"], m["kept"]], "all_up": st(a[:, 0] - A[:, 0]), "kept_up": st(a[:, 1] - A[:, 1]),
                                    "kept_up_share_pct": R((a[:, 1] - A[:, 1]).mean() / (a[:, 0] - A[:, 0]).mean() * 100, 4), "stopped_n_from_to": [out["main"]["mean"]["stopped_n"], m["stopped_n"]]}
        print(nm, round(time.time() - t0, 1), flush=True)
    out["robust"] = rob
    out["remake"] = [{"seed": 284600 + k, "events": 100, "diff_kept": pack(table({}, seed=284600 + k, ev=100))["diff_kept"]} for k in (1, 2, 3)]
    out["hist_outside"] = R(EV * N - H.sum(), 0)

    json.dump(out, open(c.RES / "a2846_main.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    wcsv(c.RES / "robust.csv", rob)
    wcsv(c.DATA / "goal_time_hist.csv", [{"from_min": int(EDGE[i]), "to_min": int(EDGE[i + 1]), "in_time": R(H[0, i] / EV, 3), "late": R(H[1, i] / EV, 3), "stopped": R(H[2, i] / EV, 3)} for i in range(len(EDGE) - 1)])
    wcsv(c.DATA / "events.csv", [{"event": r + 1, "all_min": R(A[r, 0], 4), "kept_min": R(A[r, 1], 4), "diff_min": R(A[r, 0] - A[r, 1], 4), "stopped_n": int(A[r, 6]), "late_n": int(A[r, 7])} for r in range(EV)])
    save = lambda f, n, t: c.save(f, n, SRC + t, y=-.03); M = out["main"]["mean"]

    # 図1：ゴールの時刻の山と、2つの平均
    fig, axes = plt.subplots(2, 1, figsize=(9, 6.6)); x = (EDGE[:-1] + EDGE[1:]) / 2; h = H / EV
    for ax in axes:
        ax.bar(x, h[0], 9.4, color=c.LIGHT, label="間に合った人"); ax.bar(x, h[1], 9.4, bottom=h[0], color=c.GREEN, label="ゴールに遅れた人（平均に入る）")
        ax.bar(x, h[2], 9.4, bottom=h[0] + h[1], color=c.ORANGE, label="途中で止められた人（平均から抜ける）"); ax.set_ylabel("1回平均の人数（人）")
    ax = axes[0]; ax.set_xlim(140, 560); ax.set_ylim(0, 450)
    ax.axvline(M["all"], color=c.INK, lw=1.4); ax.axvline(M["kept"], color=c.BLUE, lw=1.4)
    ax.text(M["all"] + 3, 415, f"全員の平均 {R(M['all'], 2)}分", fontsize=9); ax.text(M["kept"] - 3, 415, f"除いた平均 {R(M['kept'], 2)}分", fontsize=9, ha="right", color=c.BLUE)
    ax.legend(frameon=False, fontsize=9, loc="center right"); ax.set_title("止められた人を除くと、遅い側が抜けて平均が速く見える")
    ax = axes[1]; ax.set_xlim(300, 560); ax.set_ylim(0, 140); ax.axvline(360, color=c.INK, ls="--", lw=1); ax.text(362, 130, "ゴールの制限時間360分", fontsize=9)
    ax.set_title("300分から先を大きく見たもの", fontsize=11); ax.set_xlabel("関門がなく全員が最後まで行ったとしたときの、ゴールの時刻（分、10分ごと）"); fig.tight_layout()
    save(fig, "a2846_goal_times.png", "。200回の平均。560分より後の人は描いていない")

    # 図2：置き方ごとの差
    fig, ax = plt.subplots(figsize=(8.6, 4.2))
    for i, b in enumerate(rob):
        s = full[b["variant"]]["diff_kept"]; ax.barh(i, s["mean"], .6, color=c.BLUE if i == 0 else c.LIGHT); whisk(ax, i, s, True); ax.text(s["q90"] + .3, i, f"{R(s['mean'], 2)}分", va="center", fontsize=9)
    ax.set_yticks(range(len(rob))); ax.set_yticklabels([b["variant"] for b in rob], fontsize=9); ax.invert_yaxis(); ax.set_xlim(0, 24)
    ax.set_xlabel("全員の平均−止められた人を除いた平均（分）"); ax.set_title("どの置き方でも、除いた平均のほうが速く見える")
    save(fig, "a2846_diff_by_setting.png", "。棒は200回の平均、ひげは催しごとの値の10%点〜90%点")

    # 図3：全員が5%遅い場
    P = out["pace_plus5pct"]; fig, ax = plt.subplots(figsize=(7.4, 4.2))
    for k, col, lab, up in (("all_from_to", c.INK, "全員が最後まで行ったとき", P["all_up"]), ("kept_from_to", c.BLUE, "止められた人を除いた平均", P["kept_up"])):
        v = P[k]; ax.plot([0, 1], v, "o-", color=col); ax.text(-.04, v[0], f"{R(v[0], 2)}分", ha="right", va="center", fontsize=9, color=col)
        ax.text(1.04, v[1], f"{R(v[1], 2)}分（+{R(up['mean'], 2)}分）\n{lab}", va="center", fontsize=9, color=col)
    ax.set_xlim(-.35, 1.9); ax.set_ylim(268, 306); ax.set_xticks([0, 1]); ax.set_xticklabels(["共通の場", "全員の1kmの時間が\n5%長い場"]); ax.set_ylabel("ゴールのタイムの平均（分）")
    ax.set_title("全員が5%遅くなっても、除いた平均の延びは小さく出る")
    save(fig, "a2846_pace_plus5pct.png", "。200回の平均。縦軸は268分から")
    print("done", round(time.time() - t0, 1))


if __name__ == "__main__":
    main()
