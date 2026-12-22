"""2847 関門を締め時刻の前の5分以内に通った人のうち、ゴールにも間に合う人は何%なのか？（関門の時刻）

共通の場（乱数の種2841、催し200回）。関門ごとに、締め時刻−300秒より後で締め時刻以下に通った人
（それまでの関門も全部通った人だけ）を取り出し、残りの関門もゴールも通った人の割合を数える。作り直しは種 284701〜284703。
"""
import json
import time
import numpy as np
import matplotlib.pyplot as plt
import common as c

R = c.round_half_up
SRC = "出典：作成者が置いた架空の長い距離の催し（記事2847、共通の場の乱数の種 2841）"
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

NB = 15      # 余裕を1分ごとに分ける数（0〜15分）


def table(kw, w=300, seed=c.FIELD_SEED, ev=EV, fine=None):
    """催しごと・関門ごとの（通った人, 番号0〜6になった人）と、どれか1か所でも w 秒以内だった人の表"""
    by = np.zeros((ev, 5, 7), dtype=np.int64); a = np.zeros((ev, 4), dtype=np.int64)
    for r in range(ev):
        T = c.pass_times(c.draw(r, seed=seed), POS, **kw); s = c.judge(T, CLOSE); any_ = np.zeros(N, bool)
        for g in range(5):
            left = CLOSE[g] - T[g]; near = (s > g) & (left < w); any_ |= near; by[r, g] = np.bincount(s[near], minlength=7)
            if fine is not None:
                k = left // 60; sel = (s > g) & (k < NB)
                fine[0, g] += np.bincount(k[sel], minlength=NB); fine[1, g] += np.bincount(k[sel & (s == 6)], minlength=NB)
        a[r] = any_.sum(), (any_ & (s == 6)).sum(), (~any_ & (s > 0)).sum(), (~any_ & (s == 6)).sum()
    return by, a


def ratio(num, den):
    """人数を足してから割った割合（%）と、催しごとの割合の標準誤差・10%点・90%点"""
    v = st(num / den * 100)
    return {"pct": R(num.sum() / den.sum() * 100, 4), "se": v["se"], "q10": v["q10"], "q90": v["q90"]}


def pack(by, a):
    n = by.sum(2); g = []
    for k in range(5):
        d = by[:, k]; tot = d.sum()
        g.append({"gate": k + 1, "n": st(n[:, k]), "finish": ratio(d[:, 6], n[:, k]), "stopped_next_pct": R(d[:, k + 1].sum() / tot * 100, 4),
                  "end_pct": [R(x / tot * 100, 4) for x in d.sum(0)]})
    return {"by_gate": g, "any_n": st(a[:, 0]), "any_finish": ratio(a[:, 1], a[:, 0]), "never_n": st(a[:, 2]), "never_finish": ratio(a[:, 3], a[:, 2]),
            "gate1_share_of_any_pct": R(n[:, 0].sum() / a[:, 0].sum() * 100, 4)}


def main():
    t0 = time.time(); out = head(t0); F = np.zeros((2, 5, NB))
    by, a = table({}, fine=F); out["main"] = pack(by, a)
    e = by[:, :, 6] / by.sum(2) * 100
    out["gate1_minus_gate5_pt"] = {"pooled": R(out["main"]["by_gate"][0]["finish"]["pct"] - out["main"]["by_gate"][4]["finish"]["pct"], 4), **{"event_" + k: v for k, v in st(e[:, 0] - e[:, 4]).items()}, "events_gate1_higher": int((e[:, 0] > e[:, 4]).sum())}
    out["gate4_minus_gate5_pt"] = {"pooled": R(out["main"]["by_gate"][3]["finish"]["pct"] - out["main"]["by_gate"][4]["finish"]["pct"], 4), **{"event_" + k: v for k, v in st(e[:, 3] - e[:, 4]).items()}, "events_gate4_higher": int((e[:, 3] > e[:, 4]).sum())}
    out["five_min_share_of_close_pct"] = [R(300 / x * 100, 4) for x in CLOSE[:5]]
    out["by_left_minute"] = [{"left_min_from": k, "left_min_to": k + 1, **{f"gate{g + 1}_n": R(F[0, g, k] / EV, 4) for g in range(5)}, **{f"gate{g + 1}_finish_pct": R(F[1, g, k] / F[0, g, k] * 100, 4) for g in range(5)}} for k in range(NB)]
    print("main", round(time.time() - t0, 1), flush=True)
    rob = []
    for nm, kw, w in [("5分以内（主な比べ）", None, 300), ("2分以内", {}, 120), ("10分以内", {}, 600), ("遅くなる人0", {"slow_share": 0}, 300), ("遅くなる人4割", {"slow_share": .4}, 300), ("1kmごとの上下0", {"walk_sd": 0}, 300), ("1kmごとの上下2%", {"walk_sd": .02}, 300)]:
        v = out["main"] if kw is None else pack(*table(kw, w))
        rob.append({"variant": nm, "any_n": v["any_n"]["mean"], "any_finish_pct": v["any_finish"]["pct"], "any_se": v["any_finish"]["se"], "any_q10": v["any_finish"]["q10"], "any_q90": v["any_finish"]["q90"], **{f"gate{k + 1}_pct": v["by_gate"][k]["finish"]["pct"] for k in range(5)}})
        print(nm, round(time.time() - t0, 1), flush=True)
    out["robust"] = rob; out["remake"] = []
    for k in (1, 2, 3):
        v = pack(*table({}, seed=284700 + k, ev=100)); out["remake"].append({"seed": 284700 + k, "events": 100, "any_finish_pct": v["any_finish"]["pct"], "by_gate_pct": [x["finish"]["pct"] for x in v["by_gate"]]})
    json.dump(out, open(c.RES / "a2847_main.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    wcsv(c.RES / "robust.csv", rob); wcsv(c.DATA / "by_left_minute.csv", out["by_left_minute"])
    wcsv(c.DATA / "by_gate_end.csv", [{"gate": x["gate"], "n": x["n"]["mean"], **{f"stopped_gate{i + 1}_pct": x["end_pct"][i] for i in range(5)}, "late_goal_pct": x["end_pct"][5], "in_time_pct": x["end_pct"][6]} for x in out["main"]["by_gate"]])
    save = lambda f, n, t: c.save(f, n, SRC + t, y=-.03); G = out["main"]["by_gate"]

    # 図1：関門ごとの割合
    fig, ax = plt.subplots(figsize=(9, 4.5)); items = [(f"関門{k + 1}\n{R(G[k]['n']['mean'], 1)}人", G[k]["finish"], c.BLUE) for k in range(5)] + [(f"どれか1か所でも\n5分以内 {R(out['main']['any_n']['mean'], 1)}人", out["main"]["any_finish"], c.ORANGE), ("5分以内が\n一度もない人", out["main"]["never_finish"], c.GRAY)]
    for i, (lab, s, col) in enumerate(items):
        ax.bar(i, s["pct"], .6, color=col); whisk(ax, i, {**s, "mean": s["pct"]}); ax.text(i, s["q90"] + 1.5, f"{R(s['pct'], 2):.2f}%", ha="center", fontsize=9)
    ax.set_xticks(range(7)); ax.set_xticklabels([x[0] for x in items], fontsize=8.5); ax.set_ylim(0, 110); ax.set_ylabel("ゴールにも間に合った人の割合（%）")
    ax.set_title("締めの前5分以内に通った人が間に合う割合は、関門1で高く、関門4・5で低い")
    save(fig, "a2847_finish_by_gate.png", "。棒は200回の人数を足して割った割合、ひげは催しごとの割合の10%点〜90%点")

    # 図2：そのあとどこで終わったか
    fig, ax = plt.subplots(figsize=(9.4, 4.2)); cols = {1: "#f6b79c", 2: "#f0976f", 3: c.ORANGE, 4: "#b94a1f", 5: c.GREEN, 6: c.LIGHT}; labs = {1: "関門2で止まる", 2: "関門3で止まる", 3: "関門4で止まる", 4: "関門5で止まる", 5: "ゴールに遅れる", 6: "ゴールに間に合う"}
    left = np.zeros(5)
    for j in (6, 1, 2, 3, 4, 5):
        v = np.array([x["end_pct"][j] for x in G]); ax.barh(range(5), v, .6, left=left, color=cols[j], label=labs[j])
        for i in range(5):
            if v[i] > 3: ax.text(left[i] + v[i] / 2, i, f"{R(v[i], 1)}", ha="center", va="center", fontsize=8.5, color="white" if j == 4 else c.INK)
        left += v
    ax.set_yticks(range(5)); ax.set_yticklabels([f"関門{k + 1}を5分以内" for k in range(5)]); ax.invert_yaxis(); ax.set_xlim(0, 100); ax.set_xlabel("5分以内に通った人のうちの割合（%）")
    ax.legend(frameon=False, ncol=3, fontsize=8.5, loc="upper center", bbox_to_anchor=(.5, -.17)); ax.set_title("5分以内に通ったあと、どこで終わったか")
    c.save(fig, "a2847_where_end.png", SRC + "。200回の人数を足した割合。3%以下は数字を省いた", y=-.17)

    # 図3：残り1分ごと
    fig, ax = plt.subplots(figsize=(8.8, 4.5)); x = np.arange(NB) + .5; cc = [c.BLUE, "#6d5bd0", c.GREEN, c.ORANGE, c.INK]
    for g in range(5):
        ax.plot(x, [b[f"gate{g + 1}_finish_pct"] for b in out["by_left_minute"]], "o-", ms=4, color=cc[g], label=f"関門{g + 1}")
    ax.axvspan(0, 5, color=c.GRAY, alpha=.15, lw=0); ax.text(.15, 101, "5分以内", fontsize=9); ax.set_xlim(0, NB); ax.set_ylim(0, 108); ax.set_xticks(range(0, NB + 1))
    ax.set_xlabel("締め時刻までの残り（分、1分ごと）"); ax.set_ylabel("ゴールにも間に合った人の割合（%）"); ax.legend(frameon=False, loc="lower right"); ax.set_title("同じ「5分以内」の中でも、残りが少ない人ほど間に合う割合が低い")
    save(fig, "a2847_by_left_minute.png", "。200回の人数を足した割合")
    print("done", round(time.time() - t0, 1))


if __name__ == "__main__":
    main()
