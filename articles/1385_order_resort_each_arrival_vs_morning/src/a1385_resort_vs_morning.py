"""1385 新しい仕事が来るたびに並べ直すのと、朝に1回だけ並べるのとで、平均の終わる時刻と締め切りに遅れる件数は
どれだけ違うのか？（架空のデータ）

作成者が置いた架空の事務の窓口（C窓口）の書類の仕事。1日30件。朝9時の時点でたまっている札があり、
残りは9時〜17時のあいだにでたらめな時刻に来る。1か所で1件ずつこなし、始めた仕事は途中で止めない。
締め切りは、来た時刻の1〜4時間後（一様）。作業の時間の見込みは本当の時間と同じに置いた。
並べ方：
  来た順
  朝に1回だけ並べる：朝にたまった札だけを決まり（短い順／締め切りの近い順）で並べ、あとから来た札はその後ろに来た順に足す
  朝と昼（13時）の2回並べる：13時を過ぎて最初に次を選ぶときに、待っている札をもう1回並べ直す
  来るたびに並べ直す：次の仕事を選ぶたびに、そのとき待っている札全部から決まりで選ぶ
平均の終わる時刻（9時から何分後か）。来た時刻はどの並べ方でも同じなので、平均の終わる時刻の差は、
来てから終わるまでの平均の差と等しい（式どおり）。手が空いたまま待つことはどの並べ方でも同じなので、
全部が終わる時刻はどの並べ方でも同じ（式どおり）。
確かめ：朝にたまっている割合（3通り）× 混み具合（3通り）× 作業の時間のばらつき（3通り）＝27通り。
"""
import json
import time
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from common import RES, DATA, save, BLUE, ORANGE, GRAY, INK, LIGHT, GREEN

SEED = 1385
SRC = "架空の事務の窓口の仕事の札（作成者が置いた分布からの乱数、seed 1385）"
N = 30
OPEN = 480.0          # 9時〜17時（分）
NOON = 240.0          # 13時
DUE_LO, DUE_HI = 60.0, 240.0
BASE = dict(share=0.5, load=0.9, cv=0.8)
DAYS = 4000
DAYS_CHECK = 1000
POLICIES = [("arrival", None, "来た順"),
            ("once", "shortest", "朝1回・短い順"), ("twice", "shortest", "朝と昼・短い順"), ("each", "shortest", "来るたび・短い順"),
            ("once", "deadline", "朝1回・締め切り順"), ("twice", "deadline", "朝と昼・締め切り順"), ("each", "deadline", "来るたび・締め切り順")]


def make_days(rng, days, share, load, cv):
    m = int(round(share * N))
    arr = np.zeros((days, N))
    arr[:, m:] = np.sort(rng.uniform(0, OPEN, (days, N - m)), axis=1)
    mean = load * OPEN / N
    s = np.sqrt(np.log(1 + cv ** 2))
    p = rng.lognormal(np.log(mean) - s * s / 2, s, (days, N))
    d = arr + rng.uniform(DUE_LO, DUE_HI, (days, N))
    return arr, p, d, m


def simulate(arr, p, d, m, kind, rule):
    D, n = p.shape
    rows = np.arange(D)
    idx = np.arange(n)[None, :] * 1e-6
    val = None if rule is None else (p if rule == "shortest" else d)
    if kind == "arrival":
        key = arr + idx
    elif kind == "each":
        key = val.copy()
    else:
        key = arr + idx
        key[:, :m] = -1e6 + val[:, :m]
    done = np.zeros((D, n), dtype=bool)
    resorted = np.zeros(D, dtype=bool)
    t = np.zeros(D)
    comp = np.zeros((D, n))
    for _ in range(n):
        nxt = np.where(done, np.inf, arr).min(axis=1)
        t = np.maximum(t, nxt)          # 待っている札がなければ、次の札が来るまで待つ
        avail = (~done) & (arr <= t[:, None] + 1e-12)
        if kind == "twice":
            go = (~resorted) & (t >= NOON)
            if go.any():
                upd = go[:, None] & avail
                key = np.where(upd, -2e6 + val, key)
                resorted |= go
        k = np.where(avail, key, np.inf)
        j = k.argmin(axis=1)
        t = t + p[rows, j]
        comp[rows, j] = t
        done[rows, j] = True
    return comp


def metrics(arr, d, comp):
    flow = comp - arr
    lat = comp - d
    return dict(mean_finish=comp.mean(axis=1), mean_flow=flow.mean(axis=1), max_flow=flow.max(axis=1),
                late=(lat > 1e-9).sum(axis=1), max_late=np.maximum(lat.max(axis=1), 0), all_finish=comp.max(axis=1))


def r(x, k=4):
    return float(round(float(x), k))


def summ(mt):
    return {"mean_finish_min": r(mt["mean_finish"].mean(), 2), "mean_flow_min": r(mt["mean_flow"].mean(), 2),
            "max_flow_min": r(mt["max_flow"].mean(), 1), "late_jobs": r(mt["late"].mean(), 3),
            "zero_late_day_pct": r((mt["late"] == 0).mean() * 100, 2), "max_late_min": r(mt["max_late"].mean(), 1),
            "all_finish_min": r(mt["all_finish"].mean(), 2)}


def run_all(arr, p, d, m):
    res = {}
    for kind, rule, lab in POLICIES:
        res[lab] = metrics(arr, d, simulate(arr, p, d, m, kind, rule))
    return res


def main():
    t0 = time.time()
    rng = np.random.default_rng(SEED)
    out = {"setting": {"jobs_per_day": N, "open_min": OPEN, "noon_min": NOON, "due_after_arrival_min": [DUE_LO, DUE_HI],
                       **BASE, "p_mean_min": r(BASE["load"] * OPEN / N, 2), "days": DAYS}}

    arr, p, d, m = make_days(rng, DAYS, **BASE)
    res = run_all(arr, p, d, m)
    tab = [{"policy": lab, **summ(res[lab])} for _, _, lab in POLICIES]
    pd.DataFrame(tab).to_csv(RES / "base_policies.csv", index=False)
    out["base_policies"] = tab
    a, b = res["朝1回・短い順"], res["来るたび・短い順"]
    c, e = res["朝1回・締め切り順"], res["来るたび・締め切り順"]
    f = res["来た順"]
    allf = np.stack([res[lab]["all_finish"] for _, _, lab in POLICIES])
    out["base"] = {
        "morning_jobs": m,
        "shortest_finish_once_minus_each_min": r((a["mean_finish"] - b["mean_finish"]).mean(), 2),
        "shortest_flow_once_minus_each_min": r((a["mean_flow"] - b["mean_flow"]).mean(), 2),
        "shortest_finish_diff_equals_flow_diff": bool(np.allclose(a["mean_finish"] - b["mean_finish"], a["mean_flow"] - b["mean_flow"])),
        "shortest_each_better_day_pct": r((b["mean_finish"] < a["mean_finish"] - 1e-9).mean() * 100, 2),
        "shortest_each_worse_day_pct": r((b["mean_finish"] > a["mean_finish"] + 1e-9).mean() * 100, 2),
        "shortest_max_flow_each_minus_once_min": r((b["max_flow"] - a["max_flow"]).mean(), 1),
        "shortest_max_flow_once_min": r(a["max_flow"].mean(), 1), "shortest_max_flow_each_min": r(b["max_flow"].mean(), 1),
        "shortest_late_once_minus_each": r((a["late"] - b["late"]).mean(), 3),
        "deadline_late_once_minus_each": r((c["late"] - e["late"]).mean(), 3),
        "deadline_each_fewer_late_day_pct": r((e["late"] < c["late"]).mean() * 100, 2),
        "deadline_each_more_late_day_pct": r((e["late"] > c["late"]).mean() * 100, 2),
        "deadline_finish_once_minus_each_min": r((c["mean_finish"] - e["mean_finish"]).mean(), 2),
        "shortest_vs_arrival_finish_min": r((f["mean_finish"] - b["mean_finish"]).mean(), 2),
        "once_shortest_vs_arrival_finish_min": r((f["mean_finish"] - a["mean_finish"]).mean(), 2),
        "all_finish_same_all_policies": bool(np.allclose(allf, allf[0])),
        "share_of_gain_from_once_pct": r((f["mean_finish"] - a["mean_finish"]).mean() / (f["mean_finish"] - b["mean_finish"]).mean() * 100, 1),
        "share_of_gain_from_twice_pct": r((f["mean_finish"] - res["朝と昼・短い順"]["mean_finish"]).mean() / (f["mean_finish"] - b["mean_finish"]).mean() * 100, 1),
    }
    # 朝に全部そろっていれば、朝1回と来るたびは同じ（作りどおり）
    arr1, p1, d1, m1 = make_days(rng, 500, 1.0, BASE["load"], BASE["cv"])
    r1 = run_all(arr1, p1, d1, m1)
    out["all_in_morning_identical"] = bool(
        np.allclose(r1["朝1回・短い順"]["mean_finish"], r1["来るたび・短い順"]["mean_finish"]) and
        np.allclose(r1["朝1回・締め切り順"]["late"], r1["来るたび・締め切り順"]["late"]))

    # 27通り
    rows = []
    for share in [0.2, 0.5, 0.8]:
        for load in [0.7, 0.9, 1.1]:
            for cv in [0.4, 0.8, 1.5]:
                A, P, Dd, M = make_days(rng, DAYS_CHECK, share, load, cv)
                rr = run_all(A, P, Dd, M)
                a_, b_, t_ = rr["朝1回・短い順"], rr["来るたび・短い順"], rr["朝と昼・短い順"]
                c_, e_, u_ = rr["朝1回・締め切り順"], rr["来るたび・締め切り順"], rr["朝と昼・締め切り順"]
                f_ = rr["来た順"]
                rows.append({"morning_share": share, "load": load, "cv": cv,
                             "arrival_finish": r(f_["mean_finish"].mean(), 1),
                             "once_shortest_finish": r(a_["mean_finish"].mean(), 1), "twice_shortest_finish": r(t_["mean_finish"].mean(), 1),
                             "each_shortest_finish": r(b_["mean_finish"].mean(), 1),
                             "shortest_finish_diff": r((a_["mean_finish"] - b_["mean_finish"]).mean(), 2),
                             "arrival_late": r(f_["late"].mean(), 3),
                             "once_deadline_late": r(c_["late"].mean(), 3), "twice_deadline_late": r(u_["late"].mean(), 3),
                             "each_deadline_late": r(e_["late"].mean(), 3),
                             "deadline_late_diff": r((c_["late"] - e_["late"]).mean(), 3),
                             "each_shortest_max_flow": r(b_["max_flow"].mean(), 1), "once_shortest_max_flow": r(a_["max_flow"].mean(), 1)})
    ck = pd.DataFrame(rows)
    ck.to_csv(RES / "settings.csv", index=False)
    out["settings"] = {
        "n": len(ck),
        "shortest_finish_diff_min": r(ck["shortest_finish_diff"].min(), 2), "shortest_finish_diff_max": r(ck["shortest_finish_diff"].max(), 2),
        "deadline_late_diff_min": r(ck["deadline_late_diff"].min(), 3), "deadline_late_diff_max": r(ck["deadline_late_diff"].max(), 3),
        "shortest_each_better_n": int((ck["shortest_finish_diff"] > 0).sum()),
        "deadline_each_fewer_n": int((ck["deadline_late_diff"] > 0).sum()),
        "deadline_each_more_n": int((ck["deadline_late_diff"] < 0).sum()),
    }
    by_share = ck.groupby("morning_share")[["shortest_finish_diff", "deadline_late_diff"]].agg(["min", "max"]).round(3)
    by_share.columns = [f"{a}_{b}" for a, b in by_share.columns]
    by_share.reset_index().to_csv(RES / "by_morning_share.csv", index=False)
    out["by_morning_share"] = by_share.reset_index().to_dict(orient="records")

    # データ
    i = 0
    ca = simulate(arr[i:i + 1], p[i:i + 1], d[i:i + 1], m, "once", "shortest")[0]
    cb = simulate(arr[i:i + 1], p[i:i + 1], d[i:i + 1], m, "each", "shortest")[0]
    cc = simulate(arr[i:i + 1], p[i:i + 1], d[i:i + 1], m, "once", "deadline")[0]
    ce = simulate(arr[i:i + 1], p[i:i + 1], d[i:i + 1], m, "each", "deadline")[0]
    pd.DataFrame({"job": np.arange(1, N + 1), "arrive_min": np.round(arr[i], 1), "minutes": np.round(p[i], 2),
                  "deadline_min": np.round(d[i], 1),
                  "once_shortest_finish": np.round(ca, 1), "each_shortest_finish": np.round(cb, 1),
                  "once_deadline_finish": np.round(cc, 1), "each_deadline_finish": np.round(ce, 1)}).to_csv(DATA / "example_day.csv", index=False)
    pd.DataFrame({"day": np.arange(1, 501),
                  **{f"finish_{k}": np.round(res[lab]["mean_finish"][:500], 2) for k, (_, _, lab) in
                     zip(["arrival", "once_shortest", "twice_shortest", "each_shortest", "once_deadline", "twice_deadline", "each_deadline"], POLICIES)},
                  **{f"late_{k}": res[lab]["late"][:500] for k, (_, _, lab) in
                     zip(["arrival", "once_shortest", "twice_shortest", "each_shortest", "once_deadline", "twice_deadline", "each_deadline"], POLICIES)}}
                 ).to_csv(DATA / "days_500.csv", index=False)

    # 図1：基本の7つ
    fig, axs = plt.subplots(1, 2, figsize=(12.5, 4.4))
    fig.subplots_adjust(wspace=0.55)
    labs = [z["policy"] for z in tab]
    cols = [GRAY, LIGHT, BLUE, BLUE, "#f3b79c", ORANGE, ORANGE]
    v1 = [z["mean_finish_min"] for z in tab]
    v2 = [z["late_jobs"] for z in tab]
    for ax, v, ttl, fmt in [(axs[0], v1, "平均の終わる時刻（9時から何分後か）", "{:.1f}"),
                            (axs[1], v2, "締め切りに遅れた仕事（件）", "{:.2f}")]:
        ax.barh(range(7), v, color=cols)
        for k_, x in enumerate(v):
            ax.text(x, k_, " " + fmt.format(x), va="center", fontsize=9)
        ax.set_yticks(range(7), labs, fontsize=9)
        ax.invert_yaxis()
        ax.set_xlim(0, max(v) * 1.25)
        ax.set_title(ttl, fontsize=11)
    fig.suptitle("1日の平均（基本の置き方、4,000日）", fontsize=12, y=1.03)
    save(fig, "a1385_base_policies.png", SRC)

    # 図2：朝にたまっている割合ごと（混み具合0.9・ばらつき0.8）
    sub = ck[(ck["load"] == 0.9) & (ck["cv"] == 0.8)]
    fig, axs = plt.subplots(1, 2, figsize=(10.5, 4.2))
    x = np.arange(len(sub))
    w = 0.27
    for ax, cols3, keys, ttl in [(axs[0], [LIGHT, BLUE, "#174a8a"], ["once_shortest_finish", "twice_shortest_finish", "each_shortest_finish"], "短い順：平均の終わる時刻（分）"),
                                 (axs[1], ["#f3b79c", ORANGE, "#9c3d14"], ["once_deadline_late", "twice_deadline_late", "each_deadline_late"], "締め切り順：遅れた仕事（件）")]:
        for k_, (kk, cc_) in enumerate(zip(keys, cols3)):
            ax.bar(x + (k_ - 1) * w, sub[kk], w, color=cc_, label=["朝1回", "朝と昼", "来るたび"][k_])
        ax.set_xticks(x, [f"{int(s * 100)}%" for s in sub["morning_share"]])
        ax.set_xlabel("朝9時にたまっている札の割合")
        ax.set_ylim(0, sub[keys].values.max() * 1.15)
        ax.set_title(ttl, fontsize=11)
        ax.legend(frameon=False, fontsize=9)
    fig.suptitle("朝にたまっている割合ごと（混み具合0.9・作業の時間のばらつき0.8、各1,000日）", fontsize=12, y=1.03)
    save(fig, "a1385_by_morning_share.png", SRC)

    # 図3：27通りの差
    fig, axs = plt.subplots(1, 2, figsize=(11, 4.4))
    labs27 = [f"{int(a_ * 100)}%/{b_}/{c_}" for a_, b_, c_ in zip(ck["morning_share"], ck["load"], ck["cv"])]
    for ax, key, ttl, col in [(axs[0], "shortest_finish_diff", "短い順：平均の終わる時刻の差（分、朝1回−来るたび）", BLUE),
                              (axs[1], "deadline_late_diff", "締め切り順：遅れた件数の差（件、朝1回−来るたび）", ORANGE)]:
        ax.bar(np.arange(27), ck[key], color=col)
        ax.set_ylim(min(0, ck[key].min()) * 1.15, ck[key].max() * 1.2)
        ax.axhline(0, color=INK, lw=0.8)
        ax.set_xticks(np.arange(27), labs27, rotation=90, fontsize=6.5)
        ax.set_title(ttl, fontsize=10.5)
        ax.text(0.99, 0.98, "0より上：来るたびに並べ直すほうが良い", transform=ax.transAxes, ha="right", va="top", fontsize=8.5, color=INK)
        ax.set_xlabel("朝にたまっている割合／混み具合／作業の時間のばらつき", fontsize=9)
    fig.suptitle("27通りの置き方（各1,000日）", fontsize=12, y=1.03)
    save(fig, "a1385_settings.png", SRC, y=-0.2)

    out["run_sec"] = round(time.time() - t0, 1)
    with open(RES / "a1385_main.json", "w", encoding="utf-8") as fo:
        json.dump({k: v for k, v in out.items() if k != "run_sec"}, fo, ensure_ascii=False, indent=1)
    print(json.dumps(out, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
