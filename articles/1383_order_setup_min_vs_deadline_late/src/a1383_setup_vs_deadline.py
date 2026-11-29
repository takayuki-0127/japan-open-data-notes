"""1383 前の仕事と似た仕事を続けると準備の時間が減るとき、準備の時間の合計がいちばん小さくなる並べ方は、
締め切りに遅れる仕事を何件増やすのか？（架空のデータ）

作成者が置いた架空の印刷所（A所）。朝の時点で、その日の仕事の札が30件たまっている。印刷機1台で1件ずつこなす。
仕事にはインクの色の濃さ（1〜5の5段階）があり、前の仕事との濃さの差が大きいほど、間の準備（洗い・色合わせ）が長い。
準備の時間＝s0＋s1×（濃さの差）。朝は濃さ1の状態から始める。
並べ方：
  締め切りの近い順（準備を見ない）
  準備の合計がいちばん小さい順（薄い色から濃い色へ。同じ濃さの中は締め切りの近い順）
  あいだ：まだの仕事のうち、いちばん近い締め切りから W 分以内の締め切りの仕事の中で、準備のいちばん短いものを先に
          （W=0 は締め切りの近い順、W を大きくすると準備の合計がいちばん小さい順に近づき、W=∞ で同じになる）
札の作業の時間の見込みは本当の時間と同じに置いた。
確かめ：準備の重さ s1（3通り）× 締め切りのきつさ（3通り）× 濃さの段階の数（3通り）＝27通り。
"""
import json
import time
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from common import RES, DATA, save, BLUE, ORANGE, GRAY, INK, LIGHT, GREEN

SEED = 1383
SRC = "架空の印刷所の仕事の札（作成者が置いた分布からの乱数、seed 1383）"
N = 30            # 1日の仕事の数
P_MEAN, P_CV = 12.0, 0.5   # 作業の時間（分）
S0 = 2.0          # 同じ濃さどうしの準備（分）
BASE = dict(s1=3.0, dmax=600.0, k=5)
DMIN = 30.0       # 締め切りは朝から DMIN〜dmax 分後に一様
DAYS = 2000
DAYS_CHECK = 500
WINDOWS = [0, 10, 20, 30, 60, 120, 240, np.inf]


def make_days(rng, days, dmax, k):
    s = np.sqrt(np.log(1 + P_CV ** 2))
    m = np.log(P_MEAN) - s * s / 2
    p = rng.lognormal(m, s, (days, N))
    typ = rng.integers(1, k + 1, (days, N))
    d = rng.uniform(DMIN, dmax, (days, N))
    return p, typ, d


def run(p, typ, d, s1, W):
    """W 分の窓で準備の短いものを先に取る。戻り値：完了時刻・各仕事の準備・順番"""
    D, n = p.shape
    done = np.zeros((D, n), dtype=bool)
    cur = np.ones(D)
    t = np.zeros(D)
    comp = np.zeros((D, n))
    setup = np.zeros((D, n))
    order = np.zeros((D, n), dtype=int)
    rows = np.arange(D)
    for step in range(n):
        dd = np.where(done, np.inf, d)
        dmin = dd.min(axis=1, keepdims=True)
        cand = (~done) & (d <= dmin + W)
        st = S0 + s1 * np.abs(typ - cur[:, None])
        key = np.where(cand, st * 1e6 + d, np.inf)
        j = key.argmin(axis=1)
        sj = st[rows, j]
        t = t + sj + p[rows, j]
        comp[rows, j] = t
        setup[rows, j] = sj
        order[:, step] = j
        done[rows, j] = True
        cur = typ[rows, j].astype(float)
    return comp, setup, order


def metrics(p, d, comp, setup):
    late = comp > d + 1e-9
    lateness = comp - d
    return dict(
        setup_total=setup.sum(axis=1),
        late=late.sum(axis=1),
        max_late=np.maximum(lateness.max(axis=1), 0.0),
        tardy_total=np.maximum(lateness, 0).sum(axis=1),
        mean_finish=comp.mean(axis=1),
        all_finish=comp.max(axis=1),
    )


def r(x, k=4):
    return float(round(float(x), k))


def summarize(mt):
    return {
        "setup_total_min": r(mt["setup_total"].mean(), 2),
        "late_jobs": r(mt["late"].mean(), 3),
        "late_jobs_p90": r(np.percentile(mt["late"], 90), 1),
        "zero_late_day_pct": r((mt["late"] == 0).mean() * 100, 2),
        "max_late_min": r(mt["max_late"].mean(), 2),
        "tardy_total_min": r(mt["tardy_total"].mean(), 1),
        "mean_finish_min": r(mt["mean_finish"].mean(), 2),
        "all_finish_min": r(mt["all_finish"].mean(), 2),
    }


def main():
    t0 = time.time()
    rng = np.random.default_rng(SEED)
    out = {"setting": {"jobs_per_day": N, "p_mean_min": P_MEAN, "p_cv": P_CV, "s0_min": S0, **BASE,
                       "deadline_from_min": DMIN, "days": DAYS}}

    # ---- 基本 ----
    p, typ, d = make_days(rng, DAYS, BASE["dmax"], BASE["k"])
    res = {}
    per_day = {}
    for W in WINDOWS:
        comp, setup, order = run(p, typ, d, BASE["s1"], W)
        mt = metrics(p, d, comp, setup)
        res[W] = summarize(mt)
        per_day[W] = mt
        if W == 0:
            ex_deadline = (comp[0], setup[0], order[0])
        if W == np.inf:
            ex_min = (comp[0], setup[0], order[0])
    deadline, mn = per_day[0], per_day[np.inf]
    diff_late = mn["late"] - deadline["late"]
    base = {
        "deadline": res[0], "min_setup": res[np.inf],
        "late_diff_mean": r(diff_late.mean(), 3),
        "late_more_day_pct": r((diff_late > 0).mean() * 100, 2),
        "late_same_day_pct": r((diff_late == 0).mean() * 100, 2),
        "late_fewer_day_pct": r((diff_late < 0).mean() * 100, 2),
        "setup_saved_min": r((deadline["setup_total"] - mn["setup_total"]).mean(), 2),
        "all_finish_saved_min": r((deadline["all_finish"] - mn["all_finish"]).mean(), 2),
        "all_finish_diff_equals_setup_diff": bool(np.allclose(deadline["all_finish"] - mn["all_finish"],
                                                              deadline["setup_total"] - mn["setup_total"])),
        "max_late_diff_mean": r((mn["max_late"] - deadline["max_late"]).mean(), 2),
        "work_total_min": r(p.sum(axis=1).mean(), 2),
    }
    # 濃さの段階の並びで、準備の合計の最小は式どおり 30×s0＋s1×（いちばん濃い段−1）
    formula = N * S0 + BASE["s1"] * (typ.max(axis=1) - 1)
    base["min_setup_formula_match"] = bool(np.allclose(mn["setup_total"], formula))
    base["min_setup_formula_mean"] = r(formula.mean(), 2)
    # 締め切りの近い順の準備：となりどうしの濃さの差の平均（でたらめな2つの差の平均は (k^2-1)/(3k)）
    k = BASE["k"]
    base["deadline_setup_formula_mean"] = r((N - 1) * (S0 + BASE["s1"] * (k * k - 1) / (3 * k))
                                       + (S0 + BASE["s1"] * (k - 1) / 2), 2)
    out["base"] = base

    # 遅れた件数の差（日ごと）の分布
    vals, cnts = np.unique(diff_late, return_counts=True)
    pd.DataFrame({"late_diff": vals, "days": cnts, "pct": np.round(cnts / DAYS * 100, 2)}).to_csv(
        RES / "late_diff_dist.csv", index=False)

    # 窓 W ごと
    rows = []
    for W in WINDOWS:
        rows.append({"window_min": "inf" if W == np.inf else int(W), **res[W]})
    bw = pd.DataFrame(rows)
    bw.to_csv(RES / "by_window.csv", index=False)
    best_i = int(bw["late_jobs"].values.argmin())
    out["by_window"] = rows
    out["best_window_base"] = rows[best_i]["window_min"]

    # 日のきつさ（締め切りの近い順の準備込みで全部が終わる時刻 ÷ 締め切りの最大）で分ける
    tight = deadline["all_finish"] / d.max(axis=1)
    qs = np.quantile(tight, [0, 1 / 3, 2 / 3, 1])
    tb = []
    for i in range(3):
        msk = (tight >= qs[i]) & (tight <= qs[i + 1]) if i == 2 else (tight >= qs[i]) & (tight < qs[i + 1])
        tb.append({"third": ["ゆとりのある日", "ふつうの日", "詰まった日"][i],
                   "days": int(msk.sum()),
                   "deadline_late": r(deadline["late"][msk].mean(), 3),
                   "min_setup_late": r(mn["late"][msk].mean(), 3),
                   "late_diff": r(diff_late[msk].mean(), 3),
                   "fewer_day_pct": r((diff_late[msk] < 0).mean() * 100, 2),
                   "more_day_pct": r((diff_late[msk] > 0).mean() * 100, 2)})
    pd.DataFrame(tb).to_csv(RES / "by_tightness.csv", index=False)
    out["by_tightness"] = tb

    # ---- 確かめ：27通り ----
    rows = []
    for s1 in [1.5, 3.0, 6.0]:
        for dmax in [480.0, 600.0, 720.0]:
            for kk in [3, 5, 8]:
                pp, tt, dd = make_days(rng, DAYS_CHECK, dmax, kk)
                rr = {}
                for W in WINDOWS:
                    c, s, _ = run(pp, tt, dd, s1, W)
                    rr[W] = metrics(pp, dd, c, s)
                e, m_ = rr[0], rr[np.inf]
                lw = [rr[W]["late"].mean() for W in WINDOWS]
                bi = int(np.argmin(lw))
                rows.append({"s1": s1, "deadline_max": int(dmax), "levels": kk,
                             "deadline_setup": r(e["setup_total"].mean(), 1), "min_setup": r(m_["setup_total"].mean(), 1),
                             "deadline_late": r(e["late"].mean(), 3), "min_setup_late": r(m_["late"].mean(), 3),
                             "late_diff": r((m_["late"] - e["late"]).mean(), 3),
                             "deadline_max_late": r(e["max_late"].mean(), 1), "min_setup_max_late": r(m_["max_late"].mean(), 1),
                             "best_window": "inf" if WINDOWS[bi] == np.inf else int(WINDOWS[bi]),
                             "best_late": r(lw[bi], 3)})
    ck = pd.DataFrame(rows)
    ck.to_csv(RES / "settings.csv", index=False)
    out["settings"] = {
        "n": len(ck),
        "late_diff_min": r(ck["late_diff"].min(), 3), "late_diff_max": r(ck["late_diff"].max(), 3),
        "min_setup_more_late_n": int((ck["late_diff"] > 0).sum()),
        "min_setup_fewer_late_n": int((ck["late_diff"] < 0).sum()),
        "best_is_deadline_n": int((ck["best_window"].astype(str) == "0").sum()),
        "best_is_min_setup_n": int((ck["best_window"].astype(str) == "inf").sum()),
        "best_between_n": int((~ck["best_window"].astype(str).isin(["0", "inf"])).sum()),
        "deadline_minus_best_max": r((ck["deadline_late"] - ck["best_late"]).max(), 3),
    }

    # ---- データ ----
    comp_e, set_e, ord_e = ex_deadline
    comp_m, set_m, ord_m = ex_min
    pos_e = np.empty(N, int); pos_e[ord_e] = np.arange(1, N + 1)
    pos_m = np.empty(N, int); pos_m[ord_m] = np.arange(1, N + 1)
    pd.DataFrame({"job": np.arange(1, N + 1), "level": typ[0], "minutes": np.round(p[0], 2),
                  "deadline_min": np.round(d[0], 1),
                  "deadline_pos": pos_e, "deadline_setup": np.round(set_e, 2), "deadline_finish": np.round(comp_e, 2),
                  "deadline_late": (comp_e > d[0]).astype(int),
                  "minsetup_pos": pos_m, "minsetup_setup": np.round(set_m, 2), "minsetup_finish": np.round(comp_m, 2),
                  "minsetup_late": (comp_m > d[0]).astype(int)}).to_csv(DATA / "example_day.csv", index=False)
    out["example"] = {"deadline_late": int((comp_e > d[0]).sum()), "min_setup_late": int((comp_m > d[0]).sum()),
                      "deadline_setup": r(set_e.sum(), 2), "min_setup_setup": r(set_m.sum(), 2),
                      "deadline_all_finish": r(comp_e.max(), 2), "min_setup_all_finish": r(comp_m.max(), 2)}
    pd.DataFrame({"day": np.arange(1, 501),
                  "deadline_setup": np.round(deadline["setup_total"][:500], 2), "minsetup_setup": np.round(mn["setup_total"][:500], 2),
                  "deadline_late": deadline["late"][:500], "minsetup_late": mn["late"][:500]}).to_csv(DATA / "days_500.csv", index=False)

    # ---- 図 ----
    # 図1：窓 W ごとの準備の合計と遅れた件数
    fig, ax = plt.subplots(figsize=(7.4, 4.4))
    xs = bw["setup_total_min"].values
    ys = bw["late_jobs"].values
    ax.plot(xs, ys, "-o", color=BLUE)
    labels = ["締め切りの近い順" if w == 0 else ("準備の合計が最小" if w == "inf" else f"窓{w}分")
              for w in bw["window_min"]]
    for x, y, lb in zip(xs, ys, labels):
        ax.annotate(lb, (x, y), textcoords="offset points", xytext=(6, 6), fontsize=8.5, color=INK)
    ax.set_xlabel("1日の準備の時間の合計（分、2,000日の平均）")
    ax.set_ylabel("締め切りに遅れた仕事（件、1日の平均）")
    ax.set_xlim(0, xs.max() * 1.22)
    ax.set_ylim(0, ys.max() * 1.25)
    ax.set_title("両端の並べ方の遅れた件数はほぼ同じで、あいだの窓60分が最少（基本の置き方）", fontsize=12)
    save(fig, "a1383_window_tradeoff.png", SRC)

    # 図2：日のきつさの3分の1ずつで、遅れた件数
    fig, ax = plt.subplots(figsize=(7.2, 4.2))
    x = np.arange(3)
    w = 0.36
    a = [z["deadline_late"] for z in tb]
    b = [z["min_setup_late"] for z in tb]
    ax.bar(x - w / 2, a, w, color=BLUE, label="締め切りの近い順")
    ax.bar(x + w / 2, b, w, color=ORANGE, label="準備の合計が最小の順")
    for i in range(3):
        ax.text(x[i] - w / 2, a[i], f"{a[i]:.2f}", ha="center", va="bottom", fontsize=9)
        ax.text(x[i] + w / 2, b[i], f"{b[i]:.2f}", ha="center", va="bottom", fontsize=9)
    ax.set_xticks(x, [z["third"] for z in tb])
    ax.set_ylim(0, max(a + b) * 1.2)
    ax.set_ylabel("締め切りに遅れた仕事（件、1日の平均）")
    ax.set_title("日のきつさで3つに分けた遅れた件数（基本の置き方）")
    ax.legend(frameon=False)
    save(fig, "a1383_by_tightness.png", SRC)

    # 図3：27通りの遅れた件数の差
    fig, ax = plt.subplots(figsize=(8.2, 4.4))
    lab = [f"{a_}/{b_}/{c_}" for a_, b_, c_ in zip(ck["s1"], ck["deadline_max"], ck["levels"])]
    col = [ORANGE if v > 0 else BLUE for v in ck["late_diff"]]
    ax.bar(np.arange(len(ck)), ck["late_diff"], color=col)
    ax.axhline(0, color=INK, lw=0.8)
    ax.set_xticks(np.arange(len(ck)), lab, rotation=90, fontsize=7)
    ax.set_xlabel("濃さの差1段の準備（分）／締め切りの遅い側（分）／濃さの段階の数")
    ax.set_ylabel("遅れた件数の差（件、1日の平均）")
    ax.set_title("遅れた件数の差：準備の合計が最小の順−締め切りの近い順（27通り、各500日）", fontsize=11.5)
    ax.text(0.99, 0.97, "橙：最小の順で増えた　青：減った", transform=ax.transAxes, ha="right", va="top", fontsize=9, color=INK)
    save(fig, "a1383_settings.png", SRC, y=-0.16)

    out["run_sec"] = round(time.time() - t0, 1)
    with open(RES / "a1383_main.json", "w", encoding="utf-8") as f:
        json.dump({k_: v for k_, v in out.items() if k_ != "run_sec"}, f, ensure_ascii=False, indent=1)
    print(json.dumps(out, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
