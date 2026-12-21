"""2574 360日の要る数の記録のうち最初の90日だけで平均を見込んで予備を決めると、足りない日は2%からどれだけ外れるのか？（予備の置き分け）

企画148の共通の場（場の種2565）。分けて置く。1,000回それぞれ・拠点ごとに、日0〜89 の要る数の平均 m̂ を出し、
式（common.need_S(m̂)）で S を決める（拠点ごとに S が違う）。足りない日は日90〜359 の270日で数え、
本当の平均（1）で決めた S＝17 と比べる。シミュレーションは common.short_days（S の値ごとに流して拠点×回に当てる）。
確かめ：見込む日数30・180日、360日全部（その360日で数える）、上限1%、場を作り直す（make_demand(seed=257401〜257405)）。
場面の種（2574）は使っていない（場の乱数から見込むだけ）。
"""
import json
import time
import numpy as np
import matplotlib.pyplot as plt
from common import (make_demand, need_S, short_rate, short_days, field_check, q_inv, FIELD_EXPECTED,
                    N_SITES, MU, WARM, DAYS, YEARS, RES, DATA, save, BLUE, ORANGE, GRAY, INK, LIGHT, GREEN)

NO = 2574
SRC = f"出典：作成者が置いた架空のデータ（記事{NO}）。企画148の共通の場（乱数 seed 2565）"
EST_DAYS = [30, 90, 180, 360]

_S = {}


def S_of(m, target):
    key = (round(float(m), 9), target)
    if key not in _S:
        _S[key] = need_S(max(key[0], 1e-9), target=target)
    return _S[key]


_R = {}


def rate_formula(S):
    if S not in _R:
        _R[S] = short_rate(S, MU)
    return _R[S]


def run_configs(dem, configs):
    """configs：名前 → (見込む日数 nd または None＝本当の平均, 上限)。返り値：名前 → (S (Y,16), 足りない日 (Y,360,16))"""
    Smat = {}
    for name, (nd, tg) in configs.items():
        if nd is None:
            Smat[name] = np.full((dem.shape[0], dem.shape[2]), need_S(MU, target=tg), dtype=int)
        else:
            mhat = dem[:, WARM:WARM + nd].mean(axis=1)
            Smat[name] = np.vectorize(lambda m: S_of(m, tg))(mhat)
    sd = {name: np.zeros((dem.shape[0], DAYS, dem.shape[2]), dtype=bool) for name in configs}
    allS = sorted(set(int(v) for M in Smat.values() for v in np.unique(M)))
    for Sv in allS:
        r = short_days(dem, Sv)
        for name in configs:
            m = Smat[name] == Sv
            if m.any():
                sd[name] |= r & m[:, None, :]
        del r
    return Smat, sd


def stats(S, sd, nd):
    ev = sd[:, 90:] if nd != 360 else sd
    per = ev.mean(axis=1)
    u, c = np.unique(S, return_counts=True)
    return {"eval_days": int(ev.shape[1]), "mean_rate_pct": 100 * float(ev.mean()),
            "over2_pct": 100 * float((per > 0.02).mean()), "over4_pct": 100 * float((per > 0.04).mean()),
            "q90_pct": 100 * float(q_inv(per.ravel(), 0.9)), "q50_pct": 100 * float(q_inv(per.ravel(), 0.5)),
            "S_mean": float(S.mean()), "S_min": int(S.min()), "S_max": int(S.max()),
            "S_total_per_run_mean": float(S.sum(axis=1).mean()),
            "formula_rate_mean_pct": 100 * float(np.mean([rate_formula(int(v)) for v in S.ravel()])),
            "S_dist": {str(int(k)): int(v) for k, v in zip(u, c)}}, per


def main():
    t0 = time.time()
    got = field_check()
    out = {"field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}}

    dem = make_demand()
    configs = {f"est{nd}": (nd, 0.02) for nd in EST_DAYS}
    configs["known"] = (None, 0.02)
    configs["est90_t1"] = (90, 0.01)
    configs["known_t1"] = (None, 0.01)
    Smat, sd = run_configs(dem, configs)
    print("sim", round(time.time() - t0, 1))

    res, per = {}, {}
    for name, (nd, tg) in configs.items():
        evnd = 360 if nd == 360 else 90
        res[name], per[name] = stats(Smat[name], sd[name], evnd)
        res[name]["est_days"] = nd; res[name]["target_pct"] = 100 * tg
    # 本当の平均で決めた S を360日全部で数えた値（360日で見込む置き方と並べる）
    known_all, _ = stats(Smat["known"], sd["known"], 360)
    res["known_all360"] = known_all
    out["configs"] = res

    # S ごとの日90〜359 の割合（90日で見込む）
    S90, ev90 = Smat["est90"], sd["est90"][:, 90:]
    byS = []
    for Sv in np.unique(S90):
        m = S90 == Sv
        p = ev90.mean(axis=1)[m]
        byS.append({"S": int(Sv), "count": int(m.sum()), "share_pct": 100 * float(m.mean()),
                    "mean_rate_pct": 100 * float(p.mean()), "formula_rate_pct": 100 * rate_formula(int(Sv)),
                    "over4_pct": 100 * float((p > 0.04).mean())})
    out["by_S_est90"] = byS
    mh90 = dem[:, WARM:WARM + 90].mean(axis=1)
    m = res["est90"]; k = res["known"]
    out["main"] = {
        "S_known": int(need_S(MU)), "mhat90_min": float(mh90.min()), "mhat90_max": float(mh90.max()),
        "mhat90_sd": float(mh90.std()),
        "rate_est90_pct": m["mean_rate_pct"], "rate_known_pct": k["mean_rate_pct"],
        "over2_est90_pct": m["over2_pct"], "over2_known_pct": k["over2_pct"],
        "over4_est90_pct": m["over4_pct"], "over4_known_pct": k["over4_pct"],
        "q90_est90_pct": m["q90_pct"], "q90_known_pct": k["q90_pct"],
        "over4_added_by_estimate_pt": m["over4_pct"] - k["over4_pct"],
        "over2_added_by_estimate_pt": m["over2_pct"] - k["over2_pct"],
        "S17_share_pct": 100 * float((S90 == 17).mean()), "S_below17_share_pct": 100 * float((S90 < 17).mean()),
        "S_above17_share_pct": 100 * float((S90 > 17).mean()),
    }
    print("stats", round(time.time() - t0, 1))

    # ---- 確かめ：場を作り直す（90日で見込む・本当の平均） ----
    rs = []
    for kk in range(1, 6):
        d2 = make_demand(seed=NO * 100 + kk)
        Sm, sdd = run_configs(d2, {"est90": (90, 0.02), "known": (None, 0.02)})
        a, _ = stats(Sm["est90"], sdd["est90"], 90); b, _ = stats(Sm["known"], sdd["known"], 90)
        rs.append({"seed": NO * 100 + kk, "rate_est90_pct": a["mean_rate_pct"], "over4_est90_pct": a["over4_pct"],
                   "over2_est90_pct": a["over2_pct"], "rate_known_pct": b["mean_rate_pct"],
                   "over4_known_pct": b["over4_pct"], "over2_known_pct": b["over2_pct"]})
        del d2, sdd
    out["reseed"] = rs
    print("robust", round(time.time() - t0, 1))

    # ---- 書き出し ----
    with open(RES / f"a{NO}_main.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)

    def wcsv(path, rows):
        with open(path, "w", encoding="utf-8") as f:
            ks = list(rows[0].keys()); f.write(",".join(ks) + "\n")
            for x in rows:
                f.write(",".join(f"{x[c]:.6f}" if isinstance(x[c], float) else str(x[c]) for c in ks) + "\n")
    cfg_rows = []
    for name in ["est30", "est90", "est180", "est360", "known", "known_all360", "est90_t1", "known_t1"]:
        r = res[name]
        cfg_rows.append({"config": name, "est_days": "" if r.get("est_days") is None else r["est_days"],
                         "target_pct": r.get("target_pct", 2.0), "eval_days": r["eval_days"],
                         "mean_rate_pct": r["mean_rate_pct"], "over2_pct": r["over2_pct"], "over4_pct": r["over4_pct"],
                         "q90_pct": r["q90_pct"], "S_mean": r["S_mean"], "S_min": r["S_min"], "S_max": r["S_max"],
                         "formula_rate_mean_pct": r["formula_rate_mean_pct"]})
    wcsv(RES / "configs.csv", cfg_rows)
    wcsv(RES / "by_S_est90.csv", byS)
    wcsv(RES / "reseed.csv", rs)
    # 拠点×回ごとの日90〜359 の足りない日数（90日で見込む・本当の平均）
    cnt_e = (per["est90"] * 270).round().astype(int); cnt_k = (per["known"] * 270).round().astype(int)
    hist = []
    for dcount in range(0, int(max(cnt_e.max(), cnt_k.max())) + 1):
        hist.append({"short_days_270": dcount, "est90": int((cnt_e == dcount).sum()), "known": int((cnt_k == dcount).sum())})
    wcsv(DATA / "short_days_hist.csv", hist)
    wcsv(DATA / "S_dist_est90.csv", [{"S": b["S"], "count": b["count"]} for b in byS])

    # ---- 図1：拠点×回ごとの270日の足りない日数 ----
    fig, ax = plt.subplots(figsize=(8, 4.5))
    xs = np.array([h["short_days_270"] for h in hist])
    ax.step(xs, [h["known"] for h in hist], where="mid", color=BLUE, lw=1.4, label=f"本当の平均で決めた S＝{out['main']['S_known']}")
    ax.step(xs, [h["est90"] for h in hist], where="mid", color=ORANGE, lw=1.4, label="最初の90日の平均で決めた S")
    for lim, lab in [(0.02, "2%（5.4日）"), (0.04, "4%（10.8日）")]:
        ax.axvline(lim * 270, color=GRAY, ls="--", lw=0.9)
        ax.text(lim * 270 + 0.3, ax.get_ylim()[1] * 0.95, lab, color=GRAY, fontsize=8.5, va="top")
    ax.set_xlim(-0.5, 40); ax.set_ylim(0, None)
    ax.set_xlabel("日90〜359（270日）の足りない日数"); ax.set_ylabel("拠点×回の数（全16,000）")
    ax.legend(frameon=False, fontsize=9, loc="center right")
    ax.set_title(f"4%を超える拠点×回：{k['over4_pct']:.2f}% → {m['over4_pct']:.2f}%")
    save(fig, f"a{NO}_short_days_hist.png", SRC + "。360日を1,000回×16拠点、40日より右は省いた")

    # ---- 図2：決まった S の散らばりと、S ごとの割合 ----
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.3))
    xs = [b["S"] for b in byS]
    axes[0].bar(xs, [b["count"] for b in byS], color=[ORANGE if s == 17 else LIGHT for s in xs], width=0.7)
    axes[0].set_xticks(xs); axes[0].set_xlabel("最初の90日の平均で決めた S（個）"); axes[0].set_ylabel("拠点×回の数")
    axes[0].set_title("決まった S の散らばり", fontsize=11)
    axes[1].plot(xs, [b["mean_rate_pct"] for b in byS], "o", color=INK, ms=5, label="シミュレーション（日90〜359）")
    axes[1].plot(xs, [b["formula_rate_pct"] for b in byS], "-", color=BLUE, lw=1.2, label="式（その S の割合）")
    axes[1].axhline(2, color=GRAY, ls="--", lw=0.9)
    axes[1].set_xticks(xs); axes[1].set_xlabel("決まった S（個）"); axes[1].set_ylabel("足りない日の割合（%）")
    axes[1].set_yscale("log"); axes[1].legend(frameon=False, fontsize=8.5)
    axes[1].set_title("S ごとの足りない日の割合（縦軸は対数）", fontsize=11)
    save(fig, f"a{NO}_S_dist.png", SRC + "。破線は2%。S＝23（4拠点×回）は足りない日が0日で、対数の軸に点が出ない", y=-0.04)

    # ---- 図3：見込む日数と外れ方 ----
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2))
    labs = ["30日", "90日", "180日", "本当の平均"]
    keys = ["est30", "est90", "est180", "known"]
    cols = [LIGHT, ORANGE, LIGHT, BLUE]
    for ax, key, ttl, yl in [(axes[0], "mean_rate_pct", "足りない日の割合の平均", "日90〜359 の足りない日の割合（%）"),
                             (axes[1], "over4_pct", "4%を超える拠点×回の割合", "拠点×回の割合（%）")]:
        v = [res[kk][key] for kk in keys]
        ax.bar(range(4), v, color=cols, width=0.6)
        for i, vi in enumerate(v):
            ax.text(i, vi + max(v) * 0.02, f"{vi:.2f}%", ha="center", fontsize=9)
        ax.set_xticks(range(4)); ax.set_xticklabels(labs); ax.set_xlabel("平均を見込んだ日数")
        ax.set_ylabel(yl); ax.set_title(ttl, fontsize=11); ax.set_ylim(0, max(v) * 1.15)
    axes[0].axhline(2, color=GRAY, ls="--", lw=0.9)
    save(fig, f"a{NO}_est_days.png", SRC + "。どれも日90〜359 の270日で数えた（180日で見込むときは、見込む日と数える日が日90〜179 で重なる）", y=-0.04)
    print("done", round(time.time() - t0, 1))


if __name__ == "__main__":
    main()
