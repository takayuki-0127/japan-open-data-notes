"""2334 出る間隔が2分から2分30秒に延びた1時間のあと、ふつうの列の待ちは何時間延びたままなのか？（乗り物の待ち列）

企画128の共通の場（場の種2325、60日）・基準の乗せ方で、出る時刻だけを変える。
times=dispatch_times(slow=(10800, 14400, 150))：前の台が12:00〜13:00 未満に出たとき、次の台は150秒後（その1時間に出る台は30台→24台）。
同じ組で基準（2分おき）と比べ、乗った秒の差を数える。
延びたまま＝待ちが1分以上延びたふつうの列の組のうち、いちばん遅く着いた組の着いた時刻−延びた1時間の終わり（時間）。60日の平均。
確かめ：延びる時間帯 10:00〜11:00・16:00〜17:00、延びる幅 135秒・180秒、くり返しの場 seed=[2334, k]（k＝1〜3）。
"""
import json
import time
import numpy as np
import matplotlib.pyplot as plt
from common import (make_field, run_field, simulate_day, dispatch_times, line_stats, field_check, FIELD_EXPECTED, OPEN_S,
                    RES, DATA, save, BLUE, ORANGE, GRAY, INK, GREEN, LIGHT)

NO = 2334
SRC = f"出典：作成者が置いた架空のデータ（記事{NO}）。企画128の共通の場（場の種2325）、60日"
BIN = 900          # 着いた時刻の区切り（15分）
NB = OPEN_S // BIN


def compare(field, base, slow):
    """slow=(a, b, s) の出る時刻で動かし、同じ組で基準と比べる"""
    tm = dispatch_times(slow=slow)
    rec, extra, ncar, last_shift, share1 = [], [], [], [], []
    W = np.zeros(NB); P = np.zeros(NB)
    days = []
    for d, (g0, c0) in zip(field, base):
        g1, c1 = simulate_day(d, times=tm)
        ok = g0["line"] == 0
        dw = (g1["board"] - g0["board"]) / 60
        late = np.nonzero((dw >= 1) & ok)[0]
        r = (int(g0["t"][late[-1]]) - slow[1]) / 3600 if len(late) else 0.0
        rec.append(r)
        sz = g0["size"][ok]
        ex = float((dw[ok] * sz).sum() / sz.sum())
        extra.append(ex)
        ncar.append(int(((c1["T"] > slow[0]) & (c1["T"] <= slow[1])).sum()))
        last_shift.append((int(c1["T"][-1]) - int(c0["T"][-1])) / 60)
        share1.append(float(sz[dw[ok] >= 1].sum() / sz.sum() * 100))
        b = (g0["t"][ok] // BIN).astype(int)
        W += np.bincount(b, weights=dw[ok] * sz, minlength=NB)
        P += np.bincount(b, weights=sz, minlength=NB)
        days.append({"day": len(days) + 1, "recover_h": r, "extra_wait_min": ex, "max_extra_min": float(dw[ok].max()),
                     "last_car_shift_min": last_shift[-1], "share_delayed_1min_pct": share1[-1]})
    rec = np.array(rec)
    return {
        "slow": list(slow), "cars_in_slow_hour": float(np.mean(ncar)),
        "recover_h_mean": float(rec.mean()), "recover_h_min": float(rec.min()), "recover_h_max": float(rec.max()),
        "recover_h_q50": float(np.quantile(rec, 0.5, method="inverted_cdf")),
        "window_h": (OPEN_S - slow[1]) / 3600,
        "recover_share_of_window_pct": float(rec.mean() / ((OPEN_S - slow[1]) / 3600) * 100),
        "days_until_last_30min": int((rec >= (OPEN_S - slow[1]) / 3600 - 0.5).sum()),
        "days_recover_le_1h": int((rec <= 1).sum()),
        "extra_wait_min_mean": float(np.mean(extra)),
        "share_delayed_1min_pct_mean": float(np.mean(share1)),
        "last_car_shift_min_mean": float(np.mean(last_shift)),
    }, W / np.where(P > 0, P, 1), days


def queue_by_time(field, times=None):
    """台が出たあと列に残った人数を、出た時刻の15分ごとに60日で平均する"""
    S = np.zeros(NB + 8); C = np.zeros(NB + 8)
    for d in field:
        g, c = simulate_day(d, times=times)
        b = np.minimum((c["T"] - 1) // BIN, NB + 7).astype(int)
        S += np.bincount(b, weights=c["left"], minlength=NB + 8)
        C += np.bincount(b, minlength=NB + 8)
    return S / np.where(C > 0, C, 1)


def main():
    t0 = time.time()
    got, raw = field_check()
    out = {"field_check": {"expected": FIELD_EXPECTED, "got": got, "raw": raw, "all_equal": got == FIELD_EXPECTED}}
    F = make_field()
    base = run_field(F)
    out["base"] = {"normal": line_stats(base, 0)}
    tm = dispatch_times(slow=(10800, 14400, 150))
    slow_res = [simulate_day(d, times=tm) for d in F]
    out["slow_12_13_normal"] = line_stats(slow_res, 0)

    variants = [("12:00〜13:00、150秒（主な比べ）", (10800, 14400, 150)),
                ("10:00〜11:00、150秒", (3600, 7200, 150)),
                ("16:00〜17:00、150秒", (25200, 28800, 150)),
                ("12:00〜13:00、135秒", (10800, 14400, 135)),
                ("12:00〜13:00、180秒", (10800, 14400, 180))]
    rob, curves = [], {}
    for name, slow in variants:
        r, curve, days = compare(F, base, slow)
        r["variant"] = name
        rob.append(r); curves[name] = curve
        if slow == (10800, 14400, 150):
            out["main"] = r
            main_days = days
        print(name, round(time.time() - t0, 1))
    out["robust"] = rob

    rep = []
    for k in (1, 2, 3):
        Fk = make_field(seed=[NO, k])
        bk = run_field(Fk)
        r, _, _ = compare(Fk, bk, (10800, 14400, 150))
        rep.append({"seed": f"[{NO}, {k}]", "recover_h_mean": r["recover_h_mean"], "recover_h_min": r["recover_h_min"],
                    "recover_h_max": r["recover_h_max"], "extra_wait_min_mean": r["extra_wait_min_mean"],
                    "cars_in_slow_hour": r["cars_in_slow_hour"]})
    out["repeat"] = rep
    print("repeat", round(time.time() - t0, 1))

    qb = queue_by_time(F); qs = queue_by_time(F, tm)
    out["extra_wait_by_arrival_15min_max"] = {k: float(np.max(v)) for k, v in curves.items()}
    out["extra_wait_by_arrival_15min"] = {k: [float(x) for x in v] for k, v in curves.items()}

    with open(RES / f"a{NO}_main.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)

    def wcsv(path, rows):
        with open(path, "w", encoding="utf-8") as f:
            ks = list(rows[0].keys()); f.write(",".join(ks) + "\n")
            for x in rows:
                f.write(",".join(f"{x[k]:.6f}" if isinstance(x[k], float) else str(x[k]) for k in ks) + "\n")
    wcsv(RES / "robust.csv", [{k: v for k, v in r.items() if k != "slow"} for r in rob])
    wcsv(RES / "repeat.csv", rep)
    wcsv(DATA / "days_main.csv", main_days)
    names = [n for n, _ in variants]
    crows = []
    for b in range(NB):
        row = {"arrive_from": f"{9 + b * BIN // 3600}:{(b * BIN % 3600) // 60:02d}"}
        for i, n in enumerate(names):
            row[f"extra_min_v{i + 1}"] = float(curves[n][b])
        crows.append(row)
    wcsv(DATA / "extra_wait_by_arrival.csv", crows)
    qrows = [{"depart_bin_from": f"{9 + b * BIN // 3600}:{(b * BIN % 3600) // 60:02d}", "left_base": float(qb[b]),
              "left_slow_12_13": float(qs[b])} for b in range(NB + 8)]
    wcsv(DATA / "queue_by_depart_time.csv", qrows)

    # ---- 図1：列に残った人数（基準と、12時台に延びた日） ----
    x = 9 + (np.arange(NB + 8) + 0.5) * BIN / 3600
    fig, ax = plt.subplots(figsize=(9, 4.4))
    ax.axvspan(12, 13, color=LIGHT, alpha=0.5, lw=0)
    ax.text(12.5, max(qs) * 1.03, "間隔が\n2分30秒", ha="center", va="bottom", fontsize=9, color=INK)
    ax.plot(x, qb, color=GRAY, lw=2, label="いつも2分おき")
    ax.plot(x, qs, color=ORANGE, lw=2, label="12:00〜13:00 だけ2分30秒おき")
    ax.set_xticks(range(9, 22)); ax.set_xticklabels([f"{h}時" for h in range(9, 22)], fontsize=9)
    ax.set_xlabel("台が出た時刻"); ax.set_ylabel("台が出たあと列に残った人数（60日の平均）")
    ax.set_ylim(0, max(qs) * 1.2); ax.legend(frameon=False, loc="upper right")
    ax.set_title("延びた1時間で増えた列は、夕方まで残る")
    save(fig, f"a{NO}_queue_by_time.png", SRC + "。15分ごとに平均")

    # ---- 図2：着いた時刻ごとの待ちの延び（延びた時間帯で比べる） ----
    xa = 9 + (np.arange(NB) + 0.5) * BIN / 3600
    fig, ax = plt.subplots(figsize=(9, 4.4))
    for (n, c) in zip(names[:3], [ORANGE, BLUE, GREEN]):
        ax.plot(xa, curves[n], color=c, lw=2, label=n.replace("、150秒（主な比べ）", "").replace("、150秒", "") + " に延びた")
    ax.set_xticks(range(9, 20)); ax.set_xticklabels([f"{h}時" for h in range(9, 20)], fontsize=9)
    ax.set_xlabel("着いた時刻（15分ごと）"); ax.set_ylabel("待ちの延び（分、ふつうの列、60日の平均）")
    ax.set_ylim(0, None); ax.legend(frameon=False, loc="upper left", fontsize=9.5)
    ax.set_title("1時間だけ2分30秒おきにしたときの、着いた時刻ごとの待ちの延び")
    save(fig, f"a{NO}_extra_by_arrival.png", SRC + "。同じ組で、2分おきと比べた乗った秒の差")

    # ---- 図3：日ごとの延びたままの時間 ----
    rh = np.array([d["recover_h"] for d in main_days])
    fig, ax = plt.subplots(figsize=(8.5, 4.2))
    ax.bar(np.arange(1, len(rh) + 1), rh, color=BLUE, width=0.75)
    ax.axhline(6, color=GRAY, ls="--", lw=1, label="6時間＝19:00（来る人が止まる）")
    ax.axhline(rh.mean(), color=ORANGE, lw=1.2, label=f"60日の平均 {rh.mean():.3f}時間")
    ax.set_xlabel("日"); ax.set_ylabel("延びたままの時間（時間、13:00 から）")
    ax.set_ylim(0, 7.6); ax.set_xlim(0, len(rh) + 1)
    ax.legend(frameon=False, loc="upper left", ncol=2, fontsize=9)
    ax.set_title("待ちが1分以上延びた組が、13:00 のあと何時間後に着いた組まで続いたか")
    save(fig, f"a{NO}_recover_by_day.png", SRC + "。12:00〜13:00 に出る台の間隔を150秒にした置き方")
    print("done", round(time.time() - t0, 1))


if __name__ == "__main__":
    main()
