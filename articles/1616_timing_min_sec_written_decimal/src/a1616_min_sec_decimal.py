"""1616 「4分50秒」を「4.50分」と書いた記録が1割まざると、平均のタイムと順位はどれだけずれ、どの記録が目立たずに残るのか
企画68の共通の場：架空の地域の大人の記録会。参加者200人（番号1〜200だけ）。1,000mを10人ずつ20組で走る（組はくじ）。
1,000mの本当のタイムは平均240秒・標準偏差25秒（190〜330秒に収める。外れたら引き直す）。その日の調子の振れは1回ごとに標準偏差1.5%。
機械の時計は0.001秒まで、誤差なし（正しい答え）。5kmは1,000mの5.4倍に1人ずつ±2%の振れ（一様）を掛け、合図からスタートの線を越えるまで0〜90秒。seed 1616
この場面で足したもの（作成者が置いた）：
- 記録の表は「分」の小数で書く決まり（小数第3位まで。4分50秒＝4.833分）
- 200人のうち1割（20人、でたらめに選ぶ）の記録を、係が「分.秒」の形で書いた（秒は切り捨てた整数。4分50.7秒→4.50）。表を読む側はすべて分の小数として読む
- 見つけ方の比べ：①平均±標準偏差の3倍の外、②四分位の幅の1.5倍の外、③小数の部分が0.60以上（「分.秒」ではありえない）、④同じ組の着順と記録のタイムの順が合わない
1日を作り直して5,000回。確かめ：まざる割合5%・20%、正しい書き方を小数第2位（0.6秒刻み）、5km（一斉に出る、合図からのタイム。④は200人の着順で照らす）
"""
import json, time
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from common import save, DATA, RES, BLUE, ORANGE, GRAY, INK, LIGHT, GREEN

SEED = 1616
N, H, G = 200, 20, 10
REPS = 5000
SRC = "出典：架空の記録会の記録の表、200人（作成者が置いた本当のタイム・書き方の取り違えからの乱数、seed 1616）"


def r(v, k=3):
    return round(float(v), k)


def true_times(rng, shape):
    t = rng.normal(240, 25, shape)
    bad = (t < 190) | (t > 330)
    while bad.any():
        t[bad] = rng.normal(240, 25, bad.sum())
        bad = (t < 190) | (t > 330)
    return t


def ranks(v):
    return np.argsort(np.argsort(v, 1, kind="stable"), 1, kind="stable") + 1


def sim(rng, reps=REPS, rate=0.10, dec=3, event="1000"):
    T = true_times(rng, (reps, N))
    if event == "1000":
        t = np.round(T * (1 + rng.normal(0, 0.015, (reps, N))), 3)
        heat = np.argsort(rng.random((reps, N)), 1) % H
    else:
        T5 = T * 5.4 * (1 + rng.uniform(-0.02, 0.02, (reps, N)))
        t = np.round(T5 * (1 + rng.normal(0, 0.015, (reps, N))) + rng.uniform(0, 90, (reps, N)), 3)
        heat = np.zeros((reps, N), dtype=int)
    nmis = int(round(rate * N))
    mis = np.zeros((reps, N), bool)
    idx = np.argsort(rng.random((reps, N)), 1)[:, :nmis]
    np.put_along_axis(mis, idx, True, 1)
    m = np.floor(t / 60); ss = np.floor(t - 60 * m)
    written_ms = m + ss / 100
    written_ok = np.round(t / 60, dec)
    written = np.where(mis, written_ms, written_ok)
    read = written * 60
    err = read - t
    # 見つけ方
    mu, sd = read.mean(1, keepdims=True), read.std(1, keepdims=True)
    f_sd = np.abs(read - mu) > 3 * sd
    q1, q3 = np.percentile(read, 25, axis=1, keepdims=True), np.percentile(read, 75, axis=1, keepdims=True)
    iqr = q3 - q1
    f_iqr = (read < q1 - 1.5 * iqr) | (read > q3 + 1.5 * iqr)
    frac = np.round(written - np.floor(written), 3)
    f_frac = frac >= 0.60
    # ④同じ組の着順（機械の時計の順）と記録の順が合わない
    f_order = np.zeros((reps, N), bool)
    for h in range(heat.max() + 1):
        sel = heat == h
        # 組ごとに n×10 の表にする
        cnt = sel.sum(1)[0]
        ti = t[sel].reshape(reps, cnt); ri = read[sel].reshape(reps, cnt)
        ahead = ti[:, :, None] < ti[:, None, :]  # j が i より先に着いた → ahead[:, j, i]
        inv = ahead & (ri[:, :, None] > ri[:, None, :])  # 先に着いた j の記録の方が遅い
        bad = inv.any(1) | inv.any(2)
        f_order[sel] = bad.reshape(-1)
    return {"t": t, "read": read, "mis": mis, "err": err, "ss": ss, "f_sd": f_sd, "f_iqr": f_iqr, "f_frac": f_frac, "f_order": f_order}


def summ(o):
    t, read, mis, err = o["t"], o["read"], o["mis"], o["err"]
    rt, rr = ranks(t), ranks(read)
    up = rt - rr
    top_t, top_r = rt <= 20, rr <= 20
    ra = rt - rt.mean(1, keepdims=True); rb = rr - rr.mean(1, keepdims=True)
    rho = float(np.mean((ra * rb).sum(1) / np.sqrt((ra ** 2).sum(1) * (rb ** 2).sum(1))))
    d = {"mean_shift_all_sec": r((read.mean(1) - t.mean(1)).mean()),
         "mean_err_mis_sec": r(err[mis].mean()), "err_mis_p10": r(np.percentile(err[mis], 10)), "err_mis_p90": r(np.percentile(err[mis], 90)),
         "err_mis_min": r(err[mis].min()), "err_ok_absmax": r(np.abs(err[~mis]).max(), 4),
         "rank_up_mis_mean": r(up[mis].mean(), 2), "rank_up_mis_p90": r(np.percentile(up[mis], 90), 1), "rank_up_mis_max": int(up[mis].max()),
         "rank_down_ok_mean": r(-up[~mis].mean(), 3),
         "top20_mis_share_pct": r(100 * (top_r & mis).sum() / top_r.sum(), 2), "top20_mis_share_true_pct": r(100 * (top_t & mis).sum() / top_t.sum(), 2),
         "top20_ok_pushed_out": r((top_t & ~top_r & ~mis).sum(1).mean(), 3),
         "rank_corr": r(rho, 5)}
    for k in ["f_sd", "f_iqr", "f_frac", "f_order"]:
        d[f"{k}_mis_caught_pct"] = r(100 * (o[k] & mis).sum() / mis.sum(), 2)
        d[f"{k}_ok_flagged_per_day"] = r((o[k] & ~mis).sum(1).mean(), 3)
    d["frac_below_060_per_day"] = r((~o["f_frac"]).sum(1).mean(), 3)
    return d


def main():
    t0 = time.time()
    rng = np.random.default_rng(SEED)
    o = sim(rng)
    base = summ(o)
    # 誤差の大きさごとの見つかり方
    mis = o["mis"]; e = -o["err"][mis]; fo = o["f_order"][mis]
    bins = [0, 5, 10, 15, 20, 25]
    rows = []
    for lo, hi in zip(bins[:-1], bins[1:]):
        b = (e >= lo) & (e < hi)
        rows.append({"err_faster_sec": f"{lo}〜{hi}秒", "share_of_mis_pct": r(100 * b.mean(), 2), "order_check_caught_pct": r(100 * fo[b].mean(), 2),
                     "sd3_caught_pct": r(100 * o["f_sd"][mis][b].mean(), 2)})
    byerr = pd.DataFrame(rows)
    byerr.to_csv(RES / "by_error_size.csv", index=False)
    # 秒の部分ごとの誤差（式：0.4×秒＋小数）
    ss = o["ss"][mis]
    sse = pd.DataFrame({"ss": ss, "err": -o["err"][mis]}).groupby("ss")["err"].mean().reset_index()
    sse["formula_0p4ss_plus_half"] = 0.4 * sse["ss"] + 0.5
    sse["err"] = sse["err"].round(3); sse["formula_0p4ss_plus_half"] = sse["formula_0p4ss_plus_half"].round(3)
    sse = sse.rename(columns={"ss": "seconds_part", "err": "err_faster_sec_mean"})
    sse["seconds_part"] = sse["seconds_part"].astype(int)
    sse.to_csv(RES / "err_by_seconds_part.csv", index=False)

    # 確かめ
    checks = [dict(case="基本（1,000m・1割・小数第3位）", **base)]
    for name, kw in [("まざる割合5%", dict(rate=0.05)), ("まざる割合20%", dict(rate=0.20)),
                     ("正しい書き方を小数第2位", dict(dec=2)), ("5km（合図からのタイム）", dict(event="5k"))]:
        oc = sim(np.random.default_rng(SEED + 10 + len(checks)), reps=2000, **kw)
        checks.append(dict(case=name, **summ(oc)))
    ch = pd.DataFrame(checks)
    ch.to_csv(RES / "checks.csv", index=False)

    # 1日分のデータ
    o1 = sim(np.random.default_rng(SEED + 1), reps=1)
    rr = ranks(o1["read"])[0]; rt = ranks(o1["t"])[0]
    m = np.floor(o1["t"][0] / 60)
    one = pd.DataFrame({"runner": np.arange(1, N + 1), "machine_sec": np.round(o1["t"][0], 3),
                        "written_min": np.round(o1["read"][0] / 60, 3), "read_sec": np.round(o1["read"][0], 3),
                        "written_as_min_sec": o1["mis"][0].astype(int), "rank_machine": rt, "rank_record": rr,
                        "flag_sd3": o1["f_sd"][0].astype(int), "flag_order": o1["f_order"][0].astype(int)})
    one.to_csv(DATA / "record_sheet_one_day.csv", index=False)
    one_mis = one[one["written_as_min_sec"] == 1]

    head = dict(base)
    head.update({"true_mean_sec": r(o["t"].mean()),
                 "max_gap_seconds_part_vs_formula": r((sse["err_faster_sec_mean"] - sse["formula_0p4ss_plus_half"]).abs().max(), 3),
                 "mis_read_sec_min_max": [r(o["read"][o["mis"]].min()), r(o["read"][o["mis"]].max())],
                 "ok_read_sec_min_max": [r(o["read"][~o["mis"]].min()), r(o["read"][~o["mis"]].max())],
                 "share_of_mis_bins_total_pct": r(byerr["share_of_mis_pct"].sum(), 2),
                 "err_formula_note": "記録−本当＝−(0.4×秒の部分＋秒の小数)",
                 "one_day_mis_rank_up_max": int((one_mis["rank_machine"] - one_mis["rank_record"]).max()),
                 "one_day_mis_in_top20": int((one_mis["rank_record"] <= 20).sum()),
                 "one_day_mis_flag_sd3": int(one_mis["flag_sd3"].sum()), "one_day_mis_flag_order": int(one_mis["flag_order"].sum())})
    out = {"seed": SEED, "reps": REPS, "headline": head, "by_error_size": byerr.to_dict("records"), "checks": ch.to_dict("records")}
    with open(RES / "a1616_main.json", "w", encoding="utf-8") as fp:
        json.dump(out, fp, ensure_ascii=False, indent=1)

    # 図1：1日分の記録（機械の時計と記録の表）
    fig, ax = plt.subplots(figsize=(7.4, 4.4))
    ok = one[one["written_as_min_sec"] == 0]
    ax.scatter(ok["machine_sec"], ok["read_sec"], s=12, color=GRAY, label="分の小数で書いた記録（180人）")
    ax.scatter(one_mis["machine_sec"], one_mis["read_sec"], s=26, color=ORANGE, label="「分.秒」で書いた記録（20人）")
    lim = [185, 335]
    ax.plot(lim, lim, color=INK, lw=0.8, ls=":")
    ax.set_xlim(lim); ax.set_ylim(lim)
    ax.set_xlabel("機械の時計のタイム（秒）"); ax.set_ylabel("記録の表から読んだタイム（秒）")
    ax.set_title("「分.秒」で書いた記録は、本当より速く読まれる（1日分）")
    ax.legend(frameon=False, fontsize=9, loc="upper left")
    save(fig, "a1616_one_day.png", SRC)

    # 図2：秒の部分ごとの誤差
    fig, ax = plt.subplots(figsize=(7.4, 4.2))
    ax.bar(sse["seconds_part"], sse["err_faster_sec_mean"], color=BLUE, width=0.8, label="乱数（5,000回の平均）")
    ax.plot(sse["seconds_part"], sse["formula_0p4ss_plus_half"], color=ORANGE, lw=1.2, label="式：0.4×秒の部分＋0.5")
    ax.set_ylim(0, 26)
    ax.set_xlabel("書いた「秒」の部分（4分50秒なら50）"); ax.set_ylabel("本当より速く読まれる秒数（平均）")
    ax.set_title("「分.秒」の取り違えで速く読まれる秒数")
    ax.legend(frameon=False, fontsize=9, loc="upper left")
    save(fig, "a1616_err_by_seconds.png", SRC)

    # 図3：見つけ方ごとに見つかった割合
    names = ["平均±標準偏差の3倍の外", "四分位の幅の1.5倍の外", "同じ組の着順と合わない"]
    caught = [base[f"{k}_mis_caught_pct"] for k in ["f_sd", "f_iqr", "f_order"]]
    falsef = [base[f"{k}_ok_flagged_per_day"] for k in ["f_sd", "f_iqr", "f_order"]]
    fig, ax = plt.subplots(figsize=(7.6, 4.3))
    x = np.arange(3)
    ax.bar(x, caught, color=BLUE, width=0.55)
    for xi, c, f in zip(x, caught, falsef):
        ax.text(xi, c + 1.5, f"{c:.2f}%\n（ほかの記録も1日{f:.3f}人）", ha="center", fontsize=8.5)
    ax.set_xticks(x); ax.set_xticklabels(names, fontsize=9.5)
    ax.set_ylim(0, 100); ax.set_ylabel("「分.秒」の記録のうち引っかかった割合（%）")
    ax.set_title("見つけ方ごとに、「分.秒」の記録が引っかかった割合")
    save(fig, "a1616_detect.png", SRC)
    print(json.dumps(head, ensure_ascii=False, indent=1))
    print(byerr); print("sec", time.time() - t0)


if __name__ == "__main__":
    main()
