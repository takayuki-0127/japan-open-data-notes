"""1620 10回の記録で決めたハンデは本当の差からどれだけ外れ、1対1の勝つ割合は組ごとにどれだけ5割から散らばり、
20回・40回ではどこまで縮むのか（ハンディキャップ）"""
import json, time
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from common import save, FIG, RES, DATA, BLUE, ORANGE, GRAY, INK, LIGHT, GREEN
import handi as H

T0 = time.time()
SEED = 1620
NS = [5, 10, 20, 40, 80]
R = 1000
R_ROB = 300
SRC = "出典：架空の大会の参加者50人（作成者が置いた腕と乱数、seed 1620）"


def r4(x):
    return float(round(float(x), 4))


def world(rng_people, mu_lo=100, mu_hi=180, sd_lo=10.0, sd_hi=30.0):
    mu, sd = H.make_players(rng_people, H.N, mu_lo, mu_hi, sd_lo, sd_hi)
    p = H.pmfs(mu, sd)
    ia, ib = H.all_pairs()
    # a を本当の平均が高い人（同じなら番号の小さい人）にそろえる
    swap = mu[ib] > mu[ia]
    a = np.where(swap, ib, ia)
    b = np.where(swap, ia, ib)
    sf = H.diff_sf(p[a], p[b])
    return mu, sd, a, b, sf


def run(rng, mu, sd, a, b, sf, n, reps, keep_first=False):
    rows = np.arange(len(a))
    gap = mu[a] - mu[b]
    sig = np.sqrt(sd[a] ** 2 + sd[b] ** 2)
    pair_dev = np.empty((reps, len(a)))
    err = np.empty((reps, len(a)))
    person_dev = np.empty((reps, H.N))
    first = None
    for r in range(reps):
        rec = H.scores(rng, mu, sd, n)
        m = rec.mean(axis=1)
        t = m[a] - m[b]
        pw = H.win_a(sf, rows, t)          # 上手な人の勝つ割合
        pair_dev[r] = pw - 0.5
        err[r] = t - gap                    # ハンデの外れ（点）
        tot = np.zeros(H.N)
        np.add.at(tot, a, pw)
        np.add.at(tot, b, 1 - pw)
        person_dev[r] = tot / (H.N - 1) - 0.5
        if keep_first and r == 0:
            first = (rec, m, t, pw)
    return dict(pair_dev=pair_dev, err=err, person_dev=person_dev, gap=gap, sig=sig, first=first)


def formula(n):
    """式の目安：外れ÷1回の点の差の散らばり が平均0・標準偏差 1/√n の山の形のとき、勝つ割合＝Φ(z)"""
    z = np.linspace(-8, 8, 160001)
    w = np.exp(-z ** 2 / 2)
    w /= w.sum()
    dev = H.phi(z / np.sqrt(n)) - 0.5
    absd = np.abs(dev)
    out40 = 2 * (1 - H.phi(np.sqrt(n) * 0.2533471031357997))
    out45 = 2 * (1 - H.phi(np.sqrt(n) * 0.12566134685507402))
    return dict(abs_dev_pt=float((absd * w).sum() * 100), sd_pt=float(np.sqrt((dev ** 2 * w).sum()) * 100),
                out40_60_pct=float(out40 * 100), out45_55_pct=float(out45 * 100))


def summ(o, n, sd_people):
    d = o["pair_dev"] * 100
    e = o["err"]
    pdv = o["person_dev"] * 100
    a_rms = np.sqrt(np.mean((sd_people[0] ** 2 + sd_people[1] ** 2 + 1 / 6) / n))
    f = formula(n)
    return dict(
        records=n,
        err_abs_mean=r4(np.abs(e).mean()), err_sd=r4(e.std()), err_rms_formula=r4(a_rms),
        win_better_mean_pct=r4(50 + d.mean()),
        dev_abs_mean_pt=r4(np.abs(d).mean()), dev_sd_pt=r4(d.std()),
        win_p10_pct=r4(50 + np.percentile(d, 10)), win_p90_pct=r4(50 + np.percentile(d, 90)),
        win_min_pct=r4(50 + d.min()), win_max_pct=r4(50 + d.max()),
        out40_60_pct=r4((np.abs(d) > 10).mean() * 100), out45_55_pct=r4((np.abs(d) > 5).mean() * 100),
        better_under50_pct=r4((d < 0).mean() * 100),
        formula_dev_abs_mean_pt=r4(f["abs_dev_pt"]), formula_dev_sd_pt=r4(f["sd_pt"]),
        formula_out40_60_pct=r4(f["out40_60_pct"]), formula_out45_55_pct=r4(f["out45_55_pct"]),
        person_dev_abs_mean_pt=r4(np.abs(pdv).mean()), person_dev_sd_pt=r4(pdv.std()),
        person_out45_55_pct=r4((np.abs(pdv) > 5).mean() * 100),
        person_p10_pct=r4(50 + np.percentile(pdv, 10)), person_p90_pct=r4(50 + np.percentile(pdv, 90)),
    )


def main():
    ss = np.random.SeedSequence(SEED)
    k_people, k_rec, k_rob = ss.spawn(3)
    mu, sd, a, b, sf = world(np.random.default_rng(k_people))
    rows = np.arange(len(a))

    # 参考：本当の平均の差をそのままハンデにしたとき
    ref = H.win_a(sf, rows, mu[a] - mu[b])
    ref_dev = np.abs(ref - 0.5).max() * 100

    rec_keys = k_rec.spawn(len(NS))
    by_n, outs = [], {}
    for n, kk in zip(NS, rec_keys):
        o = run(np.random.default_rng(kk), mu, sd, a, b, sf, n, R, keep_first=(n in (10, 20, 40)))
        outs[n] = o
        by_n.append(summ(o, n, (sd[a], sd[b])))
    by_n = pd.DataFrame(by_n)
    by_n.to_csv(RES / "by_records.csv", index=False)

    # 10回の記録で、組の性質ごとの散らばり
    o10 = outs[10]
    d10 = np.abs(o10["pair_dev"]) * 100
    gap = o10["gap"]
    sig = o10["sig"]
    gap_bins = [(0, 10), (10, 30), (30, 50), (50, 81)]
    rows_gap = []
    for lo, hi in gap_bins:
        sel = (gap >= lo) & (gap < hi)
        rows_gap.append(dict(kind="本当の平均の差", band=f"{lo}〜{hi - 1}点" if hi < 81 else f"{lo}点以上",
                             pairs=int(sel.sum()), dev_abs_mean_pt=r4(d10[:, sel].mean()),
                             out40_60_pct=r4((d10[:, sel] > 10).mean() * 100)))
    q = np.quantile(sig, [1 / 3, 2 / 3])
    sig_bins = [(0, q[0], "小さい3分の1"), (q[0], q[1], "中ほどの3分の1"), (q[1], 1e9, "大きい3分の1")]
    for lo, hi, lab in sig_bins:
        sel = (sig >= lo) & (sig < hi)
        rows_gap.append(dict(kind="2人の点のばらつき（√(σa²+σb²)）", band=f"{lab}（{sig[sel].min():.1f}〜{sig[sel].max():.1f}点）",
                             pairs=int(sel.sum()), dev_abs_mean_pt=r4(d10[:, sel].mean()),
                             out40_60_pct=r4((d10[:, sel] > 10).mean() * 100)))
    by_pair_kind = pd.DataFrame(rows_gap)
    by_pair_kind.to_csv(RES / "by_pair_kind_n10.csv", index=False)

    # 確かめ：参加者の置き方を変えた6通り
    rob = []
    settings = [(100, 180, 10, 30), (100, 180, 5, 15), (100, 180, 20, 40),
                (130, 150, 10, 30), (130, 150, 5, 15), (130, 150, 20, 40)]
    keys = k_rob.spawn(len(settings))
    for (ml, mh, sl, sh), kk in zip(settings, keys):
        kp, kr = kk.spawn(2)
        mu2, sd2, a2, b2, sf2 = world(np.random.default_rng(kp), ml, mh, sl, sh)
        rk = kr.spawn(3)
        for n, k3 in zip([10, 20, 40], rk):
            o = run(np.random.default_rng(k3), mu2, sd2, a2, b2, sf2, n, R_ROB)
            s = summ(o, n, (sd2[a2], sd2[b2]))
            rob.append(dict(mean_range=f"{ml}〜{mh}", sd_range=f"{sl}〜{sh}", **{k: s[k] for k in
                            ["records", "err_abs_mean", "dev_abs_mean_pt", "out40_60_pct", "formula_dev_abs_mean_pt",
                             "person_dev_abs_mean_pt", "person_out45_55_pct"]}))
    rob = pd.DataFrame(rob)
    rob.to_csv(RES / "robust.csv", index=False)

    # データ：参加者と、最初の1回の記録
    f10, f20, f40 = outs[10]["first"], outs[20]["first"], outs[40]["first"]
    pd.DataFrame(dict(player=np.arange(1, H.N + 1), true_mean=mu.astype(int), true_sd=sd,
                      record_mean_10=np.round(f10[1], 4), record_mean_20=np.round(f20[1], 4),
                      record_mean_40=np.round(f40[1], 4))).to_csv(DATA / "players.csv", index=False)
    rec10 = f10[0]
    pd.DataFrame(rec10.astype(int), columns=[f"r{i + 1}" for i in range(10)]).assign(
        player=np.arange(1, H.N + 1))[["player"] + [f"r{i + 1}" for i in range(10)]].to_csv(DATA / "records_10_first.csv", index=False)
    pd.DataFrame(dict(better=a + 1, other=b + 1, true_gap=(mu[a] - mu[b]).astype(int),
                      handicap_10=np.round(f10[2], 4), error_10=np.round(f10[2] - (mu[a] - mu[b]), 4),
                      win_better_10_pct=np.round(f10[3] * 100, 4))).to_csv(DATA / "pairs_10_first.csv", index=False)

    def row(n):
        return by_n[by_n.records == n].iloc[0].to_dict()

    main_js = dict(
        seed=SEED, players=H.N, pairs=int(len(a)), reps=R,
        people=dict(mean_min=int(mu.min()), mean_max=int(mu.max()), sd_min=float(sd.min()), sd_max=float(sd.max()),
                    sd_rms=r4(np.sqrt((sd ** 2).mean()))),
        true_gap_handicap_max_dev_pt=r4(ref_dev),
        by_records={str(n): row(n) for n in NS},
        shrink_10_to_40=dict(err_abs=r4(row(40)["err_abs_mean"] / row(10)["err_abs_mean"]),
                             dev_abs=r4(row(40)["dev_abs_mean_pt"] / row(10)["dev_abs_mean_pt"]),
                             person_dev_abs=r4(row(40)["person_dev_abs_mean_pt"] / row(10)["person_dev_abs_mean_pt"])),
        formula_dev_gap_max_pt=r4((by_n.dev_abs_mean_pt - by_n.formula_dev_abs_mean_pt).abs().max()),
        person_vs_pair_10=r4(row(10)["person_dev_abs_mean_pt"] / row(10)["dev_abs_mean_pt"]),
        first_10=dict(dev_abs_mean_pt=r4(np.abs(f10[3] - 0.5).mean() * 100),
                      out40_60_pct=r4((np.abs(f10[3] - 0.5) > 0.1).mean() * 100),
                      win_min_pct=r4(f10[3].min() * 100), win_max_pct=r4(f10[3].max() * 100)),
        robust_range=dict(dev_abs_10=[r4(rob[rob.records == 10].dev_abs_mean_pt.min()), r4(rob[rob.records == 10].dev_abs_mean_pt.max())],
                          dev_abs_40=[r4(rob[rob.records == 40].dev_abs_mean_pt.min()), r4(rob[rob.records == 40].dev_abs_mean_pt.max())],
                          err_abs_10=[r4(rob[rob.records == 10].err_abs_mean.min()), r4(rob[rob.records == 10].err_abs_mean.max())]),
    )

    # 図1：組ごとの勝つ割合の散らばり
    fig, ax = plt.subplots(figsize=(7.4, 4.2))
    bins = np.arange(0.5, 101, 3.0)  # 50% が真ん中に来る3%刻み
    for n, col, lab in [(10, ORANGE, "10回"), (20, BLUE, "20回（共通の場）"), (40, GREEN, "40回")]:
        v = 50 + outs[n]["pair_dev"].ravel() * 100
        h, _ = np.histogram(v, bins)
        ax.stairs(h / h.sum() * 100, bins, color=col, lw=1.8, label=f"記録{lab}")
    ax.axvline(50, color=GRAY, lw=1, ls="--")
    ax.set_xlim(10, 90)
    ax.set_ylim(0, None)
    ax.set_xlabel("ハンデ付きの1対1で、本当の平均が高い人の勝つ割合（%）")
    ax.set_ylabel("組の割合（%、3%刻み）")
    ax.set_title("記録の回数ごとの、1対1の勝つ割合の散らばり（1,225組×1,000回）")
    ax.legend(frameon=False)
    save(fig, "a1620_pair_hist.png", SRC)

    # 図2：記録の回数と5割からの離れ（組・人）
    fig, ax = plt.subplots(figsize=(7.4, 4.2))
    x = np.arange(len(NS))
    w = 0.38
    b1 = ax.bar(x - w / 2, by_n.dev_abs_mean_pt, w, color=BLUE, label="組ごと（1対1）")
    b2 = ax.bar(x + w / 2, by_n.person_dev_abs_mean_pt, w, color=ORANGE, label="人ごと（49人との平均）")
    ax.scatter(x - w / 2, by_n.formula_dev_abs_mean_pt, color=INK, marker="_", s=300, zorder=3, label="組ごとの式の目安")
    for bb in list(b1) + list(b2):
        ax.text(bb.get_x() + bb.get_width() / 2, bb.get_height() + 0.15, f"{bb.get_height():.2f}", ha="center", fontsize=8.5)
    ax.set_xticks(x, [f"{n}回" for n in NS])
    ax.set_ylim(0, by_n.dev_abs_mean_pt.max() * 1.25)
    ax.set_xlabel("ハンデを決めた記録の回数")
    ax.set_ylabel("勝つ割合の5割からの離れ（平均、ポイント）")
    ax.set_title("記録の回数と、勝つ割合の5割からの離れ")
    ax.legend(frameon=False)
    save(fig, "a1620_by_records.png", SRC)

    # 図3：確かめ
    fig, ax = plt.subplots(figsize=(7.8, 4.2))
    labs = [f"平均{m}\nばらつき{s}" for m, s in zip(rob[rob.records == 10].mean_range, rob[rob.records == 10].sd_range)]
    x = np.arange(len(labs))
    w = 0.27
    for i, (n, col) in enumerate([(10, ORANGE), (20, BLUE), (40, GREEN)]):
        v = rob[rob.records == n].dev_abs_mean_pt.values
        bb = ax.bar(x + (i - 1) * w, v, w, color=col, label=f"記録{n}回")
        for r_ in bb:
            ax.text(r_.get_x() + r_.get_width() / 2, r_.get_height() + 0.12, f"{r_.get_height():.1f}", ha="center", fontsize=7.5)
    ax.set_xticks(x, labs, fontsize=8.5)
    ax.set_ylim(0, rob.dev_abs_mean_pt.max() * 1.25)
    ax.set_ylabel("組ごとの5割からの離れ（平均、ポイント）")
    ax.set_title("参加者の置き方を変えた6通り（各300回）")
    ax.legend(frameon=False, ncol=3)
    save(fig, "a1620_robust.png", SRC)

    with open(RES / "a1620_main.json", "w", encoding="utf-8") as fp:
        json.dump(main_js, fp, ensure_ascii=False, indent=1)
    print(json.dumps(main_js, ensure_ascii=False, indent=1))
    print(by_pair_kind.to_string())
    print(rob.to_string())
    print(f"{time.time() - T0:.1f} sec")


if __name__ == "__main__":
    main()
