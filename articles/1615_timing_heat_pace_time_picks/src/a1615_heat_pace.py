"""1615 組の中の顔ぶれでペースが変わる（速い人のいる組は全体が少し速くなる）と置くと、タイムの速い順で拾われる人は、速い人の多い組にどれだけ偏るのか
企画68の共通の場：架空の地域の大人の記録会。参加者200人（番号1〜200だけ）。1周400mのトラックの1,000mを10人ずつ20組で走る。組はくじ。
1,000mの本当のタイムは平均240秒・標準偏差25秒（190〜330秒に収める。外れたら引き直す）。その日の調子の振れは1回ごとに標準偏差1.5%。
機械の時計は0.001秒まで、誤差なし。seed 1615
この場面で足したもの（作成者が置いた）：
- 組のペース：組のほかの9人の本当のタイムの平均が、200人の本当のタイムの平均より1秒速いごとに、その人のタイムが0.3秒速くなる（遅いときは遅くなる）
  タイム＝本当のタイム×(1＋調子の振れ)＋0.3×(ほかの9人の平均−200人の平均)
- 次へ進む決まり：各組の着順の上位2人（40人）と、残り160人の中でタイムの速い8人（タイムで拾う）
- 組の速さ：組の10人の本当のタイムの平均。速い順に5組ずつ4つに分ける
1日を作り直して5,000回（くじ・本当のタイム・調子の振れを毎回引き直す）。同じ乱数で、ペースの効き目を0にしたときと比べる
確かめ：効き目0・0.15・0.5、タイムで拾う人数4・16、調子の振れ1.0%・2.5%、組でいちばん速い人に引っぱられる置き方
"""
import json, time
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from common import save, DATA, RES, BLUE, ORANGE, GRAY, INK, LIGHT, GREEN

SEED = 1615
N, H, G = 200, 20, 10
REPS = 5000
SRC = "出典：架空の記録会の1,000m、200人・20組（作成者が置いた本当のタイム・組のペース・調子の振れからの乱数、seed 1615）"
QN = ["速い5組", "2番目の5組", "3番目の5組", "遅い5組"]


def r(v, k=3):
    return round(float(v), k)


def true_times(rng, shape):
    t = rng.normal(240, 25, shape)
    bad = (t < 190) | (t > 330)
    while bad.any():
        t[bad] = rng.normal(240, 25, bad.sum())
        bad = (t < 190) | (t > 330)
    return t


def draw(rng, reps, sd):
    T = true_times(rng, (reps, N))
    heat = np.argsort(rng.random((reps, N)), 1) % H  # くじ：各組10人
    E = rng.normal(0, sd, (reps, N))
    return T, heat, E


def run(T, heat, E, beta, picks=8, model="mean"):
    reps = T.shape[0]
    # 組ごとの並べかえ
    order = np.argsort(heat * 1000 + 0, axis=1, kind="stable")  # 組の順に並べる
    Th = np.take_along_axis(T, order, 1).reshape(reps, H, G)
    Eh = np.take_along_axis(E, order, 1).reshape(reps, H, G)
    fmean = T.mean(1)[:, None, None]
    if model == "mean":
        others = (Th.sum(2, keepdims=True) - Th) / (G - 1)
        pace = beta * (others - fmean)
    else:  # 組でいちばん速い（ほかの9人の中で）人に引っぱられる
        s = np.sort(Th, 2)
        mo = np.where(Th == s[:, :, :1], s[:, :, 1:2], s[:, :, :1])
        pace = beta * (mo - mo.mean((1, 2), keepdims=True))
    t = np.round(Th * (1 + Eh) + pace, 3)
    place = np.argsort(np.argsort(t, 2), 2) + 1
    top2 = place <= 2
    rest = np.where(top2, np.inf, t).reshape(reps, N)
    sel = np.argsort(rest, 1, kind="stable")[:, :picks]  # 同じタイムなら並びの先の人（0.001秒の同着はまれ）
    tp = np.zeros((reps, N), bool)
    np.put_along_axis(tp, sel, True, 1)
    tp = tp.reshape(reps, H, G)
    hmean = Th.mean(2)
    hrank = np.argsort(np.argsort(hmean, 1), 1)  # 0=いちばん速い組
    hq = (hrank // 5)[:, :, None].repeat(G, 2)
    trank = (np.argsort(np.argsort(T, 1), 1) + 1)
    trank_h = np.take_along_axis(trank, order, 1).reshape(reps, H, G)
    return {"t": t, "Th": Th, "pace": pace, "top2": top2, "tp": tp, "hq": hq, "trank": trank_h, "place": place}


def summarize(o, picks):
    tp, hq = o["tp"], o["hq"]
    share = [100 * (tp & (hq == q)).sum() / tp.sum() for q in range(4)]
    border = (o["trank"] >= 41) & (o["trank"] <= 60)
    adv = tp | o["top2"]
    pick_b = [100 * (tp & border & (hq == q)).sum() / (border & (hq == q)).sum() for q in range(4)]
    adv_b = [100 * (adv & border & (hq == q)).sum() / (border & (hq == q)).sum() for q in range(4)]
    return share, pick_b, adv_b


def main():
    t0 = time.time()
    rng = np.random.default_rng(SEED)
    T, heat, E = draw(rng, REPS, 0.015)
    o3 = run(T, heat, E, 0.3)
    o0 = run(T, heat, E, 0.0)
    s3, pb3, ab3 = summarize(o3, 8)
    s0, pb0, ab0 = summarize(o0, 8)
    byq = pd.DataFrame({"heat_group": QN, "time_pick_share_pace03_pct": [r(v, 2) for v in s3],
                        "time_pick_share_pace0_pct": [r(v, 2) for v in s0],
                        "border_time_pick_pace03_pct": [r(v, 2) for v in pb3], "border_time_pick_pace0_pct": [r(v, 2) for v in pb0],
                        "border_advance_pace03_pct": [r(v, 2) for v in ab3], "border_advance_pace0_pct": [r(v, 2) for v in ab0]})
    byq.to_csv(RES / "by_heat_group.csv", index=False)
    # 入れかわり（同じ乱数で、ペースの効き目を0にしたときと比べる）
    changed = ((o3["tp"] & ~o0["tp"]).reshape(REPS, -1).sum(1))
    adv3, adv0 = o3["tp"] | o3["top2"], o0["tp"] | o0["top2"]
    changed_adv = ((adv3 & ~adv0).reshape(REPS, -1).sum(1))
    pace_pick = o3["pace"][o3["tp"]]
    hmean = o3["Th"].mean(2)
    hq_sd = float(hmean.std(1).mean())
    pace_all = o3["pace"]
    # 本当の上位48人のうち落ちた人（参考）
    true48 = o3["trank"] <= 48
    miss3 = (true48 & ~adv3).reshape(REPS, -1).sum(1).mean()
    miss0 = (true48 & ~adv0).reshape(REPS, -1).sum(1).mean()

    # 1日分のデータ
    rng1 = np.random.default_rng(SEED + 1)
    T1, h1, E1 = draw(rng1, 1, 0.015)
    d = run(T1, h1, E1, 0.3)
    rows = []
    for hh in range(H):
        for g in range(G):
            rows.append({"heat": hh + 1, "true_sec": r(d["Th"][0, hh, g]), "pace_sec": r(d["pace"][0, hh, g]),
                         "time_sec": r(d["t"][0, hh, g]), "heat_place": int(d["place"][0, hh, g]),
                         "heat_group": QN[int(d["hq"][0, hh, g])],
                         "advanced": "着順" if d["top2"][0, hh, g] else ("タイム" if d["tp"][0, hh, g] else "")})
    one = pd.DataFrame(rows).sort_values(["heat", "heat_place"])
    one.insert(0, "runner_no", np.arange(1, N + 1))  # 番号は並べたあとに振る（番号に意味はない）
    one.to_csv(DATA / "heats_one_day.csv", index=False)

    # 確かめ
    checks = []
    cases = [("基本", 0.3, 8, 0.015, "mean")]
    cases += [(f"効き目{b}", b, 8, 0.015, "mean") for b in (0.0, 0.15, 0.5)]
    cases += [(f"タイムで拾う{p}人（効き目0）", 0.0, p, 0.015, "mean") for p in (4, 16)]
    cases += [(f"タイムで拾う{p}人", 0.3, p, 0.015, "mean") for p in (4, 16)]
    cases += [("調子の振れ1.0%", 0.3, 8, 0.010, "mean"), ("調子の振れ2.5%", 0.3, 8, 0.025, "mean"),
              ("調子の振れ1.0%（効き目0）", 0.0, 8, 0.010, "mean"), ("調子の振れ2.5%（効き目0）", 0.0, 8, 0.025, "mean"),
              ("いちばん速い人に引っぱられる0.3", 0.3, 8, 0.015, "fast"), ("いちばん速い人に引っぱられる0.15", 0.15, 8, 0.015, "fast")]
    cache = {}
    for name, b, p, sd, model in cases:
        if name == "基本":
            s, pb, ab = s3, pb3, ab3
        else:
            if sd not in cache:
                cache[sd] = draw(np.random.default_rng(SEED + int(sd * 10000)), 2000, sd)
            Tc, hc, Ec = cache[sd]
            s, pb, ab = summarize(run(Tc, hc, Ec, b, p, model), p)
        checks.append({"case": name, "pace_per_sec": b, "time_picks": p, "form_sd_pct": r(100 * sd, 1), "model": "ほかの9人の平均" if model == "mean" else "ほかの9人でいちばん速い人",
                       "share_fast5_pct": r(s[0], 2), "share_slow5_pct": r(s[3], 2),
                       "border_pick_fast5_pct": r(pb[0], 2), "border_pick_slow5_pct": r(pb[3], 2),
                       "border_adv_fast5_pct": r(ab[0], 2), "border_adv_slow5_pct": r(ab[3], 2)})
    ch = pd.DataFrame(checks)
    add = []
    for _, row in ch.iterrows():
        if row["model"] == "ほかの9人の平均" and row["pace_per_sec"] == 0.3:
            if row["case"] == "基本":
                add.append(r(s3[0] - s0[0], 2))
            else:
                m0 = ch[(ch["model"] == row["model"]) & (ch["pace_per_sec"] == 0.0) & (ch["time_picks"] == row["time_picks"]) & (ch["form_sd_pct"] == row["form_sd_pct"])]
                add.append(r(row["share_fast5_pct"] - m0["share_fast5_pct"].iloc[0], 2))
        else:
            add.append(None)
    ch["added_by_pace03_vs_pace0_pt"] = add
    ch.to_csv(RES / "checks.csv", index=False)

    head = {"true_mean_sec": r(T.mean()), "true_sd_sec": r(T.std()),
            "heat_mean_sd_sec": r(hq_sd), "pace_sd_sec": r(pace_all.std()),
            "pace_range_p10_p90": [r(np.percentile(pace_all, 10)), r(np.percentile(pace_all, 90))],
            "share_fast5_pace03": r(s3[0], 2), "share_fast5_pace0": r(s0[0], 2),
            "share_slow5_pace03": r(s3[3], 2), "share_slow5_pace0": r(s0[3], 2),
            "share_fast10_pace03": r(s3[0] + s3[1], 2), "share_fast10_pace0": r(s0[0] + s0[1], 2),
            "border_pick_fast5_pace03": r(pb3[0], 2), "border_pick_slow5_pace03": r(pb3[3], 2),
            "border_pick_fast5_pace0": r(pb0[0], 2), "border_pick_slow5_pace0": r(pb0[3], 2),
            "border_adv_fast5_pace03": r(ab3[0], 2), "border_adv_slow5_pace03": r(ab3[3], 2),
            "border_adv_fast5_pace0": r(ab0[0], 2), "border_adv_slow5_pace0": r(ab0[3], 2),
            "share_fast5_added_by_pace_pt": r(s3[0] - s0[0], 2),
            "one_day_advanced_n": int((one["advanced"] != "").sum()),
            "one_day_time_picks_in_top2": int(((one["advanced"] == "タイム") & (one["heat_place"] <= 2)).sum()),
            "all_days_advanced_n_min_max": [int((o3["tp"] | o3["top2"]).reshape(REPS, -1).sum(1).min()), int((o3["tp"] | o3["top2"]).reshape(REPS, -1).sum(1).max())],
            "time_picks_changed_vs_pace0_mean": r(changed.mean(), 3),
            "time_picks_changed_zero_share_pct": r(100 * (changed == 0).mean(), 2),
            "advancers_changed_vs_pace0_mean": r(changed_adv.mean(), 3),
            "pace_of_time_picks_mean_sec": r(pace_pick.mean()),
            "true_top48_missed_pace03": r(miss3, 3), "true_top48_missed_pace0": r(miss0, 3),
            "one_day_time_picks_by_group": one[one["advanced"] == "タイム"]["heat_group"].value_counts().reindex(QN, fill_value=0).astype(int).to_dict()}
    out = {"seed": SEED, "reps": REPS, "headline": head, "by_heat_group": byq.to_dict("records"), "checks": ch.to_dict("records")}
    with open(RES / "a1615_main.json", "w", encoding="utf-8") as fp:
        json.dump(out, fp, ensure_ascii=False, indent=1)

    # 図1：タイムで拾われた8人の組の内訳
    x = np.arange(4); w = 0.38
    fig, ax = plt.subplots(figsize=(7.4, 4.3))
    ax.bar(x - w / 2, byq["time_pick_share_pace0_pct"], w, color=GRAY, label="組のペースの効き目なし")
    ax.bar(x + w / 2, byq["time_pick_share_pace03_pct"], w, color=BLUE, label="効き目あり（1秒あたり0.3秒）")
    for xi, a, b in zip(x, byq["time_pick_share_pace0_pct"], byq["time_pick_share_pace03_pct"]):
        ax.text(xi - w / 2, a + 0.8, f"{a:.2f}%", ha="center", fontsize=8.5)
        ax.text(xi + w / 2, b + 0.8, f"{b:.2f}%", ha="center", fontsize=8.5, color=BLUE)
    ax.axhline(25, color=INK, lw=0.8, ls=":")
    ax.set_xticks(x); ax.set_xticklabels(QN)
    ax.set_ylim(0, 90); ax.set_ylabel("タイムで拾われた8人の内訳（%）")
    ax.set_xlabel("組の速さ（組の10人の本当のタイムの平均の順）")
    ax.set_title("タイムで拾われる人は、速い組から多く出る")
    ax.legend(frameon=False, fontsize=9, loc="upper right")
    save(fig, "a1615_pick_share.png", SRC)

    # 図2：本当の速さが41〜60位の人がタイムで拾われる割合
    fig, ax = plt.subplots(figsize=(7.4, 4.3))
    ax.bar(x - w / 2, byq["border_time_pick_pace0_pct"], w, color=GRAY, label="組のペースの効き目なし")
    ax.bar(x + w / 2, byq["border_time_pick_pace03_pct"], w, color=BLUE, label="効き目あり（1秒あたり0.3秒）")
    for xi, a, b in zip(x, byq["border_time_pick_pace0_pct"], byq["border_time_pick_pace03_pct"]):
        ax.text(xi - w / 2, a + 0.5, f"{a:.2f}%", ha="center", fontsize=8.5)
        ax.text(xi + w / 2, b + 0.5, f"{b:.2f}%", ha="center", fontsize=8.5, color=BLUE)
    ax.set_xticks(x); ax.set_xticklabels(QN)
    ax.set_ylim(0, max(byq["border_time_pick_pace03_pct"].max(), byq["border_time_pick_pace0_pct"].max()) * 1.25)
    ax.set_ylabel("タイムで拾われた割合（%）"); ax.set_xlabel("その人が入った組の速さ")
    ax.set_title("本当の速さが41〜60位の人がタイムで拾われる割合")
    ax.legend(frameon=False, fontsize=9, loc="upper right")
    save(fig, "a1615_border_pick.png", SRC)

    # 図3：確かめ（速い5組から出た割合）
    sel = ch[ch["model"] == "ほかの9人の平均"]
    fig, ax = plt.subplots(figsize=(7.4, 4.3))
    for p, c in [(4, GREEN), (8, BLUE), (16, ORANGE)]:
        rows = sel[(sel["time_picks"] == p) & (sel["form_sd_pct"] == 1.5)].sort_values("pace_per_sec")
        ax.plot(rows["pace_per_sec"], rows["share_fast5_pct"], "o-", color=c, label=f"タイムで拾う{p}人")
        for xx, yy in zip(rows["pace_per_sec"], rows["share_fast5_pct"]):
            ax.text(xx + 0.012, yy + (1.5 if p != 16 else -4.5), f"{yy:.2f}%", fontsize=8, color=c)
    ax.axhline(25, color=INK, lw=0.8, ls=":")
    ax.set_ylim(0, 100); ax.set_xlim(-0.03, 0.62)
    ax.set_xlabel("組のペースの効き目（ほかの9人の平均が1秒速いごとに速くなる秒数）")
    ax.set_ylabel("速い5組から出た割合（%）")
    ax.set_title("タイムで拾われた人のうち、速い5組から出た割合")
    ax.text(0.6, 26.5, "4つに等しく分かれたときの25%", ha="right", fontsize=8, color=INK)
    ax.legend(frameon=False, fontsize=9, loc="lower right")
    save(fig, "a1615_robust.png", SRC)
    print(json.dumps(head, ensure_ascii=False, indent=1))
    print("sec", time.time() - t0)


if __name__ == "__main__":
    main()
