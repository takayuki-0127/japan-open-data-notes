"""1388 同じ日に締め切りの仕事が何件も重なるとき、その中を来た順に並べるか短い順に並べるかで、遅れた件数はどれだけ違うのか？（架空のデータ）

作成者が置いた架空のC事務所の窓口。月曜の朝、1週間分の仕事の札が箱にたまっている（番号は来た順）。
1か所で1件ずつ、途中で止めずにこなす。1日の作業は480分、5日で2,400分。週の途中で新しい札は来ない。
作業の時間：中央値30分・対数をとると標準偏差0.8の正規分布から引き、1分単位に丸める（札の見込みは本当の時間と同じ）。
件数：混み具合×2,400分÷作業の時間の平均（四捨五入）。基本の混み具合は1.1（週の仕事が5日分より1割多い）。
締め切り：締め切りの時刻の数（刻み）を置き、各札に等しい見込みで割り当てる。
  基本は「日ごと」＝各日の終わり（480・960・…・2,400分）の5つ。刻みが少ないほど、同じ締め切りの札が多く重なる。
  「ばらばら」は0〜2,400分のどこでも（1分単位、一様）。
並べ方：締め切りの近い順。同じ締め切りの中を ①来た順 ②短い順 ③長い順（比べのため）で並べる。
  ④遅れる件数がいちばん少ない並べ方（締め切りの近い順に入れていき、遅れが出たら、それまでに入れた中でいちばん長い札を後ろに回す）。
物差し：遅れた件数、最大の遅れ、遅れの合計（分）。
作りどおり：同じ締め切りの中の並べ方を変えても、各締め切りの組が終わる時刻は変わらないので、最大の遅れは①〜③で同じ。
"""
import heapq
import json
import time
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from common import RES, DATA, save, BLUE, ORANGE, GRAY, INK, LIGHT, GREEN

SEED = 1388
SRC = "架空のC事務所の窓口の仕事の札（作成者が置いた分布からの乱数、seed 1388）"
MED, SIG = 30.0, 0.8
WEEK, DAY = 2400, 480
WEEKS = 5000
TIE = ["arrival", "shortest", "longest"]
TIE_JA = {"arrival": "同じ締め切りの中は来た順", "shortest": "同じ締め切りの中は短い順",
          "longest": "同じ締め切りの中は長い順", "fewest": "遅れる件数がいちばん少ない並べ方"}
SLOTS = [1, 5, 10, 20, 40, "ばらばら"]
LOADS = [0.8, 0.9, 1.0, 1.1, 1.2]
BASE_LOAD, BASE_SLOT = 1.1, 5


def mean_time(sig):
    r = np.random.default_rng(0)
    return float(np.maximum(1, np.round(MED * np.exp(sig * r.standard_normal(2_000_000)))).mean())


def make_week(rng, n, slots, sig):
    p = np.maximum(1, np.round(MED * np.exp(sig * rng.standard_normal(n))))
    if slots == "ばらばら":
        due = rng.integers(1, WEEK + 1, n).astype(float)
    else:
        due = (rng.integers(1, slots + 1, n) * (WEEK / slots)).astype(float)
    return p, due


def schedule(p, due, tie):
    idx = np.arange(len(p))
    second = idx if tie == "arrival" else (p if tie == "shortest" else -p)
    order = np.lexsort((idx, second, due))
    fin = np.empty(len(p))
    fin[order] = np.cumsum(p[order])
    late = np.maximum(0, fin - due)
    return int((late > 0).sum()), float(late.max()), float(late.sum())


def fewest_late(p, due):
    order = np.lexsort((np.arange(len(p)), due))
    t, heap, removed = 0.0, [], 0
    for j in order:
        t += p[j]
        heapq.heappush(heap, -p[j])
        if t > due[j]:
            t += heapq.heappop(heap)  # いちばん長い札を後ろへ
            removed += 1
    return removed


def simulate(rng, load, slots, sig=SIG, weeks=WEEKS, mt=None, keep=0):
    mt = mt or mean_time(sig)
    n = int(round(load * WEEK / mt))
    res = {t: dict(late=[], maxl=[], suml=[]) for t in TIE}
    few, kept = [], []
    for w in range(weeks):
        p, due = make_week(rng, n, slots, sig)
        for t in TIE:
            a, b, c = schedule(p, due, t)
            res[t]["late"].append(a); res[t]["maxl"].append(b); res[t]["suml"].append(c)
        few.append(fewest_late(p, due))
        if w < keep:
            kept.append(pd.DataFrame(dict(week=w + 1, job=np.arange(1, n + 1), work_min=p.astype(int), due_min=due)))
    row = dict(load=load, slots=str(slots), log_sd=sig, jobs=n, jobs_per_deadline=(round(n / slots, 2) if slots != "ばらばら" else 1.0))
    for t in TIE:
        row[f"late_jobs_{t}"] = round(float(np.mean(res[t]["late"])), 3)
        row[f"max_late_{t}_min"] = round(float(np.mean(res[t]["maxl"])), 1)
        row[f"total_late_{t}_min"] = round(float(np.mean(res[t]["suml"])), 1)
    row["late_jobs_fewest"] = round(float(np.mean(few)), 3)
    la, ls = row["late_jobs_arrival"], row["late_jobs_shortest"]
    row["shortest_minus_arrival_late_jobs"] = round(ls - la, 3)
    row["shortest_cut_vs_arrival_pct"] = round(100 * (la - ls) / la, 2) if la > 0 else 0.0
    gap = la - row["late_jobs_fewest"]
    row["possible_cut_jobs"] = round(gap, 3)
    row["shortest_share_of_possible_cut_pct"] = round(100 * (la - ls) / gap, 2) if gap > 0 else None
    row["max_late_same_all_weeks"] = bool(np.allclose(res["arrival"]["maxl"], res["shortest"]["maxl"]) and
                                          np.allclose(res["arrival"]["maxl"], res["longest"]["maxl"]))
    row["weeks_shortest_more_late_pct"] = round(100 * float(np.mean(np.array(res["shortest"]["late"]) > np.array(res["arrival"]["late"]))), 2)
    return row, kept


def main():
    t0 = time.time()
    rng = np.random.default_rng(SEED)
    mt = mean_time(SIG)
    out = {"setting": dict(week_min=WEEK, day_min=DAY, median_min=MED, log_sd=SIG, work_mean_min=round(mt, 2),
                           base_load=BASE_LOAD, base_slots=BASE_SLOT, weeks=WEEKS)}

    rows, kept = [], []
    for ld in LOADS:
        for s in SLOTS:
            r, k = simulate(rng, ld, s, mt=mt, keep=100 if (ld, s) == (BASE_LOAD, BASE_SLOT) else 0)
            rows.append(r)
            kept += k
    g = pd.DataFrame(rows)
    g.to_csv(RES / "by_load_slots.csv", index=False)
    dk = pd.concat(kept)
    dk.to_csv(DATA / "base_weeks_100.csv", index=False)
    chk = {t: [] for t in TIE}
    for _, wk in dk.groupby("week"):
        for t in TIE:
            chk[t].append(schedule(wk.work_min.values.astype(float), wk.due_min.values, t)[0])
    out["data_check_100weeks_late_jobs"] = {t: round(float(np.mean(v)), 3) for t, v in chk.items()}
    base = g[(g.load == BASE_LOAD) & (g.slots == str(BASE_SLOT))].iloc[0].to_dict()
    out["base"] = base
    out["by_slots_base_load"] = g[g.load == BASE_LOAD][["slots", "jobs_per_deadline", "late_jobs_arrival", "late_jobs_shortest",
                                                         "late_jobs_fewest", "shortest_cut_vs_arrival_pct"]].to_dict("records")
    tied = g[g.slots != "ばらばら"]
    out["grid"] = dict(
        cases=len(g),
        max_late_same_all_cases=bool(g.max_late_same_all_weeks.all()),
        cut_pct_range_tied=[float(tied.shortest_cut_vs_arrival_pct.min()), float(tied.shortest_cut_vs_arrival_pct.max())],
        cut_jobs_range_tied=[float(-tied.shortest_minus_arrival_late_jobs.max()), float(-tied.shortest_minus_arrival_late_jobs.min())],
        scattered_cut_jobs=g[g.slots == "ばらばら"][["load", "shortest_minus_arrival_late_jobs"]].to_dict("records"),
        share_of_possible_range=[float(tied.shortest_share_of_possible_cut_pct.min()), float(tied.shortest_share_of_possible_cut_pct.max())],
        weeks_shortest_more_late_pct_max=float(g.weeks_shortest_more_late_pct.max()),
        cut_pct_by_slots={str(k): [float(v.min()), float(v.max())] for k, v in g.groupby("slots").shortest_cut_vs_arrival_pct})

    # 確かめ：作業の時間のばらつき
    rob = []
    for sig in [0.4, 0.8, 1.2]:
        m2 = mean_time(sig)
        for s in [1, 5, 20]:
            r, _ = simulate(rng, BASE_LOAD, s, sig=sig, weeks=2000, mt=m2)
            rob.append(r)
    rob = pd.DataFrame(rob)
    rob.to_csv(RES / "robustness_log_sd.csv", index=False)
    out["robustness_log_sd"] = rob[["log_sd", "slots", "late_jobs_arrival", "late_jobs_shortest", "late_jobs_fewest",
                                    "shortest_cut_vs_arrival_pct", "max_late_same_all_weeks"]].to_dict("records")
    (RES / "a1388_main.json").write_text(json.dumps(out, ensure_ascii=False, indent=1, default=float), encoding="utf-8")

    # 図1：基本の週
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    names = ["arrival", "shortest", "longest", "fewest"]
    labels = ["来た順", "短い順", "長い順", "いちばん\n少ない並べ方"]
    cols = [GRAY, BLUE, ORANGE, GREEN]
    vals = [base[f"late_jobs_{t}"] for t in names]
    bars = axes[0].bar(labels, vals, color=cols)
    for b, v in zip(bars, vals):
        axes[0].text(b.get_x() + b.get_width() / 2, v, f"{v}件", ha="center", va="bottom")
    axes[0].set_ylim(0, max(vals) * 1.2)
    axes[0].set_ylabel("1週間に遅れた件数（平均）")
    axes[0].set_title("遅れた件数", fontsize=11)
    vals2 = [base[f"max_late_{t}_min"] for t in TIE]
    bars = axes[1].bar(labels[:3], vals2, color=cols[:3])
    for b, v in zip(bars, vals2):
        axes[1].text(b.get_x() + b.get_width() / 2, v, f"{v}分", ha="center", va="bottom")
    axes[1].set_ylim(0, max(vals2) * 1.2)
    axes[1].set_ylabel("最大の遅れ（分、平均）")
    axes[1].set_title("最大の遅れ（3つとも同じ）", fontsize=11)
    fig.suptitle(f"締め切りの近い順・締め切りは日ごと（1つに{base['jobs_per_deadline']}件）・混み具合1.1：同じ締め切りの中の並べ方",
                 fontsize=11.5, y=1.03)
    save(fig, "a1388_base_week.png", "出典：" + SRC)

    # 図2：刻みごと（混み具合1.1）
    s = g[g.load == BASE_LOAD]
    fig, ax = plt.subplots(figsize=(9.5, 4.2))
    x = np.arange(len(s))
    w = 0.27
    for i, (t, c, lab) in enumerate([("arrival", GRAY, "中は来た順"), ("shortest", BLUE, "中は短い順"), ("fewest", GREEN, "いちばん少ない並べ方")]):
        ax.bar(x + (i - 1) * w, s[f"late_jobs_{t}"], w, color=c, label=lab)
    ax.set_xticks(x, [f"{sl}\n（1つに{jp}件）" if sl != "ばらばら" else "ばらばら" for sl, jp in zip(s.slots, s.jobs_per_deadline)])
    ax.set_xlabel("締め切りの時刻の数（1週間に）")
    ax.set_ylabel("1週間に遅れた件数（平均）")
    ax.set_ylim(0, s[["late_jobs_arrival", "late_jobs_shortest", "late_jobs_fewest"]].values.max() * 1.3)
    ax.legend(frameon=False, ncol=3, fontsize=9, loc="upper left")
    ax.set_title("締め切りが重なるほど、中の並べ方で遅れた件数が分かれた（混み具合1.1）", fontsize=11.5)
    save(fig, "a1388_by_slots.png", "出典：" + SRC, y=-0.08)

    # 図3：混み具合 × 刻み の減った割合
    piv = g.pivot(index="load", columns="slots", values="shortest_cut_vs_arrival_pct")[[str(x) for x in SLOTS]]
    fig, ax = plt.subplots(figsize=(7.5, 3.8))
    ax.imshow(piv.values, cmap="Blues", aspect="auto", vmin=0)
    for i in range(piv.shape[0]):
        for j in range(piv.shape[1]):
            v = piv.values[i, j]
            ax.text(j, i, f"{v}%", ha="center", va="center", color="white" if v > np.nanmax(piv.values) * 0.6 else INK, fontsize=9)
    ax.set_xticks(range(piv.shape[1]), list(piv.columns))
    ax.set_yticks(range(piv.shape[0]), [str(v) for v in piv.index])
    ax.set_xlabel("締め切りの時刻の数（1週間に）")
    ax.set_ylabel("混み具合")
    ax.set_title("中を短い順にすると、来た順より遅れた件数が減った割合")
    save(fig, "a1388_cut_grid.png", "出典：" + SRC)
    print("done", round(time.time() - t0, 1))


if __name__ == "__main__":
    main()
