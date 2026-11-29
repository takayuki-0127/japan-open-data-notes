"""1379 締め切りの近い順は、いちばん大きい遅れを小さくするが、遅れた件数も小さくするのか？ 詰まった日はどうか？（架空のデータ）

作成者が置いた架空の印刷所の受付に、朝の時点で仕事の札が20件たまっている。1か所で1件ずつ、途中で止めずにこなす。
札の作業の時間は本当の時間と同じと置く。作業の時間は中央値30分で右に長い分布（対数をとると標準偏差0.8の正規分布）、1分単位。
締め切り（朝からの分）は、その仕事の作業の時間に、0〜L分のどこか（でたらめ）を足したもの。
詰まり具合＝その日の作業の時間の合計÷L。基本は1.0、確かめに0.5・0.75・1.5・2.0。
並べ方：来た順（でたらめな並び）・短い順・締め切りの近い順・遅れる件数がいちばん少ない並べ方
（締め切りの近い順に足していき、遅れが出たら、それまでに入れた中でいちばん長い仕事を後ろへ回す手順）。
数えるもの：いちばん大きい遅れ（分、遅れなしは0）・遅れた件数・遅れの合計。
確かめ：8件の日を300日、全部の並べ方（40,320通り）と照らす。件数・ばらつき。
"""
import itertools
import json
import time
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from common import RES, DATA, save, BLUE, ORANGE, GRAY, INK, LIGHT, GREEN

SEED = 1379
SRC = "架空の印刷所の仕事の札（作成者が置いた分布からの乱数、seed 1379）"
MED, SIG = 30.0, 0.8
RULES = ["arrival", "shortest", "deadline", "fewest_late"]
NAMES = {"arrival": "来た順", "shortest": "短い順", "deadline": "締め切りの近い順", "fewest_late": "遅れる件数が最少の並べ方"}
COLS = {"arrival": BLUE, "shortest": GREEN, "deadline": ORANGE, "fewest_late": GRAY}


def draw_day(rng, n, sig, tight):
    p = np.maximum(1.0, np.round(MED * np.exp(sig * rng.standard_normal(n))))
    L = p.sum() / tight
    d = p + np.round(rng.random(n) * L)
    return p, d


def min_late_order(p, d):
    """締め切りの近い順に足し、遅れたらそれまでの中でいちばん長いものを外す。外したものは最後に締め切り順"""
    order = list(np.argsort(d, kind="stable"))
    kept, t, removed = [], 0.0, []
    for j in order:
        kept.append(j); t += p[j]
        if t > d[j]:
            k = max(kept, key=lambda i: (p[i], -i))
            kept.remove(k); removed.append(k); t -= p[k]
    removed.sort(key=lambda i: (d[i], i))
    return kept + removed


def orders(p, d):
    n = len(p)
    return {"arrival": list(range(n)), "shortest": list(np.argsort(p, kind="stable")),
            "deadline": list(np.argsort(d, kind="stable")), "fewest_late": min_late_order(p, d)}


def measure(p, d, seq):
    seq = np.asarray(seq)
    c = np.cumsum(p[seq])
    late = np.maximum(0.0, c - d[seq])
    return late.max(), int((late > 0).sum()), late.sum()


def run(rng, days, n, sig, tight, keep=False):
    res = {r: np.zeros((days, 3)) for r in RULES}
    for i in range(days):
        p, d = draw_day(rng, n, sig, tight)
        for r, s in orders(p, d).items():
            res[r][i] = measure(p, d, s)
    return res


def summary(res):
    e, m, s, f = res["deadline"], res["fewest_late"], res["shortest"], res["arrival"]
    out = {}
    for r in RULES:
        out[f"{r}_max_late_mean_min"] = round(float(res[r][:, 0].mean()), 1)
        out[f"{r}_late_count_mean"] = round(float(res[r][:, 1].mean()), 3)
        out[f"{r}_total_late_mean_min"] = round(float(res[r][:, 2].mean()), 1)
    out["deadline_count_minus_min_mean"] = round(float((e[:, 1] - m[:, 1]).mean()), 3)
    out["deadline_count_above_min_days_pct"] = round(float((e[:, 1] > m[:, 1]).mean() * 100), 2)
    out["shortest_fewer_late_than_deadline_days_pct"] = round(float((s[:, 1] < e[:, 1]).mean() * 100), 2)
    out["deadline_fewer_late_than_shortest_days_pct"] = round(float((e[:, 1] < s[:, 1]).mean() * 100), 2)
    out["deadline_max_late_le_others_days_pct"] = round(float(((e[:, 0] <= f[:, 0] + 1e-9) & (e[:, 0] <= s[:, 0] + 1e-9)
                                                          & (e[:, 0] <= m[:, 0] + 1e-9)).mean() * 100), 2)
    out["no_late_possible_days_pct"] = round(float((m[:, 1] == 0).mean() * 100), 2)
    out["deadline_no_late_days_pct"] = round(float((e[:, 1] == 0).mean() * 100), 2)
    return out


def main():
    t0 = time.time()
    rng = np.random.default_rng(SEED)
    out = {}

    # 基本
    base = run(rng, 20_000, 20, SIG, 1.0)
    out["base"] = {"jobs": 20, "days": 20_000, "tightness": 1.0, **summary(base)}
    pd.DataFrame({f"{r}_{k}": base[r][:2000, i] for r in RULES for i, k in enumerate(["max_late", "late_count", "total_late"])}
                 ).round(1).to_csv(DATA / "base_first2000days.csv", index=False)

    # 詰まり具合
    rows = []
    for tight in [0.5, 0.75, 1.0, 1.5, 2.0]:
        r = run(rng, 5_000, 20, SIG, tight)
        rows.append({"tightness": tight, "days": 5_000, **summary(r)})
    tg = pd.DataFrame(rows)
    tg.to_csv(RES / "by_tightness.csv", index=False)

    # 確かめ1：件数・ばらつき
    rows = []
    for n, sig in [(10, SIG), (40, SIG), (20, 0.4), (20, 1.2)]:
        for tight in [1.0, 1.5]:
            r = run(rng, 3_000, n, sig, tight)
            sm = summary(r)
            rows.append({"jobs": n, "log_sd": sig, "tightness": tight, "days": 3_000,
                         **{k: sm[k] for k in ["arrival_max_late_mean_min", "shortest_max_late_mean_min", "deadline_max_late_mean_min",
                                               "fewest_late_max_late_mean_min", "arrival_late_count_mean", "shortest_late_count_mean",
                                               "deadline_late_count_mean", "fewest_late_late_count_mean",
                                               "deadline_count_above_min_days_pct", "shortest_fewer_late_than_deadline_days_pct"]}})
    ck = pd.DataFrame(rows)
    ck.to_csv(RES / "checks_jobs_spread.csv", index=False)

    # 確かめ2：8件の日を全部の並べ方と照らす
    agree_max, agree_cnt = 0, 0
    D8 = 300
    for _ in range(D8):
        p, d = draw_day(rng, 8, SIG, 1.0)
        perms = np.array(list(itertools.permutations(range(8))))
        c = np.cumsum(p[perms], 1)
        late = np.maximum(0, c - d[perms])
        best_max = late.max(1).min()
        best_cnt = (late > 0).sum(1).min()
        o = orders(p, d)
        agree_max += abs(measure(p, d, o["deadline"])[0] - best_max) < 1e-9
        agree_cnt += measure(p, d, o["fewest_late"])[1] == best_cnt
    out["brute_force_8jobs"] = {"days": D8, "deadline_equals_best_max_late_days": int(agree_max),
                                "fewest_late_equals_best_count_days": int(agree_cnt)}

    out["by_tightness"] = tg.to_dict("records")
    out["checks"] = ck.to_dict("records")

    # 例の1日（詰まり具合1.5）
    erng = np.random.default_rng(SEED + 1)
    p, d = draw_day(erng, 20, SIG, 1.5)
    o = orders(p, d)
    ex = pd.DataFrame({"job": [f"札{i + 1:02d}" for i in range(20)], "job_time_min": p.astype(int), "deadline_min": d.astype(int)})
    for r in RULES:
        pos = np.empty(20, int); pos[o[r]] = np.arange(1, 21)
        fin = np.empty(20); fin[o[r]] = np.cumsum(p[o[r]])
        ex[f"order_{r}"] = pos
        ex[f"late_{r}_min"] = np.maximum(0, fin - d).astype(int)
    ex.to_csv(DATA / "example_day_tight15.csv", index=False)
    out["example_tight15"] = {r: {"max_late_min": int(ex[f"late_{r}_min"].max()), "late_count": int((ex[f"late_{r}_min"] > 0).sum())}
                              for r in RULES}

    # 図1：基本の2つの物差し
    b = out["base"]
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2))
    x = np.arange(4)
    for ax, key, ttl, fmt in [(axes[0], "max_late_mean_min", "いちばん大きい遅れ（分、平均）", "{:.1f}"),
                              (axes[1], "late_count_mean", "遅れた件数（20件のうち、平均）", "{:.3f}")]:
        v = [b[f"{r}_{key}"] for r in RULES]
        ax.bar(x, v, 0.6, color=[COLS[r] for r in RULES])
        for i, vv in enumerate(v):
            ax.text(i, vv * 1.01 + max(v) * 0.01, fmt.format(vv), ha="center", fontsize=9)
        ax.set_xticks(x); ax.set_xticklabels(["来た順", "短い順", "締め切りの\n近い順", "遅れる件数が\n最少の並べ方"], fontsize=9)
        ax.set_ylim(0, max(v) * 1.15)
        ax.set_title(ttl, fontsize=11)
    fig.suptitle("詰まり具合1.0の日（2万日）：締め切りの近い順は最大の遅れが最小、件数は最少ではない", fontsize=12, y=1.02)
    save(fig, "a1379_base_two_measures.png", SRC, y=-0.03)

    # 図2：詰まり具合ごとの遅れた件数
    fig, ax = plt.subplots(figsize=(7.6, 4.4))
    for r in RULES:
        ax.plot(tg.tightness, tg[f"{r}_late_count_mean"], marker="o", color=COLS[r], label=NAMES[r])
    ax.set_ylim(0, 20)
    ax.set_xticks(tg.tightness)
    ax.set_xlabel("詰まり具合（その日の作業の時間の合計÷締め切りの散らばる幅）")
    ax.set_ylabel("遅れた件数（20件のうち、平均）")
    ax.set_title("詰まった日には、締め切りの近い順の遅れた件数が短い順を上回る（この置き方では来た順も）")
    ax.legend(frameon=False, fontsize=9, loc="upper left")
    save(fig, "a1379_late_count_by_tightness.png", SRC)

    # 図3：詰まり具合ごとの最大の遅れ
    fig, ax = plt.subplots(figsize=(7.6, 4.4))
    for r in RULES:
        ax.plot(tg.tightness, tg[f"{r}_max_late_mean_min"], marker="o", color=COLS[r], label=NAMES[r])
    ax.set_ylim(0, None)
    ax.set_xticks(tg.tightness)
    ax.set_xlabel("詰まり具合（その日の作業の時間の合計÷締め切りの散らばる幅）")
    ax.set_ylabel("いちばん大きい遅れ（分、平均）")
    ax.set_title("いちばん大きい遅れは、どの詰まり具合でも締め切りの近い順が最小")
    ax.legend(frameon=False, fontsize=9, loc="center left", bbox_to_anchor=(1.01, 0.5))
    save(fig, "a1379_max_late_by_tightness.png", SRC)

    out["run_sec"] = round(time.time() - t0, 1)
    with open(RES / "a1379_main.json", "w", encoding="utf-8") as f:
        json.dump({k: v for k, v in out.items() if k != "run_sec"}, f, ensure_ascii=False, indent=1)
    print(json.dumps(out, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
