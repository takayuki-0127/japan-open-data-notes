"""1372 社内の大会で参加する人が年ごとに増えると、一人ひとりの力の分布が同じでも、
大会の最高得点の記録はどれだけ多く出るのか？（架空のデータ）

作成者が置いた架空の会社の社内の大会。一人ひとりの得点は、毎年・誰でも同じ分布
（平均60点・標準偏差10点の正規分布、小数まで記録して同点なし）から引く。1年目の参加者は20人。
参加者の増え方：毎年同じ20人／毎年+3人／毎年+10%／毎年+20%／11年目から一度に3倍（60人）。
「記録」は、その年の最高得点がそれまでの年の最高得点をすべて上回った年（2〜20年目の19年で数える）。
式：t年目に記録が出る確率は（t年目の参加者数）÷（1〜t年目の参加者数の合計）。分布の形によらない。
比べる数え方：毎年、参加者から20人だけをでたらめに選び、その20人の最高で記録を数える。
確かめ：増え方（毎年0〜30%）の6通り、新しく加わる人の力が低い4通り、得点の分布の形3通り。seed 1372
"""
import json
import time
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from common import RES, DATA, save, BLUE, ORANGE, GRAY, INK, LIGHT, GREEN

SEED = 1372
SRC = "架空の社内の大会の得点（作成者が置いた分布からの乱数、seed 1372）"
MU, SD, T, M0 = 60.0, 10.0, 20, 20
R = 40_000
YEARS = np.arange(1, T + 1)


def plan(kind, rate=0.0):
    if kind == "const":
        m = np.full(T, M0)
    elif kind == "plus3":
        m = M0 + 3 * (YEARS - 1)
    elif kind == "pct":
        m = np.round(M0 * (1 + rate) ** (YEARS - 1)).astype(int)
    elif kind == "step":
        m = np.where(YEARS >= 11, 3 * M0, M0)
    return np.asarray(m, dtype=int)


SCEN = [("const", 0.0, "毎年20人"), ("plus3", 0.0, "毎年+3人"), ("pct", 0.10, "毎年+10%"),
        ("pct", 0.20, "毎年+20%"), ("step", 0.0, "11年目から3倍")]


def noise(rng, shape, size):
    if shape == "normal":
        return rng.standard_normal(size, dtype=np.float32)
    if shape == "skew":
        s = 0.8
        x = rng.lognormal(0.0, s, size).astype(np.float32)
        return (x - np.exp(s * s / 2)) / np.sqrt((np.exp(s * s) - 1) * np.exp(s * s))
    if shape == "flat":
        return ((rng.random(size, dtype=np.float32) - 0.5) * np.sqrt(12)).astype(np.float32)


def yearly_max(rng, m, r=R, shape="normal", newcomer_gap=0.0):
    """年ごとの最高得点（r×T）と、20人だけ選んだときの最高（r×T）"""
    top = np.empty((r, T)); top20 = np.empty((r, T))
    for j, mj in enumerate(m):
        z = noise(rng, shape, (r, mj))
        if newcomer_gap > 0 and mj > M0:
            z[:, M0:] -= newcomer_gap
        s = MU + SD * z
        top[:, j] = s.max(1)
        top20[:, j] = s[:, :M0].max(1)  # 同じ分布の人をでたらめに並べた最初の20人＝でたらめに選んだ20人
    return top, top20


def records(top):
    prev = np.maximum.accumulate(top, axis=1)[:, :-1]
    return top[:, 1:] > prev  # 2〜T年目


def formula_rate(m):
    return m / np.cumsum(m)


def main():
    t0 = time.time()
    rng = np.random.default_rng(SEED)
    out = {"scenarios": [], "by_year": []}
    curves = {}
    for kind, rate, name in SCEN:
        m = plan(kind, rate)
        top, top20 = yearly_max(rng, m)
        rec, rec20 = records(top), records(top20)
        fr = formula_rate(m)[1:]
        c = rec.sum(1)
        row = {"scenario": name, "entrants_year1": int(m[0]), "entrants_year20": int(m[-1]),
               "entrants_total": int(m.sum()),
               "records_years2_20_mean": round(float(c.mean()), 4),
               "formula_records": round(float(fr.sum()), 4),
               "records_ratio_vs_const": None,
               "no_record_pct": round(float((c == 0).mean() * 100), 2),
               "record_rate_year20_pct": round(float(rec[:, -1].mean() * 100), 2),
               "formula_year20_pct": round(float(fr[-1] * 100), 2),
               "records_pick20_mean": round(float(rec20.sum(1).mean()), 4),
               "top_score_year1_mean": round(float(top[:, 0].mean()), 2),
               "top_score_year20_mean": round(float(top[:, -1].mean()), 2),
               "best_ever_year20_mean": round(float(top.max(1).mean()), 2),
               "best_ever_pick20_mean": round(float(top20.max(1).mean()), 2)}
        out["scenarios"].append(row)
        curves[name] = (rec.mean(0) * 100, fr * 100)
        for j in range(T - 1):
            out["by_year"].append({"scenario": name, "year": j + 2, "entrants": int(m[j + 1]),
                                   "record_rate_pct": round(float(rec[:, j].mean() * 100), 2),
                                   "formula_pct": round(float(fr[j] * 100), 2)})
    base = out["scenarios"][0]["records_years2_20_mean"]
    for row in out["scenarios"]:
        row["records_ratio_vs_const"] = round(row["records_years2_20_mean"] / base, 4)
    sc = pd.DataFrame(out["scenarios"]); sc.to_csv(RES / "scenarios.csv", index=False)
    pd.DataFrame(out["by_year"]).to_csv(RES / "record_rate_by_year.csv", index=False)

    # ---- 確かめ：増え方の割合 ----
    grows = []
    for rate in [0.0, 0.02, 0.05, 0.10, 0.20, 0.30]:
        m = plan("pct", rate)
        top, _ = yearly_max(rng, m, r=10_000)
        c = records(top).sum(1)
        fr = formula_rate(m)[1:]
        grows.append({"growth_pct": round(rate * 100), "entrants_year20": int(m[-1]),
                      "records_years2_20_mean": round(float(c.mean()), 4),
                      "formula_records": round(float(fr.sum()), 4),
                      "formula_ratio_vs_const": round(float(fr.sum() / formula_rate(plan('const'))[1:].sum()), 4),
                      "formula_year20_pct": round(float(fr[-1] * 100), 2),
                      "limit_rate_pct": round(rate / (1 + rate) * 100, 2)})
    gd = pd.DataFrame(grows); gd.to_csv(RES / "grid_growth.csv", index=False)
    out["grid_growth"] = grows

    # ---- 確かめ：新しく加わる人の力が低い（毎年+10%、常連20人は同じ分布） ----
    gaps = []
    m10 = plan("pct", 0.10)
    for gap in [0.0, 0.25, 0.5, 1.0]:
        top, _ = yearly_max(rng, m10, r=20_000, newcomer_gap=gap)
        c = records(top).sum(1)
        gaps.append({"newcomer_gap_sd": gap, "newcomer_gap_points": gap * SD,
                     "records_years2_20_mean": round(float(c.mean()), 4),
                     "ratio_vs_const": round(float(c.mean()) / base, 4)})
    gpd = pd.DataFrame(gaps); gpd.to_csv(RES / "newcomer_gap.csv", index=False)
    out["newcomer_gap"] = gaps

    # ---- 確かめ：分布の形（毎年+10%） ----
    shapes = []
    for key, name in [("normal", "正規（左右対称）"), ("skew", "右に裾の長い形"), ("flat", "平らな形")]:
        top, _ = yearly_max(rng, m10, r=20_000, shape=key)
        c = records(top).sum(1)
        shapes.append({"shape": key, "name": name, "records_years2_20_mean": round(float(c.mean()), 4)})
    shd = pd.DataFrame(shapes); shd.to_csv(RES / "shapes.csv", index=False)
    out["shapes"] = shapes

    # ---- 例：毎年+10%の大会の20年 ----
    ex_rng = np.random.default_rng(SEED + 1)
    tops = []
    for mj in m10:
        tops.append(float((MU + SD * ex_rng.standard_normal(mj)).max()))
    tops = np.array(tops)
    prevb = np.r_[np.nan, np.maximum.accumulate(tops)[:-1]]
    exd = pd.DataFrame({"year": YEARS, "entrants": m10, "top_score": np.round(tops, 2),
                        "best_before": np.round(prevb, 2), "record": np.r_[0, (tops[1:] > prevb[1:]).astype(int)]})
    exd.to_csv(DATA / "contest_plus10pct_20years.csv", index=False)
    out["example"] = {"record_years": exd.year[exd.record == 1].tolist()}

    # ---- 図1：年ごとの記録の出る割合 ----
    fig, ax = plt.subplots(figsize=(6.8, 4.4))
    cols = {"毎年20人": INK, "毎年+3人": GREEN, "毎年+10%": BLUE, "毎年+20%": ORANGE, "11年目から3倍": GRAY}
    yrs = np.arange(2, T + 1)
    for name, (simr, fr) in curves.items():
        ax.plot(yrs, fr, color=cols[name], lw=1.2, label=name)
        ax.plot(yrs, simr, "o", color=cols[name], ms=3.5)
    ax.set_ylim(0, 60); ax.set_xticks(range(2, 21, 2))
    ax.set_xlabel("年"); ax.set_ylabel("その年に記録が出た割合（%）")
    ax.set_title("参加者が増えると、後の年でも記録が出続ける")
    ax.legend(frameon=False, fontsize=9)
    save(fig, "a1372_by_year.png", SRC + f"。1年目20人。線は式、点は乱数（各{R:,}回）")

    # ---- 図2：19年の記録の回数 ----
    fig, ax = plt.subplots(figsize=(6.8, 4.4))
    xs = np.arange(len(sc)); w = 0.38
    ax.bar(xs - w / 2, sc.records_years2_20_mean, width=w, color=BLUE, label="参加者全員の最高で数える")
    ax.bar(xs + w / 2, sc.records_pick20_mean, width=w, color=LIGHT, label="毎年20人だけ選んで数える")
    for x, v in zip(xs, sc.records_years2_20_mean):
        ax.text(x - w / 2, v, f"{v:.4f}", ha="center", va="bottom", fontsize=8)
    for x, v in zip(xs, sc.records_pick20_mean):
        ax.text(x + w / 2, v, f"{v:.4f}", ha="center", va="bottom", fontsize=8)
    ax.set_xticks(xs); ax.set_xticklabels(sc.scenario, fontsize=9)
    ax.set_ylim(0, sc.records_years2_20_mean.max() * 1.2)
    ax.set_ylabel("2〜20年目に記録が出た回数（平均）")
    ax.set_title("同じ力でも参加者が増えると記録が増え、20人だけで数えるとほぼ同じ")
    ax.legend(frameon=False, fontsize=9, loc="upper left")
    save(fig, "a1372_counts.png", SRC + f"。各{R:,}回")

    # ---- 図3：増え方の割合と記録の回数 ----
    fig, ax = plt.subplots(figsize=(6.8, 4.2))
    ax.bar(gd.growth_pct.astype(str) + "%", gd.records_years2_20_mean, color=BLUE, width=.55)
    for i, v in enumerate(gd.records_years2_20_mean):
        ax.text(i, v, f"{v:.4f}", ha="center", va="bottom", fontsize=9)
    ax.set_ylim(0, gd.records_years2_20_mean.max() * 1.18)
    ax.set_xlabel("参加者の増え方（毎年）"); ax.set_ylabel("2〜20年目に記録が出た回数（平均）")
    ax.set_title("参加者の増え方と、19年の記録の回数")
    save(fig, "a1372_growth.png", SRC + "。1年目20人。各1万回")

    (RES / "a1372_main.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    print(sc.to_string()); print(gd.to_string()); print(gpd.to_string()); print(shd.to_string()); print(out["example"])
    print("run_sec", round(time.time() - t0, 1))


if __name__ == "__main__":
    main()
