"""2332 優先の券の枠を1時間ごとに均等に配るのと、来る人の多い時間に寄せるのとで、ふつうの列の最長の待ちは何分違うのか？（乗り物の待ち列）

企画128の共通の場（場の種2325、60日、基準の乗せ方。優先の列から入れる割合100%＝4列）。
1日の枠400人分（来る人の見込み2,000人の20%）。p_pri は時間帯ごとの配列で渡す（組ごとに u_pri＜p なら優先の組）。
  均等：時間帯ごとに40人分（p＝40÷その時間帯の来る人）
  寄せる：11:00〜15:00 の4時間だけに配る（時間帯2〜5で p＝400÷1,050、ほかは0）
確かめ：来る人に比例（全時間帯20%）、9:00〜13:00 だけ、15:00〜19:00 だけ、優先なし（0%）、くり返しの場 seed=[2332, k]（k＝1〜10）。
"""
import json
import time
import numpy as np
import matplotlib.pyplot as plt
from common import (make_field, run_field, line_stats, field_check, round_half_up, FIELD_EXPECTED, RATE_BASE, HOURS,
                    RES, DATA, save, BLUE, ORANGE, GRAY, GREEN, INK, LIGHT)

SRC = "出典：作成者が置いた架空のデータ（記事2332）。企画128の共通の場（乱数 seed 2325）"
R = RATE_BASE
H = np.arange(HOURS)
ALLOC = [
    ("uniform", "均等（1時間40人分）", 40 / R),
    ("peak_11_15", "11〜15時に寄せる", np.where(np.isin(H, [2, 3, 4, 5]), 400 / R[2:6].sum(), 0.0)),
    ("proportional", "来る人に比例（20%）", np.full(HOURS, 0.2)),
    ("morning_9_13", "9〜13時だけ", np.where(H < 4, 400 / R[:4].sum(), 0.0)),
    ("evening_15_19", "15〜19時だけ", np.where(H >= 6, 400 / R[6:].sum(), 0.0)),
    ("none", "優先なし（0%）", np.zeros(HOURS)),
]


def wait_by_hour(res, line=0):
    w = np.zeros(HOURS); p = np.zeros(HOURS)
    for g, _ in res:
        h = np.minimum(g["t"] // 3600, HOURS - 1)
        ok = (g["board"] >= 0) & (g["line"] == line)
        for k in range(HOURS):
            m = ok & (h == k)
            w[k] += g["wait_person_sum"][m].sum(); p[k] += g["size"][m].sum()
    return w / np.maximum(p, 1) / 60


def daymax_hour(res, line=0):
    """日ごとに、最長の待ちだった組の着いた時間帯（同じ待ちが並んだら最初の組）"""
    hs = []
    for g, _ in res:
        ok = np.nonzero((g["board"] >= 0) & (g["line"] == line))[0]
        wt = (g["board"] - g["t"])[ok]
        hs.append(int(g["t"][ok[int(np.argmax(wt))]] // 3600))
    return np.array(hs)


def pri_given_by_hour(F, p):
    """時間帯ごとに優先の券を持った人（1日平均）"""
    from common import sizes_from_u
    out = np.zeros(HOURS)
    for d in F:
        sz = sizes_from_u(d["u_size"])
        pri = d["u_pri"] < p[d["hour"]]
        for k in range(HOURS):
            out[k] += sz[pri & (d["hour"] == k)].sum()
    return out / len(F)


def wcsv(path, rows):
    with open(path, "w", encoding="utf-8") as f:
        ks = list(rows[0].keys()); f.write(",".join(ks) + "\n")
        for x in rows:
            f.write(",".join(f"{x[k]:.6f}" if isinstance(x[k], float) else str(x[k]) for k in ks) + "\n")


def main():
    t0 = time.time()
    got, raw = field_check()
    out = {"field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}}
    F = make_field(seed=2325)

    rows = []; whr = {}; pgh = {}
    for key, name, p in ALLOC:
        res = run_field(F, p_pri=p)
        n = line_stats(res, 0); q = line_stats(res, 1)
        dh = daymax_hour(res)
        whr[key] = wait_by_hour(res); pgh[key] = pri_given_by_hour(F, p)
        rows.append({"key": key, "name": name, "p_by_hour": " ".join(f"{v:.4f}" for v in p),
                     "normal_mean_min": n["mean"], "normal_daymax_mean_min": n["max_mean"], "normal_daymax_max_min": n["max_max"],
                     "normal_people_per_day": n["people"], "pri_people_per_day": q["people"],
                     "pri_mean_min": q["mean"], "pri_daymax_mean_min": q["max_mean"],
                     "daymax_arrival_hour_mean": float(dh.mean()) + 9.0,
                     "daymax_arrival_hour_mode": int(np.bincount(dh, minlength=HOURS).argmax()) + 9})
    by = {r["key"]: r for r in rows}
    u, pk = by["uniform"], by["peak_11_15"]
    out["main"] = {"uniform": u, "peak_11_15": pk,
                   "diff_daymax_mean_min": pk["normal_daymax_mean_min"] - u["normal_daymax_mean_min"],
                   "diff_mean_min": pk["normal_mean_min"] - u["normal_mean_min"],
                   "slots_per_day": 400, "expected_people_per_day": float(R.sum()),
                   "p_uniform": [float(v) for v in 40 / R], "p_peak": float(400 / R[2:6].sum())}
    out["allocations"] = rows
    out["wait_by_hour_normal"] = {k: [float(v) for v in whr[k]] for k in whr}
    out["pri_people_by_hour"] = {k: [float(v) for v in pgh[k]] for k in pgh}

    rep = []
    for k in range(1, 11):
        F2 = make_field(seed=[2332, k])
        row = {"k": k}
        for key, name, p in ALLOC:
            row[f"{key}_daymax_mean_min"] = line_stats(run_field(F2, p_pri=p), 0)["max_mean"]
        row["diff_peak_minus_uniform_min"] = row["peak_11_15_daymax_mean_min"] - row["uniform_daymax_mean_min"]
        rep.append(row)
    out["repeat"] = rep
    d = [x["diff_peak_minus_uniform_min"] for x in rep]
    out["repeat_summary"] = {"diff_mean_min": float(np.mean(d)), "diff_min_min": min(d), "diff_max_min": max(d),
                             "n_positive": int(sum(v > 0 for v in d)),
                             **{f"{key}_daymax_mean_min_mean": float(np.mean([x[f"{key}_daymax_mean_min"] for x in rep])) for key, _, _ in ALLOC}}
    out["estimate_kbrief"] = {"uniform": 74.218, "peak_11_15": 79.021, "diff": 4.803, "uniform_mean": 36.100, "peak_mean": 36.155,
                              "proportional": 74.154, "morning_9_13": 62.758, "evening_15_19": 124.009}
    e = out["estimate_kbrief"]
    out["estimate_match"] = bool(all(round_half_up(by[k]["normal_daymax_mean_min"], 3) == e[k]
                                     for k in ("uniform", "peak_11_15", "proportional", "morning_9_13", "evening_15_19"))
                                 and round_half_up(u["normal_mean_min"], 3) == e["uniform_mean"]
                                 and round_half_up(pk["normal_mean_min"], 3) == e["peak_mean"])

    with open(RES / "a2332_main.json", "w", encoding="utf-8") as fo:
        json.dump(out, fo, ensure_ascii=False, indent=1)
    wcsv(RES / "allocations.csv", rows)
    wcsv(RES / "repeat.csv", rep)
    hr = []
    for h in range(HOURS):
        r = {"hour": f"{9 + h}時台", "rate_per_h": float(R[h])}
        for key, _, _ in ALLOC:
            r[f"pri_people_{key}"] = float(pgh[key][h])
        for key, _, _ in ALLOC:
            r[f"normal_wait_{key}_min"] = float(whr[key][h])
        hr.append(r)
    wcsv(DATA / "by_hour.csv", hr)

    # ---- 図1：配り方ごとの最長の待ち ----
    order = ["none", "morning_9_13", "proportional", "uniform", "peak_11_15", "evening_15_19"]
    fig, ax = plt.subplots(figsize=(8.8, 4.4))
    v = [by[k]["normal_daymax_mean_min"] for k in order]
    cols = [GRAY, LIGHT, LIGHT, BLUE, ORANGE, LIGHT]
    ax.bar(range(len(order)), v, color=cols, width=0.6)
    for k, vv in enumerate(v):
        ax.text(k, vv + 1.5, f"{vv:.3f}分", ha="center", fontsize=9)
    ax.set_xticks(range(len(order))); ax.set_xticklabels([by[k]["name"].replace("（", "\n（") for k in order], fontsize=9)
    ax.set_ylim(0, max(v) * 1.15); ax.set_ylabel("ふつうの列の1日の最長の待ち（60日平均、分）")
    ax.set_title("1日400人分の枠を、どの時間帯に配るか")
    save(fig, "a2332_daymax_by_allocation.png", SRC)

    # ---- 図2：時間帯ごとの券と、ふつうの列の待ち ----
    fig, axs = plt.subplots(2, 1, figsize=(8.8, 6.6), sharex=True, gridspec_kw={"height_ratios": [2, 3]})
    x = np.arange(HOURS); w = 0.38
    axs[0].bar(x - w / 2, pgh["uniform"], width=w, color=BLUE, label="均等")
    axs[0].bar(x + w / 2, pgh["peak_11_15"], width=w, color=ORANGE, label="11〜15時に寄せる")
    axs[0].set_ylabel("優先の券を持った人\n（1日平均）", fontsize=10, linespacing=1.4); axs[0].legend(fontsize=9, frameon=False, ncol=2, loc="upper right")
    axs[0].set_ylim(0, max(pgh["peak_11_15"].max(), pgh["uniform"].max()) * 1.3)
    axs[0].set_title("時間帯ごとの優先の券（上）と、ふつうの列の待ち（下）")
    for key, col, lb in (("none", GRAY, "優先なし"), ("uniform", BLUE, "均等"), ("peak_11_15", ORANGE, "11〜15時に寄せる")):
        axs[1].plot(x, whr[key], marker="o", color=col, lw=2, label=lb)
    axs[1].set_ylabel("ふつうの列の待ちの平均（分）\n（着いた時間帯ごと）", fontsize=10, linespacing=1.4)
    axs[1].set_ylim(0, max(max(whr["uniform"]), max(whr["peak_11_15"])) * 1.15)
    axs[1].set_xticks(x); axs[1].set_xticklabels([f"{9 + h}時" for h in range(HOURS)])
    axs[1].set_xlabel("着いた時間帯"); axs[1].legend(fontsize=9, frameon=False, loc="upper left")
    save(fig, "a2332_by_hour.png", SRC)

    # ---- 図3：くり返しの場 ----
    fig, ax = plt.subplots(figsize=(8.8, 4.2))
    ax.bar(range(len(rep)), d, color=[ORANGE if v > 0 else LIGHT for v in d], width=0.6)
    ax.axhline(0, color=INK, lw=0.8)
    for k, vv in enumerate(d):
        ax.text(k, vv + (0.3 if vv >= 0 else -1.0), f"{vv:+.2f}", ha="center", fontsize=9)
    ax.set_xticks(range(len(rep))); ax.set_xticklabels([str(x["k"]) for x in rep])
    ax.set_xlabel("くり返しの場 k（種 [2332, k]）"); ax.set_ylabel("寄せる−均等（最長の待ち、分）")
    ax.set_ylim(min(0, min(d) * 1.3), max(d) * 1.25)
    ax.set_title(f"くり返しの場10個で、寄せると最長の待ちが延びたのは{out['repeat_summary']['n_positive']}個")
    save(fig, "a2332_repeat_diff.png", SRC, y=-0.04)
    print("sec", round(time.time() - t0, 1))


if __name__ == "__main__":
    main()
