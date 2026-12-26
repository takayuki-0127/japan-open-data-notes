"""3797 1枚ずつはける回数がばらつく40枚を1日1組はくとき、はける組が7組を下回るまでの日数（靴下の片割れ）

柄が20種類・5種類・1種類のかごを、同じはける回数の40枚で2,000回ずつ動かす。
"""
import csv
import json
import numpy as np
import matplotlib.pyplot as plt
from common import (wear_out, mean_band, ratio_band, q_inv, field_check, rounded, FIELD_EXPECTED, DAY_RUNS, PAIRS,
                    RES, DATA, save, BLUE, ORANGE, GRAY, GREEN, INK, BROWN)

NO = 3797
SRC = "出典：作成者が置いた架空のデータ（記事3797）。架空の靴下20組・40枚、2,000回、乱数の種 3797"
REMAKE = (1, 2, 3, 4, 5)


def checked():
    got = rounded(field_check())
    return {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}


def dump(out, name):
    (RES / name).write_text(json.dumps(out, ensure_ascii=False, indent=1, default=float), encoding="utf-8")


def wcsv(path, rows):
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, lineterminator="\n"); w.writerow(rows[0])
        w.writerows([[f"{v:.6f}" if isinstance(v, float) else v for v in x.values()] for x in rows])


def qs(v):
    return [float(q_inv(v, q)) for q in (.1, .5, .9)]


def err(b):
    """値・幅の下・幅の上 → 図の縦線の長さ"""
    return [[b[0] - b[1]], [b[2] - b[0]]]


PLACES = {"はいた回数の少ない物から選ぶ": dict(pick="least"), "7日ごとにまとめて洗う": dict(weekly=True),
          "はける回数のばらつきが半分（15回）": dict(shape=16), "ばらつきが約1.4倍（42.4回）": dict(shape=2),
          "4組を下回るまで": dict(floor=4), "10組を下回るまで": dict(floor=10),
          "どの靴下もちょうど60回": dict(shape=1e8)}           # ばらつき0.006回なので、四捨五入で全部60になる


def seed(k=0):
    return NO * 100 + k if k else NO


def lives(s, shape=4, mean=60):
    """wear_out と同じ乱数で決まる、40枚のはける回数［回×枚］"""
    return np.maximum(1, np.floor(np.random.default_rng([s, 0]).gamma(shape, mean / shape, (DAY_RUNS, 2 * PAIRS)) + .5)).astype(np.int64)


def three(k=0, kinds=(20, 5, 1), **kw):
    v = {n: wear_out(n, seed(k), **kw) for n in kinds}
    out = {str(n): {"day": mean_band(d), "single": mean_band(r), "q": qs(d)} for n, (d, r) in v.items()}
    out["r5_20"], out["r1_20"] = ratio_band(v[5][0], v[20][0]), ratio_band(v[1][0], v[20][0])
    out["d5_20"], out["d1_5"] = mean_band(v[5][0] - v[20][0]), mean_band(v[1][0] - v[5][0])
    return out, v


def main():
    out = {"field_check": checked()}; m, v = three(kinds=(20, 10, 5, 2, 1)); out["main"] = m
    L = lives(seed()); total = L.sum(1)
    out["life"] = {"mean": float(L.mean()), "sd": float(L.std(ddof=1)), "min": int(L.min()), "max": int(L.max()), "sum_40": mean_band(total), "q_one": qs(L.ravel())}
    out["used_pct"] = {str(n): [100 * x for x in ratio_band(2 * d, total)] for n, (d, _) in v.items()}
    out["order_pct"] = {"5_gt_20": 100 * float((v[5][0] > v[20][0]).mean()), "1_gt_5": 100 * float((v[1][0] > v[5][0]).mean()), "1_gt_20": 100 * float((v[1][0] > v[20][0]).mean())}
    out["share_first_step_pct"] = 100 * m["d5_20"][0] / (m["d5_20"][0] + m["d1_5"][0])
    out["remake"], worse = {}, {"5_le_20": 0, "1_le_20": 0}
    for k in REMAKE:
        out["remake"][str(k)], w = three(k); worse["5_le_20"] += int((w[5][0] <= w[20][0]).sum()); worse["1_le_20"] += int((w[1][0] <= w[20][0]).sum())
    out["remake_not_longer"] = {"runs": DAY_RUNS * len(REMAKE), **worse}
    out["places"] = {n: three(**kw)[0] for n, kw in PLACES.items()}
    e = lives(seed(), 1e8); out["equal60"] = {"min": int(e.min()), "max": int(e.max()), "remake": {str(k): three(k, shape=1e8)[0] for k in REMAKE}}
    dump(out, "a3797_main.json")
    rows = [("主な場", m)] + list(out["places"].items()) + [("作り直し" + k, x) for k, x in out["remake"].items()]
    wcsv(RES / "places.csv", [{"rule": n, **{f"day_{c}kinds": x[c]["day"][0] for c in ("20", "5", "1")}, "ratio_5_to_20": x["r5_20"][0], "ratio_1_to_20": x["r1_20"][0], **{f"single_{c}kinds": x[c]["single"][0] for c in ("20", "5", "1")}} for n, x in rows])
    wcsv(RES / "equal60.csv", [{"rule": n, **{f"day_{c}kinds": x[c]["day"][0] for c in ("20", "5", "1")}, "ratio_5_to_20": x["r5_20"][0], "ratio_1_to_20": x["r1_20"][0]} for n, x in [("主な種", out["places"]["どの靴下もちょうど60回"])] + [("作り直し" + k, x) for k, x in out["equal60"]["remake"].items()]])
    wcsv(DATA / "per_run_days.csv", [{"run": i + 1, "sum_of_40_lives": int(total[i]), **{f"day_{n}kinds": int(v[n][0][i]) for n in v}} for i in range(DAY_RUNS)])
    # ---- 図1 ----
    fig, axes = plt.subplots(1, 2, figsize=(10.6, 4.5)); ks = ("20", "10", "5", "2", "1")
    look = {"20": dict(color=BLUE), "5": dict(color=ORANGE), "1": dict(color="white", edgecolor=ORANGE, lw=2)}
    for i, n in enumerate(ks):
        b = m[n]["day"]; axes[0].bar(i, b[0], width=.62, **look.get(n, dict(color=GRAY))); axes[0].errorbar(i, b[0], yerr=err(b), color=INK, lw=1.2, capsize=4); axes[0].text(i, b[0] + 22, f"{b[0]:,.0f}日", ha="center")
        s = m[n]["single"]; axes[1].bar(i, s[0], width=.62, color=GREEN); axes[1].errorbar(i, s[0], yerr=err(s), color=INK, lw=1.2, capsize=4); axes[1].text(i, s[0] + .35, f"{s[0]:.1f}枚", ha="center")
    for ax in axes:
        ax.set_xticks(range(5)); ax.set_xticklabels([f"{n}種類" for n in ks]); ax.set_xlabel("20組の柄の種類")
    axes[0].set_ylim(0, 1200); axes[0].set_ylabel("7組を下回るまでの日数（日）"); axes[0].set_title("この場では、日数の延びのほとんどが5種類までに出る"); axes[1].set_ylim(0, 16.5); axes[1].set_ylabel("そのとき残る片割れ（枚）"); axes[1].set_title("そのとき残っている片割れ")
    fig.tight_layout(); save(fig, "a3797_days_by_kinds.png", SRC + "。灰色は間を埋めた確かめ、細い縦線は平均の幅")
    # ---- 図2 ----
    fig, ax = plt.subplots(figsize=(8.8, 4.4)); bins = np.arange(400, 1501, 25)
    for n, kw in ((20, dict(color=BLUE, alpha=.75)), (5, dict(color=ORANGE, alpha=.6)), (1, dict(histtype="step", color=ORANGE, lw=2))):
        ax.hist(v[n][0], bins=bins, label=f"{n}種類（平均{v[n][0].mean():,.0f}日）", **kw)
    ax.set_xlim(400, 1450); ax.set_ylim(0, 330); ax.set_xlabel("7組を下回るまでの日数（日）"); ax.set_ylabel("回の数（2,000回のうち、25日ごと）"); ax.legend(frameon=False, loc="upper right"); ax.set_title("この場の日数の散らばり。20種類と5種類も一部は重なる")
    save(fig, "a3797_spread.png", SRC)
    # ---- 図3 ----
    fig, ax = plt.subplots(figsize=(9.2, 4.9)); rs = rows[:8]
    for i, (n, x) in enumerate(rs):
        c = BLUE if i == 0 else BROWN if "60回" in n else GRAY
        ax.plot(x["r5_20"][0], i, "o", color=c, ms=9, label="5種類÷20種類" if i == 0 else None); ax.plot(x["r1_20"][0], i, "o", mfc="white", mec=c, mew=2, ms=9, label="1種類÷20種類" if i == 0 else None)
        k = 3 if n == "どの靴下もちょうど60回" else 2; ax.text(max(x["r1_20"][0], x["r5_20"][0]) + .015, i, f"{x['r5_20'][0]:.{k}f}倍・{x['r1_20'][0]:.{k}f}倍", va="center", fontsize=9.5)
    ax.axvline(1, color=INK, ls=":", lw=1.2); ax.set_xlim(.95, 1.75); ax.set_yticks(range(len(rs))); ax.set_yticklabels([n for n, _ in rs]); ax.set_ylim(len(rs) - .5, -.6); ax.set_xlabel("7組（または決めた組）を下回るまでの日数は、20種類の何倍か"); ax.legend(frameon=False, loc="lower right")
    ax.set_title("はける回数がそろうほど、柄を減らした延びは小さい（この場）"); save(fig, "a3797_places.png", SRC + "。点線は20種類と同じ")


if __name__ == "__main__":
    main()
