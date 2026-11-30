"""1664 回数の差を1年で数えるか、月ごとの差を数えて足すかで、「公平」と言える差の見え方はどう変わるのか（当番の回り方）

企画72の共通の場（架空の職場の大人の集まりの当番、9人 A〜I、52週×月〜金＝260日、休業日10日、休み4%）。
場の作り方はこのファイルに書く（common.py は801のまま）。
"""
import json
import numpy as np
import matplotlib.pyplot as plt
from common import save, RES, DATA, BLUE, ORANGE, GRAY, INK, LIGHT, GREEN

SEED_FIELD, SEED = 1653, 1664
Y, P = 10_000, 0.04
NAMES = "ABCDEFGHIJ"
WD = "月火水木金"
SRC = "出典：架空の職場の当番（作成者が置いた決まりと乱数、場の種1653・seed 1664）"

DAYS = np.arange(1, 261)
WEEK = (DAYS - 1) // 5 + 1
DOW = (DAYS - 1) % 5
MONTH = (WEEK - 1) // 4 + 1
HOLI = sorted([5 * (w - 1) + 1 for w in (10, 20, 30, 40, 50)] + [5 * 25 + 4, 5 * 25 + 5] + [5 * 51 + 3, 5 * 51 + 4, 5 * 51 + 5])
OPEN = ~np.isin(DAYS, HOLI)
OPEN_IDX = np.where(OPEN)[0]
assert len(OPEN_IDX) == 250
OPEN_BY_MONTH = [int(OPEN[MONTH == m].sum()) for m in range(1, 14)]
MONTH_START = {int(d) for d in OPEN_IDX if d == OPEN_IDX[MONTH[OPEN_IDX] == MONTH[d]][0]}

RULES = {"seq": "順に回す（飛ばす）", "reset": "毎月 A から始め直す", "lot": "毎日くじ"}


def quant(x, q):
    s = np.sort(np.asarray(x).ravel())
    k = int(np.ceil(q * len(s) - 1e-12)) - 1
    return s[max(k, 0)].item()


def q3(x):
    return {"p10": quant(x, 0.1), "p50": quant(x, 0.5), "p90": quant(x, 0.9)}


def check_field():
    rng = np.random.default_rng(SEED_FIELD)
    a = rng.random((260, 10)) < 0.04
    return {"absent_total_260x10": int(a.sum()), "absent_open_days_A_to_I": int(a[OPEN][:, :9].sum()), "expected": [132, 118]}


def first_present(absent, start, n):
    out = np.full(len(start), -1)
    ar = np.arange(len(start))
    for k in range(n):
        c = (start + k) % n
        ok = (out < 0) & ~absent[ar, c]
        out[ok] = c[ok]
    return out


def draw(n, p, seed=SEED):
    """年ごとに、まず休みの表 rng.random((260, n)) < p、そのあとにくじの数 rng.random(260) を引く"""
    rng = np.random.default_rng(seed)
    ab = np.empty((Y, 260, n), bool)
    u = np.empty((Y, 260))
    for y in range(Y):
        ab[y] = rng.random((260, n)) < p
        u[y] = rng.random(260)
    return ab, u


def run(ab, u, n):
    """日ごとの当番（y, 260）。休業日・当番なしは -1"""
    y = ab.shape[0]
    ar = np.arange(y)
    duty = {r: np.full((y, 260), -1) for r in RULES}
    tag = np.zeros(y, int)
    tag_r = np.zeros(y, int)
    none = {r: 0 for r in RULES}
    for d in OPEN_IDX:
        a = ab[:, d, :]
        who = first_present(a, tag, n)
        ok = who >= 0
        duty["seq"][:, d] = who; none["seq"] += int((~ok).sum())
        tag = np.where(ok, (who + 1) % n, tag)
        if int(d) in MONTH_START:
            tag_r = np.zeros(y, int)
        who = first_present(a, tag_r, n)
        ok = who >= 0
        duty["reset"][:, d] = who; none["reset"] += int((~ok).sum())
        tag_r = np.where(ok, (who + 1) % n, tag_r)
        # くじ：休んでいない人を A→ の順に並べ、floor(u×人数) 番目
        pres = ~a
        k = pres.sum(1)
        pick = np.floor(u[:, d] * k).astype(int)
        csum = np.cumsum(pres, 1)
        who = np.where(k > 0, (csum <= pick[:, None]).sum(1), -1)
        duty["lot"][:, d] = who; none["lot"] += int((k == 0).sum())
    return duty, none


def counts_by_part(duty, n, part):
    """part: 日ごとの区切りの番号（0始まり, 260）。(y, 区切り, n) の回数"""
    y = duty.shape[0]
    npart = int(part.max()) + 1
    c = np.zeros((y, npart, n), int)
    for i in range(n):
        m = duty == i
        for k in range(npart):
            c[:, k, i] = m[:, part == k].sum(1)
    return c


PARTS = {"1週": (WEEK - 1), "2週": (WEEK - 1) // 2, "4週（月）": (WEEK - 1) // 4, "13週": (WEEK - 1) // 13, "1年": np.zeros(260, int)}


def measures(duty, n):
    cm = counts_by_part(duty, n, PARTS["4週（月）"])
    year = cm.sum(1)
    G = year.max(1) - year.min(1)
    gm = cm.max(2) - cm.min(2)                 # (y, 13)
    M = gm.sum(1)
    return year, G, gm, M


def summarize(duty, n):
    year, G, gm, M = measures(duty, n)
    return {"year_gap_mean": float(G.mean()), "year_gap_q": q3(G), "year_gap_min": int(G.min()), "year_gap_max": int(G.max()),
            "month_sum_mean": float(M.mean()), "month_sum_q": q3(M), "month_sum_min": int(M.min()),
            "month_gap_mean": float(gm.mean()),
            "ratio_month_sum_over_year_gap_mean": float((M / np.maximum(G, 1)).mean()),
            "ratio_of_means": float(M.mean() / G.mean()),
            "share_year_gap_le2_pct": float((G <= 2).mean() * 100),
            "share_every_month_gap_le1_pct": float((gm.max(1) <= 1).mean() * 100),
            "share_month_sum_at_floor_pct": float((M == int(sum(1 for k in OPEN_BY_MONTH if k % n != 0))).mean() * 100)}


def main():
    n = 9
    out = {"field_check": check_field(), "years": Y, "absent_rate": P, "n_people": n, "holidays_day_no": HOLI, "open_days": 250,
           "open_days_by_month": [int(OPEN[MONTH == m].sum()) for m in range(1, 14)]}
    # 休みがないとき（作りどおり）
    ab0 = np.zeros((1, 260, n), bool)
    d0, _ = run(ab0, np.zeros((1, 260)), n)
    out["no_absence"] = {}
    for r in ("seq", "reset"):
        year, G, gm, M = measures(d0[r], n)
        out["no_absence"][r] = {"year_counts": dict(zip(NAMES, year[0].tolist())), "year_gap": int(G[0]),
                                "month_gaps": gm[0].tolist(), "month_sum": int(M[0])}
    # 月ごとの差の下限：営業日が9で割り切れない月の数
    out["month_floor"] = int(sum(1 for k in out["open_days_by_month"] if k % n != 0))
    ab, u = draw(n, P)
    duty, none = run(ab, u, n)
    out["none_days"] = none
    out["main"] = {r: summarize(duty[r], n) for r in RULES}
    # 区切りの長さと差の合計（順に回す・くじ）
    part_rows = []
    for name, part in PARTS.items():
        npart = int(part.max()) + 1
        row = {"part": name, "n_parts": npart}
        for r in RULES:
            c = counts_by_part(duty[r], n, part)
            g = (c.max(2) - c.min(2)).sum(1)
            row[f"{r}_sum_mean"] = float(g.mean())
            row[f"{r}_sum_p10"] = quant(g, 0.1); row[f"{r}_sum_p90"] = quant(g, 0.9)
        c0 = counts_by_part(d0["seq"], n, part)
        row["seq_no_absence_sum"] = int((c0.max(2) - c0.min(2)).sum())
        part_rows.append(row)
    out["parts"] = part_rows
    keys = list(part_rows[0].keys())
    with open(RES / "parts.csv", "w", encoding="utf-8") as f:
        f.write(",".join(keys) + "\n")
        for r in part_rows:
            f.write(",".join(f"{r[k]:.4f}" if isinstance(r[k], float) else str(r[k]) for k in keys) + "\n")
    # 同じ年での並び：1年の差で「順に回す」より「始め直す」が公平に見える年、月ごとの合計で見える年
    _, Gs, _, Ms = measures(duty["seq"], n)
    _, Gr, _, Mr = measures(duty["reset"], n)
    _, Gl, _, Ml = measures(duty["lot"], n)
    out["paired"] = {"reset_year_gap_larger_than_seq_pct": float((Gr > Gs).mean() * 100),
                     "reset_month_sum_le_seq_pct": float((Mr <= Ms).mean() * 100),
                     "reset_month_sum_minus_seq_mean": float((Mr - Ms).mean()),
                     "reset_year_gap_minus_seq_mean": float((Gr - Gs).mean()),
                     "lot_month_sum_minus_seq_mean": float((Ml - Ms).mean()),
                     "lot_year_gap_minus_seq_mean": float((Gl - Gs).mean())}
    # 始め直す決まりの人ごとの1年の回数
    yr = measures(duty["reset"], n)[0]
    ys = measures(duty["seq"], n)[0]
    yl = measures(duty["lot"], n)[0]
    out["per_person_mean"] = {r: dict(zip(NAMES, [float(v) for v in yy.mean(0)])) for r, yy in (("seq", ys), ("reset", yr), ("lot", yl))}
    # 確かめ：人数×休みの割合
    rob = []
    for nn in (7, 9, 10):
        for pp in (0.0, 0.04, 0.08):
            if nn == 9 and pp == P:
                dd = duty
            else:
                a_, u_ = draw(nn, pp)
                dd, _ = run(a_, u_, nn)
                del a_, u_
            row = {"n": nn, "p": pp}
            for r in RULES:
                s_ = summarize(dd[r], nn)
                row.update({f"{r}_year_gap_mean": s_["year_gap_mean"], f"{r}_month_sum_mean": s_["month_sum_mean"],
                            f"{r}_year_gap_le2_pct": s_["share_year_gap_le2_pct"]})
            row["month_floor"] = int(sum(1 for k in out["open_days_by_month"] if k % nn != 0))
            rob.append(row)
    out["robust"] = rob
    keys = list(rob[0].keys())
    with open(RES / "robust.csv", "w", encoding="utf-8") as f:
        f.write(",".join(keys) + "\n")
        for r in rob:
            f.write(",".join(f"{r[k]:.4f}" if isinstance(r[k], float) else str(r[k]) for k in keys) + "\n")
    # data：年ごとの2つの物差し
    with open(DATA / "gap_by_year.csv", "w", encoding="utf-8") as f:
        f.write("year,seq_year_gap,seq_month_sum,reset_year_gap,reset_month_sum,lot_year_gap,lot_month_sum\n")
        for i in range(Y):
            f.write(f"{i + 1},{Gs[i]},{Ms[i]},{Gr[i]},{Mr[i]},{Gl[i]},{Ml[i]}\n")
    # data：例の1年（場の種1653の休みの表、A〜I）を順に回したときの月ごとの回数
    rng = np.random.default_rng(SEED_FIELD)
    ex = (rng.random((260, 10)) < 0.04)[:, :9]
    dex, _ = run(ex[None], np.zeros((1, 260)), 9)
    cm = counts_by_part(dex["seq"], 9, PARTS["4週（月）"])[0]
    with open(DATA / "example_year_by_month.csv", "w", encoding="utf-8") as f:
        f.write("month,open_days," + ",".join(NAMES[:9]) + ",gap\n")
        for m in range(13):
            f.write(f"{m + 1},{out['open_days_by_month'][m]}," + ",".join(map(str, cm[m])) + f",{cm[m].max() - cm[m].min()}\n")
    yex = cm.sum(0)
    out["example_year"] = {"year_counts": dict(zip(NAMES, yex.tolist())), "year_gap": int(yex.max() - yex.min()),
                           "month_sum": int((cm.max(1) - cm.min(1)).sum())}

    # ---- 図 ----
    # 図1：3つの決まりの2つの物差し（平均）
    fig, axs = plt.subplots(1, 2, figsize=(9, 4))
    rs = list(RULES)
    cols = [BLUE, GREEN, ORANGE]
    for ax, key, ttl in ((axs[0], "year_gap_mean", "1年の回数の差"), (axs[1], "month_sum_mean", "月ごとの差の13か月の合計")):
        v = [out["main"][r][key] for r in rs]
        ax.bar(range(3), v, color=cols)
        for i, vv in enumerate(v):
            ax.text(i, vv * 1.01 + 0.2, f"{vv:.3f}", ha="center", fontsize=9)
        ax.set_xticks(range(3), [RULES[r].replace("（飛ばす）", "\n（飛ばす）").replace("から", "から\n") for r in rs], fontsize=9)
        ax.set_ylim(0, max(v) * 1.15)
        ax.set_title(ttl)
        ax.set_ylabel("回（10,000年の平均）")
    fig.suptitle("同じ当番の回し方でも、物差しで並びが変わる（9人・休み4%）", fontsize=12)
    fig.tight_layout()
    save(fig, "a1664_two_measures.png", SRC)
    # 図2：年ごとの散らばり（順に回す・始め直す）
    fig, ax = plt.subplots(figsize=(7, 4.5))
    rng2 = np.random.default_rng(0)
    for r, G, M, col in (("seq", Gs, Ms, BLUE), ("reset", Gr, Mr, GREEN), ("lot", Gl, Ml, ORANGE)):
        idx = np.arange(1000)
        ax.scatter(G[idx] + rng2.uniform(-0.25, 0.25, 1000), M[idx] + rng2.uniform(-0.25, 0.25, 1000), s=6, alpha=0.4, color=col, label=RULES[r])
    ax.axhline(out["month_floor"], color=GRAY, lw=0.8, ls="--")
    ax.text(20, out["month_floor"] - 3.5, f"月ごとの合計の下限 {out['month_floor']}回（作りどおり）", fontsize=8, color=GRAY)
    ax.set_xlim(0, None); ax.set_ylim(0, None)
    ax.set_xlabel("1年の回数の差（回）")
    ax.set_ylabel("月ごとの差の13か月の合計（回）")
    ax.set_title("年ごとの2つの物差し（最初の1,000年。点は少しずらして描いた）")
    ax.legend(frameon=False, loc="center right", markerscale=3)
    save(fig, "a1664_scatter.png", SRC)
    # 図3：区切りの長さと差の合計（順に回す）
    fig, ax = plt.subplots(figsize=(7.5, 4))
    labs = [r["part"] for r in part_rows]
    xx = np.arange(len(part_rows))
    ax.bar(xx - 0.2, [r["seq_no_absence_sum"] for r in part_rows], 0.4, color=GRAY, label="順に回す・休みなし（作りどおり）")
    ax.bar(xx + 0.2, [r["seq_sum_mean"] for r in part_rows], 0.4, color=BLUE, label="順に回す・休み4%（平均）")
    for i, r in enumerate(part_rows):
        ax.text(i - 0.2, r["seq_no_absence_sum"] + 0.8, str(r["seq_no_absence_sum"]), ha="center", fontsize=8)
        ax.text(i + 0.2, r["seq_sum_mean"] + 0.8, f"{r['seq_sum_mean']:.3f}", ha="center", fontsize=8)
    ax.set_xticks(xx, [f"{l}ごと\n（{r['n_parts']}区切り）" for l, r in zip(labs, part_rows)], fontsize=9)
    ax.set_ylim(0, None)
    ax.set_ylabel("区切りごとの差の合計（回）")
    ax.set_title("区切りを細かくするほど、差の合計は大きく見える")
    ax.legend(frameon=False, loc="upper right")
    save(fig, "a1664_parts.png", SRC)

    with open(RES / "a1664_main.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    print("done")


if __name__ == "__main__":
    main()
