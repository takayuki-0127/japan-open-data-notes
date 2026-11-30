"""1663 1か月分の当番表を前もって作るのと、毎日その場で決めるのとで、休みの代わりに入る回数はどれだけ違い、代わりは誰に偏るのか（当番の回り方）

企画72の共通の場（架空の職場の大人の集まりの当番、9人 A〜I、52週×月〜金＝260日、休業日10日、休み4%）。
場の作り方はこのファイルに書く（common.py は801のまま）。
"""
import json
import numpy as np
import matplotlib.pyplot as plt
from common import save, RES, DATA, BLUE, ORANGE, GRAY, INK, LIGHT, GREEN

SEED_FIELD, SEED = 1653, 1663
Y, P = 10_000, 0.04
NAMES = "ABCDEFGHIJ"
WD = "月火水木金"
SRC = "出典：架空の職場の当番（作成者が置いた決まりと乱数、場の種1653・seed 1663）"

# ---- 共通の場：暦と休業日・月の区切り ----
DAYS = np.arange(1, 261)
WEEK = (DAYS - 1) // 5 + 1
DOW = (DAYS - 1) % 5
MONTH = (WEEK - 1) // 4 + 1                      # 4週ずつの13区切り
HOLI = sorted([5 * (w - 1) + 1 for w in (10, 20, 30, 40, 50)] + [5 * 25 + 4, 5 * 25 + 5] + [5 * 51 + 3, 5 * 51 + 4, 5 * 51 + 5])
OPEN = ~np.isin(DAYS, HOLI)
OPEN_IDX = np.where(OPEN)[0]
assert len(OPEN_IDX) == 250
MONTH_OPEN = MONTH[OPEN_IDX]                     # 営業日ごとの月
POS_IN_MONTH = np.array([int((MONTH_OPEN[:j] == MONTH_OPEN[j]).sum()) + 1 for j in range(250)])  # 月の中で何番目の営業日か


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


def run(absent, n):
    """absent: (y, 260, n)。2つの決まりを同じ休みの表で回す。
    S＝その日に決める（既定の飛ばす）、T1＝前もって作る表（表の順番は前の月の表の続き）、
    T2＝前もって作る表（月の初めの表は、前の月の最後に実際に入った人の次から）"""
    y = absent.shape[0]
    ar = np.arange(y)
    o = {}
    for rule in ("S", "T1", "T2"):
        o[rule] = {"cnt": np.zeros((y, n), int), "sub": np.zeros((y, n), int),      # 代わりに入った回数（人ごと）
                   "lost": np.zeros((y, n), int),                                     # 自分の番（札・表）で休んで抜けた回数
                   "offplan": np.zeros((y, 250), bool),                               # 月の初めに作れた予定と違う人が入った日
                   "offset": np.zeros((y, n), int), "none": 0}
    tag = np.zeros(y, int)                 # S の札
    t2_next = np.zeros(y, int)             # T2 の表の次の人
    last_actual_t2 = np.full(y, -1)
    month_start_tag = np.zeros(y, int)
    month_start_t2 = np.zeros(y, int)
    for j, d in enumerate(OPEN_IDX):
        ab = absent[:, d, :]
        pos = POS_IN_MONTH[j] - 1
        if pos == 0:
            month_start_tag = tag.copy()
            if j > 0:
                t2_next = np.where(last_actual_t2 >= 0, (last_actual_t2 + 1) % n, t2_next)
            month_start_t2 = t2_next.copy()
        # S：その日に決める
        plan_s = (month_start_tag + pos) % n
        who = first_present(ab, tag, n)
        ok = who >= 0
        r = o["S"]
        r["none"] += int((~ok).sum())
        r["cnt"][ar[ok], who[ok]] += 1
        sk = ok & (who != tag)
        r["sub"][ar[sk], who[sk]] += 1
        r["lost"][ar[sk], tag[sk]] += 1
        r["offset"][ar[sk], ((who - tag) % n)[sk]] += 1
        r["offplan"][:, j] = ok & (who != plan_s)
        tag = np.where(ok, (who + 1) % n, tag)
        # T1・T2：前もって作る表
        for rule, tab in (("T1", np.full(y, j % n)), ("T2", (month_start_t2 + pos) % n)):
            who = first_present(ab, tab, n)
            ok = who >= 0
            r = o[rule]
            r["none"] += int((~ok).sum())
            r["cnt"][ar[ok], who[ok]] += 1
            sk = ok & (who != tab)
            r["sub"][ar[sk], who[sk]] += 1
            r["lost"][ar[sk], tab[sk]] += 1
            r["offset"][ar[sk], ((who - tab) % n)[sk]] += 1
            r["offplan"][:, j] = ok & (who != tab)
            if rule == "T2":
                last_actual_t2 = np.where(ok, who, last_actual_t2)
    return o


def no_absence_counts(n):
    return np.array([sum(1 for j in range(250) if j % n == i) for i in range(n)])


def simulate(n, p, seed=SEED):
    rng = np.random.default_rng(seed)
    parts = []
    for _ in range(Y // 1000):
        parts.append(run(rng.random((1000, 260, n)) < p, n))
    o = {}
    for rule in parts[0]:
        o[rule] = {k: (np.concatenate([q[rule][k] for q in parts]) if k != "none" else sum(q[rule][k] for q in parts)) for k in parts[0][rule]}
    return o


def slope_prev(o, n):
    """人ごとの1年の回数の増減（全員の平均からの差）を、すぐ前の人（札の順で1つ前）が抜けた回数で説明する傾き"""
    c = o["cnt"] - o["cnt"].mean(1, keepdims=True)
    prev_lost = np.roll(o["lost"], 1, axis=1)
    own_lost = o["lost"]
    x1, x2, yy = prev_lost.ravel().astype(float), own_lost.ravel().astype(float), c.ravel().astype(float)
    X = np.column_stack([np.ones_like(x1), x1, x2])
    b = np.linalg.lstsq(X, yy, rcond=None)[0]
    return {"slope_prev_lost": float(b[1]), "slope_own_lost": float(b[2])}


def summarize(o, n):
    gap = o["cnt"].max(1) - o["cnt"].min(1)
    subs = o["sub"].sum(1)
    off = o["offset"].sum(0)
    tot = off.sum()
    return {"subs_per_year_mean": float(subs.mean()), "subs_q": q3(subs),
            "gap_mean": float(gap.mean()), "gap_q": q3(gap),
            "offplan_share_pct": float(o["offplan"].mean() * 100),
            "offset_share_pct": {str(k): float(off[k] / tot * 100) for k in range(1, n)},
            "sub_by_person_mean": [float(v) for v in o["sub"].mean(0)],
            "lost_by_person_mean": [float(v) for v in o["lost"].mean(0)],
            "cnt_by_person_mean": [float(v) for v in o["cnt"].mean(0)],
            "max_sub_one_person_mean": float(o["sub"].max(1).mean()),
            "max_sub_one_person_q": q3(o["sub"].max(1)),
            "none_days": int(o["none"]), **slope_prev(o, n)}


LAB = {"S": "その日に決める（飛ばす）", "T1": "前もって作る表", "T2": "前もって作る表（月ごとに続きを直す）"}


def main():
    n = 9
    out = {"field_check": check_field(), "years": Y, "absent_rate": P, "n_people": n, "holidays_day_no": HOLI,
           "open_days": 250, "open_days_by_month": [int((MONTH_OPEN == m).sum()) for m in range(1, 14)],
           "no_absence_counts": dict(zip(NAMES, no_absence_counts(n).tolist()))}
    o = simulate(n, P)
    out["main"] = {k: summarize(v, n) for k, v in o.items()}
    # 同じ年での比べ
    sd = o["S"]["sub"].sum(1); st = o["T1"]["sub"].sum(1)
    out["paired"] = {"subs_equal_share": float((sd == st).mean()),
                     "subs_S_minus_T1_mean": float((sd - st).mean())}
    # 月の中の位置ごとの、予定と違う日の割合
    pos_rows = []
    for k in range(1, int(POS_IN_MONTH.max()) + 1):
        m = POS_IN_MONTH == k
        pos_rows.append({"pos": k, "n_days": int(m.sum()),
                         **{f"offplan_{r}_pct": float(o[r]["offplan"][:, m].mean() * 100) for r in o}})
    out["offplan_by_position"] = pos_rows
    with open(RES / "offplan_by_position.csv", "w", encoding="utf-8") as f:
        f.write("pos_in_month,n_days,offplan_S_pct,offplan_T1_pct,offplan_T2_pct\n")
        for r in pos_rows:
            f.write(f"{r['pos']},{r['n_days']},{r['offplan_S_pct']:.4f},{r['offplan_T1_pct']:.4f},{r['offplan_T2_pct']:.4f}\n")
    # 前の人が抜けた回数ごとの、1年の回数の増減の平均
    bins = []
    for r in ("S", "T1"):
        c = o[r]["cnt"] - o[r]["cnt"].mean(1, keepdims=True)
        pl = np.roll(o[r]["lost"], 1, axis=1)
        for v in range(0, 5):
            m = (pl >= v) if v == 4 else (pl == v)
            bins.append({"rule": r, "prev_lost": f"{v}以上" if v == 4 else str(v), "share_pct": float(m.mean() * 100),
                         "cnt_dev_mean": float(c[m].mean())})
    out["dev_by_prev_lost"] = bins
    with open(RES / "dev_by_prev_lost.csv", "w", encoding="utf-8") as f:
        f.write("rule,prev_lost,share_pct,cnt_dev_mean\n")
        for b in bins:
            f.write(f"{b['rule']},{b['prev_lost']},{b['share_pct']:.4f},{b['cnt_dev_mean']:.4f}\n")
    # 確かめ：人数×休みの割合
    rob = []
    for nn in (7, 9, 10):
        for pp in (0.02, 0.04, 0.08):
            oo = o if (nn == 9 and pp == P) else simulate(nn, pp)
            row = {"n": nn, "p": pp}
            for r in ("S", "T1", "T2"):
                s_ = summarize(oo[r], nn)
                row.update({f"{r}_subs_mean": s_["subs_per_year_mean"], f"{r}_gap_mean": s_["gap_mean"],
                            f"{r}_offplan_pct": s_["offplan_share_pct"], f"{r}_offset1_pct": s_["offset_share_pct"]["1"],
                            f"{r}_slope_prev": s_["slope_prev_lost"], f"{r}_max_sub_mean": s_["max_sub_one_person_mean"]})
            rob.append(row)
    out["robust"] = rob
    keys = list(rob[0].keys())
    with open(RES / "robust.csv", "w", encoding="utf-8") as f:
        f.write(",".join(keys) + "\n")
        for r in rob:
            f.write(",".join(f"{r[k]:.4f}" if isinstance(r[k], float) else str(r[k]) for k in keys) + "\n")
    # data：例の1年（場の種1653の休みの表、A〜I）
    rng = np.random.default_rng(SEED_FIELD)
    ex = (rng.random((260, 10)) < 0.04)[:, :9]
    tag, rows = 0, []
    mst = 0
    for j, d in enumerate(OPEN_IDX):
        pos = POS_IN_MONTH[j] - 1
        if pos == 0:
            mst = tag
        who_s = first_present(ex[None, d, :], np.array([tag]), 9)[0]
        tab = j % 9
        who_t = first_present(ex[None, d, :], np.array([tab]), 9)[0]
        rows.append((d + 1, WEEK[d], MONTH[d], WD[DOW[d]], "".join(NAMES[i] for i in range(9) if ex[d, i]),
                     NAMES[(mst + pos) % 9], NAMES[who_s], NAMES[tab], NAMES[who_t]))
        tag = (who_s + 1) % 9
    with open(DATA / "example_year.csv", "w", encoding="utf-8") as f:
        f.write("day,week,month,weekday,absent,S_plan_at_month_start,S_duty,T1_table,T1_duty\n")
        for r in rows:
            f.write(",".join(map(str, r)) + "\n")
    out["example_year"] = {
        "T1_subs": sum(1 for r in rows if r[7] != r[8]),
        "S_offplan_days": sum(1 for r in rows if r[5] != r[6]),
        "T1_counts": {c: sum(1 for r in rows if r[8] == c) for c in NAMES[:9]},
        "S_counts": {c: sum(1 for r in rows if r[6] == c) for c in NAMES[:9]}}
    # 年ごとの代わりの回数（data）
    with open(DATA / "subs_by_year.csv", "w", encoding="utf-8") as f:
        f.write("year,S_subs,T1_subs,T2_subs,S_gap,T1_gap,T2_gap,T1_max_sub_one_person\n")
        g = {r: o[r]["cnt"].max(1) - o[r]["cnt"].min(1) for r in o}
        ss = {r: o[r]["sub"].sum(1) for r in o}
        mx = o["T1"]["sub"].max(1)
        for i in range(Y):
            f.write(f"{i + 1},{ss['S'][i]},{ss['T1'][i]},{ss['T2'][i]},{g['S'][i]},{g['T1'][i]},{g['T2'][i]},{mx[i]}\n")

    # ---- 図 ----
    fig, ax = plt.subplots(figsize=(7.5, 4))
    xs = [r["pos"] for r in pos_rows]
    ax.plot(xs, [r["offplan_S_pct"] for r in pos_rows], "o-", color=BLUE, label=LAB["S"])
    ax.plot(xs, [r["offplan_T1_pct"] for r in pos_rows], "s-", color=ORANGE, label=LAB["T1"])
    ax.set_xlabel("月の中で何番目の営業日か")
    ax.set_ylabel("月の初めの予定と違う人が入った日の割合（%）")
    ax.set_ylim(0, None)
    ax.set_xticks(range(1, 21, 2))
    ax.set_title("月の初めの予定どおりにならなかった日（9人・休み4%・10,000年）")
    ax.legend(frameon=False, loc="upper left")
    save(fig, "a1663_offplan.png", SRC)

    fig, ax = plt.subplots(figsize=(7.5, 4))
    labs = ["0", "1", "2", "3", "4以上"]
    xx = np.arange(5)
    for k, (r, col) in enumerate((("S", BLUE), ("T1", ORANGE))):
        vals = [b["cnt_dev_mean"] for b in bins if b["rule"] == r]
        ax.bar(xx + (k - 0.5) * 0.4, vals, 0.4, color=col, label=LAB[r])
        for i, v in enumerate(vals):
            ax.text(xx[i] + (k - 0.5) * 0.4, v + (0.06 if v >= 0 else -0.06), f"{v:.3f}", ha="center",
                    va="bottom" if v >= 0 else "top", fontsize=8)
    ax.axhline(0, color=INK, lw=0.8)
    ax.set_xticks(xx, labs)
    ax.set_xlabel("札の順で1つ前の人が、自分の番に休んで抜けた回数（1年）")
    ax.set_ylabel("1年の回数の、9人の平均からの差（回）")
    ax.set_title("1つ前の人の休みが、自分の回数にどう返ってくるか")
    ax.legend(frameon=False, loc="upper left")
    save(fig, "a1663_prev_lost.png", SRC)

    fig, ax = plt.subplots(figsize=(7.5, 4))
    offs = range(1, 5)
    for k, (r, col) in enumerate((("S", BLUE), ("T1", ORANGE))):
        v = [out["main"][r]["offset_share_pct"][str(i)] for i in offs]
        ax.bar(np.arange(4) + (k - 0.5) * 0.4, v, 0.4, color=col, label=LAB[r])
        for i, vv in enumerate(v):
            ax.text(i + (k - 0.5) * 0.4, vv + 1, f"{vv:.2f}", ha="center", fontsize=8)
    ax.set_xticks(np.arange(4), ["すぐ次の人", "2人先", "3人先", "4人先"])
    ax.set_ylim(0, 110)
    ax.set_ylabel("代わりに入った日のうちの割合（%）")
    ax.set_title("休んだ人の代わりに入った人は、札の順で何人先か")
    ax.legend(frameon=False, loc="upper right")
    save(fig, "a1663_offset.png", SRC)

    with open(RES / "a1663_main.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    print("done")


if __name__ == "__main__":
    main()
