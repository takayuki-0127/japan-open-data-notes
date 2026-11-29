"""1521 平均の客数と1人の受ける時間から「ちょうど足りる人数」を置くと、待ちはどれだけ長くなり、何人足すと落ち着くのか
架空の店のレジ（10〜20時）。時間帯ごとの客数と1人の会計の時間を作成者が置き、乱数で客を作る。seed 1521
"""
import heapq, json, math, time
import numpy as np
import matplotlib.pyplot as plt
from common import save, DATA, RES, BLUE, ORANGE, GRAY, INK, LIGHT, GREEN

SEED = 1521
OPEN = 10                       # 開店の時刻
LAM = [42, 66, 104, 128, 86, 58, 72, 96, 118, 64]   # 1時間あたりの客数の見込み（10時台〜19時台）
H = len(LAM)
MEAN_SVC = 3.0                  # 1人の会計の平均（分）
CV = 1.0                        # 会計の時間のばらつきの係数（標準偏差÷平均）
TARGET = 1.0                    # 落ち着いたとみなす線：時間帯ごとの平均の待ち（分）
DAYS = 300
GRID_DAYS = 60
SRC = "出典：架空の店のレジ（作成者が置いた客数と会計の時間からの乱数、seed 1521）"


def make_day(rng, lam, mean_svc, cv):
    arr = []
    for h, l in enumerate(lam):
        n = rng.poisson(l)
        arr.append(h * 60 + rng.uniform(0, 60, n))
    arr = np.sort(np.concatenate(arr))
    shape = 1.0 / cv ** 2
    svc = rng.gamma(shape, mean_svc / shape, len(arr))
    return arr, svc


def simulate(arr, svc, staff):
    """1列に並び、空いたレジに来た順に進む。人数は1時間ごと。時間の終わりに受けている客は最後まで受ける。
    閉店（最後の時間帯の終わり）までに来た客は、最後の時間帯の人数で受け切る。"""
    Hn = len(staff)
    c = max(staff)
    act = [[staff[h] > k for h in range(Hn)] for k in range(c)]

    def nxt(k, s):
        h = int(s // 60)
        if h >= Hn - 1:
            return s if act[k][Hn - 1] else None
        if act[k][h]:
            return s
        for hh in range(h + 1, Hn):
            if act[k][hh]:
                return hh * 60.0
        return None

    heap = []
    for k in range(c):
        s = nxt(k, 0.0)
        if s is not None:
            heap.append((s, k))
    heapq.heapify(heap)
    w = np.empty(len(arr))
    al = arr.tolist(); sl = svc.tolist()
    for i in range(len(al)):
        t = al[i]
        while True:
            f, k = heapq.heappop(heap)
            s = f if f > t else t
            s2 = nxt(k, s)
            if s2 is None:
                continue
            if s2 != s:
                heapq.heappush(heap, (s2, k))
                continue
            break
        w[i] = s - t
        heapq.heappush(heap, (s + sl[i], k))
    return w


def formula_wait(lam_h, mean_svc, n):
    """同じ混み方がずっと続くと置いたときの、会計の時間が長いほどなだらかに減る形での平均の待ち（分）の式の値"""
    a = lam_h * mean_svc / 60.0
    if n <= a:
        return float("inf")
    s = sum(a ** k / math.factorial(k) for k in range(n))
    top = a ** n / math.factorial(n) * n / (n - a)
    pw = top / (s + top)
    return pw / (n / mean_svc - lam_h / 60.0)


def run_days(days, plans):
    """plans: {名前: 人数の列}。同じ日の客で各案を流す（共通の乱数）"""
    out = {p: {"wait_sum": np.zeros(H), "n": np.zeros(H), "ge5": np.zeros(H), "day_mean": [], "day_max_hour": []}
           for p in plans}
    for arr, svc in days:
        hour = np.minimum((arr // 60).astype(int), H - 1)
        for p, st in plans.items():
            w = simulate(arr, svc, st)
            o = out[p]
            o["wait_sum"] += np.bincount(hour, weights=w, minlength=H)
            o["n"] += np.bincount(hour, minlength=H)
            o["ge5"] += np.bincount(hour, weights=(w >= 5).astype(float), minlength=H)
            o["day_mean"].append(w.mean())
            hm = np.bincount(hour, weights=w, minlength=H) / np.maximum(np.bincount(hour, minlength=H), 1)
            o["day_max_hour"].append(hm.max())
    res = {}
    for p, o in out.items():
        res[p] = {"hour_mean": o["wait_sum"] / o["n"], "hour_ge5": o["ge5"] / o["n"] * 100,
                  "mean": o["wait_sum"].sum() / o["n"].sum(), "ge5": o["ge5"].sum() / o["n"].sum() * 100,
                  "day_mean": np.array(o["day_mean"]), "day_max_hour": np.array(o["day_max_hour"])}
    return res


def settle_by_hour(days, base, target):
    """時間帯ごとに足す：平均の待ちが線を超える最も早い時間帯に1人ずつ足し、全部の時間帯が線以下になるまで続ける"""
    st = list(base)
    steps = 0
    while True:
        r = run_days(days, {"x": st})["x"]
        over = [h for h in range(H) if r["hour_mean"][h] > target]
        if not over:
            return st, r, steps
        st[over[0]] += 1
        steps += 1


def main():
    t0 = time.time()
    rng = np.random.default_rng(SEED)
    load = [l * MEAN_SVC / 60 for l in LAM]
    exact = [math.ceil(x - 1e-9) for x in load]
    rounded = [max(1, int(math.floor(x + 0.5))) for x in load]
    days = [make_day(rng, LAM, MEAN_SVC, CV) for _ in range(DAYS)]
    plans = {"round": rounded, "exact": exact}
    for k in (1, 2, 3):
        plans[f"exact_plus{k}"] = [e + k for e in exact]
    res = run_days(days, plans)
    settled, rset, steps = settle_by_hour(days, exact, TARGET)
    res["by_hour"] = rset

    # 時間帯ごとの表
    rows = []
    for h in range(H):
        rows.append({"hour": OPEN + h, "customers_per_hour": LAM[h], "load": round(load[h], 2),
                     "staff_exact": exact[h], "busy_share_pct": round(load[h] / exact[h] * 100, 1),
                     "wait_exact_min": round(res["exact"]["hour_mean"][h], 2),
                     "formula_wait_exact_min": round(formula_wait(LAM[h], MEAN_SVC, exact[h]), 2),
                     "ge5_exact_pct": round(res["exact"]["hour_ge5"][h], 2),
                     "wait_plus1_min": round(res["exact_plus1"]["hour_mean"][h], 2),
                     "wait_plus2_min": round(res["exact_plus2"]["hour_mean"][h], 2),
                     "staff_by_hour": settled[h], "added_by_hour": settled[h] - exact[h],
                     "wait_by_hour_min": round(rset["hour_mean"][h], 2),
                     "staff_round": rounded[h], "wait_round_min": round(res["round"]["hour_mean"][h], 2)})
    with open(RES / "by_hour.csv", "w", encoding="utf-8") as f:
        f.write(",".join(rows[0].keys()) + "\n")
        for r in rows:
            f.write(",".join(str(v) for v in r.values()) + "\n")

    def summ(p, st):
        r = res[p]
        return {"person_hours": int(sum(st)), "mean_wait_min": round(r["mean"], 2), "ge5_pct": round(r["ge5"], 2),
                "max_hour_mean_wait_min": round(float(r["hour_mean"].max()), 2),
                "hours_over_target": int((r["hour_mean"] > TARGET).sum()),
                "day_mean_wait_p10_p90_min": [round(float(np.percentile(r["day_mean"], 10)), 2),
                                             round(float(np.percentile(r["day_mean"], 90)), 2)],
                "days_with_some_hour_over_target_pct": round(float((r["day_max_hour"] > TARGET).mean() * 100), 1)}
    plan_rows = {"round": summ("round", rounded), "exact": summ("exact", exact)}
    for k in (1, 2, 3):
        plan_rows[f"exact_plus{k}"] = summ(f"exact_plus{k}", [e + k for e in exact])
    plan_rows["by_hour"] = summ("by_hour", settled)
    plan_rows["by_hour"]["added_person_hours"] = int(sum(settled) - sum(exact))
    workload_ph = round(sum(load), 2)

    # 確かめ：27通り
    grid = []
    for scale in (0.5, 1.0, 2.0):
        for cv in (0.5, 1.0, 1.5):
            lam = [l * scale for l in LAM]
            ld = [l * MEAN_SVC / 60 for l in lam]
            ex = [math.ceil(x - 1e-9) for x in ld]
            g_rng = np.random.default_rng([SEED, int(scale * 10), int(cv * 10)])
            gdays = [make_day(g_rng, lam, MEAN_SVC, cv) for _ in range(GRID_DAYS)]
            # 一律に足す
            uni = {}
            for k in range(0, 5):
                uni[k] = run_days(gdays, {"x": [e + k for e in ex]})["x"]
            for target in (0.5, 1.0, 2.0):
                kmin = next((k for k in range(5) if uni[k]["hour_mean"].max() <= target), None)
                st_h, r_h, _ = settle_by_hour(gdays, ex, target)
                grid.append({"scale": scale, "service_cv": cv, "target_min": target,
                             "person_hours_exact": sum(ex), "workload_person_hours": round(sum(ld), 2),
                             "mean_wait_exact_min": round(uni[0]["mean"], 2),
                             "max_hour_wait_exact_min": round(float(uni[0]["hour_mean"].max()), 2),
                             "ge5_exact_pct": round(uni[0]["ge5"], 2),
                             "uniform_add_needed": kmin,
                             "by_hour_added_person_hours": sum(st_h) - sum(ex),
                             "by_hour_added_share_pct": round((sum(st_h) - sum(ex)) / sum(ex) * 100, 1),
                             "by_hour_max_added_in_one_hour": max(s - e for s, e in zip(st_h, ex))})
    with open(RES / "grid.csv", "w", encoding="utf-8") as f:
        f.write(",".join(grid[0].keys()) + "\n")
        for g in grid:
            f.write(",".join(str(v) for v in g.values()) + "\n")

    # データ：1日分の客
    arr, svc = days[0]
    w0 = simulate(arr, svc, exact); w1 = simulate(arr, svc, [e + 1 for e in exact]); wb = simulate(arr, svc, settled)
    with open(DATA / "one_day_customers.csv", "w", encoding="utf-8") as f:
        f.write("customer_id,arrival_min,service_min,wait_exact_min,wait_plus1_min,wait_by_hour_min\n")
        for i in range(len(arr)):
            f.write(f"{i+1},{arr[i]:.3f},{svc[i]:.3f},{w0[i]:.3f},{w1[i]:.3f},{wb[i]:.3f}\n")

    ex_hm = res["exact"]["hour_mean"]
    main_json = {
        "setting": {"open_hours": f"{OPEN}-{OPEN+H}", "customers_per_hour": LAM, "mean_service_min": MEAN_SVC,
                    "service_cv": CV, "target_hour_mean_wait_min": TARGET, "days": DAYS, "seed": SEED,
                    "customers_per_day_mean": round(float(np.mean([len(d[0]) for d in days])), 1)},
        "workload_person_hours": workload_ph,
        "plans": plan_rows,
        "exact_busy_share_range_pct": [round(min(l / e for l, e in zip(load, exact)) * 100, 1),
                                       round(max(l / e for l, e in zip(load, exact)) * 100, 1)],
        "exact_hour_wait_range_min": [round(float(ex_hm.min()), 2), round(float(ex_hm.max()), 2)],
        "by_hour_steps": steps,
        "one_day_customers": int(len(arr)),
        "grid_summary": {
            "mean_wait_exact_min_range": [min(g["mean_wait_exact_min"] for g in grid), max(g["mean_wait_exact_min"] for g in grid)],
            "max_hour_wait_exact_min_range": [min(g["max_hour_wait_exact_min"] for g in grid), max(g["max_hour_wait_exact_min"] for g in grid)],
            "uniform_add_needed_range": [min(g["uniform_add_needed"] for g in grid), max(g["uniform_add_needed"] for g in grid)],
            "by_hour_added_person_hours_range": [min(g["by_hour_added_person_hours"] for g in grid), max(g["by_hour_added_person_hours"] for g in grid)],
            "by_hour_added_share_pct_range": [min(g["by_hour_added_share_pct"] for g in grid), max(g["by_hour_added_share_pct"] for g in grid)],
            "combos_where_uniform_plus1_enough": sum(1 for g in grid if g["uniform_add_needed"] is not None and g["uniform_add_needed"] <= 1),
            "combos": len(grid)},
    }
    with open(RES / "a1521_main.json", "w", encoding="utf-8") as f:
        json.dump(main_json, f, ensure_ascii=False, indent=1)

    # 図1：時間帯ごとの平均の待ち（ちょうど・+1・時間帯ごとに足す）
    x = np.arange(H)
    fig, ax = plt.subplots(figsize=(8.6, 4.2))
    bw = 0.27
    ax.bar(x - bw, ex_hm, bw, color=ORANGE, label="ちょうど足りる人数（仕事量の切り上げ）")
    ax.bar(x, res["exact_plus1"]["hour_mean"], bw, color=LIGHT, label="全部の時間帯に1人足す")
    ax.bar(x + bw, rset["hour_mean"], bw, color=BLUE, label=f"線を超えた時間帯だけ足す（計{sum(settled)-sum(exact)}人時）")
    ax.axhline(TARGET, color=GRAY, lw=1, ls="--", label=f"線：平均{TARGET:g}分")
    ax.set_xticks(x); ax.set_xticklabels([f"{OPEN+h}時台" for h in range(H)], fontsize=9)
    ax.set_ylabel("その時間帯に来た客の平均の待ち（分）"); ax.set_ylim(0, None)
    ax.set_title(f"架空の店のレジ：時間帯ごとの平均の待ち（{DAYS}日の平均）")
    ax.legend(fontsize=8.5, frameon=False, loc="upper left")
    save(fig, "a1521_hour_wait.png", SRC)

    # 図2：ふさがる割合と待ち（ちょうど足りる人数）
    fig, ax = plt.subplots(figsize=(6.4, 4.4))
    bs = [l / e * 100 for l, e in zip(load, exact)]
    ax.scatter(bs, ex_hm, color=ORANGE, s=40, zorder=3, label="乱数で動かした値")
    fw = [formula_wait(LAM[h], MEAN_SVC, exact[h]) for h in range(H)]
    ax.scatter(bs, fw, color=GRAY, marker="x", s=36, zorder=3, label="同じ混み方が続くと置いた式の値")
    offs = {10: (5, -3), 11: (-14, -15), 12: (4, -11), 13: (5, -3), 14: (5, 2), 15: (-60, 9), 16: (-70, 6),
            17: (-20, -16), 18: (2, -14), 19: (5, 3)}
    for h in range(H):
        far = abs(offs[OPEN + h][0]) >= 40
        ax.annotate(f"{OPEN+h}時台（{exact[h]}人）", (bs[h], ex_hm[h]), fontsize=7.5, xytext=offs[OPEN + h], textcoords="offset points",
                    arrowprops=dict(arrowstyle="-", color=GRAY, lw=0.6) if far else None)
    ax.set_xlabel("人がふさがる割合＝仕事量÷人数（%）"); ax.set_ylabel("平均の待ち（分）")
    ax.set_xlim(65, 100); ax.set_ylim(0, None)
    ax.set_title("ちょうど足りる人数のときの、ふさがる割合と平均の待ち")
    ax.legend(fontsize=8.5, frameon=False, loc="upper left")
    save(fig, "a1521_busy_share.png", SRC)

    # 図3：足した人時と1日の平均の待ち
    fig, ax = plt.subplots(figsize=(7.2, 4.2))
    names = [("ちょうど", "exact"), ("全部に+1", "exact_plus1"), ("全部に+2", "exact_plus2"), ("全部に+3", "exact_plus3"),
             ("線を超えた所だけ足す", "by_hour")]
    vals = [plan_rows[k]["max_hour_mean_wait_min"] for _, k in names]
    phs = [plan_rows[k]["person_hours"] for _, k in names]
    cols = [ORANGE, LIGHT, LIGHT, LIGHT, BLUE]
    ax.bar(range(len(names)), vals, color=cols)
    for i, (v, p) in enumerate(zip(vals, phs)):
        ax.text(i, v, f"{v:.2f}分\n{p}人時", ha="center", va="bottom", fontsize=8.5)
    ax.axhline(TARGET, color=GRAY, lw=1, ls="--")
    ax.set_xticks(range(len(names))); ax.set_xticklabels([n for n, _ in names], fontsize=9)
    ax.set_ylabel("いちばん待つ時間帯の平均の待ち（分）"); ax.set_ylim(0, max(vals) * 1.25)
    ax.set_title("人の時間の合計と、いちばん待つ時間帯の待ち")
    save(fig, "a1521_plans.png", SRC)
    print("done", round(time.time() - t0, 1), "sec")


if __name__ == "__main__":
    main()
