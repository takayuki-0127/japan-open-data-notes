"""1522 人を1人ずつ増やすと、平均の待ちは何人目まで大きく減り、それは時間帯の混み具合でどう変わるのか
架空の施設の受付（9〜18時）。時間帯ごとの客数と1人の受ける時間を作成者が置き、乱数で客を作る。seed 1522
"""
import heapq, json, math, time
import numpy as np
import matplotlib.pyplot as plt
from common import save, DATA, RES, BLUE, ORANGE, GRAY, INK, LIGHT, GREEN

SEED = 1522
OPEN = 9
LAM = [21, 44, 78, 62, 33, 52, 94, 70, 28]   # 1時間あたりの客数の見込み（9時台〜17時台）
H = len(LAM)
MEAN_SVC = 4.0          # 1人の受ける時間の平均（分）
CV = 1.0                # 受ける時間のばらつきの係数（標準偏差÷平均）
LINE = 1.0              # 「大きく減る」とみなす線：1人足してその時間帯の平均の待ちが何分以上減るか
OTHER_EXTRA = 3         # 調べない時間帯は「仕事量の切り上げ＋3人」に置く
J = 6                   # 調べる時間帯の人数：切り上げ＋0〜＋5人
DAYS = 200
GRID_DAYS = 50
SRC = "出典：架空の施設の受付（作成者が置いた客数と受ける時間からの乱数、seed 1522）"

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



def ceil_load(lam, mean_svc):
    return [math.ceil(l * mean_svc / 60 - 1e-9) for l in lam]


def sweep(days, lam, mean_svc):
    """時間帯 h の人数だけを 切り上げ＋j にし、ほかは 切り上げ＋OTHER_EXTRA。同じ日の客で比べる（共通の乱数）。
    返す値：own[h][j] その時間帯に来た客の平均の待ち（分）、tot[h][j] 1日の全員の待ちの合計（分、1日あたり）、
    own_sum[h][j] その時間帯に来た客の待ちの合計（分、1日あたり）"""
    ex = ceil_load(lam, mean_svc)
    Hn = len(lam)
    own = np.zeros((Hn, J)); tot = np.zeros((Hn, J)); own_sum = np.zeros((Hn, J)); ge5 = np.zeros((Hn, J))
    nh = np.zeros(Hn)
    for arr, svc in days:
        hour = np.minimum((arr // 60).astype(int), Hn - 1)
        nh += np.bincount(hour, minlength=Hn)
        for h in range(Hn):
            m = hour == h
            for j in range(J):
                st = [e + OTHER_EXTRA for e in ex]
                st[h] = ex[h] + j
                w = simulate(arr, svc, st)
                own_sum[h, j] += w[m].sum()
                ge5[h, j] += (w[m] >= 5).sum()
                tot[h, j] += w.sum()
    nd = len(days)
    own = own_sum / nh[:, None]
    return ex, own, own_sum / nd, tot / nd, ge5 / nh[:, None] * 100, nh / nd


def last_big(own_h, line):
    """1人足して平均の待ちが line 分以上減った、最後の j（なければ 0）"""
    last = 0
    for j in range(1, J):
        if own_h[j - 1] - own_h[j] >= line:
            last = j
    return last


def main():
    t0 = time.time()
    rng = np.random.default_rng(SEED)
    load = [l * MEAN_SVC / 60 for l in LAM]
    days = [make_day(rng, LAM, MEAN_SVC, CV) for _ in range(DAYS)]
    ex, own, own_sum, tot, ge5, nh = sweep(days, LAM, MEAN_SVC)

    rows = []
    for h in range(H):
        for j in range(J):
            rows.append({"hour": OPEN + h, "customers_per_hour": LAM[h], "load": round(load[h], 2),
                         "staff": ex[h] + j, "added_over_ceil": j, "over_load": round(ex[h] + j - load[h], 2),
                         "mean_wait_min": round(own[h, j], 2),
                         "drop_from_prev_min": "" if j == 0 else round(own[h, j - 1] - own[h, j], 2),
                         "formula_wait_min": round(formula_wait(LAM[h], MEAN_SVC, ex[h] + j), 2),
                         "ge5_pct": round(ge5[h, j], 2),
                         "hour_wait_total_per_day_min": round(own_sum[h, j], 1),
                         "day_wait_total_per_day_min": round(tot[h, j], 1),
                         "day_total_drop_from_prev_min": "" if j == 0 else round(tot[h, j - 1] - tot[h, j], 1),
                         "spill_share_of_drop_pct": "" if j == 0 or tot[h, j - 1] - tot[h, j] <= 0 else
                         round(((tot[h, j - 1] - tot[h, j]) - (own_sum[h, j - 1] - own_sum[h, j])) / (tot[h, j - 1] - tot[h, j]) * 100, 1)})
    with open(RES / "by_hour_staff.csv", "w", encoding="utf-8") as f:
        f.write(",".join(rows[0].keys()) + "\n")
        for r in rows:
            f.write(",".join(str(v) for v in r.values()) + "\n")

    summ = []
    for h in range(H):
        lb = last_big(own[h], LINE)
        summ.append({"hour": OPEN + h, "customers_per_hour": LAM[h], "load": round(load[h], 2), "staff_ceil": ex[h],
                     "busy_share_ceil_pct": round(load[h] / ex[h] * 100, 1), "wait_ceil_min": round(own[h, 0], 2), "drop_1st_min": round(own[h, 0] - own[h, 1], 2),
                     "drop_2nd_min": round(own[h, 1] - own[h, 2], 2), "drop_3rd_min": round(own[h, 2] - own[h, 3], 2),
                     "last_big_added": lb, "last_big_staff": ex[h] + lb,
                     "last_big_over_load": round(ex[h] + lb - load[h], 2),
                     "day_total_drop_1st_min": round(tot[h, 0] - tot[h, 1], 1),
                     "day_total_drop_2nd_min": round(tot[h, 1] - tot[h, 2], 1),
                     "spill_share_1st_pct": round(((tot[h, 0] - tot[h, 1]) - (own_sum[h, 0] - own_sum[h, 1])) / (tot[h, 0] - tot[h, 1]) * 100, 1)})
    with open(RES / "hour_summary.csv", "w", encoding="utf-8") as f:
        f.write(",".join(summ[0].keys()) + "\n")
        for r in summ:
            f.write(",".join(str(v) for v in r.values()) + "\n")

    # 1日の待ちの合計で見た「次の1人」：どの時間帯に足すと合計がいちばん減るか（j=0→1、j=1→2 を全部並べる）
    cands = []
    for h in range(H):
        for j in range(1, 3):
            cands.append({"hour": OPEN + h, "nth_added": j, "day_total_drop_min": round(tot[h, j - 1] - tot[h, j], 1),
                          "own_mean_drop_min": round(own[h, j - 1] - own[h, j], 2)})
    cands.sort(key=lambda c: -c["day_total_drop_min"])

    # 確かめ：27通り
    grid = []
    for scale in (0.5, 1.0, 2.0):
        for cv in (0.5, 1.0, 1.5):
            lam = [l * scale for l in LAM]
            ld = [l * MEAN_SVC / 60 for l in lam]
            g_rng = np.random.default_rng([SEED, int(scale * 10), int(cv * 10)])
            gdays = [make_day(g_rng, lam, MEAN_SVC, cv) for _ in range(GRID_DAYS)]
            gex, gown, gos, gtot, gge5, gnh = sweep(gdays, lam, MEAN_SVC)
            for line in (0.5, 1.0, 2.0):
                lbs = [last_big(gown[h], line) for h in range(H)]
                over = [gex[h] + lbs[h] - ld[h] for h in range(H)]
                busiest = int(np.argmax(lam)); quiet = int(np.argmin(lam))
                grid.append({"scale": scale, "service_cv": cv, "line_min": line,
                             "busiest_hour": OPEN + busiest, "busiest_last_big_staff": gex[busiest] + lbs[busiest],
                             "busiest_last_big_added": lbs[busiest],
                             "quiet_hour": OPEN + quiet, "quiet_last_big_staff": gex[quiet] + lbs[quiet],
                             "quiet_last_big_added": lbs[quiet],
                             "last_big_added_min": min(lbs), "last_big_added_max": max(lbs),
                             "last_big_over_load_min": round(min(over), 2), "last_big_over_load_max": round(max(over), 2),
                             "busiest_drop_2nd_min": round(gown[busiest, 1] - gown[busiest, 2], 2),
                             "quiet_drop_1st_min": round(gown[quiet, 0] - gown[quiet, 1], 2),
                             "busiest_day_total_drop_2nd_min": round(gtot[busiest, 1] - gtot[busiest, 2], 1),
                             "quiet_day_total_drop_1st_min": round(gtot[quiet, 0] - gtot[quiet, 1], 1)})
    with open(RES / "grid.csv", "w", encoding="utf-8") as f:
        f.write(",".join(grid[0].keys()) + "\n")
        for g in grid:
            f.write(",".join(str(v) for v in g.values()) + "\n")

    arr, svc = days[0]
    with open(DATA / "one_day_customers.csv", "w", encoding="utf-8") as f:
        f.write("customer_id,arrival_min,service_min\n")
        for i in range(len(arr)):
            f.write(f"{i+1},{arr[i]:.3f},{svc[i]:.3f}\n")

    busiest = int(np.argmax(LAM)); quiet = int(np.argmin(LAM))
    main_json = {
        "setting": {"open_hours": f"{OPEN}-{OPEN+H}", "customers_per_hour": LAM, "mean_service_min": MEAN_SVC,
                    "service_cv": CV, "line_min": LINE, "other_hours_staff": f"ceil+{OTHER_EXTRA}",
                    "days": DAYS, "seed": SEED, "customers_per_day_mean": round(float(nh.sum()), 1)},
        "hour_summary": summ,
        "top_next_person_by_day_total": cands[:6],
        "busiest_hour": OPEN + busiest, "quiet_hour": OPEN + quiet,
        "last_big_added_range": [min(s["last_big_added"] for s in summ), max(s["last_big_added"] for s in summ)],
        "last_big_staff_range": [min(s["last_big_staff"] for s in summ), max(s["last_big_staff"] for s in summ)],
        "last_big_over_load_range": [min(s["last_big_over_load"] for s in summ), max(s["last_big_over_load"] for s in summ)],
        "spill_share_1st_pct_range": [min(s["spill_share_1st_pct"] for s in summ), max(s["spill_share_1st_pct"] for s in summ)],
        "grid_summary": {
            "combos": len(grid),
            "busiest_last_big_staff_range": [min(g["busiest_last_big_staff"] for g in grid), max(g["busiest_last_big_staff"] for g in grid)],
            "quiet_last_big_staff_range": [min(g["quiet_last_big_staff"] for g in grid), max(g["quiet_last_big_staff"] for g in grid)],
            "last_big_added_range": [min(g["last_big_added_min"] for g in grid), max(g["last_big_added_max"] for g in grid)],
            "last_big_over_load_range": [min(g["last_big_over_load_min"] for g in grid), max(g["last_big_over_load_max"] for g in grid)],
            "combos_busiest_staff_gt_quiet": sum(1 for g in grid if g["busiest_last_big_staff"] > g["quiet_last_big_staff"]),
            "combos_busiest_day_total_2nd_gt_quiet_1st": sum(1 for g in grid if g["busiest_day_total_drop_2nd_min"] > g["quiet_day_total_drop_1st_min"])},
    }
    with open(RES / "a1522_main.json", "w", encoding="utf-8") as f:
        json.dump(main_json, f, ensure_ascii=False, indent=1)

    # 図1：時間帯ごと、人数を増やしたときの平均の待ち（代表の4時間帯）
    fig, ax = plt.subplots(figsize=(7.6, 4.4))
    pick = sorted(range(H), key=lambda h: LAM[h])
    pick = [pick[0], pick[3], pick[6], pick[-1]]
    cols = [GRAY, GREEN, BLUE, ORANGE]
    for h, c in zip(pick, cols):
        xs = [ex[h] + j for j in range(J)]
        ax.plot(xs, own[h], marker="o", color=c, label=f"{OPEN+h}時台（1時間{LAM[h]}人、仕事量{load[h]:.2f}人分）")
    ax.set_xlabel("その時間帯に置く人数"); ax.set_ylabel("その時間帯に来た客の平均の待ち（分）")
    ax.set_ylim(0, None)
    ax.set_title(f"人数を1人ずつ増やしたときの平均の待ち（{DAYS}日の平均）")
    ax.legend(fontsize=8.5, frameon=False)
    save(fig, "a1522_wait_curve.png", SRC)

    # 図2：時間帯ごとの「何人目まで1分以上減ったか」
    fig, ax = plt.subplots(figsize=(8.2, 4.2))
    x = np.arange(H)
    ax.bar(x, [s["last_big_staff"] for s in summ], color=BLUE, label="1分以上減った最後の人数")
    ax.scatter(x, load, color=ORANGE, zorder=3, label="仕事量（客数×受ける時間の平均÷60分）")
    for i, s in enumerate(summ):
        ax.text(i, s["last_big_staff"], f"{s['last_big_staff']}人", ha="center", va="bottom", fontsize=8.5)
    ax.set_xticks(x); ax.set_xticklabels([f"{OPEN+h}時台" for h in range(H)], fontsize=9)
    ax.set_ylabel("人数"); ax.set_ylim(0, max(s["last_big_staff"] for s in summ) * 1.2)
    ax.set_title("時間帯ごとの、1人足して平均の待ちが1分以上減った最後の人数")
    ax.legend(fontsize=8.5, frameon=False, loc="upper left")
    save(fig, "a1522_last_big.png", SRC)

    # 図3：1人足したときの、1日の待ちの合計の減り（1人目・2人目）
    fig, ax = plt.subplots(figsize=(8.2, 4.2))
    bw = 0.38
    d1 = [tot[h, 0] - tot[h, 1] for h in range(H)]; d2 = [tot[h, 1] - tot[h, 2] for h in range(H)]
    ax.bar(x - bw / 2, d1, bw, color=ORANGE, label="切り上げの人数から1人足す")
    ax.bar(x + bw / 2, d2, bw, color=LIGHT, label="さらにもう1人足す")
    ax.set_xticks(x); ax.set_xticklabels([f"{OPEN+h}時台" for h in range(H)], fontsize=9)
    ax.set_ylabel("1日の全員の待ちの合計の減り（分）"); ax.set_ylim(0, max(d1) * 1.15)
    ax.set_title("1人足したときの、1日の待ちの合計の減り（あとの時間帯の分も含む）")
    ax.legend(fontsize=8.5, frameon=False, loc="upper left")
    save(fig, "a1522_day_total_drop.png", SRC)
    print("done", round(time.time() - t0, 1), "sec")


if __name__ == "__main__":
    main()
