"""1529 受付と案内の両方をこなせる人を何割入れると、両方を別々に置くより要る人数はどれだけ減り、2割だけでどこまで届くか（シフトの人数）

架空の展示施設の入口。客は「受付」（入場の手続き、平均3分）か「案内」（場所や順路の問い合わせ、平均2分）のどちらかの用で来る（基本は受付6割・案内4割）。
受ける時間は、どの人が受けても同じ分布から引く（用ごとに平均だけが違う。長いほどなだらかに少なくなる形）。
働く人は3種類：受付だけの人・案内だけの人・両方こなせる人。用ごとに列を作る。
  客が来たとき：その用だけの人が空いていればその人、いなければ両方こなせる人が空いていればその人、どちらもいなければ自分の用の列に並ぶ。
  手が空いたとき：受付だけ・案内だけの人は自分の用の列の先頭を受ける。両方こなせる人は、2つの列の先頭のうち長く待っている方を受ける。
要る人数：受付の客の平均の待ちと案内の客の平均の待ちが、どちらも目標（基本2分）以内になる最小の合計人数。
時間帯は3つ（空いた・ふつう・混んだ。1分あたりの客1人・2人・4人）で、それぞれ来方が一定の場として長く動かして数える。
"""
import json
import math
import time
import heapq
from collections import deque
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from common import DATA, FIG, RES, BLUE, ORANGE, GRAY, INK, LIGHT, GREEN, save

SEED = 1529
SRC = "出典：架空の展示施設の入口（作成者が置いた来方・用の割合・受ける時間からの乱数、seed 1529）"
SVC = (3.0, 2.0)            # 受付・案内の平均の受ける時間（分）
MIX_B = 0.4                 # 案内の客の割合
TARGET = 2.0
BANDS = [("quiet", "空いた時間帯", 1.0, 4), ("normal", "ふつうの時間帯", 2.0, 5), ("busy", "混んだ時間帯", 4.0, 3)]  # 1分あたりの客, 1日の時間
N_CUST, WARM = 100_000, 5_000
N_CUST_GRID = 40_000


def stream(rng, lam, mix_b, n):
    t = np.cumsum(rng.exponential(1 / lam, n))
    kind = (rng.random(n) < mix_b).astype(np.int64)
    u = rng.exponential(1.0, n)
    svc = u * np.where(kind == 0, SVC[0], SVC[1])
    return t, kind, svc


def simulate(st, a, b, m):
    """a：受付だけ、b：案内だけ、m：両方こなせる人。受付・案内それぞれの客の待ちを返す"""
    arr, kind, svc = st
    n = len(arr)
    idle = [a, b, m]
    qs = (deque(), deque())
    heap = []
    w = np.empty(n)
    i = 0
    arr_l = arr.tolist(); kind_l = kind.tolist(); svc_l = svc.tolist()
    push, pop = heapq.heappush, heapq.heappop
    while i < n or heap:
        if heap and (i >= n or heap[0][0] <= arr_l[i]):
            t, s = pop(heap)
            if s < 2:
                q = qs[s]
                if q:
                    j = q.popleft(); w[j] = t - arr_l[j]; push(heap, (t + svc_l[j], s))
                else:
                    idle[s] += 1
            else:
                qa, qb = qs
                if qa and (not qb or arr_l[qa[0]] <= arr_l[qb[0]]):
                    j = qa.popleft()
                elif qb:
                    j = qb.popleft()
                else:
                    idle[2] += 1
                    continue
                w[j] = t - arr_l[j]; push(heap, (t + svc_l[j], 2))
        else:
            t = arr_l[i]; k = kind_l[i]
            if idle[k] > 0:
                idle[k] -= 1; w[i] = 0.0; push(heap, (t + svc_l[i], k))
            elif idle[2] > 0:
                idle[2] -= 1; w[i] = 0.0; push(heap, (t + svc_l[i], 2))
            else:
                qs[k].append(i)
            i += 1
    return w


class Searcher:
    def __init__(self, st, target, warm):
        self.st, self.target, self.warm = st, target, warm
        arr, kind, svc = st
        dur = arr[-1] - arr[0]
        self.load = [float(svc[kind == k].sum() / dur) for k in (0, 1)]   # 受付・案内の仕事の量（人分）
        self.cache = {}
        self.kind = kind[warm:]

    def waits(self, a, b, m):
        key = (a, b, m)
        if key not in self.cache:
            LA, LB = self.load
            if a + m <= LA or b + m <= LB or a + b + m <= LA + LB:
                self.cache[key] = (math.inf, math.inf, math.inf)
            else:
                w = simulate(self.st, a, b, m)[self.warm:]
                self.cache[key] = (float(w[self.kind == 0].mean()), float(w[self.kind == 1].mean()), float(w.mean()))
        return self.cache[key]

    def ok(self, a, b, m):
        wa, wb, _ = self.waits(a, b, m)
        return wa <= self.target and wb <= self.target

    def min_for(self, m):
        LA, LB = self.load
        a = max(0, math.floor(LA) + 1 - m); b = max(0, math.floor(LB) + 1 - m)
        while not self.ok(a, b, m):
            wa, wb, _ = self.waits(a, b, m)
            if wa >= wb:
                a += 1
            else:
                b += 1
        improved = True
        while improved and a + b > 0:
            improved = False
            tot = a + b - 1
            for a2 in range(tot + 1):
                if self.ok(a2, tot - a2, m):
                    a, b = a2, tot - a2; improved = True
                    break
        return a, b

    def best_split(self, n_total, m):
        """合計 n_total 人のうち両方こなせる人が m 人のとき、2つの用の待ちの大きい方がいちばん小さくなる分け方"""
        best = None
        for a in range(n_total - m + 1):
            b = n_total - m - a
            wa, wb, wall = self.waits(a, b, m)
            sc = max(wa, wb)
            if best is None or sc < best[0]:
                best = (sc, a, b, wa, wb, wall)
        return best


def curve_for(se):
    rows = []
    m = 0
    while True:
        a, b = se.min_for(m)
        wa, wb, wall = se.waits(a, b, m)
        rows.append({"flex": m, "reception_only": a, "guide_only": b, "total": a + b + m,
                     "flex_share_pct": round(m / (a + b + m) * 100, 2),
                     "wait_reception": round(wa, 4), "wait_guide": round(wb, 4), "wait_all": round(wall, 4)})
        if a == 0 and b == 0:
            break
        m += 1
    return pd.DataFrame(rows)


def summary_from_curve(cv):
    n_sep = int(cv.total.iloc[0]); n_full = int(cv.total.iloc[-1])
    r20 = cv[cv.flex_share_pct >= 20].iloc[0]
    n_min = int(cv.total.min())
    first_min = cv[cv.total == n_min].iloc[0]
    return {"n_separate": n_sep, "n_all_flexible": n_full, "n_min": n_min,
            "first_reach_min_flex": int(first_min.flex), "first_reach_min_share_pct": float(first_min.flex_share_pct),
            "share20_flex": int(r20.flex), "share20_share_pct": float(r20.flex_share_pct), "share20_total": int(r20.total),
            "saved_full": n_sep - n_full, "saved_min": n_sep - n_min, "saved_share20": n_sep - int(r20.total)}


def fixed_curve(se, n_total, ms=None):
    """合計人数を n_total に固定して、両方こなせる人の数 m を変える"""
    rows = []
    for m in (range(n_total + 1) if ms is None else ms):
        sc, a, b, wa, wb, wall = se.best_split(n_total, m)
        rows.append({"total": n_total, "flex": m, "flex_share_pct": round(m / n_total * 100, 2), "reception_only": a,
                     "guide_only": b, "wait_reception": round(wa, 4), "wait_guide": round(wb, 4), "wait_all": round(wall, 4),
                     "worse_kind_wait": round(sc, 4), "meets_target": bool(sc <= se.target)})
    f = pd.DataFrame(rows)
    w0, wn = f.worse_kind_wait.iloc[0], f.worse_kind_wait.iloc[-1]
    f["reach_pct"] = np.round((w0 - f.worse_kind_wait) / (w0 - wn) * 100, 2) if w0 > wn else np.nan
    return f


def m20(n):
    return math.ceil(0.2 * n - 1e-9)


def main():
    t0 = time.time()
    curves, sums, fixes = [], {}, []
    for i, (key, ja, lam, hrs) in enumerate(BANDS):
        st = stream(np.random.default_rng(SEED + i), lam, MIX_B, N_CUST)
        se = Searcher(st, TARGET, WARM)
        cv = curve_for(se); cv.insert(0, "band", key); curves.append(cv)
        s = summary_from_curve(cv)
        fx = fixed_curve(se, s["n_separate"]); fx.insert(0, "band", key); fixes.append(fx)
        r20 = fx[fx.flex == m20(s["n_separate"])].iloc[0]
        s.update({"rate_per_min": lam, "hours": hrs, "load_reception": round(se.load[0], 3), "load_guide": round(se.load[1], 3),
                  "fixed_sep_flex0_worse_wait": float(fx.worse_kind_wait.iloc[0]),
                  "fixed_sep_all_flex_worse_wait": float(fx.worse_kind_wait.iloc[-1]),
                  "fixed_sep_share20_flex": int(r20.flex), "fixed_sep_share20_share_pct": float(r20.flex_share_pct),
                  "fixed_sep_share20_worse_wait": float(r20.worse_kind_wait), "fixed_sep_share20_reach_pct": float(r20.reach_pct)})
        sums[key] = s
        if key == "busy":
            pd.DataFrame({"arrive_min": np.round(st[0][:5000], 4), "kind": np.where(st[1][:5000] == 0, "受付", "案内"),
                          "service_min": np.round(st[2][:5000], 4)}).to_csv(DATA / "busy_first5000.csv", index=False)
    cvall = pd.concat(curves); cvall.to_csv(RES / "by_flex_count.csv", index=False)
    fxall = pd.concat(fixes); fxall.to_csv(RES / "fixed_total_separate.csv", index=False)
    day = {"separate": sum(sums[k]["n_separate"] * h for k, _, _, h in BANDS),
           "share20": sum(sums[k]["share20_total"] * h for k, _, _, h in BANDS),
           "all_flexible": sum(sums[k]["n_all_flexible"] * h for k, _, _, h in BANDS)}
    # 確かめ：案内の割合 × 目標 × 時間帯
    grid = []; gi = 0
    for mb in [0.2, 0.4, 0.5]:
        for tg in [1.0, 2.0, 4.0]:
            for i, (key, ja, lam, hrs) in enumerate(BANDS):
                gi += 1
                st = stream(np.random.default_rng(SEED + 100 + gi), lam, mb, N_CUST_GRID)
                sg = Searcher(st, tg, WARM)
                s = summary_from_curve(curve_for(sg))
                n = s["n_separate"]
                fx = fixed_curve(sg, n, [0, m20(n), n])
                grid.append({"mix_guide": mb, "target_min": tg, "band": key, **s,
                             "share20_people_reach_pct": (round(s["saved_share20"] / s["saved_full"] * 100, 1) if s["saved_full"] > 0 else None),
                             "fixed_share20_flex": m20(n), "fixed_flex0_worse_wait": float(fx.worse_kind_wait.iloc[0]),
                             "fixed_share20_worse_wait": float(fx.worse_kind_wait.iloc[1]),
                             "fixed_all_flex_worse_wait": float(fx.worse_kind_wait.iloc[2]),
                             "fixed_share20_reach_pct": float(fx.reach_pct.iloc[1]),
                             "all_flex_min_worse_wait": round(max(sg.waits(0, 0, s["n_all_flexible"])[:2]), 4)})
    grid = pd.DataFrame(grid); grid.to_csv(RES / "grid.csv", index=False)
    gpos = grid[grid.saved_full > 0]
    res = {
        "setting": {"service_mean_min": {"reception": SVC[0], "guide": SVC[1]}, "mix_guide": MIX_B, "target_mean_wait_min": TARGET,
                    "bands": [{"band": k, "rate_per_min": l, "hours": h} for k, _, l, h in BANDS],
                    "customers_per_run": N_CUST, "warmup": WARM, "seed": SEED},
        "base": sums,
        "day_staff_hours": day,
        "day_saved_people_hours": {k: day["separate"] - day[k] for k in ("share20", "all_flexible")},
        "day_saved_vs_separate_pct": {k: round((1 - day[k] / day["separate"]) * 100, 2) for k in ("share20", "all_flexible")},
        "grid_summary": {"n": int(len(grid)),
                         "saved_full_range": [int(grid.saved_full.min()), int(grid.saved_full.max())],
                         "saved_full_zero_count": int((grid.saved_full == 0).sum()),
                         "share20_people_reach_full_count": int((gpos.share20_people_reach_pct >= 100).sum()),
                         "n_saved_full_pos": int(len(gpos)),
                         "share20_people_reach_pct_range": [float(gpos.share20_people_reach_pct.min()), float(gpos.share20_people_reach_pct.max())],
                         "first_reach_min_share_pct_range": [float(grid.first_reach_min_share_pct.min()), float(grid.first_reach_min_share_pct.max())],
                         "first_reach_min_flex_range": [int(grid.first_reach_min_flex.min()), int(grid.first_reach_min_flex.max())],
                         "first_reach_min_flex_le2_count": int((grid.first_reach_min_flex <= 2).sum()),
                         "first_reach_min_flex_ge4": grid[grid.first_reach_min_flex >= 4][["mix_guide", "target_min", "band", "first_reach_min_flex", "n_min", "all_flex_min_worse_wait"]].to_dict("records"),
                         "n_min_below_full_count": int((grid.n_min < grid.n_all_flexible).sum()),
                         "fixed_share20_reach_pct_range": [float(grid.fixed_share20_reach_pct.min()), float(grid.fixed_share20_reach_pct.max())],
                         "by_band": {k: {"saved_full_range": [int(x.saved_full.min()), int(x.saved_full.max())],
                                         "n_separate_range": [int(x.n_separate.min()), int(x.n_separate.max())],
                                         "fixed_share20_reach_pct_range": [float(x.fixed_share20_reach_pct.min()), float(x.fixed_share20_reach_pct.max())]}
                                     for k, x in grid.groupby("band")}},
    }
    with open(RES / "a1529_main.json", "w", encoding="utf-8") as f:
        json.dump(res, f, ensure_ascii=False, indent=1)

    # 図1：時間帯ごとの要る人数（両方こなせる人の数で）
    fig, axs = plt.subplots(1, 3, figsize=(12, 4.2))
    for ax, (key, ja, lam, hrs) in zip(axs, BANDS):
        cv = cvall[cvall.band == key]
        ax.bar(cv.flex, cv.total - cv.flex, color=LIGHT, label="受付だけ・案内だけの人")
        ax.bar(cv.flex, cv.flex, bottom=cv.total - cv.flex, color=BLUE, label="両方こなせる人")
        for r in cv.itertuples():
            ax.text(r.flex, r.total, f"{r.total}", ha="center", va="bottom", fontsize=8)
        ax.set_ylim(0, cv.total.max() * 1.3); ax.set_xticks(cv.flex)
        ax.set_xlabel("両方こなせる人の数"); ax.set_title(f"{ja}（1分に{lam:g}人）", fontsize=11)
    axs[0].set_ylabel("要る人数（人）")
    axs[0].legend(fontsize=8, frameon=False, loc="upper left")
    fig.suptitle("両方こなせる人を1〜2人入れると、要る人数は全員が両方こなせるときと同じになる", fontsize=12, y=1.03)
    save(fig, "a1529_by_flex.png", SRC + "\n要る人数は受付と案内の客の平均の待ちがどちらも2分以内になる最小の合計。棒の上の数字は合計人数")
    # 図2：別々に置くときの人数のままで、両方こなせる人の割合を増やす
    fig, ax = plt.subplots(figsize=(8, 4.3))
    for (key, ja, lam, hrs), col in zip(BANDS, [GREEN, BLUE, ORANGE]):
        f2 = fxall[fxall.band == key]
        ax.plot(f2.flex_share_pct, f2.reach_pct, "o-", color=col, label=f"{ja}（合計{int(f2.total.iloc[0])}人）")
    ax.axvline(20, color=GRAY, ls="--", lw=1); ax.text(21, 5, "2割", color=GRAY, fontsize=9)
    ax.set_ylim(0, 110); ax.set_xlim(-3, 103)
    ax.set_xlabel("両方こなせる人の割合（%）"); ax.set_ylabel("待ちの縮みのうち届いた割合（%）")
    ax.set_title("人数を変えずに両方こなせる人の割合を増やしたときの、長い方の待ちの縮み")
    ax.legend(frameon=False, fontsize=9, loc="lower right")
    save(fig, "a1529_reach.png", SRC + "\n人数は別々に置くときの最小。100%＝全員が両方こなせるときの縮み。受付と案内のうち長い方の平均の待ちで数えた")
    # 図3：1日の人の時間（時間帯ごとの「人数×時間」を積み上げる）
    fig, ax = plt.subplots(figsize=(8.6, 3.9))
    plans = [("別々に置く", "n_separate", None), ("両方こなせる人を\n2割以上入れる", "share20_total", "share20_flex"),
             ("全員が両方こなせる", "n_all_flexible", None)]
    bcols = [LIGHT, BLUE, ORANGE]
    for yi, (lab, key, fkey) in enumerate(plans):
        left = 0
        for (bk, ja, lam, hrs), col in zip(BANDS, bcols):
            n = sums[bk][key]; w = n * hrs
            ax.barh(yi, w, left=left, color=col, edgecolor="white", height=0.6,
                    label=f"{ja}（{hrs}時間）" if yi == 0 else None)
            extra = f"\nうち両方{sums[bk][fkey]}人" if fkey else ""
            ax.text(left + w / 2, yi, f"{n}人×{hrs}時間{extra}", ha="center", va="center", fontsize=8,
                    color="white" if col in (BLUE, ORANGE) else INK)
            left += w
        ax.text(left + 1, yi, f"計{left}", ha="left", va="center", fontsize=10)
    ax.set_yticks(range(len(plans))); ax.set_yticklabels([p_[0] for p_ in plans]); ax.invert_yaxis()
    ax.set_xlim(0, day["separate"] * 1.12); ax.set_xlabel("1日の人の時間の合計（人×時間）")
    ax.set_title(f"どの時間帯も1人ずつ減り、1日で{day['separate'] - day['all_flexible']}人×時間少ない（2割以上でも全員と同じ）")
    ax.legend(frameon=False, fontsize=8.5, loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=3)
    save(fig, "a1529_day_hours.png", SRC + "。棒の中は時間帯ごとの要る人数×時間")
    print(json.dumps(res, ensure_ascii=False, indent=1), round(time.time() - t0, 1))


if __name__ == "__main__":
    main()
