"""A1524 休憩で抜ける分を入れずに時間帯ごとの人数を決めると、昼の前後の時間帯で、要る人数にどれだけ足りなくなるのか"""
import heapq, json, math, time
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.optimize import milp, LinearConstraint, Bounds
from common import DATA, RES, BLUE, ORANGE, GRAY, INK, LIGHT, GREEN, save

SEED = 1524
SRC = "出典：架空の施設の受付（作成者が置いた客の来方・受ける時間・勤務の決まりからの乱数、seed 1524）"

OPEN, HOURS = 9, 12                      # 9時〜21時
LAM = [60, 80, 110, 150, 170, 130, 90, 90, 110, 140, 120, 70]   # 1時間に来る客の数（平均）
SVC_MEAN, SVC_SHAPE = 3.0, 2.0           # 1人の客を受ける時間：平均3分、右に裾を引く形（標準偏差は約2.12分）
TARGET = 2.0                              # 待ちの目標：平均2分以内
DAYS = 300
S8 = list(range(9, 14))                   # 8時間の勤務（うち休憩1時間）の始まり 9〜13時
S4 = list(range(9, 18))                   # 4時間の勤務（休憩なし）の始まり 9〜17時


def svc(rng, n):
    return rng.gamma(SVC_SHAPE, SVC_MEAN / SVC_SHAPE, n)


def wait_const(arr, s, c):
    free = [0.0] * c
    w = np.empty(len(arr))
    for i in range(len(arr)):
        a = arr[i]; f = heapq.heappop(free)
        st = a if a > f else f
        w[i] = st - a
        heapq.heappush(free, st + s[i])
    return w


def need(lam, seed, hours=400):
    """1時間に lam 人がでたらめに来る状態が続くとき、平均の待ちが目標以内になるいちばん少ない人数"""
    rng = np.random.default_rng(seed)
    n = rng.poisson(lam * hours)
    arr = np.sort(rng.uniform(0, hours * 60, n)).tolist(); s = svc(rng, n).tolist()
    cut = n // 20
    c = max(1, math.ceil(lam * SVC_MEAN / 60))
    while True:
        m = float(wait_const(arr, s, c)[cut:].mean())
        if m <= TARGET:
            return c, m
        c += 1


def wait_windows(arr, s, wins):
    """持ち場にいる時間（区切り）が人ごとに決まった受付。客は来た順に、いちばん早く受け始められる人に受けてもらう"""
    K = len(wins); free = [0.0] * K; ptr = [0] * K
    w = np.empty(len(arr))
    for i in range(len(arr)):
        a = arr[i]; best = math.inf; bk = -1
        for k in range(K):
            wk = wins[k]; p = ptr[k]
            t = a if a > free[k] else free[k]
            while p < len(wk) and wk[p][1] <= t:
                p += 1
            ptr[k] = p
            if p == len(wk):
                continue
            st = t if t > wk[p][0] else wk[p][0]
            if st < best:
                best = st; bk = k
        w[i] = best - a
        free[bk] = best + s[i]
    return w


# ---- 勤務の組み方（時間帯ごとの人数だけを決める。誰が入るかは決めない） ----
# 8時間の勤務は「何時間目に休憩するか」で分けて数える。break_hours は休憩に入る勤務の何時間目か（1から数える）

def shift_types(break_hours):
    T = []
    for s in S8:
        for b in break_hours:
            T.append(("8h", s, b))
    for s in S4:
        T.append(("4h", s, None))
    return T


def cover(T, with_break):
    """時間帯ごとに、その勤務1つが持ち場に何人分いるか（with_break=False なら休憩を数えない＝いる人の数）"""
    M = np.zeros((HOURS, len(T)))
    for j, (kind, s, b) in enumerate(T):
        L = 8 if kind == "8h" else 4
        for h in range(s, s + L):
            if h - OPEN >= HOURS:
                continue
            on = 1.0
            if with_break and b is not None and h == s + b - 1:
                on = 0.0
            M[h - OPEN, j] = on
    return M


def plan(r, break_hours, cap4, account_break, mode="tie", hours_fixed=None):
    """足りない時間帯が出ないように、勤務の時間の合計がいちばん少なくなる組み方を探す。
    account_break=False：休憩を入れずに、いる人の数が要る人数以上になるように組み、休憩は決まりどおりに割り振る
      （同じ始まりの8時間の勤務の人を、休憩に入る時間にできるだけ均等に分け、余りは遅い時間へ）
    account_break=True：休憩で抜ける分を入れて、持ち場にいる人数が要る人数以上になるように組む
      （同じ始まりの人の休憩の分け方の差は1人まで）
    cap4：4時間の勤務の数の上限（8時間の勤務の数に対する倍率。None なら上限なし）
    mode="tie"：合計がいちばん少ない組み方のうち、勤務の数が少なく、始まりの早いもの
      （まず合計の最小を求め、次にその合計のまま、勤務の数（人数）が少ないもの、その中で始まりの早いものを選ぶ）
    mode="hours"：合計の最小だけを求める
    mode="min"/"max"：合計がいちばん少ない組み方（hours_fixed）のうち、足りない人の時間がいちばん少ない／多いもの"""
    if mode == "tie":
        hrs = plan(r, break_hours, cap4, account_break, "hours")[4]
        return plan(r, break_hours, cap4, account_break, "order", hrs)
    T = shift_types(break_hours)
    nb = len(break_hours); nT = len(T); H = HOURS
    hours = np.array([8.0 if k == "8h" else 4.0 for k, _, _ in T])
    Mh, Mf = cover(T, False), cover(T, True)
    nv = nT + 2 * H                       # x（勤務の数）、s（時間帯ごとの足りない人数）、z（足りるかどうかの印）
    rows, lo, hi = [], [], []

    def add(row, a, b):
        rows.append(row); lo.append(a); hi.append(b)
    for h in range(H):
        row = np.zeros(nv); row[:nT] = Mf[h] if account_break else Mh[h]
        add(row, r[h], np.inf)
        # s_h ≥ r_h − 持ち場にいる人数
        row = np.zeros(nv); row[:nT] = Mf[h]; row[nT + h] = 1
        add(row, r[h], np.inf)
        if mode == "max":
            # s_h ≤ r_h − 持ち場 + 50(1−z_h)、 s_h ≤ 50 z_h
            row = np.zeros(nv); row[:nT] = Mf[h]; row[nT + h] = 1; row[nT + H + h] = 50
            add(row, -np.inf, r[h] + 50)
            row = np.zeros(nv); row[nT + h] = 1; row[nT + H + h] = -50
            add(row, -np.inf, 0)
    for i8 in range(len(S8)):
        for a_ in range(nb):
            for b_ in range(nb):
                if a_ == b_:
                    continue
                row = np.zeros(nv); row[i8 * nb + b_] = 1; row[i8 * nb + a_] = -1
                if account_break:
                    add(row, -np.inf, 1)
                elif b_ > a_:
                    add(row, 0, 1)        # 遅い休憩の人数 − 早い休憩の人数 は0か1
    if cap4 is not None:
        row = np.zeros(nv); row[:nT] = [-cap4 if k == "8h" else 1.0 for k, _, _ in T]
        add(row, -np.inf, 0)
    if hours_fixed is not None:
        row = np.zeros(nv); row[:nT] = hours
        add(row, hours_fixed, hours_fixed)
    c = np.zeros(nv)
    if mode == "hours":
        c[:nT] = hours
    elif mode == "order":
        c[:nT] = [100 + s for _, s, _ in T]
    elif mode == "min":
        c[nT:nT + H] = 1
    else:
        c[nT:nT + H] = -1
    ub = np.r_[np.full(nT, 50), np.full(H, 50), np.ones(H)]
    res = milp(c, constraints=LinearConstraint(np.array(rows), np.array(lo, float), np.array(hi, float)),
               integrality=np.ones(nv), bounds=Bounds(0, ub))
    x = np.round(res.x[:nT]).astype(int)
    head = (Mh @ x).astype(int); floor = (Mf @ x).astype(int)
    return T, x, head, floor, float(hours @ x)


def windows_of(T, x):
    """勤務の組み方から、1人ずつの持ち場にいる区切りを作る（分。開いてから数える）。閉める時刻にいる人は、並んだ客を受け終わるまでいる"""
    wins = []
    for (kind, s, b), n in zip(T, x):
        L = 8 if kind == "8h" else 4
        a0, a1 = (s - OPEN) * 60, min((s - OPEN + L) * 60, HOURS * 60)
        segs = [(a0, a1)] if b is None else [(a0, a0 + (b - 1) * 60), (a0 + b * 60, a1)]
        segs = [g for g in segs if g[1] > g[0]]
        if segs[-1][1] >= HOURS * 60:
            segs[-1] = (segs[-1][0], math.inf)
        for _ in range(n):
            wins.append(segs)
    return wins


def simulate(wins, seed, days=DAYS, lam_scale=1.0):
    rng = np.random.default_rng(seed)
    rows = []
    for d in range(days):
        arr = []
        for h in range(HOURS):
            k = rng.poisson(LAM[h] * lam_scale)
            arr.append(np.sort(rng.uniform(h * 60, (h + 1) * 60, k)))
        arr = np.concatenate(arr); s = svc(rng, len(arr))
        w = wait_windows(arr.tolist(), s.tolist(), wins)
        rows.append(pd.DataFrame({"day": d, "arrive_min": arr, "service_min": s, "wait_min": w}))
    return pd.concat(rows, ignore_index=True)


def by_hour(df):
    h = (df.arrive_min // 60).astype(int) + OPEN
    g = df.assign(hour=h).groupby("hour").wait_min
    return pd.DataFrame({"wait_mean": g.mean(), "over10_pct": g.apply(lambda v: (v >= 10).mean() * 100)})


def by_hour(df):
    h = (df.arrive_min // 60).astype(int) + OPEN
    g = df.assign(hour=h).groupby("hour").wait_min
    return pd.DataFrame({"wait_mean": g.mean(), "over10_pct": g.apply(lambda v: (v >= 10).mean() * 100)})


def summ(df, hours=None):
    if hours is not None:
        df = df[(df.arrive_min // 60 + OPEN).isin(hours)]
    return {"wait_mean": round(float(df.wait_min.mean()), 3), "over10_pct": round(float((df.wait_min >= 10).mean() * 100), 3),
            "customers": int(len(df))}


def main():
    t0 = time.time()
    r = []; r_wait = []
    for i, l in enumerate(LAM):
        c, m = need(l, SEED + 100 + i); r.append(c); r_wait.append(m)
    r = np.array(r)
    bb = (4, 5)
    # 休憩を入れずに組んだ、勤務の時間の合計がいちばん少ない組み方（合計は1つに決まるが、組み方は1つではない）
    TQ, xQ, hQ, fQ, hrsA = plan(r, bb, 1.0, False)               # Q：勤務の数が少なく始まりの早いもの
    TP, xP, hP, fP, _ = plan(r, bb, 1.0, False, "max", hrsA)      # P：同じ合計で足りない人の時間がいちばん多いもの
    TR, xR, hR, fR, _ = plan(r, bb, 1.0, False, "min", hrsA)      # 同じ合計で足りない人の時間がいちばん少ないもの
    TB, xB, hB, fB, hrsB = plan(r, bb, 1.0, True)                # B：休憩で抜ける分を入れて組んだもの
    sP, sQ, sR = (np.maximum(0, r - f) for f in (fP, fQ, fR))
    TP0 = [(k, s, None) for k, s, b in TP]                         # 対照：P の人が休憩を取らなかったら
    sims = {"P": simulate(windows_of(TP, xP), SEED + 1), "Q": simulate(windows_of(TQ, xQ), SEED + 1),
            "B": simulate(windows_of(TB, xB), SEED + 1), "P_nobreak": simulate(windows_of(TP0, xP), SEED + 1)}
    hourly = pd.DataFrame({"hour": [OPEN + h for h in range(HOURS)], "customers_per_hour": LAM, "need": r,
                           "need_wait_mean_steady": np.round(r_wait, 3),
                           "P_present": hP, "P_on_floor": fP, "P_short": sP,
                           "Q_present": hQ, "Q_on_floor": fQ, "Q_short": sQ,
                           "R_on_floor": fR, "R_short": sR, "B_present": hB, "B_on_floor": fB})
    for nm, df in sims.items():
        hh = by_hour(df)
        hourly[f"{nm}_wait_mean"] = hh.wait_mean.round(2).to_numpy()
        hourly[f"{nm}_over10_pct"] = hh.over10_pct.round(2).to_numpy()
    hourly.to_csv(RES / "hourly.csv", index=False)
    plans = []
    for nm, T, x in (("P", TP, xP), ("Q", TQ, xQ), ("R", TR, xR), ("B", TB, xB)):
        for (k, s, b), n in zip(T, x):
            if n:
                plans.append({"plan": nm, "length": k, "start_hour": s, "break_at_hour_of_shift": b if b else "", "count": int(n)})
    pd.DataFrame(plans).to_csv(RES / "plans.csv", index=False)

    def hrs_of(sh):
        return [int(OPEN + h) for h in range(HOURS) if sh[h] > 0]
    pr = {}
    for nm, sh, hd, fl in (("P", sP, hP, fP), ("Q", sQ, hQ, fQ), ("R", sR, hR, fR)):
        pr[nm] = {"present_hours": int(hd.sum()), "on_floor_hours": int(fl.sum()), "break_staff_hours": int(hd.sum() - fl.sum()),
                  "short_staff_hours": int(sh.sum()), "short_hours": hrs_of(sh), "short_max": int(sh.max())}
    for nm in ("P", "Q"):
        sh = pr[nm]["short_hours"]; nxt = [h + 1 for h in sh if h + 1 < OPEN + HOURS and h + 1 not in sh]
        pr[nm]["all"] = summ(sims[nm]); pr[nm]["short_hours_wait"] = summ(sims[nm], sh)
        pr[nm]["next_hours"] = nxt; pr[nm]["next_hours_wait"] = summ(sims[nm], nxt)
        hh = hourly.set_index("hour")
        wh = int(hh[f"{nm}_wait_mean"].idxmax())
        pr[nm]["worst_hour"] = {"hour": wh, "wait_mean": float(hh.loc[wh, f"{nm}_wait_mean"]), "over10_pct": float(hh.loc[wh, f"{nm}_over10_pct"])}
        pr[nm]["B_same_hours_wait"] = summ(sims["B"], sh)
    base = {"need": r.tolist(), "need_staff_hours": int(r.sum()), "A_paid_hours": hrsA, "B_paid_hours": hrsB,
            "B_minus_A_hours": hrsB - hrsA, "B_over_A": round(hrsB / hrsA, 4), "B_on_floor_hours": int(fB.sum()),
            "plans": pr, "B_all": summ(sims["B"]), "P_nobreak_all": summ(sims["P_nobreak"])}

    # 確かめ：休憩の置き方×4時間の勤務の上限×客の数（人数の数え合わせだけ。待ちは数えない）
    rob = []
    BREAKS = {"4・5時間目に半分ずつ": (4, 5), "全員5時間目": (5,), "3〜5時間目に3分の1ずつ": (3, 4, 5)}
    CAPS = {"4時間の勤務なし": 0.0, "4時間は8時間の数まで": 1.0, "上限なし": None}
    for sc in (0.5, 1.0, 2.0):
        rr = np.array([need(l * sc, SEED + 200 + i)[0] for i, l in enumerate(LAM)]) if sc != 1.0 else r
        for bn, bh in BREAKS.items():
            for cn, cp in CAPS.items():
                _, _, h1, f1, p1 = plan(rr, bh, cp, False)
                p2 = plan(rr, bh, cp, True)[4]
                fmin = plan(rr, bh, cp, False, "min", p1)[3]
                _, _, hmax, fmax, _ = plan(rr, bh, cp, False, "max", p1)
                smax = np.maximum(0, rr - fmax)
                rob.append({"customer_scale": sc, "break_rule": bn, "shift4_cap": cn, "need_staff_hours": int(rr.sum()),
                            "A_paid_hours": p1, "A_max_break_staff_hours": int(hmax.sum() - fmax.sum()),
                            "A_short_min": int(np.maximum(0, rr - fmin).sum()), "A_short_max": int(smax.sum()),
                            "A_short_max_hours": " ".join(str(OPEN + h) for h in range(HOURS) if smax[h] > 0),
                            "B_paid_hours": p2, "B_minus_A_hours": p2 - p1})
    rob = pd.DataFrame(rob); rob.to_csv(RES / "robust.csv", index=False)
    allh = [int(h) for s in rob.A_short_max_hours for h in s.split()]
    rob_sum = {"rows": int(len(rob)), "short_min_min": int(rob.A_short_min.min()), "short_min_max": int(rob.A_short_min.max()),
               "short_max_min": int(rob.A_short_max.min()), "short_max_max": int(rob.A_short_max.max()),
               "rows_short_min_zero": int((rob.A_short_min == 0).sum()),
               "short_max_over_break_min": round(float((rob.A_short_max / rob.A_max_break_staff_hours).min()), 4),
               "short_max_over_break_max": round(float((rob.A_short_max / rob.A_max_break_staff_hours).max()), 4),
               "short_max_hour_first": min(allh), "short_max_hour_last": max(allh),
               "rows_B_equals_A_hours": int((rob.B_minus_A_hours == 0).sum()),
               "B_minus_A_hours_min": float(rob.B_minus_A_hours.min()), "B_minus_A_hours_max": float(rob.B_minus_A_hours.max())}

    main_res = {"settings": {"open_hours": [OPEN, OPEN + HOURS], "customers_per_hour": LAM, "service_mean_min": SVC_MEAN,
                             "service_sd_min": round(SVC_MEAN / math.sqrt(SVC_SHAPE), 3), "target_wait_mean_min": TARGET,
                             "days": DAYS, "shift8_starts": S8, "shift4_starts": S4, "base_break_rule": "4・5時間目に半分ずつ",
                             "base_shift4_cap": "4時間の勤務の数は8時間の勤務の数まで"},
                "base": base, "robust_summary": rob_sum}
    with open(RES / "a1524_main.json", "w", encoding="utf-8") as fo:
        json.dump(main_res, fo, ensure_ascii=False, indent=1)
    sims["P"][sims["P"].day == 0].drop(columns="day").round(3).to_csv(DATA / "customers_day1_P.csv", index=False)

    # 図1：時間帯ごとの要る人数と持ち場にいる人数（P と Q）
    x = np.arange(HOURS); lab = [f"{OPEN + h}時" for h in range(HOURS)]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.4), sharey=True)
    for ax, nm, hd, fl, sh in ((axes[0], "P", hP, fP, sP), (axes[1], "Q", hQ, fQ, sQ)):
        ax.bar(x - 0.2, hd, 0.4, color=LIGHT, label="いる人の数")
        ax.bar(x + 0.2, fl, 0.4, color=BLUE, label="持ち場にいる人数（休憩を引いた）")
        ax.step(np.r_[x - 0.5, x[-1] + 0.5], np.r_[r, r[-1]], where="post", color=ORANGE, lw=2, label="要る人数")
        for h in range(HOURS):
            if sh[h]:
                ax.text(x[h] + 0.2, fl[h] + 0.2, f"−{sh[h]}", ha="center", color=ORANGE, fontsize=9, fontweight="bold")
        ax.set_xticks(x); ax.set_xticklabels([l.replace("時", "") for l in lab], fontsize=9); ax.set_xlabel("時")
        ax.set_ylim(0, max(hd) + 2.5)
        ax.set_title(f"組み方{nm}：{'・'.join(str(h) for h in pr[nm]['short_hours'])}時に足りない（{pr[nm]['short_staff_hours']}人の時間）", fontsize=10.5)
    axes[0].set_ylabel("人"); axes[0].legend(frameon=False, fontsize=8.5, loc="upper left")
    fig.suptitle(f"休憩を入れずに組んだ、勤務の時間の合計が同じ{int(hrsA)}時間の2つの組み方", fontsize=12)
    save(fig, "a1524_staff_by_hour.png", SRC)

    # 図2：時間帯ごとの平均の待ち
    fig, ax = plt.subplots(figsize=(8.6, 4.2))
    ax.plot(x, hourly.P_wait_mean, "-o", color=ORANGE, label="組み方P（昼に足りない）")
    ax.plot(x, hourly.Q_wait_mean, "-s", color=GREEN, label="組み方Q（夕方に足りない）")
    ax.plot(x, hourly.B_wait_mean, "-o", color=BLUE, label=f"組み方B（休憩で抜ける分を入れた、{int(hrsB)}時間）")
    ax.plot(x, hourly.P_nobreak_wait_mean, "--", color=GRAY, label="対照：組み方Pで休憩を取らなかったら")
    ax.axhline(TARGET, color=GRAY, lw=0.8, ls=":"); ax.text(HOURS - 0.6, TARGET + 0.15, "目標2分", color=GRAY, fontsize=8.5, ha="right")
    ax.set_xticks(x); ax.set_xticklabels(lab, fontsize=9); ax.set_ylim(0, None)
    ax.set_ylabel("来た時間帯ごとの平均の待ち（分）"); ax.legend(frameon=False, fontsize=8.5)
    w = pr["P"]["worst_hour"]
    ax.set_title(f"組み方Pでは{w['hour']}時の平均の待ちが{w['wait_mean']}分（{DAYS}日の平均）", fontsize=10.5)
    save(fig, "a1524_wait_by_hour.png", SRC)

    # 図3：確かめ27通りの、同じ合計の組み方の中の足りない人の時間の幅
    fig, ax = plt.subplots(figsize=(8.8, 5.2))
    rob["lbl"] = rob.break_rule + "／" + rob.shift4_cap
    labs = list(dict.fromkeys(rob.lbl)); yy = np.arange(len(labs))
    cols = {0.5: LIGHT, 1.0: BLUE, 2.0: INK}
    for k, sc in enumerate((0.5, 1.0, 2.0)):
        d = rob[rob.customer_scale == sc].set_index("lbl").loc[labs]
        y = yy + (k - 1) * 0.27
        ax.hlines(y, d.A_short_min, d.A_short_max, color=cols[sc], lw=5, label=f"客の数 {sc}倍")
        ax.plot(d.A_short_min, y, "|", color=cols[sc], ms=9); ax.plot(d.A_short_max, y, "|", color=cols[sc], ms=9)
    ax.set_yticks(yy); ax.set_yticklabels(labs, fontsize=8); ax.invert_yaxis(); ax.set_xlim(0, rob.A_short_max.max() + 1)
    ax.set_xlabel("要る人数に足りない人の時間（1日の合計。同じ合計の組み方の中の少ない側〜多い側）")
    ax.legend(frameon=False, fontsize=8.5, loc="lower right")
    ax.set_title(f"27通りで、足りない人の時間は少ない側{rob_sum['short_min_min']}〜{rob_sum['short_min_max']}、多い側{rob_sum['short_max_min']}〜{rob_sum['short_max_max']}", fontsize=10.5)
    save(fig, "a1524_robust.png", SRC)
    print("done", round(time.time() - t0, 1))


if __name__ == "__main__":
    main()
