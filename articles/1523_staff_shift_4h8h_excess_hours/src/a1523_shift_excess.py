"""1523 勤務の長さが4時間と8時間に決まっていると、時間帯ごとに要る人数にぴったり合わせられず、余る人の時間は1日にどれだけ出るのか
架空の催しの案内の持ち場（9〜21時）。時間帯ごとの客数と1人の案内の時間を作成者が置き、要る人数を式で出し、
勤務の長さの決まりの中で人の時間の合計がいちばん少ない置き方を、整数の組み合わせの計算で探す。seed 1523
"""
import heapq, json, math, time
import numpy as np
import matplotlib.pyplot as plt
from scipy.optimize import milp, LinearConstraint, Bounds
from common import save, DATA, RES, BLUE, ORANGE, GRAY, INK, LIGHT, GREEN

SEED = 1523
OPEN = 9
L_BASE = 12             # 開いている時間（9〜21時）
MEAN_PER_HOUR = 75      # 1時間あたりの客数の平均（基本）
WIDTH = 1.5             # 山の幅（時間、基本）
MEAN_SVC = 2.5          # 1人の案内の平均（分）
CV = 1.0
TARGET = 1.0            # 要る人数：同じ混み方が続くと置いた式で、平均の待ちが1分以内になる最小の人数
DAYS = 200
N_PROFILES = 600
SRC = "出典：架空の催しの案内の持ち場（作成者が置いた客数・案内の時間・勤務の長さの決まりからの計算と乱数、seed 1523）"

RULES = {
    "8h": {"lens": [8], "starts": None, "label": "8時間だけ"},
    "4h": {"lens": [4], "starts": None, "label": "4時間だけ"},
    "4h8h": {"lens": [4, 8], "starts": None, "label": "4時間と8時間"},
    "4h6h8h": {"lens": [4, 6, 8], "starts": None, "label": "4・6・8時間"},
    "4h8h_fixed": {"lens": [4, 8], "starts": "fixed", "label": "4時間と8時間（始まりは4時間おき）"},
    "4h8h_half8": {"lens": [4, 8], "starts": None, "half8": True, "label": "4時間と8時間（人の時間の半分以上は8時間）"},
}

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



def profile(L, mean_per_hour, width, p1=None, p2=None, a1=1.0, a2=1.1, floor=0.3):
    p1 = L * 0.25 if p1 is None else p1
    p2 = L * 0.75 if p2 is None else p2
    h = np.arange(L) + 0.5
    raw = floor + a1 * np.exp(-(h - p1) ** 2 / (2 * width ** 2)) + a2 * np.exp(-(h - p2) ** 2 / (2 * width ** 2))
    lam = raw / raw.mean() * mean_per_hour
    return [round(float(v), 1) for v in lam]


def required(lam, mean_svc, target):
    req = []
    for l in lam:
        n = max(1, math.ceil(l * mean_svc / 60 - 1e-9))
        while formula_wait(l, mean_svc, n) > target:
            n += 1
        req.append(n)
    return req


def shifts_for(rule, L):
    r = RULES[rule]
    out = []
    for ln in r["lens"]:
        if ln > L:
            continue
        if r["starts"] == "fixed":
            starts = list(range(0, L - ln + 1, 4))
            if (L - ln) not in starts:
                starts.append(L - ln)       # 閉まる時刻に終わる枠も置く
        else:
            starts = range(0, L - ln + 1)
        for s in starts:
            out.append((s, ln))
    return out


def best_cover(req, rule):
    """勤務の長さの決まりの中で、どの時間帯も要る人数以上になる置き方のうち、人の時間（人数×時間）の合計が最も少ないもの"""
    L = len(req)
    sh = shifts_for(rule, L)
    A = np.zeros((L, len(sh)))
    for j, (s, ln) in enumerate(sh):
        A[s:s + ln, j] = 1
    c = np.array([ln for _, ln in sh], dtype=float)
    cons = [LinearConstraint(A, lb=np.array(req, float), ub=np.inf)]
    if RULES[rule].get("half8"):
        row = np.array([ln if ln == 8 else 0 for _, ln in sh], float) - 0.5 * c
        cons.append(LinearConstraint(row.reshape(1, -1), lb=0, ub=np.inf))
    res = milp(c, constraints=cons,
               integrality=np.ones(len(sh)), bounds=Bounds(0, np.inf))
    x = np.round(res.x).astype(int)
    cover = (A @ x).astype(int)
    return int(round(res.fun)), cover.tolist(), [(OPEN + s, ln, int(k)) for (s, ln), k in zip(sh, x) if k > 0]


def main():
    t0 = time.time()
    lam = profile(L_BASE, MEAN_PER_HOUR, WIDTH)
    load = [l * MEAN_SVC / 60 for l in lam]
    req = required(lam, MEAN_SVC, TARGET)
    req_ph = sum(req)
    base = {}
    for rule in RULES:
        tot, cover, plan = best_cover(req, rule)
        base[rule] = {"label": RULES[rule]["label"], "person_hours": tot, "excess_person_hours": tot - req_ph,
                      "excess_share_pct": round((tot - req_ph) / req_ph * 100, 1), "cover": cover,
                      "shifts": [{"start": s, "length_h": ln, "count": k} for s, ln, k in plan],
                      "hours_with_excess": int(sum(1 for c, r in zip(cover, req) if c > r)),
                      "max_excess_in_one_hour": int(max(c - r for c, r in zip(cover, req)))}

    # 乱数の客で、要る人数ぴったりのときと、決まりで置いたときの待ちを比べる
    rng = np.random.default_rng(SEED)
    days = [make_day(rng, lam, MEAN_SVC, CV) for _ in range(DAYS)]
    plans = {"req": req, "8h": base["8h"]["cover"], "4h8h": base["4h8h"]["cover"], "4h8h_half8": base["4h8h_half8"]["cover"]}
    sim = {}
    for p, st in plans.items():
        ws = []; ge5 = 0; n = 0
        hs = np.zeros(L_BASE); hn = np.zeros(L_BASE)
        for arr, svc in days:
            w = simulate(arr, svc, st)
            hour = np.minimum((arr // 60).astype(int), L_BASE - 1)
            hs += np.bincount(hour, weights=w, minlength=L_BASE); hn += np.bincount(hour, minlength=L_BASE)
            ws.append(w.sum()); n += len(w); ge5 += (w >= 5).sum()
        hm = hs / hn
        sim[p] = {"mean_wait_min": round(sum(ws) / n, 2), "ge5_pct": round(ge5 / n * 100, 2),
                  "max_hour_mean_wait_min": round(float(hm.max()), 2), "hour_mean": [round(float(v), 2) for v in hm]}

    rows = []
    for h in range(L_BASE):
        rows.append({"hour": OPEN + h, "customers_per_hour": lam[h], "load": round(load[h], 2), "required": req[h],
                     "formula_wait_at_required_min": round(formula_wait(lam[h], MEAN_SVC, req[h]), 2),
                     "cover_8h": base["8h"]["cover"][h], "cover_4h": base["4h"]["cover"][h],
                     "cover_4h8h": base["4h8h"]["cover"][h], "cover_4h8h_half8": base["4h8h_half8"]["cover"][h], "cover_4h6h8h": base["4h6h8h"]["cover"][h],
                     "cover_4h8h_fixed": base["4h8h_fixed"]["cover"][h],
                     "sim_wait_required_min": sim["req"]["hour_mean"][h], "sim_wait_4h8h_min": sim["4h8h"]["hour_mean"][h],
                     "sim_wait_4h8h_half8_min": sim["4h8h_half8"]["hour_mean"][h], "sim_wait_8h_min": sim["8h"]["hour_mean"][h]})
    with open(RES / "by_hour.csv", "w", encoding="utf-8") as f:
        f.write(",".join(rows[0].keys()) + "\n")
        for r in rows:
            f.write(",".join(str(v) for v in r.values()) + "\n")

    # 1,000通りのでたらめな客数の形
    prng = np.random.default_rng([SEED, 2])
    pro_rows = []
    for i in range(N_PROFILES):
        lm = profile(L_BASE, prng.uniform(30, 150), prng.uniform(0.8, 2.5), p1=prng.uniform(1.5, 5.0),
                     p2=prng.uniform(7.0, 10.5), a1=prng.uniform(0.4, 1.6), a2=prng.uniform(0.4, 1.6),
                     floor=prng.uniform(0.1, 0.6))
        rq = required(lm, MEAN_SVC, TARGET)
        row = {"profile": i + 1, "customers_per_day": round(sum(lm), 1), "required_person_hours": sum(rq),
               "required_max": max(rq), "required_min": min(rq)}
        for rule in ("8h", "4h", "4h8h", "4h8h_half8", "4h6h8h", "4h8h_fixed"):
            tot, _, _ = best_cover(rq, rule)
            row[f"excess_share_{rule}_pct"] = round((tot - sum(rq)) / sum(rq) * 100, 2)
        pro_rows.append(row)
    with open(RES / "profiles.csv", "w", encoding="utf-8") as f:
        f.write(",".join(pro_rows[0].keys()) + "\n")
        for r in pro_rows:
            f.write(",".join(str(v) for v in r.values()) + "\n")

    def pct(rule, q):
        return round(float(np.percentile([r[f"excess_share_{rule}_pct"] for r in pro_rows], q)), 1)
    prof_summary = {}
    for rule in ("8h", "4h", "4h8h", "4h8h_half8", "4h6h8h", "4h8h_fixed"):
        v = np.array([r[f"excess_share_{rule}_pct"] for r in pro_rows])
        prof_summary[rule] = {"median": pct(rule, 50), "p10": pct(rule, 10), "p90": pct(rule, 90),
                              "max": round(float(v.max()), 1), "zero_share_pct": round(float((v == 0).mean() * 100), 1)}
    # 大きさ（1日の要る人の時間）で3つに分けた中央値
    rph = np.array([r["required_person_hours"] for r in pro_rows])
    q1, q2 = np.percentile(rph, [33.33, 66.67])
    size_rows = {}
    for name, m in (("small", rph <= q1), ("middle", (rph > q1) & (rph <= q2)), ("large", rph > q2)):
        size_rows[name] = {"required_person_hours_range": [int(rph[m].min()), int(rph[m].max())],
                           "profiles": int(m.sum())}
        for rule in ("8h", "4h8h", "4h8h_half8"):
            v = np.array([r[f"excess_share_{rule}_pct"] for r, mm in zip(pro_rows, m) if mm])
            size_rows[name][f"excess_share_{rule}_median_pct"] = round(float(np.median(v)), 1)

    # 開いている時間の長さ（10〜14時間）ごとに、でたらめな客数の形を200通りずつ
    by_len = []
    for L in (10, 11, 12, 13, 14):
        lrng = np.random.default_rng([SEED, 3, L])
        vals = {r: [] for r in ("8h", "4h8h", "4h8h_half8")}
        for i in range(200):
            lm = profile(L, lrng.uniform(30, 150), lrng.uniform(0.8, 2.5), p1=lrng.uniform(0.12, 0.42) * L,
                         p2=lrng.uniform(0.58, 0.88) * L, a1=lrng.uniform(0.4, 1.6), a2=lrng.uniform(0.4, 1.6),
                         floor=lrng.uniform(0.1, 0.6))
            rq = required(lm, MEAN_SVC, TARGET)
            for r in vals:
                tot, _, _ = best_cover(rq, r)
                vals[r].append((tot - sum(rq)) / sum(rq) * 100)
        row = {"open_hours": L, "profiles": 200}
        for r, v in vals.items():
            row[f"excess_share_{r}_median_pct"] = round(float(np.median(v)), 1)
            row[f"excess_share_{r}_p10_pct"] = round(float(np.percentile(v, 10)), 1)
            row[f"excess_share_{r}_p90_pct"] = round(float(np.percentile(v, 90)), 1)
        by_len.append(row)
    with open(RES / "by_open_hours.csv", "w", encoding="utf-8") as f:
        f.write(",".join(by_len[0].keys()) + "\n")
        for r in by_len:
            f.write(",".join(str(v) for v in r.values()) + "\n")

    # 確かめ：27通り（大きさ×開いている時間×山の幅）
    grid = []
    for scale in (0.5, 1.0, 2.0):
        for L in (10, 12, 14):
            for width in (0.8, 1.5, 3.0):
                lm = profile(L, MEAN_PER_HOUR * scale, width)
                rq = required(lm, MEAN_SVC, TARGET)
                g = {"scale": scale, "open_hours": L, "peak_width_h": width, "required_person_hours": sum(rq),
                     "required_min": min(rq), "required_max": max(rq)}
                for rule in ("8h", "4h", "4h8h", "4h8h_half8"):
                    tot, _, _ = best_cover(rq, rule)
                    g[f"excess_{rule}_person_hours"] = tot - sum(rq)
                    g[f"excess_share_{rule}_pct"] = round((tot - sum(rq)) / sum(rq) * 100, 1)
                grid.append(g)
    with open(RES / "grid.csv", "w", encoding="utf-8") as f:
        f.write(",".join(grid[0].keys()) + "\n")
        for g in grid:
            f.write(",".join(str(v) for v in g.values()) + "\n")

    with open(DATA / "hourly_required.csv", "w", encoding="utf-8") as f:
        f.write("hour,customers_per_hour,required\n")
        for h in range(L_BASE):
            f.write(f"{OPEN+h},{lam[h]},{req[h]}\n")

    def rng_of(key):
        v = [g[key] for g in grid]
        return [min(v), max(v)]
    main_json = {
        "setting": {"open_hours": f"{OPEN}-{OPEN+L_BASE}", "customers_per_hour": lam, "mean_service_min": MEAN_SVC,
                    "service_cv": CV, "target_formula_mean_wait_min": TARGET, "days": DAYS, "profiles": N_PROFILES,
                    "seed": SEED, "customers_per_day": round(sum(lam), 1)},
        "required": req, "required_person_hours": req_ph, "workload_person_hours": round(sum(load), 2),
        "base": base, "sim": sim,
        "profiles_summary": prof_summary, "profiles_by_size": size_rows,
        "profiles_4h8h_le_4h_share_pct": round(float(np.mean([r["excess_share_4h8h_pct"] <= r["excess_share_4h_pct"] for r in pro_rows]) * 100), 1),
        "profiles_4h8h_lt_4h_share_pct": round(float(np.mean([r["excess_share_4h8h_pct"] < r["excess_share_4h_pct"] for r in pro_rows]) * 100), 1),
        "grid_summary": {"combos": len(grid), "excess_share_8h_pct": rng_of("excess_share_8h_pct"),
                         "excess_share_4h_pct": rng_of("excess_share_4h_pct"),
                         "excess_share_4h8h_pct": rng_of("excess_share_4h8h_pct"),
                         "excess_share_4h8h_half8_pct": rng_of("excess_share_4h8h_half8_pct"),
                         "excess_4h8h_person_hours": rng_of("excess_4h8h_person_hours"),
                         "combos_4h8h_equal_4h": sum(1 for g in grid if g["excess_4h8h_person_hours"] == g["excess_4h_person_hours"]),
                         "combos_half8_gt_4h8h": sum(1 for g in grid if g["excess_4h8h_half8_person_hours"] > g["excess_4h8h_person_hours"]),
                         "combos_8h_gt_4h8h": sum(1 for g in grid if g["excess_8h_person_hours"] > g["excess_4h8h_person_hours"])},
        "by_open_hours": by_len,
    }
    with open(RES / "a1523_main.json", "w", encoding="utf-8") as f:
        json.dump(main_json, f, ensure_ascii=False, indent=1)

    # 図1：要る人数と、決まりの中で置いた人数（基本の1日）
    x = np.arange(L_BASE)
    fig, ax = plt.subplots(figsize=(8.6, 4.4))
    ax.bar(x, req, color=LIGHT, label=f"要る人数（計{req_ph}人時）")
    for rule, col in (("8h", ORANGE), ("4h8h", BLUE)):
        extra = "、4時間だけでも同じ" if base["4h"]["cover"] == base["4h8h"]["cover"] else ""
        ax.step(np.append(x, L_BASE) - 0.5, base[rule]["cover"] + [base[rule]["cover"][-1]], where="post", color=col, lw=1.8,
                label=f"{RULES[rule]['label']}で置いた人数（計{base[rule]['person_hours']}人時{extra if rule == '4h8h' else ''}）")
    ax.set_xticks(x); ax.set_xticklabels([f"{OPEN+h}時" for h in range(L_BASE)], fontsize=9)
    ax.set_ylabel("人数"); ax.set_ylim(0, max(base["8h"]["cover"]) * 1.25)
    ax.set_title("架空の案内の持ち場：要る人数と、勤務の長さの決まりの中で置いた人数")
    ax.legend(fontsize=8.5, frameon=False, loc="upper left")
    save(fig, "a1523_cover.png", SRC)

    # 図2：1,000通りの余りの割合
    fig, ax = plt.subplots(figsize=(7.6, 4.2))
    keys = ["8h", "4h", "4h8h", "4h8h_half8", "4h8h_fixed", "4h6h8h"]
    labs = ["8時間\nだけ", "4時間\nだけ", "4時間と\n8時間", "4・8時間\n（半分以上\nは8時間）", "4・8時間\n（始まり\n4時間おき）", "4・6・8\n時間"]
    med = [prof_summary[k]["median"] for k in keys]
    lo = [prof_summary[k]["median"] - prof_summary[k]["p10"] for k in keys]
    hi = [prof_summary[k]["p90"] - prof_summary[k]["median"] for k in keys]
    ax.bar(range(len(keys)), med, color=[ORANGE, GREEN, BLUE, "#7a5fc0", GRAY, LIGHT], yerr=[lo, hi], capsize=4, ecolor=INK)
    for i, m in enumerate(med):
        ax.text(i - 0.36, m + 0.6, f"{m:.1f}%", ha="left", va="bottom", fontsize=8.5)
    ax.set_xticks(range(len(keys))); ax.set_xticklabels(labs, fontsize=8.5)
    ax.set_ylabel("余る人の時間÷要る人の時間（%）"); ax.set_ylim(0, None)
    ax.set_title(f"でたらめな客数の形{N_PROFILES}通り：余りの割合の中央値（線は10〜90%点）")
    save(fig, "a1523_profiles.png", SRC)

    # 図3：開いている時間の長さごと
    fig, ax = plt.subplots(figsize=(7.4, 4.2))
    Ls = [r["open_hours"] for r in by_len]
    for rule, col, mk in (("8h", ORANGE, "o"), ("4h8h_half8", "#7a5fc0", "s"), ("4h8h", BLUE, "^")):
        ax.plot(Ls, [r[f"excess_share_{rule}_median_pct"] for r in by_len], marker=mk, color=col, label=RULES[rule]["label"])
    ax.set_xticks(Ls); ax.set_xticklabels([f"{L}時間" for L in Ls])
    ax.set_xlabel("1日に開いている時間"); ax.set_ylabel("余りの割合の中央値（%）"); ax.set_ylim(0, None)
    ax.set_title("開いている時間の長さごとの余りの割合（各200通りの中央値）")
    ax.legend(fontsize=8.5, frameon=False)
    save(fig, "a1523_by_open_hours.png", SRC)
    print("done", round(time.time() - t0, 1), "sec")


if __name__ == "__main__":
    main()
