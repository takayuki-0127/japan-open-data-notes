"""3988：「あと100・あと50で咲く」から見込んだ咲く日が、本当の日と何日外れるか"""
import csv, json
from contextlib import contextmanager
import common
from common import *

NO = 3988
LEFTS = (150, 100, 50, 20)
SRC = f"作成者が置いた架空の気温（記事{NO}、場の乱数の種{FIELD_SEED}・場面の乱数の種{NO}）"
def mean_ci(x):
    x = np.asarray(x, dtype=float).ravel()
    return {"mean": float(x.mean()), "ci": 1.96 * float(x.std(ddof=1)) / sqrt(x.size)}


def pct_ci(b):
    b = np.asarray(b, dtype=float).ravel()
    return {"mean": 100 * float(b.mean()), "ci": 196 * float(b.std(ddof=1)) / sqrt(b.size)}


def tidy(v):
    """書き出す前に、小数を四捨五入で4桁にそろえる"""
    if isinstance(v, dict): return {k: tidy(x) for k, x in v.items()}
    if isinstance(v, (list, tuple, np.ndarray)): return [tidy(x) for x in v]
    if isinstance(v, (bool, np.bool_)): return bool(v)
    if isinstance(v, (float, np.floating)): return round_half_up(v, 4)
    if isinstance(v, np.integer): return int(v)
    return v


def write_csv(path, rows):
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n"); w.writeheader(); w.writerows(tidy(rows))


def finish(out):
    out = tidy(out)
    with open(RES / f"a{NO}_main.json", "w", encoding="utf-8") as f: json.dump(out, f, ensure_ascii=False, indent=1)
    print("共通の場の確かめ", out["field_check"]["all_equal"])


def field():
    got = rounded(field_check())
    return {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}


@contextmanager
def wave(mean=T_MEAN, swing=T_SWING, cold=T_COLD):
    """季節の波（1年の平均・夏冬の振れ・いちばん寒い日）だけを入れかえる"""
    keep = common.T_MEAN, common.T_SWING, common.T_COLD
    common.T_MEAN, common.T_SWING, common.T_COLD = mean, swing, cold
    try: yield
    finally: common.T_MEAN, common.T_SWING, common.T_COLD = keep


def usual_sum(base=T_BASE, **k):
    """平年の進み：長い年（2万年）の、線を超えた分の日ごとの平均を足したもの"""
    return np.maximum(weather(np.random.default_rng([NO, 9]), 20000, **k) - base, 0).mean(0).cumsum()


def forecast(T, c, ref, left, need=T_NEED, base=T_BASE, last=None):
    """合計が need−left に初めて届いた日の終わりに、残りを見込む。返り値：見込んだ日、本当の日、見込んだ日（0は当日の終わり）
    last があれば、平年の進みの代わりに、直前 last 日の進みがそのまま続くと見る"""
    i = np.arange(len(T)); real = bloom_day(c, need); s = (c >= need - left).argmax(1); rest = need - c[i, s]
    if last:
        speed = np.array([np.maximum(T[y, d - last + 1:d + 1] - base, 0).mean() for y, d in enumerate(s)])
        guess = s + np.ceil(rest / np.maximum(speed, .1))
    else: guess = np.searchsorted(ref, ref[s] + rest)
    return guess, real, s


def in_parts(c, ref, left, parts, need=T_NEED):
    """1日の中は同じ速さで足すと見て、咲く時刻も見込みの時刻も1日の parts 分の1の刻みで出した外れ（日）。parts=0 は刻まない。
    どちらも「その日の終わり」を、その日の番号と同じ数で表す"""
    i = np.arange(len(c)); d = bloom_day(c, need); before = np.where(d > 0, c[i, d - 1], 0); real = d - 1 + (need - before) / (c[i, d] - before)
    s = (c >= need - left).argmax(1); guess = np.interp(ref[s] + need - c[i, s], ref, np.arange(DAYS))
    if parts: real, guess = (np.ceil(v * parts - 1e-9) / parts for v in (real, guess))
    return guess - real


def step_by_step(T, daily, left, parts=10):
    """別の作り：1日を parts 個に分け、1つずつ足して、本当の時刻と見込みの時刻を出す"""
    e = []
    for row in T:
        total, real, guess = 0., None, None; inc = np.maximum(row - T_BASE, 0)
        for d in range(DAYS):
            for h in range(parts):
                total += inc[d] / parts
                if real is None and total >= T_NEED - 1e-9: real = d * parts + h + 1
            if guess is None and total >= T_NEED - left:
                rest, u = T_NEED - total, (d + 1) * parts
                while rest > 1e-9: rest -= daily[u // parts] / parts; u += 1
                guess = u
            if real is not None and guess is not None: break
        e.append(abs(guess - real) / parts)
    return float(np.mean(e))


def main():
    out = {"field_check": field()}
    # ---- 主な値：2万年 ----
    T = weather(np.random.default_rng(NO), 20000); c = warm_sum(T); ref = usual_sum(); rows = []; hist = {}
    for L in LEFTS:
        g, real, s = forecast(T, c, ref, L); e = g - real; ahead = real - s; hist[L] = e
        rows.append({"left": L, "days_ahead": ahead.mean(), "miss": mean_ci(abs(e)), "bias": mean_ci(e), "over3_pct": 100 * (abs(e) > 3).mean(), "exact_pct": 100 * (e == 0).mean(),
                     "late_pct": 100 * (e > 0).mean(), "early_pct": 100 * (e < 0).mean(), "miss_over_ahead_pct": 100 * abs(e).mean() / ahead.mean(), "p95_miss": int(np.quantile(abs(e), .95, method="inverted_cdf"))})
    out["main"] = rows
    out["average_date"] = {"date": real.mean(), "miss": mean_ci(abs(real - real.mean())), "over3_pct": 100 * (abs(real - real.mean()) > 3).mean()}
    out["last_days_pace"] = []
    for L in (100, 50):
        e = {k: np.subtract(*forecast(T, c, ref, L, last=k)[:2]) for k in (7, 14)}
        out["last_days_pace"].append({"left": L, **{f"last{k}": mean_ci(abs(v)) for k, v in e.items()}, **{f"last{k}_bias": mean_ci(v) for k, v in e.items()}})
    r5 = []
    for i in range(1, 6):
        r, v = np.random.default_rng([NO * 100 + i, 1]), []
        for L in (100, 50): U = weather(r, 5000); v.append(abs(np.subtract(*forecast(U, warm_sum(U), ref, L)[:2])).mean())
        r5.append(v)
    out["remake"] = {"left": [100, 50], "low": np.min(r5, 0), "high": np.max(r5, 0)}
    # ---- 1日の中を分ける ----
    T = weather(np.random.default_rng([398801, 9]), 40000); c = warm_sum(T); parts = []
    for m, nm in ((1, "1日"), (2, "半日"), (4, "4分の1日"), (8, "8分の1日"), (0, "刻まない")):
        parts.append({"step": nm, **{f"left{L}": abs(in_parts(c, ref, L, m)).mean() for L in LEFTS}})
    out["by_step"] = {"years": 40000, "rows": parts, "same_as_day_unit": all(bool((in_parts(c, ref, L, 1) == np.subtract(*forecast(T, c, ref, L)[:2])).all()) for L in LEFTS)}
    daily = np.diff(ref, prepend=0); K = 3000
    out["step_by_step_check"] = [{"left": L, "years": K, "ten_parts": step_by_step(T[:K], daily, L), "same_years_formula_ten_parts": abs(in_parts(c[:K], ref, L, 10)).mean(), "same_years_day_unit": abs(in_parts(c[:K], ref, L, 1)).mean()} for L in (100, 50)]
    del T, c
    # ---- 置き方を変えた値 ----
    var = []
    def add(name, seed, years, w=None, base=T_BASE, need=T_NEED, **k):
        with wave(**(w or {})):
            U = weather(np.random.default_rng([NO, seed]), years, **k); q = warm_sum(U, base); rf = usual_sum(base, **k); v = {}
            for L in (100, 50):
                g, real, s = forecast(U, q, rf, L, need, base); v[f"miss{L}"] = abs(g - real).mean(); v[f"ahead{L}"] = (real - s).mean()
        var.append({"setting": name, "years": years, **v})
    for nm, k in (("日々のゆれ2度", dict(day_sd=2.)), ("日々のゆれ5度", dict(day_sd=5.)), ("年のずれ0度", dict(year_sd=0.)), ("年のずれ2度", dict(year_sd=2.)), ("前の日のゆれが残らない", dict(keep=0.)), ("前の日のゆれが9割残る", dict(keep=.9)),
                  ("足し始める線0度・合計600", dict(base=0., need=600.))): add(nm, 2, 5000, **k)
    for nm, w in (("季節の波：振れ8度", dict(swing=8.)), ("季節の波：平均17度・振れ14度", dict(mean=17., swing=14.)), ("季節の波：平均5度・振れ9度・いちばん暑い日が6月1日ごろ", dict(mean=5., swing=9., cold=-31))): add(nm, 5, 4000, w=w)
    out["settings"] = var
    finish(out)
    write_csv(RES / "main.csv", [{**{k: v for k, v in r.items() if k not in ("miss", "bias")}, "miss": r["miss"]["mean"], "miss_ci": r["miss"]["ci"], "bias": r["bias"]["mean"]} for r in rows])
    write_csv(RES / "settings.csv", var); write_csv(RES / "by_step.csv", parts)
    lim = np.arange(-15, 16); share = {L: [100 * float((np.clip(hist[L], -15, 15) == d).mean()) for d in lim] for L in LEFTS}
    write_csv(DATA / "miss_share.csv", [{"guess_minus_real": d, **{f"left{L}": share[L][i] for L in LEFTS}} for i, d in enumerate(lim)])

    # ---- 図1：外れの散らばり ----
    fig, ax = plt.subplots(figsize=(8.8, 4.4))
    ax.plot(lim, share[100], color=BLUE, marker="o", ms=4, lw=2.2, label="あと100で見込む"); ax.plot(lim, share[50], color=BLUE, marker="s", ms=4, lw=2.2, ls="--", label="あと50で見込む")
    ax.axvline(0, color=INK, lw=.8); ax.set_xlim(-12, 12); ax.set_ylim(0, 32); ax.set_xlabel("見込んだ日 − 本当に咲いた日（日。右ほど遅く見込んだ）"); ax.set_ylabel("年の割合（%）"); ax.legend(frameon=False)
    ax.set_title("あと50の方が、本当の日の近くに集まる"); save(fig, "a3988_miss_spread.png", SRC + "。2万年")

    # ---- 図2：残りごとの外れと、比べる相手 ----
    fig, ax = plt.subplots(figsize=(8.8, 4.4)); lab = ["咲く日の平均\n（足さない）"] + [f"あと{L}\n（{round_half_up(r['days_ahead'], 1)}日前）" for L, r in zip(LEFTS, rows)]
    v = [out["average_date"]["miss"]["mean"]] + [r["miss"]["mean"] for r in rows]; ax.bar(range(5), v, color=[GREEN, LIGHT, BLUE, BLUE, LIGHT], width=.6, hatch=None)
    ax.patches[3].set(facecolor="white", edgecolor=BLUE, linestyle="--", linewidth=2)
    for a, b in enumerate(v): ax.text(a, b + .12, f"{round_half_up(b, 2):.2f}日", ha="center", fontsize=10)
    ax.set_xticks(range(5)); ax.set_xticklabels(lab, fontsize=9.5); ax.set_ylabel("本当の日との外れの平均（日）"); ax.set_ylim(0, 8.5); ax.set_title("残りが少ないほど外れは小さい（この気温の場）")
    save(fig, "a3988_by_left.png", SRC + "。2万年。（　）は見込んだ日から咲く日までの平均")

    # ---- 図3：置き方を変えた値 ----
    pick = [{"setting": "もとの場", "miss100": rows[1]["miss"]["mean"], "miss50": rows[2]["miss"]["mean"]}] + var + [{"setting": f"直前{k}日の進みで見込む", **{f"miss{q['left']}": q[f"last{k}"]["mean"] for q in out["last_days_pace"]}} for k in (7, 14)]
    fig, ax = plt.subplots(figsize=(9.5, 5.6)); ys = np.arange(len(pick))[::-1]
    for y, q in zip(ys, pick): ax.plot([q["miss50"], q["miss100"]], [y, y], color=GRAY, lw=1.5, zorder=1)
    ax.scatter([q["miss100"] for q in pick], ys, color=BLUE, s=50, label="あと100", zorder=2); ax.scatter([q["miss50"] for q in pick], ys, facecolor="white", edgecolor=BLUE, linewidth=1.8, s=50, label="あと50", zorder=2)
    ax.set_yticks(ys); ax.set_yticklabels([q["setting"] for q in pick], fontsize=9.5); ax.set_xlim(0, 6.5); ax.set_xlabel("本当の日との外れの平均（日）"); ax.legend(frameon=False, loc="upper right")
    ax.set_title("日々のゆれと見込み方で、外れは大きく変わる"); save(fig, "a3988_settings.png", SRC + "。もとと直前の進みは2万年、ほかは4,000〜5,000年")


if __name__ == "__main__":
    main()
