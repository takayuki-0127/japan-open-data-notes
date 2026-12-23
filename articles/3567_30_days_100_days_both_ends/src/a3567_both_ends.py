"""3567 同じ60回の記録を30日に詰めるのと100日に広げるのとで、見込んだ周期のずれは何倍違い、100日の始めと終わりの10日だけに分けると正しい周期を選べる割合は何ポイント下がるのか？（周期探し）

ずれは、選んだ周期のまわりを細かく探し直してから数える。近い式で見込める分（期間に反比例）と、数えないと分からない分を並べる。
"""
import csv, json
import numpy as np
import matplotlib.pyplot as plt
from common import *

REMAKES = tuple(range(356101, 356106))
SRC = "出典：作成者が置いた架空の記録（乱数の種 3561）"


def checked():
    got = rounded(field_check())
    return {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}


def write(path, rows):
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, lineterminator="\n"); w.writerow(rows[0].keys())
        for r in rows:
            w.writerow([f"{v:.6f}" if isinstance(v, float) else v for v in r.values()])


def dump(out, name):
    with open(RES / name, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)


def lab(x, nd=3):
    """図に書く数（四捨五入し、終わりの0を落とす）"""
    s = f"{round_half_up(x, nd):.{nd}f}"
    return s.rstrip("0").rstrip(".") if "." in s else s


def span(v):
    """作り直しのいちばん小さい値といちばん大きい値"""
    return [float(min(v)), float(max(v))]


N = 60                         # 記録の回数


def ends(u, k, days=DAYS):
    """始めの k 日と終わりの k 日だけに、30回ずつ"""
    return np.where(np.arange(N) < N // 2, u * k, days - k + u * k)


def look(d, t, period=PERIOD, amp=AMP, freq=None):
    """周期を選び、選んだ周期のまわりを細かく探し直す。長い周期のまわりでは、くり返しの回数が0より小さい所にもかかるので、向きの符号を落とす"""
    y = values(t, d, period, amp)
    return np.abs(refine(t, y, search(t, y, freq)[0], .024, 480))


def near_formula(sd, period=PERIOD, amp=AMP, noise=NOISE):
    """近い式：ばらつきが小さく、波の数を数え違えないときの、ずれの大きさの真ん中の値（日）。
    1日あたりのくり返しの回数のずれの標準偏差＝√(2÷回数)×ばらつき÷（2π×振れ×時刻の散らばり）。0.6745 は左右対称の山の形で、大きさの真ん中の値にする数"""
    return .6744897501960817 * period ** 2 * np.sqrt(2 / N) * noise / (2 * np.pi * amp * sd)


def main():
    out = {"field_check": checked()}; rows = []; d = draws(); u = d["u"][:, :N]
    pick = [g.integers(0, RUNS, RUNS) for g in [np.random.default_rng([3567, 1])] for _ in range(300)]
    boot = lambda e: np.array([np.median(e[i]) for i in pick]); band = lambda v, b: [float(v), *(float(q) for q in np.quantile(b, [.025, .975]))]
    E, B, F = {}, {}, {}

    def add(key, name, t, near_sd=None, **kw):
        p = kw.get("period", PERIOD); f = look(d, t, **kw); e = np.abs(f - p); F[key], E[key] = f, e; B[key] = boot(e); w = np.abs(1 / f - 1 / p) * 90
        ok = {q: near(f, p, q) for q in (.01, TOL, .05)}
        r = {"error": band(np.median(e), B[key]), "right": pct_band(ok[TOL]), "right_1pct": pct_band(ok[.01]), "right_5pct": pct_band(ok[.05]), "error_when_right": float(np.median(e[ok[TOL]])), "one_wave_off": pct_band(np.abs(w - 1) < .3), "two_waves_off": pct_band(np.abs(w - 2) < .3)}
        if near_sd: r["near_formula_error"] = float(near_formula(near_sd))
        rows.append({"name": name, "error_days": r["error"][0], "error_low": r["error"][1], "error_high": r["error"][2], "near_formula_days": r.get("near_formula_error", ""), "error_when_right": r["error_when_right"], "right_1pct": r["right_1pct"][0], "right_2pct": r["right"][0], "right_5pct": r["right_5pct"][0]})
        return r

    flat = lambda k: k / np.sqrt(12); both = lambda k: np.sqrt((DAYS / 2 - k / 2) ** 2 + k * k / 12)      # 時刻の散らばり（標準偏差）
    m = {"d30": add("d30", "30日", 30 * u, flat(30)), "d100": add("d100", "100日", 100 * u, flat(100)), "ends10": add("ends10", "両端10日ずつ", ends(u, 10), both(10))}
    R = lambda k, tol=TOL: near(F[k], tol=tol)
    m["error_times_30_100"] = band(np.median(E["d30"]) / np.median(E["d100"]), B["d30"] / B["d100"]); m["error_times_ends_100"] = band(np.median(E["ends10"]) / np.median(E["d100"]), B["ends10"] / B["d100"]); m["near_formula_times"] = 100 / 30
    m["drop_ends"] = diff_band(R("d100"), R("ends10")); m["d100_minus_d30"] = diff_band(R("d100"), R("d30")); m["d30_minus_d100_5pct"] = diff_band(R("d30", .05), R("d100", .05)); out["main"] = m
    out["d60"] = add("d60", "60日", 60 * u, flat(60)); out["ends"] = {str(k): add(f"ends{k}", f"両端{k}日ずつ", ends(u, k), both(k)) for k in (3, 5, 20, 30)}; out["ends"]["10"] = m["ends10"]
    out["ends30_error_over_d100"] = band(np.median(E["ends30"]) / np.median(E["d100"]), B["ends30"] / B["d100"]); out["drop_ends30"] = diff_band(R("d100"), R("ends30"))

    alt = {}
    for key, name, kw in (("period_2.3", "周期2.3日", dict(period=2.3)), ("period_7.3", "周期7.3日", dict(period=7.3)), ("amp_0.7", "振れ0.7", dict(amp=.7)), ("amp_1.5", "振れ1.5", dict(amp=1.5)), ("from_1.5_days", "試す周期を1.5日から", dict(freq=trial_freq(329)))):
        v = [add(f"{key}_{k}", f"{l}・{name}", t, **kw) for k, l, t in (("d30", "30日", 30 * u), ("d100", "100日", 100 * u), ("ends10", "両端10日ずつ", ends(u, 10)))]
        p = kw.get("period", PERIOD); q = [near(F[f"{key}_{k}"], p) for k in ("d30", "d100", "ends10")]
        alt[key] = {"name": name, "error": [r["error"][0] for r in v], "times": v[0]["error"][0] / v[1]["error"][0], "right": [r["right"][0] for r in v], "drop_ends": diff_band(q[1], q[2])}
    out["alt"] = alt

    re = []
    for s in REMAKES:
        q = draws(s); w = q["u"][:, :N]; f = [look(q, t) for t in (30 * w, 100 * w, ends(w, 10), ends(w, 30))]; e = [float(np.median(np.abs(x - PERIOD))) for x in f]; r = [100 * float(near(x).mean()) for x in f]
        re.append({"seed": s, "error_30": e[0], "error_100": e[1], "error_ends": e[2], "times": e[0] / e[1], "right_30": r[0], "right_100": r[1], "right_ends": r[2], "drop_ends": r[1] - r[2], "error_ends30": e[3], "right_ends30": r[3], "drop_ends30": r[1] - r[3]})
    out["remake"] = re; out["remake_span"] = {k: span([r[k] for r in re]) for k in re[0] if k != "seed"}
    dump(out, "a3567_main.json"); write(RES / "a3567_conditions.csv", rows)
    write(DATA / "a3567_found_periods.csv", [{"run": i + 1, "days30": float(F["d30"][i]), "days100": float(F["d100"][i]), "both_ends10": float(F["ends10"][i]), "both_ends30": float(F["ends30"][i])} for i in range(RUNS)])

    # 図1：ずれと正しい割合
    fig, axs = plt.subplots(1, 2, figsize=(11, 4.7)); it = [("30日に\n詰める", m["d30"], "white", BLUE), ("100日に\n広げる", m["d100"], BLUE, BLUE), ("両端の\n10日ずつ", m["ends10"], GREEN, GREEN), ("両端の\n30日ずつ", out["ends"]["30"], GREEN, GREEN)]
    for ax, k, nd, top, yl in ((axs[0], "error", 4, .165, "見込んだ周期のずれの真ん中の値（日）"), (axs[1], "right", 3, 108, "正しい周期を選べた割合（%）")):
        for i, (l, r, c, e) in enumerate(it):
            q = r[k]; ax.bar(i, q[0], .58, color=c, edgecolor=e, lw=2); ax.vlines(i, q[1], q[2], color=INK, lw=1.3, zorder=5); ax.text(i, q[2] + top * .015, lab(q[0], nd) + ("%" if k == "right" else ""), ha="center", fontsize=10.5)
            if k == "error": ax.plot([i - .36, i + .36], [r["near_formula_error"]] * 2, color=INK, lw=1.6, ls=":", zorder=6, label="近い式の見込み" if i == 0 else None)
        ax.set_xticks(range(4), [i[0] for i in it]); ax.set(ylim=(0, top), ylabel=yl)
    axs[0].legend(frameon=False, loc="upper left"); axs[0].set_title("ずれ（小さいほど細かい）", fontsize=12); axs[1].set_title("正しい割合（3.7日の2%以内）", fontsize=12)
    fig.suptitle("両端の10日だけだと、近い式ではずれが縮む見込みなのに、数えると大きく増える", fontsize=13); fig.tight_layout(); save(fig, "a3567_error_and_right.png", SRC + "。60回、4,000通り。細い縦の線は95%の幅")

    # 図2：波の数の数え違い
    fig, axs = plt.subplots(2, 1, figsize=(9.6, 5.6), sharex=True); edges = np.arange(-3.55, 3.56, .1)
    for ax, k, c, l in ((axs[0], "d100", BLUE, "100日に広げた60回"), (axs[1], "ends10", GREEN, "始めと終わりの10日だけの60回")):
        x = (1 / F[k] - 1 / PERIOD) * 90; h = 100 * np.histogram(x, edges)[0] / RUNS; ax.bar(edges[:-1] + .05, h, .1, color=c, label=l); ax.set(ylabel="まとまりの割合（%）", ylim=(0, 46)); ax.legend(frameon=False, loc="upper right")
        out_side = 100 * float((np.abs(x) > 3.55).mean()); ax.text(-3.5, 40.5, f"図の外：{lab(out_side)}%", fontsize=10)
    axs[1].set_xticks(range(-3, 4)); axs[1].set_xlabel("選んだ周期で数えた90日の間の波の数 − 本当の数（0が正しい）"); fig.suptitle("両端だけだと、90日の間の波を1つ2つ数え違えた周期を選びやすい", fontsize=13); fig.tight_layout()
    save(fig, "a3567_waves_miscounted.png", SRC + "。60回、4,000通り。0.1ごとに区切った")

    # 図3：正しいとみなす幅
    fig, ax = plt.subplots(figsize=(9, 4.6)); x = np.arange(3)
    for j, (l, r, c, e) in enumerate(((("30日に詰める"), m["d30"], "white", BLUE), ("100日に広げる", m["d100"], BLUE, BLUE), ("両端の10日ずつ", m["ends10"], GREEN, GREEN))):
        for i, k in enumerate(("right_1pct", "right", "right_5pct")): q = r[k]; X = i + (j - 1) * .28; ax.bar(X, q[0], .25, color=c, edgecolor=e, lw=1.8, label=l if i == 0 else None); ax.vlines(X, q[1], q[2], color=INK, lw=1.2, zorder=5); ax.text(X, q[2] + 1.5, lab(q[0]), ha="center", fontsize=8.5)
    ax.set_xticks(x, ["1%以内", "2%以内（主な決め方）", "5%以内"]); ax.set(ylim=(0, 122), xlabel="正しいとみなす、3.7日からの幅", ylabel="正しい周期を選べた割合（%）"); ax.set_yticks(range(0, 101, 20)); ax.legend(frameon=False, ncol=3, loc="upper center")
    ax.set_title("5%以内まで正しいとみなすと、30日に詰めたほうが高くなる"); save(fig, "a3567_by_tolerance.png", SRC + "。60回、4,000通り。細い縦の線は95%の幅")


if __name__ == "__main__":
    main()
