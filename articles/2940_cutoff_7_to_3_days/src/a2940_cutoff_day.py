"""2940 締めの日を7日前から3日前に遅らせたとき、締めまでに下限に届く回の増えを数える（開く人数の下限）"""
import json, time
from common import *

NO = 2940
SRC = f"出典：作成者が置いた架空のデータ（記事{NO}、乱数の種 2937・2940）"


def R(x, nd=4):
    return round_half_up(x, nd) + 0.0      # −0.0 を 0.0 にそろえる


def band(t, k=1):
    """（平均, 下, 上）を k 倍して四捨五入で並べる（割合は k=100 で％）"""
    return [R(k * z) for z in t]


def sway(v, k=1):
    """1期の振れ（10%点と90%点）"""
    return [R(k * z) for z in q_inv(v, [.1, .9])]


def write_csv(path, rows):
    with open(path, "w", encoding="utf-8") as f:
        ks = list(rows[0]); f.write(",".join(ks) + "\n")
        for r in rows:
            f.write(",".join(str(r[k]) for k in ks) + "\n")


def field():
    """共通の場の確かめの値との照らし合わせ"""
    got = rounded(field_check())
    assert got == FIELD_EXPECTED
    return {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}


def dump(out):
    with open(RES / f"a{NO}_main.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    print(json.dumps({k: v for k, v in out.items() if k != "field_check"}, ensure_ascii=False))


STYLES = (("急に増える", 5, ORANGE), ("主な場", TAU, BLUE), ("ゆるく増える", 20, GREEN), ("毎日同じ", None, GRAY))


def reach(n, m=MINIMUM, day=EARLY_DAY, tau=TAU, early=0.0, seed=FIELD_SEED):
    """day 日前の締めで下限に届いた回［期×回］。early は、締めより後に来るはずだった人のうち、締めに合わせて早める割合"""
    e = early_count(n, day, tau, seed=seed)
    if early:
        e = e + np.random.default_rng([NO, 4]).binomial(n - e, early)
    return e >= m


def formula(m=MINIMUM, mean=MEAN, day=CLOSE_DAY, tau=TAU, early=0.0):
    """（式）day 日前の締めで下限に届く割合（％）"""
    s = share_until(day, tau); return 100 * (1 - exact_stop(m, mean * (s + early * (1 - s))))


def row(head, n, m=MINIMUM, mean=MEAN, day=EARLY_DAY, tau=TAU, early=0.0, seed=FIELD_SEED):
    a, b = reach(n, m, day, tau, early, seed).mean(1), (n >= m).mean(1); r = dict(head)
    r["share_arrived_%"] = R(100 * share_until(day, tau))
    for k, v in (("early_%", a), ("day3_%", b), ("diff_points", b - a)):
        r.update(zip((k, k + "_low", k + "_high"), band(mean_band(v), 100)))
    e, g = formula(m, mean, day, tau, early), formula(m, mean); r.update({"early_formula_%": R(e), "day3_formula_%": R(g), "diff_formula_points": R(g - e)})
    return r


def main():
    t0 = time.time(); out = {"field_check": field()}
    n = make_field()["apply"]; x = reach(n); y = n >= MINIMUM; e = early_count(n); d = 200 * (y.mean(1) - x.mean(1)); late = ~x & y
    out["main"] = {**row({}, n), "sessions_day7": band(mean_band(x.sum(1))), "sessions_day3": band(mean_band(y.sum(1))), "sessions_diff": band(mean_band(d)), "sessions_diff_sway": sway(d), "sessions_lost": int((x & ~y).sum()),
                   "late_people_mean": band(mean_band((n - e).mean(1))), "short_at_day7_reached_by_day3_%": band(boot_band(lambda a, b: a / b, late.sum(1), (~x).sum(1)), 100), "days_share_%": R(100 * share_until(EARLY_DAY, None)), "people_share_%": R(100 * share_until(EARLY_DAY))}
    out["short_by_at_day7"] = [{"short_by": k, "sessions_per_200": band(mean_band((e == 8 - k).sum(1))), "reached_by_day3_%": band(boot_band(lambda a, b: a / b, ((e == 8 - k) & y).sum(1), (e == 8 - k).sum(1)), 100)} for k in range(1, 6)]
    mins = [row({"minimum": m}, n, m) for m in range(5, 13)]; write_csv(RES / "by_minimum.csv", mins); out["by_minimum"] = mins
    means = [row({"mean": M}, n if M == 10 else make_field(M)["apply"], mean=M) for M in (8, 10, 12, 16, 20)]; write_csv(RES / "by_mean.csv", means); out["by_mean"] = means
    days = [row({"arrival": k, "cutoff_day": q}, n, day=q, tau=t) for k, t, _ in STYLES for q in (10, 7, 6, 5, 4)]; write_csv(RES / "by_day_and_arrival.csv", days); out["by_day_and_arrival"] = days
    ear = [row({"move_earlier_%": R(100 * q)}, n, early=q) for q in (0, .25, .5, .75, 1)]; write_csv(RES / "by_move_earlier.csv", ear); out["by_move_earlier"] = ear
    out["remade_fields"] = {}
    for s in (293701, 293702, 293703):
        z = row({}, make_field(seed=s)["apply"], seed=s); out["remade_fields"][str(s)] = {"diff_points": [z["diff_points"], z["diff_points_low"], z["diff_points_high"]]}
    q, w = day_weights(); write_csv(DATA / "arrival_by_day.csv", [{"days_before": int(a), "people_that_day_%": R(100 * b), "people_until_%": R(100 * share_until(a)), "days_until_%": R(100 * share_until(a, None))} for a, b in zip(q, w)])
    dump(out)

    # 図1：過ぎた日数と、来た人の割合
    fig, ax = plt.subplots(figsize=(8.8, 4.4)); a = 100 * np.array([share_until(k) for k in q]); b = 100 * np.array([share_until(k, None) for k in q])
    ax.plot(q, b, color=GRAY, lw=2, label="過ぎた受付の日数の割合"); ax.plot(q, a, color=BLUE, lw=2, label="来た人の割合（主な場）"); ax.axvline(7, color=INK, lw=.8, ls="--", label="7日前の終わり")
    for v, col in ((b[23], GRAY), (a[23], BLUE)):
        ax.scatter([7], [v], color=col, s=42, zorder=3); ax.annotate(f"{R(v, 1)}%", (7, v), xytext=(-9, 5), textcoords="offset points", ha="right", fontsize=11)
    ax.set_xlim(30.5, 2.5); ax.set_xticks((30, 25, 20, 15, 10, 7, 5, 3)); ax.set_ylim(0, 105); ax.set_xlabel("開く日の何日前の終わりか"); ax.set_ylabel("割合（％）"); ax.legend(frameon=False, loc="upper left")
    ax.set_title("7日前には日数の86%が過ぎているが、来た人は65%（置いた来方の式）"); save(fig, "a2940_days_and_people.png", f"出典：作成者が置いた架空のデータ（記事{NO}）。置いた来方から式で出した値")

    # 図2：下限ごとの届く割合
    fig, ax = plt.subplots(figsize=(8.8, 4.4)); k = np.array([r["minimum"] for r in mins])
    for dx, key, col, lab in ((-.2, "early_%", ORANGE, "締めが7日前"), (.2, "day3_%", BLUE, "締めが3日前（主な場）")):
        v = [r[key] for r in mins]; ax.bar(k + dx, v, width=.38, color=col, label=lab)
        for c, z in zip(k + dx, v):
            ax.text(c, z + 1.2, f"{R(z, 1)}", ha="center", fontsize=9)
    ax.set_xticks(k); ax.set_ylim(0, 108); ax.set_xlabel("下限（人）"); ax.set_ylabel("締めまでに下限に届いた回の割合（％）"); ax.legend(frameon=False, loc="upper right"); ax.set_title("下限8人では、締めが3日前なら69.2%、7日前なら33.9%が届く"); save(fig, "a2940_by_minimum.png", SRC + "。見込みの平均10人。2,000期の平均")

    # 図3：締めの日と来方
    fig, ax = plt.subplots(figsize=(8.8, 4.6)); g = np.arange(10, 2, -1)
    for lab, t, col in STYLES:
        ax.plot(g, [formula(day=z, tau=t) for z in g], color=col, lw=1.8); v = [r for r in days if r["arrival"] == lab]; ax.scatter([r["cutoff_day"] for r in v] + [3], [r["early_%"] for r in v] + [v[0]["day3_%"]], color=col, s=36, zorder=3, label=lab)
    ax.set_xlim(10.4, 2.6); ax.set_xticks(g); ax.set_ylim(0, 80); ax.set_xlabel("締めの日（開く日の何日前か）"); ax.set_ylabel("締めまでに下限8人に届いた回の割合（％）"); ax.legend(frameon=False, loc="lower right", title="申し込みの来方")
    ax.set_title("締めを遅らせて増える分は、申し込みの来方で大きく変わる"); save(fig, "a2940_by_day_and_arrival.png", SRC + "。線は式、点は2,000期で数えた値")
    print("秒", round(time.time() - t0, 1))


if __name__ == "__main__":
    main()
