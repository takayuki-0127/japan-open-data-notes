"""2939 合計の平均16人の講座を1日にまとめるときと2日に分けるときで、中止と、申し込んだのに出られない人を比べる（開く人数の下限）"""
import json, time
from common import *

NO = 2939
SRC = f"出典：作成者が置いた架空のデータ（記事{NO}、乱数の種 2937・2939）"


def R(x, nd=4):
    return round_half_up(x, nd)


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


def split(n, seed=NO):
    """1人ずつ半々で、どちらかの日を選ぶ"""
    a = np.random.default_rng([seed, 4]).binomial(n, .5)
    return a, n - a


def compare(total=16, m=8, extra=0.0, seed=FIELD_SEED, full=False):
    """1日にまとめるときと2日に分けるとき。人数は1講座あたり。extra は2日に分けたときの申し込みの増え"""
    n = make_field(total, seed=seed)["apply"]; a, b = split(make_field(total * (1 + extra), seed=seed)["apply"] if extra else n)
    one, sa, sb = n < m, a < m, b < m; p1 = one.mean(1); p2 = (sa.mean(1) + sb.mean(1)) / 2
    l1 = (n * one).mean(1); l2 = (a * sa + b * sb).mean(1); f1 = np.maximum(n - CAPACITY, 0).mean(1); f2 = (np.maximum(a - CAPACITY, 0) + np.maximum(b - CAPACITY, 0)).mean(1)
    # 片方だけ中止なら、その日の半分の人が開くもう1日へ移る（空きの分まで）
    half = sa ^ sb; mv = np.random.default_rng([NO, 5]).binomial(np.where(half, np.where(sa, a, b), 0), .5); mv = np.minimum(mv, np.maximum(CAPACITY - np.where(sa, b, a), 0)); l3 = l2 - mv.mean(1)
    r = {"stop_one_%": band(mean_band(p1), 100), "stop_two_%": band(mean_band(p2), 100), "ratio": band(boot_band(lambda x, y: x / y, p2, p1)), "stop_one_formula_%": R(100 * exact_stop(m, total)), "stop_two_formula_%": R(100 * exact_stop(m, total * (1 + extra) / 2)),
         "stopped_people_one": band(mean_band(l1)), "stopped_people_two": band(mean_band(l2)), "stopped_people_diff": band(mean_band(l2 - l1)),
         "full_people_one": band(mean_band(f1)), "full_people_two": band(mean_band(f2)), "full_people_diff": band(mean_band(f2 - f1)), "both_diff": band(mean_band(l2 + f2 - l1 - f1)),
         "moved_stopped_people_two": band(mean_band(l3)), "moved_stopped_people_diff": band(mean_band(l3 - l1)), "moved_both_diff": band(mean_band(l3 + f2 - l1 - f1))}
    if full:
        t1, t2 = n.mean(1), (a + b).mean(1)
        r.update({"both_one": band(mean_band(l1 + f1)), "both_two": band(mean_band(l2 + f2)), "stopped_share_of_people_one_%": band(boot_band(lambda x, y: x / y, l1, t1), 100), "stopped_share_of_people_two_%": band(boot_band(lambda x, y: x / y, l2, t2), 100),
                  "days_both_stopped_%": band(mean_band((sa & sb).mean(1)), 100), "days_one_stopped_%": band(mean_band(half.mean(1)), 100), "days_none_stopped_%": band(mean_band((~sa & ~sb).mean(1)), 100),
                  "stop_one_sway_%": sway(p1, 100), "stop_two_sway_%": sway(p2, 100), "stopped_people_diff_sway": sway(l2 - l1), "both_diff_sway": sway(l2 + f2 - l1 - f1), "terms_both_two_more_%": R(100 * (l2 + f2 > l1 + f1).mean())})
    return r


def flat(head, r, keys):
    z = dict(head)
    for k in keys:
        v = r[k]; z.update(zip((k, k + "_low", k + "_high"), v) if isinstance(v, list) else {k: v}.items())
    return z


def main():
    t0 = time.time(); out = {"field_check": field()}
    M8, M5 = compare(full=True), compare(m=5, full=True); out["main_min8"], out["min5"] = M8, M5
    keys = ("stop_one_%", "stop_two_%", "ratio", "stop_one_formula_%", "stop_two_formula_%", "stopped_people_one", "stopped_people_two", "stopped_people_diff", "full_people_one", "full_people_two", "full_people_diff", "both_diff", "moved_stopped_people_diff", "moved_both_diff")
    mins = [flat({"minimum": m}, M5 if m == 5 else M8 if m == 8 else compare(m=m), keys) for m in range(5, 11)]
    write_csv(RES / "by_minimum.csv", mins); out["by_minimum"] = mins
    var = [flat({"total_mean": T, "minimum": 8, "more_when_two": e}, M8 if (T, e) == (16, 0) else compare(T, 8, e), keys) for T, e in ((12, 0), (16, 0), (20, 0), (16, .2), (16, .5))]
    write_csv(RES / "variants.csv", var); out["variants"] = var
    out["remade_fields"] = {str(s): {f"min{m}": {k: z[k] for k in ("ratio", "stopped_people_diff", "both_diff")} for m in (8, 5) for z in [compare(m=m, seed=s)]} for s in (293701, 293702, 293703)}
    write_csv(DATA / "people_one_or_two_days.csv", [{"minimum": m, "days": d, "stopped_people": z[f"stopped_people_{k}"][0], "full_people": z[f"full_people_{k}"][0]} for m, z in ((8, M8), (5, M5)) for d, k in ((1, "one"), (2, "two"))])
    dump(out)

    # 図1：中止の割合
    fig, ax = plt.subplots(figsize=(8.8, 4.4)); x = np.arange(4); g = [("合計16人\n下限8人（主な比べ）", M8), ("合計16人\n下限5人", M5), ("合計12人\n下限8人", var[0]), ("合計20人\n下限8人", var[2])]
    first = lambda v: v[0] if isinstance(v, list) else v
    for d, key, col, lab in ((-.19, "stop_one_%", BLUE, "1日にまとめる"), (.19, "stop_two_%", ORANGE, "2日に分ける")):
        v = [first(z[key]) for _, z in g]; ax.bar(x + d, v, width=.36, color=col, label=lab)
        for a, b in zip(x + d, v):
            ax.text(a, b + 1, f"{R(b, 1)}%", ha="center", fontsize=10)
    for a, (_, z) in zip(x, g):
        ax.text(a, 80, f"{R(first(z['ratio']), 1)}倍", ha="center", fontsize=11)
    ax.set_xticks(x); ax.set_xticklabels([k for k, _ in g]); ax.set_ylim(0, 98); ax.set_ylabel("中止になった日の割合（％）"); ax.legend(frameon=False, loc="upper right", ncol=2)
    ax.set_title("2日に分けると中止は増える。何倍かは、もとの割合が小さいほど大きい"); save(fig, "a2939_stop_share.png", SRC + "。2,000期の平均。合計は1講座の申し込みの見込みの平均")

    # 図2：出られない人（中止と定員）
    fig, axes = plt.subplots(1, 2, figsize=(9.4, 4.5))
    for ax, m, z, top in ((axes[0], 8, M8, 6), (axes[1], 5, M5, 1.5)):
        s, f = ([z[f"{k}_people_{d}"][0] for d in ("one", "two")] for k in ("stopped", "full"))
        ax.bar((0, 1), s, color=ORANGE, width=.5, label="中止の日に申し込んだ人"); ax.bar((0, 1), f, bottom=s, color=GRAY, width=.5, label="定員で断った人")
        for i in (0, 1):
            ax.text(i, s[i] + f[i] + top * .02, f"合わせて{round_half_up(s[i] + f[i], 2):.2f}人", ha="center", fontsize=10.5)
        ax.set_xticks((0, 1)); ax.set_xticklabels(("1日にまとめる", "2日に分ける")); ax.set_xlim(-.55, 1.55); ax.set_ylim(0, top); ax.set_title(f"下限{m}人", fontsize=12)
    axes[0].set_ylabel("1講座あたりの人数（人）"); h, l = axes[0].get_legend_handles_labels(); fig.legend(h, l, frameon=False, ncol=2, loc="upper center", bbox_to_anchor=(.5, .95))
    fig.suptitle("合わせた人数は、下限8人では2日の方が多く、下限5人ではわずかに少ない", y=1.0); fig.tight_layout(rect=(0, 0, 1, .95)); save(fig, "a2939_cannot_attend.png", SRC + "。合計の平均16人・定員20人。2,000期の平均。左右で縦の目盛りが違う")

    # 図3：下限ごとの、2日に分けたときの増え
    fig, ax = plt.subplots(figsize=(8.8, 4.5)); x = [r["minimum"] for r in mins]
    ax.bar(x, [r["stopped_people_diff"] for r in mins], color=ORANGE, width=.6, label="中止の日に申し込んだ人の増え"); ax.bar(x, [r["full_people_diff"] for r in mins], color=GRAY, width=.6, label="定員で断った人の減り")
    ax.plot(x, [r["both_diff"] for r in mins], "o-", color=INK, label="合わせた増え")
    for a, r in zip(x, mins):
        v = r["both_diff"]; ax.text(a, r["stopped_people_diff"] + .15, f"合わせて{'+' if v > 0 else '−'}{abs(R(v, 2)):.2f}", fontsize=10, ha="center")
    ax.axhline(0, color=INK, lw=.8); ax.set_xticks(x); ax.set_ylim(-1.8, 8.6); ax.set_xlabel("下限（人）"); ax.set_ylabel("2日に分けたときの増え（1講座あたり、人）"); ax.legend(frameon=False, loc="upper left"); ax.set_title("合わせた人数は下限5人では減り、6人からは増える")
    save(fig, "a2939_by_minimum.png", SRC + "。合計の平均16人・定員20人。2,000期の平均")
    print("秒", round(time.time() - t0, 1))


if __name__ == "__main__":
    main()
