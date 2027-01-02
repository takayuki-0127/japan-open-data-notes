"""4115 緯度に合わせて傾ける棒を、傾きも向きも2度のぶれで立てたとき、1年のずれの平均が5分以内に収まる影の時計の割合"""
import csv, json, time
from common import *

SEED = 4115
SRC = "作成者が置いた架空の庭（北緯35度・影の時計。乱数の種 4115）"
R4 = lambda x: round_half_up(x, 4)
MONTHS12 = np.array([15, 46, 74, 105, 135, 166, 196, 227, 258, 288, 319, 349])
KINDS = (("both", 1, 1), ("tilt", 1, 0), ("turn", 0, 1))


def grid(step=15.0, phi=PHI, days=MONTHS12):
    d, h, _, v = day_grid(days, step, phi)
    return d, h, v


def errors(up, turn, h, v, phi=PHI):
    """台×読みの外れ（分。正は進み）。up は傾きのずれ、turn は棒が真北から東へそれた度"""
    return dial_error(v[None], h[None], stick_up=(phi + np.atleast_1d(up))[:, None], stick_turn=np.atleast_1d(turn)[:, None], phi=phi)


def dial_means(z, u, w, h, v, phi=PHI, pick=None):
    """1台ごとの、差の大きさの平均"""
    out = []
    for i in range(0, len(z), 500):
        e = np.abs(errors(z[i:i + 500, 0] * u, z[i:i + 500, 1] * w, h, v, phi))
        out.append((e if pick is None else e[:, pick]).mean(1))
    return np.concatenate(out)


def trial(seed, sd=2.0, n=4000, **k):
    _, h, v = grid(**k); phi = k.get("phi", PHI)
    z = np.random.default_rng(seed).normal(0, sd, (n, 2))
    return z, {name: dial_means(z, u, w, h, v, phi) for name, u, w in KINDS}


def summary(m, lim=5.0):
    return {f"{k}_{s}": R4(x) for k, a in m.items() for s, x in (("within5_pct", (a <= lim).mean() * 100), ("mean_min", a.mean()), ("top10_min", np.quantile(a, .9)))}


def fixed(name, up, turn, **k):
    _, h, v = grid(**k); e = errors(up, turn, h, v, k.get("phi", PHI))[0]; a = np.abs(e)
    return {"case": name, "tilt_deg": up, "turn_deg": turn, "mean_min": R4(a.mean()), "max_min": R4(a.max()), "bias_min": R4(e.mean()), "over5_pct": R4((a > 5).mean() * 100),
            "bias_before_noon": R4(e[h < 0].mean()), "bias_after_noon": R4(e[h > 0].mean())}


def crosscheck(z, n=200):
    """別の作り：棒の先と板の上の影の線を1点ずつ三角関数で出す（始めの n 台、両方がぶれた置き方）"""
    d, h, v = grid(); p = math.radians(PHI); ok = 0; worst = 0.0
    ref = dial_means(z[:n], 1, 1, h, v)
    for i in range(n):
        up, tu = math.radians(PHI + z[i, 0]), math.radians(z[i, 1]); tip = (math.cos(up) * math.sin(tu), math.cos(up) * math.cos(tu), math.sin(up)); tot = 0.0
        for ha, dd in zip(h, d):
            dc, t = math.radians(float(DEC[dd, round(ha * 4)])), math.radians(ha)
            east, north = -math.cos(dc) * math.sin(t), math.cos(p) * math.sin(dc) - math.sin(p) * math.cos(dc) * math.cos(t)
            high = math.sin(p) * math.sin(dc) + math.cos(p) * math.cos(dc) * math.cos(t)
            x, y = tip[0] - tip[2] * east / high, tip[1] - tip[2] * north / high
            read = math.degrees(math.atan2(x / math.sin(p), y))
            tot += abs((read - ha + 180) % 360 - 180) * 4
        mean = tot / len(h); worst = max(worst, abs(mean - ref[i])); ok += int(mean <= 5)
    return {"dials": n, "within5": ok, "within5_main": int((ref <= 5).sum()), "largest_gap_min": R4(worst)}


DEC = {}


def wcsv(path, rows):
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, list(rows[0]), lineterminator="\n"); w.writeheader(); w.writerows(rows)


def main():
    t0 = time.time()
    got = rounded(field_check())
    out = {"field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}}
    M = [SEED, 1]
    z, m = trial(M); s = summary(m)
    out["main"] = s | {"half_width_pct_both": R4(half_width((m["both"] <= 5) * 100.0)), "product_of_singles_pct": R4(s["tilt_within5_pct"] * s["turn_within5_pct"] / 100)}
    both_ok = (m["tilt"] <= 5) & (m["turn"] <= 5)
    out["main"] |= {"each_alone_ok_pct": R4(both_ok.mean() * 100), "each_alone_ok_but_together_over5_pct": R4((both_ok & (m["both"] > 5)).mean() * 100),
                    "one_alone_over5_but_together_ok_pct": R4((~both_ok & (m["both"] <= 5)).mean() * 100)}
    out["remake"] = [summary(trial([411500 + i, 1])[1]) for i in range(1, 6)]
    out["limits"] = [{"limit_min": L} | {k: R4((a <= L).mean() * 100) for k, a in m.items()} for L in (2, 3, 5, 7, 10, 15)]

    # 式の見込み：片方だけなら、1度あたりのずれと山の形から
    fix = [fixed(f"傾き{a:+d}度", a, 0) for a in (1, 3, 5, -3)] + [fixed(f"向き{a:+d}度", 0, a) for a in (1, 3, 5, -3)]
    fix += [fixed(f"北緯{p:g}度・{n}3度", u, t, phi=p) for p in (26.0, 43.0) for n, u, t in (("傾き", 3, 0), ("向き", 0, 3))]
    fix += [fixed(f"傾き{a:+d}度と向き{b:+d}度", a, b) for a, b in ((2, 2), (-2, 2))]
    wcsv(RES / "fixed_offsets.csv", fix)
    per = {"tilt": fix[0]["mean_min"], "turn": fix[4]["mean_min"]}
    out["formula_within5_pct"] = {k: R4(math.erf(5 / x / 2 / math.sqrt(2)) * 100) for k, x in per.items()}
    # 1度ずつのずれの表を足すだけの近い作り
    _, h, v = grid(); f, g = errors(1, 0, h, v)[0], errors(0, 1, h, v)[0]
    lin = np.concatenate([np.abs(z[i:i + 500, :1] * f + z[i:i + 500, 1:] * g).mean(1) for i in range(0, len(z), 500)])
    out["sum_of_one_degree_tables_within5_pct"] = R4((lin <= 5).mean() * 100)

    rows = []
    for name, k in [(f"ぶれ{q:g}度", dict(sd=q)) for q in (0.5, 1.0, 1.5, 3.0)] + [(f"北緯{p:g}度", dict(phi=p)) for p in (26.0, 43.0)] + [("15分おき・始めの2,000台", dict(n=2000)), ("7.5分おき・始めの2,000台", dict(n=2000, step=7.5))]:
        rows.append({"case": name} | summary(trial(M, **k)[1]))
    # 傾きと向きでぶれの大きさが違うとき
    for a, b in ((2, 1), (1, 2), (3, 2), (2, 1.5)):
        zz = z / 2 * np.array([a, b]); rows.append({"case": f"傾き{a:g}度・向き{b:g}度のぶれ"} | summary({k: dial_means(zz, u, w, h, v) for k, u, w in KINDS}))
    wcsv(RES / "by_rule.csv", rows)
    out["morning_afternoon"] = {k: {n: R4((dial_means(z, u, w, h, v, pick=p) <= 5).mean() * 100) for n, p in (("before_noon", h < 0), ("after_noon", h > 0))} for k, u, w in KINDS}
    for q in MONTHS12:
        for x in h[grid()[0] == q]:
            DEC[q, round(x * 4)] = sun(q, x)[0]
    out["crosscheck"] = crosscheck(z)
    json.dump(out, open(RES / "a4115_main.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    wcsv(DATA / "dials.csv", [{"dial": i + 1, "tilt_off_deg": R4(z[i, 0]), "turn_off_deg": R4(z[i, 1]), **{f"mean_{k}_min": R4(a[i]) for k, a in m.items()}} for i in range(len(z))])

    # 図1：5分以内の台の割合（ぶれの大きさごと）
    fig, ax = plt.subplots(figsize=(9, 4.4)); by = {r["case"]: r for r in rows}
    lv = [("1度", by["ぶれ1度"]), ("2度", s), ("3度", by["ぶれ3度"])]
    for j, (k, c, lab) in enumerate((("both", None, "両方がぶれる"), ("tilt", PURPLE, "傾きだけ"), ("turn", BROWN, "向きだけ"))):
        for i, (_, r) in enumerate(lv):
            y = r[f"{k}_within5_pct"]
            ax.bar(i + (j - 1) * .27, y, width=.25, color=c or "white", edgecolor=INK if c is None else c, lw=1.5, label=lab if i == 0 else None)
            ax.text(i + (j - 1) * .27, y + 1.5, f"{round_half_up(y, 1)}", ha="center", fontsize=10)
    ax.set_xticks(range(3), [f"ぶれ{x[0]}" for x in lv]); ax.set_ylim(0, 112); ax.set_ylabel("平均5分以内の台（%）")
    ax.legend(frameon=False, ncol=3, loc="upper center", bbox_to_anchor=(.5, -.09)); ax.set_title("両方がぶれると、5分以内の台は片方だけのときより少ない")
    save(fig, "a4115_share_within5.png", SRC + "。ぶれの大きさごとに4,000台", y=-.05)

    # 図2：1台ごとの傾き・向きのずれ
    fig, ax = plt.subplots(figsize=(6.6, 6)); ok = m["both"] <= 5
    ax.plot(z[~ok, 1], z[~ok, 0], "o", ms=2.6, color=GRAY, alpha=.6, label=f"5分より大きい {(~ok).sum():,}台"); ax.plot(z[ok, 1], z[ok, 0], "o", ms=2.6, color=INK, label=f"平均5分以内 {ok.sum():,}台")
    ax.set_xlim(-8, 8); ax.set_ylim(-8, 8); ax.set_aspect("equal"); ax.set_xlabel("棒の向きのずれ（度。東が正）"); ax.set_ylabel("棒の傾きのずれ（度。起きすぎが正）")
    ax.legend(frameon=False, loc="upper center", bbox_to_anchor=(.5, -.1), ncol=2, markerscale=2.5); ax.set_title("5分以内に収まる棒のずれ方")
    save(fig, "a4115_dials_map.png", SRC + "。4,000台", y=-.04)

    # 図3：決まった分だけそれた棒の、時刻ごとの外れ
    fig, axes = plt.subplots(1, 3, figsize=(11, 4), sharey=True)
    for ax, (n, q) in zip(axes, (("夏", SUMMER), ("春", SPRING), ("冬", WINTER))):
        _, hh, vv = grid(5.0, days=np.array([q])); ax.axhline(0, color=INK, lw=.7)
        for u, t, c, lab in ((3, 0, PURPLE, "傾きが3度起きすぎ"), (0, 3, BROWN, "向きが東へ3度")):
            ax.plot(hh / 15, errors(u, t, hh, vv)[0], color=c, lw=2.2, label=lab)
        ax.set_title(f"{n}（{q}日目）", fontsize=12); ax.set_xlabel("南中からの時間"); ax.set_xticks([-6, -3, 0, 3, 6]); ax.set_xlim(-7.2, 7.2)
    axes[0].set_ylabel("読んだ時刻の外れ（分。正は進み）"); axes[1].legend(frameon=False, fontsize=9, loc="upper center")
    axes[0].set_ylim(-16, 24)
    fig.suptitle("傾きのずれは午前と午後で向きが変わり、向きのずれは片側に寄る", y=1.02, fontsize=12.5)
    fig.tight_layout(); save(fig, "a4115_fixed_offsets.png", "作成者が置いた架空の庭（北緯35度・影の時計。乱数は使っていない）")
    print("done", round(time.time() - t0, 1))


if __name__ == "__main__":
    main()
