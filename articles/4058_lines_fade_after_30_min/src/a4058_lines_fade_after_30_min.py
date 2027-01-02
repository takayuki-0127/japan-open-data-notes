"""4058 線が付いて30分・60分で薄れる浜で、見えるいちばん上の線は、残っているいちばん上の線より平均何cm低いか（波の跡の線）"""
import csv, json, time
from common import *
NO = 4058
r4 = lambda v: v if isinstance(v, (int, np.integer)) and not isinstance(v, bool) else round_half_up(v, 4)


def write(path, head, rows):
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f, lineterminator="\n"); w.writerow(head); w.writerows(rows)
    assert {len(r) for r in csv.reader(open(path, encoding="utf-8"))} == {len(head)}


def many(fn, runs=RUNS, seed=(NO, 1), waves=900, keep=0.0, **kw):
    """同じ乱数の種の始めから1,000回ずつ引き直し、回ごとの値を縦に並べる"""
    rng = np.random.default_rng(list(seed)); out = []
    for left in range(runs, 0, -1000):
        out.append(fn(base_waves(rng, min(left, 1000), waves, keep), **kw))
    return np.concatenate(out)


def remakes(one):
    """種を変えた作り直し5通りの、いちばん小さい値といちばん大きい値"""
    a = np.array([one((NO * 100 + q, 1)) for q in range(1, 6)], dtype=float)
    return [r4(v) for v in a.min(0)], [r4(v) for v in a.max(0)], a


def beach(ax, z, per_hour=WAVES_PER_HOUR, color=BLUE, size=5):
    """横軸を時刻、縦軸を高さにして、波の先の点と、最後まで残る線を描く"""
    t = np.arange(1, len(z) + 1) / per_hour * 60; k = np.flatnonzero(remains(z))
    ax.scatter(t, z, s=size, color=LIGHT, lw=0, label="波の先（消された線）")
    for n, i in enumerate(k):
        ax.plot([t[i], t[-1]], [z[i], z[i]], color=color, lw=1.4, label="残っている線" if n == 0 else None)
    ax.scatter(t[k], z[k], s=16, color=color, zorder=3)
    ax.set_xlabel("見始めてからの時間（分）"); return t, k


def finish(out, t0):
    got = rounded(field_check())
    out = {"field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}, **out}
    assert out["field_check"]["all_equal"]
    (RES / f"a{NO}_main.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    print("秒", round(time.time() - t0, 1))


from common import _E, _Z
SRC = "出典：作成者が置いた架空の砂の浜（場の乱数の種4053、くり返しの種4058。記事4058）"
TIDES = (("still", "止まった潮", 0.0, BLUE), ("fall25", "1時間に25cm\n下がる潮", 25.0, ORANGE), ("rise25", "1時間に25cm\n上がる潮", -25.0, PURPLE))


def lower(e, minutes=(30, 60), per_hour=WAVES_PER_HOUR, **k):
    """薄れるまでの分ごとに：見えるいちばん上の線が低い cm、本当のいちばん上が見えない回（%）、残る線のうち見える割合（%）"""
    z = reached(e, per_hour=per_hour, **k); m = z.max(1); K = remains(z); r = []
    for q in minutes:
        w = round(per_hour * q / 60); a = z[:, -w:].max(1)
        r.append(np.stack([m - a, 100.0 * (m > a), 100.0 * K[:, -w:].sum(1) / K.sum(1)], 1))
    return np.concatenate(r, 1)


def height_share(x, shape):
    """のぼる高さが x cm 以下の波の割合（置いた形から）"""
    x = np.asarray(x, dtype=float); u = np.maximum(x, 0) / MEAN_CM
    if shape == "long": return -np.expm1(-(u * math.sqrt(math.pi) / 2) ** 2)
    if shape == "longer": return -np.expm1(-u)
    return np.where(x < 0, 0.0, -np.expm1(-np.interp((x / MEAN_CM - 1) / SYM_SD, _Z, _E)))


def added_up(shape, fall, minutes=(30, 60), step=0.05):
    """乱数を使わず、高さを step cm ずつに刻んで足し合わせた「低い cm」の平均"""
    g = np.arange(-100.0, 900.0, step); low = fall * hours(900)
    share = lambda lows: np.exp(sum(np.log(np.maximum(height_share(g + v, shape), 1e-300)) for v in lows))
    every = share(low); return [float(((share(low[-round(450 * q / 60):]) - every) * step).sum()) for q in minutes]


def one_by_one(z, w):
    """別の作り：波を1つずつ来させて線の一覧を作り、いちばん上の線と、最後の w 波で付いたいちばん上の線の差を見る"""
    left = []
    for i, h in enumerate(z):
        left = [(g, j) for g, j in left if g > h] + [(h, i)]
    return max(g for g, j in left) - max(g for g, j in left if j >= len(z) - w)


def main():
    t0 = time.time(); out = {"main": {}}; runs = {}
    for key, name, fall, _ in TIDES:
        a = runs[key] = many(lower, fall=fall); f = added_up("long", fall); fine = added_up("long", fall, step=0.025); lo, hi, _x = remakes(lambda s: many(lower, seed=s, fall=fall).mean(0))
        out["main"][key] = {str(q): {"added_up_cm": r4(f[c]), "added_up_half_step_cm": r4(fine[c]), "counted_cm": r4(a[:, 3 * c].mean()), "half_width": r4(half_width(a[:, 3 * c])), "remake_low_cm": lo[3 * c], "remake_high_cm": hi[3 * c],
                                    "top_not_seen_pct": r4(a[:, 3 * c + 1].mean()), "top_not_seen_remake_pct": [lo[3 * c + 1], hi[3 * c + 1]], "lines_seen_pct": r4(a[:, 3 * c + 2].mean()),
                                    "lower_when_not_seen_cm": r4(a[a[:, 3 * c + 1] > 0, 3 * c].mean()), "runs_not_seen": int((a[:, 3 * c + 1] > 0).sum()),
                                    "lower_q10_q50_q90_cm": [r4(float(np.quantile(a[:, 3 * c], p, method="inverted_cdf"))) for p in (.1, .5, .9)]} for c, q in enumerate((30, 60))}
        out["main"][key]["fell_before_last_30_60min_cm"] = [r4(fall * 1.5), r4(fall * 1.0)]
    # 作り直しの幅の外に出た値を確かめる：別の種で2万回
    out["other_seed_20000"] = {}
    for key, _, fall, _c in TIDES:
        b = many(lower, 20000, (NO, 2), fall=fall)
        out["other_seed_20000"][key] = {str(q): {"counted_cm": r4(b[:, 3 * c].mean()), "half_width": r4(half_width(b[:, 3 * c])), "top_not_seen_pct": r4(b[:, 3 * c + 1].mean()),
                                                 "top_not_seen_half_width": r4(half_width(b[:, 3 * c + 1]))} for c, q in enumerate((30, 60))}
    out["shapes"] = {s: {key: {"added_up_cm": [r4(v) for v in added_up(s, fall)], "counted_cm": [r4(v) for v in many(lower, fall=fall, shape=s)[:, [0, 3]].mean(0)]} for key, _, fall, _c in TIDES} for s in SHAPES}
    pair = lambda **k: [r4(v) for v in many(lower, **k)[:, [0, 3]].mean(0)]
    rows = [("かたまって来る波（似る強さ0.9）", dict(keep=0.9)), ("波の平均20cm", dict(mean=20.0)), ("波の平均80cm", dict(mean=80.0)), ("4秒に1つの波", dict(per_hour=900, waves=1800)), ("16秒に1つの波", dict(per_hour=225, waves=450)), ("4時間見る", dict(waves=1800))]
    out["others"] = {n: {key: pair(fall=fall, **k) for key, _, fall, _c in TIDES} for n, k in rows}
    out["tide_speed"] = {str(int(v)): pair(fall=v) for v in (-50.0, -25.0, -10.0, 0.0, 10.0, 25.0, 50.0)}
    m2, m4 = (15, 30, 60, 90), (15, 30, 60, 90, 120)
    out["minutes_2h"] = {key: {str(q): [r4(a[:, 3 * c].mean()), r4(a[:, 3 * c + 1].mean())] for c, q in enumerate(m2)} for key, _, fall, _c in TIDES for a in [many(lower, minutes=m2, fall=fall)]}
    out["minutes_4h"] = {key: {str(q): [r4(a[:, 3 * c].mean()), r4(a[:, 3 * c + 1].mean())] for c, q in enumerate(m4)} for key, _, fall, _c in TIDES for a in [many(lower, minutes=m4, fall=fall, waves=1800)]}
    worst = 0.0
    for fall in (0.0, 25.0, -25.0):
        z = reached(base_waves(np.random.default_rng([NO, 4]), 200, 900), fall)
        for q in z: worst = max(worst, abs(one_by_one(q, 225) - (q.max() - q[-225:].max())), abs(one_by_one(q, 450) - (q.max() - q[-450:].max())))
    out["check_one_by_one"] = {"runs": 600, "largest_difference_cm": r4(worst)}

    names = {k: n.replace("\n", "") for k, n, _, _c in TIDES}
    write(RES / "shapes.csv", ["波の高さの形", "潮", "30分で薄れる・足し合わせ（cm）", "30分で薄れる・数えた値（cm）", "60分で薄れる・足し合わせ（cm）", "60分で薄れる・数えた値（cm）"],
          [[SHAPE_NAMES[s], names[k], d["added_up_cm"][0], d["counted_cm"][0], d["added_up_cm"][1], d["counted_cm"][1]] for s, v in out["shapes"].items() for k, d in v.items()])
    write(RES / "minutes.csv", ["見る時間", "潮", "薄れるまで（分）", "低い分の平均（cm）", "いちばん上が見えない回（%）"],
          [[h, names[k], q, *v] for h, t in (("2時間", "minutes_2h"), ("4時間", "minutes_4h")) for k, d in out[t].items() for q, v in d.items()])

    # ---- 図1：1回の浜 ----
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.6), sharey=True); pts = []; e = base_waves(np.random.default_rng([NO, 1]), 1000, 900)
    for ax, (key, name, fall, c) in zip(axes, TIDES[:2]):
        a = runs[key][:1000]; ok = (a[:, 1] > 0); d = np.where(ok, np.abs(a[:, 0] - runs[key][:, 0].mean()), np.inf); i = int(d.argmin()); z = reached(e, fall)[i]
        t, k = beach(ax, z, color=c)
        old = k[k < 675]
        for n, w in enumerate(old): ax.plot([t[w], 120], [z[w], z[w]], color=BROWN, lw=1.6, zorder=4, label="薄れて見えなくなった線" if n == 0 else None)
        ax.scatter(t[old], z[old], s=16, color=BROWN, zorder=5); ax.axvline(90, color=INK, lw=1, ls=":"); ax.text(91, 158, "ここから後の\n線だけ見える", fontsize=8, va="top")
        ax.set_title(f"{names[key]}\n見えるいちばん上は {round_half_up(a[i, 0], 1)}cm 低い", fontsize=11.5); ax.set_ylim(-62, 160); ax.legend(fontsize=8, loc="lower left", framealpha=.95)
        pts += [[names[key], w + 1, r4(z[w]), int(w in k), int(w in k and w >= 675)] for w in range(900)]
    axes[0].set_ylabel("波の先の高さ（cm）"); fig.suptitle("30分で薄れる浜の2時間。低い分が平均にいちばん近い回を選んだ", y=1.0, fontsize=11); fig.tight_layout()
    save(fig, f"a{NO}_faded_lines.png", SRC); write(DATA / "one_beach_waves.csv", ["潮", "波の番号", "波の先の高さ（cm）", "最後まで残る線か", "薄れずに見える線か"], pts)

    # ---- 図2：3つの潮 ----
    fig, ax = plt.subplots(figsize=(8.4, 4.6))
    for i, (key, name, _, c) in enumerate(TIDES):
        for off, q, al in ((-.2, "30", 1.0), (.2, "60", .5)):
            d = out["main"][key][q]; ax.bar(i + off, d["added_up_cm"], .37, color=c, alpha=al); ax.vlines(i + off, d["remake_low_cm"], d["remake_high_cm"], color=INK, lw=3)
            ax.text(i + off, d["added_up_cm"] + 1.2, f'{q}分\n{round_half_up(d["added_up_cm"], 1)}cm', ha="center", fontsize=9.5)
    ax.set_xticks(range(3)); ax.set_xticklabels([n for _, n, _f, _c in TIDES]); ax.set_ylim(0, 49); ax.set_ylabel("見えるいちばん上が低い分の平均（cm）")
    ax.set_title("線が30分・60分で薄れる浜（右に長い形の波）"); ax.text(.99, .97, "棒は足し合わせの値、黒い線は作り直し5通りの幅", transform=ax.transAxes, ha="right", va="top", fontsize=8.5)
    save(fig, f"a{NO}_three_tides.png", SRC)

    # ---- 図3：波の高さの3つの形 ----
    fig, ax = plt.subplots(figsize=(8.4, 4.6))
    for j, (key, name, _, c) in enumerate(TIDES):
        y = [out["shapes"][s][key]["added_up_cm"][0] for s in SHAPES]; ax.bar(np.arange(3) + (j - 1) * .27, y, .25, color=c, label=names[key])
        for i, w in enumerate(y): ax.text(i + (j - 1) * .27, w + 1.2, f"{round_half_up(w, 1)}", ha="center", fontsize=9.5)
    ax.set_xticks(range(3)); ax.set_xticklabels([SHAPE_NAMES[s] for s in SHAPES]); ax.set_ylabel("見えるいちばん上が低い分の平均（cm）"); ax.set_ylim(0, 88)
    ax.set_title("30分で薄れるとき：波の高さの形で大きく動く"); ax.legend(fontsize=9, loc="upper left"); save(fig, f"a{NO}_shapes.png", SRC + "。足し合わせの値")
    finish(out, t0)


if __name__ == "__main__":
    main()
