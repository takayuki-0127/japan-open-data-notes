"""4057 高い波がかたまって来る浜と、ばらばらに来る浜で、いちばん上の線と2番目の線が1分以内に続けて付いた割合（波の跡の線）"""
import csv, json, time
from common import *
NO = 4057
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


SRC = "出典：作成者が置いた架空の砂の浜（場の乱数の種4053、くり返しの種4057。記事4057）"
MINUTES = (0.5, 1, 2, 5)
TIDES = (("still", 0.0), ("fall25", 25.0))


def top_two(e, near=(3, 7, 15, 37), **k):
    """回ごとに：上の2本の時刻の間（波の数）が near 以内か（%）、線の数、時刻の間（分）、上から2〜5番目のうち1分以内の線の数"""
    K = remains(reached(e, **k)); r = np.full((len(K), 7), np.nan)
    for i in range(len(K)):
        j = np.flatnonzero(K[i]); r[i, 4] = len(j); r[i, :4] = 0
        if len(j) > 1:
            r[i, :4] = 100.0 * (j[1] - j[0] <= np.array(near)); r[i, 5] = (j[1] - j[0]) * 8 / 60
        if len(j) >= 5: r[i, 6] = (j[1:5] - j[0] <= 7).sum()
    return r


def one_by_one(z):
    """別の作り：波を1つずつ来させ、届いた所までの線を一覧から消す。上の2本が付いた波の番号の差を返す"""
    left = []
    for i, h in enumerate(z):
        left = [(g, j) for g, j in left if g > h] + [(h, i)]
    left.sort(reverse=True)
    return left[1][1] - left[0][1] if len(left) > 1 else 0


def describe(a):
    g = np.where(np.isnan(a[:, 5]), np.inf, a[:, 5])
    return {"within_1min_pct": r4(a[:, 1].mean()), "half_width": r4(half_width(a[:, 1])),
            "within_pct_by_minutes": {str(m): r4(a[:, c].mean()) for c, m in enumerate(MINUTES)}, "lines": r4(a[:, 4].mean()),
            "gap_minutes_q10_q50_q90": [r4(float(np.quantile(g, q, method="inverted_cdf"))) for q in (.1, .5, .9)],
            "lines_2_to_5_within_1min": r4(float(np.nanmean(a[:, 6]))), "runs_with_5_lines_pct": r4(float(100 * (~np.isnan(a[:, 6])).mean())),
            "lines_2_to_5_within_1min_counts_pct": [r4(float(100 * (a[:, 6] == c).sum() / (~np.isnan(a[:, 6])).sum())) for c in range(5)]}


def main():
    t0 = time.time(); out = {}
    n = np.arange(1, 900); out["formula_scattered_still_pct"] = r4(float((np.minimum(7, n) / n).sum() / 900 * 100))
    out["main"] = {}
    for tide, fall in TIDES:
        for name, keep in (("scattered", 0.0), ("clumped", 0.9)):
            d = describe(many(top_two, keep=keep, fall=fall))
            d["remake_low"], d["remake_high"], _ = remakes(lambda s: [many(top_two, seed=s, keep=keep, fall=fall)[:, 1].mean()])
            out["main"][f"{tide}_{name}"] = d
    # 前の波に似る強さ
    out["strength"] = {}
    for keep in (0.0, 0.5, 0.7, 0.8, 0.9, 0.95):
        row = {}
        for tide, fall in TIDES:
            a = many(top_two, keep=keep, fall=fall); lo, hi, _ = remakes(lambda s: [many(top_two, seed=s, keep=keep, fall=fall)[:, 1].mean()])
            row[tide] = {"within_1min_pct": r4(a[:, 1].mean()), "half_width": r4(half_width(a[:, 1])), "remake_low": lo[0], "remake_high": hi[0], "lines": r4(a[:, 4].mean())}
        h = heights(base_waves(np.random.default_rng([NO, 3]), 400, 900, keep))
        row["height_likeness_next_wave"] = r4(float(np.corrcoef(h[:, :-1].ravel(), h[:, 1:].ravel())[0, 1]))
        row["height_likeness_7_waves_later"] = r4(float(np.corrcoef(h[:, :-7].ravel(), h[:, 7:].ravel())[0, 1]))
        out["strength"][str(keep)] = row
    # 波の高さの形
    out["shapes"] = {s: {f"{tide}_{name}": r4(many(top_two, keep=keep, fall=fall, shape=s)[:, 1].mean())
                         for tide, fall in TIDES for name, keep in (("scattered", 0.0), ("clumped", 0.9))} for s in SHAPES}
    # 見た時間・潮の速さ・上がる潮
    out["others"] = {name: {who: r4(many(top_two, keep=keep, **k)[:, 1].mean()) for who, keep in (("scattered", 0.0), ("clumped", 0.9))}
                     for name, k in (("still_1h", dict(waves=450)), ("still_4h", dict(waves=1800)), ("fall10", dict(fall=10.0)), ("fall50", dict(fall=50.0)), ("rise25", dict(fall=-25.0)))}
    # 別の作りとの照らし合わせ
    bad = 0
    for keep in (0.0, 0.9):
        for fall in (0.0, 25.0):
            z = reached(base_waves(np.random.default_rng([NO, 4]), 200, 900, keep), fall)
            for q in z:
                j = np.flatnonzero(remains(q)); bad += (j[1] - j[0] if len(j) > 1 else 0) != one_by_one(q)
    out["check_one_by_one"] = {"runs": 800, "different": int(bad)}

    st = out["strength"]
    write(RES / "strength.csv", ["前の波に似る強さ", "となりの波の高さの似かた", "7つ後の波の高さの似かた", "止まった潮で1分以内（%）", "止まった潮の作り直しの最小（%）", "止まった潮の作り直しの最大（%）", "25cm下がる潮で1分以内（%）", "25cm下がる潮の作り直しの最小（%）", "25cm下がる潮の作り直しの最大（%）"],
          [[k, v["height_likeness_next_wave"], v["height_likeness_7_waves_later"]] + [v[t][q] for t in ("still", "fall25") for q in ("within_1min_pct", "remake_low", "remake_high")] for k, v in st.items()])
    write(RES / "shapes.csv", ["波の高さの形", "潮", "ばらばらに来る波（%）", "かたまって来る波（%）"],
          [[SHAPE_NAMES[s], n, out["shapes"][s][t + "_scattered"], out["shapes"][s][t + "_clumped"]] for s in SHAPES for t, n in (("still", "止まった潮"), ("fall25", "25cm下がる潮"))])

    # ---- 図1：1回の浜 ----
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.6), sharey=True); pts = []
    for ax, name, keep, c in ((axes[0], "ばらばらに来る波", 0.0, BLUE), (axes[1], "かたまって来る波（似る強さ0.9）", 0.9, GREEN)):
        a = many(top_two, runs=1000, keep=keep); mid = np.quantile(np.nan_to_num(many(top_two, keep=keep)[:, 5], nan=np.inf), .5, method="inverted_cdf")
        i = int(np.flatnonzero(np.isclose(a[:, 5], mid))[0]); z = reached(base_waves(np.random.default_rng([NO, 1]), 1000, 900, keep))[i]
        t, k = beach(ax, z, color=c)
        ax.scatter(t[k[:2]], z[k[:2]], s=60, facecolors="none", edgecolors=INK, zorder=4, label="上の2本が付いた所")
        ax.set_title(f"{name}\n上の2本の時刻の間 {round_half_up(mid, 1)}分", fontsize=11.5); ax.legend(fontsize=8, loc="lower left", framealpha=.95)
        ax.set_ylim(-50, 155); pts += [[name, w + 1, r4(z[w]), int(w in k)] for w in range(900)]
    axes[0].set_ylabel("波の先の高さ（cm）")
    fig.suptitle("止まった潮の2時間。時刻の間が真ん中の値と同じ、始めの回を選んだ", y=1.0, fontsize=11); fig.tight_layout()
    save(fig, f"a{NO}_two_beaches.png", SRC); write(DATA / "one_beach_waves.csv", ["来かた", "波の番号", "波の先の高さ（cm）", "最後まで残る線か"], pts)

    # ---- 図2：似る強さ ----
    fig, ax = plt.subplots(figsize=(8.2, 4.5)); x = np.arange(6); v = [d["still"] for d in st.values()]
    ax.bar(x, [d["within_1min_pct"] for d in v], color=[BLUE] + [GREEN] * 5, width=.6)
    ax.vlines(x, [d["remake_low"] for d in v], [d["remake_high"] for d in v], color=INK, lw=2, label="作り直し5通りの幅")
    for i, d in enumerate(v): ax.text(i, max(d["within_1min_pct"], d["remake_high"]) + 1.2, f'{round_half_up(d["within_1min_pct"], 1)}%', ha="center", fontsize=10)
    ax.set_xticks(x); ax.set_xticklabels(["0\n（ばらばら）"] + list(st)[1:]); ax.set_xlabel("前の波に似る強さ"); ax.set_ylabel("上の2本が1分以内に付いた回（%）")
    ax.set_ylim(0, 75); ax.set_title("止まった潮：1分以内の割合は、似る強さで大きく動く"); ax.legend(fontsize=9, loc="upper left"); save(fig, f"a{NO}_strength.png", SRC + "。4,000回", y=-0.06)

    # ---- 図3：下がる潮で、波の高さの3つの形 ----
    fig, ax = plt.subplots(figsize=(8.2, 4.4)); x = np.arange(3)
    for off, who, c, lab in ((-.2, "scattered", ORANGE, "ばらばらに来る波"), (.2, "clumped", GREEN, "かたまって来る波（似る強さ0.9）")):
        y = [out["shapes"][s]["fall25_" + who] for s in SHAPES]; ax.bar(x + off, y, .38, color=c, label=lab)
        for i, w in enumerate(y): ax.text(i + off, w + 1, f"{round_half_up(w, 1)}%", ha="center", fontsize=10)
    ax.set_xticks(x); ax.set_xticklabels([SHAPE_NAMES[s] for s in SHAPES]); ax.set_ylabel("上の2本が1分以内に付いた回（%）"); ax.set_ylim(0, 72)
    ax.set_title("1時間に25cm下がる潮：波の高さの3つの形"); ax.legend(fontsize=9, loc="upper left", ncol=2); save(fig, f"a{NO}_shapes_fall25.png", SRC + "。4,000回")
    finish(out, t0)


if __name__ == "__main__":
    main()
