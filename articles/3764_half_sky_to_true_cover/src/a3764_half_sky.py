"""3764 「空の半分が雲」と書いた日を集めると、真上から見た本当の割合は平均何%で、真ん中の8割の日は何%から何%に入るのか？（雲の量の見方）

日ごとの、真上から見た割合の見込みを5〜80%から引き、その日の空を作って見上げる。
乱数は [3764, 1]（どの割合も同じ出やすさ）・2（両端の日が多い）・3（真ん中の日が多い）・4（5〜95%に広げる）。
引く順は、日ごとの割合を日の数だけ → 2,000日ずつ雲。作り直しは [376401〜376405, 1]。
"""
import csv, json
from common import *

SRC = "出典：作成者が置いた架空のデータ（記事3764。架空の空、乱数の種 3764）"
DAYS = 20000


def seed_of(art, q):
    """作り直し q の種（0が主な値）"""
    return art if q == 0 else art * 100 + q


def pct(v):
    return mean_band(np.asarray(v, float) * 100)


def clean(x):
    """json に書ける形にする（小数は10桁で切りそろえる）"""
    if isinstance(x, dict):
        return {str(k): clean(v) for k, v in x.items()}
    if isinstance(x, (list, tuple, np.ndarray)):
        return [clean(v) for v in x]
    if isinstance(x, (bool, np.bool_)):
        return bool(x)
    if isinstance(x, (int, np.integer)):
        return int(x)
    if isinstance(x, (float, np.floating)):
        return round(float(x), 10)
    return x


def dump(name, out):
    with open(RES / name, "w", encoding="utf-8") as f:
        json.dump(clean(out), f, ensure_ascii=False, indent=1)


def wcsv(path, head, rows):
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, lineterminator="\n"); w.writerow(head)
        for r in rows:
            w.writerow([round_half_up(v, 4) if isinstance(v, (float, np.floating)) else v for v in r])
    with open(path, encoding="utf-8", newline="") as f:
        assert {len(r) for r in csv.reader(f)} == {len(head)} and len(set(head)) == len(head)


def fix(v, nd=2):
    """図の中の数字。小数の桁をそろえる"""
    return f"{round_half_up(v, nd):.{nd}f}"


def check_field():
    got = rounded(field_check())
    assert got == FIELD_EXPECTED, "共通の場の確かめの値が合わない"
    return {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}


def spread(rows, key):
    """作り直しの、いちばん小さい値と大きい値"""
    v = [key(r) for r in rows]
    return min(v), max(v)


def many_days(k=1, q=0, days=DAYS, form="even", top=.80, points=None, shape="cylinder", thick=THICK, **kw):
    """日ごとの（見上げた割合の点の数、真上から見た割合%、見込みの割合）。見上げた割合は、点の数のまま返す"""
    rng = np.random.default_rng([seed_of(3764, q), k]); u = rng.random(days)
    p = {"even": u, "ends": (1 - np.cos(np.pi * u)) / 2, "middle": np.where(u < .5, np.sqrt(u / 2), 1 - np.sqrt((1 - u) / 2))}[form] * (top - .05) + .05
    S, M = [], []
    for z in range(0, days, 2000):
        c = draw_clouds(rng, 2000, p[z:z + 2000], **kw); sky = look_up(c, 2000, points, thick=thick, shape=shape)
        S.append(sky.sum(axis=(1, 2)) / sky[0].size * 100); M.append(map_pct(c, 2000, step=.5))
    return np.concatenate(S), np.concatenate(M), p * 100


def written(S, low, high):
    """見上げた割合が low% 以上 high% 未満の日（境の点の数の丸めの誤差をよける）"""
    return (S >= low - 1e-9) & (S < high - 1e-9)


def story(M, pick):
    m = M[pick]
    return {"days": int(pick.sum()), "true": mean_band(m), "q10": q_inv(m, .1), "q50": q_inv(m, .5), "q90": q_inv(m, .9), "sd": m.std(ddof=1), "true45up": pct(m >= 45), "true50up": pct(m >= 50)}


def main():
    out = {"field_check": check_field()}
    S, M, P = many_days(); half = written(S, 45, 55); m = out["main"] = story(M, half)
    m["seen_mean"] = S[half].mean(); out["all_days"] = {"seen": S.mean(), "map": M.mean()}
    out["by_written"] = {"%d割" % w: story(M, written(S, w * 10 - 5, w * 10 + 5)) for w in (3, 5, 7)}
    out["narrow_48_52"] = story(M, written(S, 48, 52))
    t = (M >= 45) & (M < 55); out["map_half"] = {"days": int(t.sum()), "seen": mean_band(S[t]), "written_half_pct": pct(half[t])}
    rem = [story(*(lambda a: (a[1], written(a[0], 45, 55)))(many_days(q=q))) for q in range(1, 6)]
    out["remake_range"] = {"true": spread(rem, lambda r: r["true"][0]), **{k: spread(rem, lambda r: r[k]) for k in ("q10", "q90", "days")}, "true45up": spread(rem, lambda r: r["true45up"][0])}
    todo = [("両端の日が多い", 2, dict(form="ends")), ("真ん中の日が多い", 3, dict(form="middle")), ("5〜95%に広げる", 4, dict(top=.95)),
            ("上下左右のまるい雲", 1, dict(days=10000, shape="egg")), ("雲の大きさ2倍", 1, dict(days=10000, half_x=17.4, rmin=.6, rmax=2.4)), ("雲の大きさ半分", 1, dict(days=10000, rmin=.15, rmax=.6)), ("厚みがほとんどない雲（0.05km）", 1, dict(days=10000, thick=.05))]
    modes = [("主な場", m)]; out["modes_seen_all"] = {}
    for name, k, kw in todo:
        a = many_days(k, **kw); modes.append((name, story(a[1], written(a[0], 45, 55)))); out["modes_seen_all"][name] = [a[0].mean(), a[1].mean()]
        print(name, modes[-1][1]["true"], flush=True)
    out["modes"] = dict(modes)
    out["points_10000"] = {}
    for b, n in ((10, 30), (20, 60), (40, 120)):
        a = many_days(days=10000, points=sky_points(bands=b, turns=n)); r = story(a[1], written(a[0], 45, 55)); out["points_10000"][b * n] = [r["true"][0], r["q10"], r["q90"], r["days"]]
    # 見込みの割合だけから出る分：式で「見上げて半分」になる割合
    a, b = .01, .9
    for _ in range(40):
        c = (a + b) / 2; a, b = (c, b) if formula_sky(cover=c) < 50 else (a, c)
    out["formula_cover_seen_half"] = 100 * a
    dump("a3764_main.json", out)
    wcsv(RES / "by_written.csv", ["書いた割合", "日の数_日", "真上から見た割合の平均_%", "平均の幅の下", "平均の幅の上", "10%点", "真ん中", "90%点"], [(k, r["days"], *r["true"], r["q10"], r["q50"], r["q90"]) for k, r in out["by_written"].items()])
    wcsv(RES / "modes.csv", ["場", "半分と書いた日_日", "真上から見た割合の平均_%", "平均の幅の下", "平均の幅の上", "10%点", "90%点", "真上でも45%以上の日_%"], [(k, r["days"], *r["true"], r["q10"], r["q90"], r["true45up"][0]) for k, r in modes])
    wcsv(DATA / "days.csv", ["日", "見込みの割合_%", "見上げた割合_%", "真上から見た割合_%"], [(i + 1, float(P[i]), float(S[i]), float(M[i])) for i in range(DAYS)])

    # ---- 図1：半分と書いた日の、真上から見た割合 ----
    from matplotlib.patches import Patch
    fig, axes = plt.subplots(1, 2, figsize=(10.6, 4.6), gridspec_kw=dict(width_ratios=[1, 1.15])); ax = axes[0]
    ax.axhspan(45, 55, color=BLUE, alpha=.22, lw=0, label="見上げて「半分」と書いた日"); ax.scatter(M[::5], S[::5], s=5, color=LIGHT, label="1日（5日に1日だけ描いた）"); ax.plot([0, 100], [0, 100], color=INK, ls=":", lw=1, label="2つの割合が同じ線")
    ax.set_xlim(0, 100); ax.set_ylim(0, 100); ax.set_aspect("equal"); ax.set_xlabel("真上から見た割合（%）"); ax.set_ylabel("見上げた割合（空の%）"); ax.legend(frameon=False, fontsize=8.5, loc="lower right"); ax.set_title("見上げた割合と、真上から見た割合", fontsize=12)
    ax = axes[1]; h = M[half]; bins = np.arange(0, 101, 5); n = np.histogram(h, bins)[0] / len(h) * 100
    ax.bar(bins[:-1] + 2.5, n, width=4.6, color=GREEN, label="日の割合"); top = n.max()
    ax.axvline(h.mean(), color=INK, lw=1.8, label="平均%s%%" % fix(h.mean())); ax.plot([m["q10"], m["q90"]], [top * 1.08] * 2, "|-", color=INK, lw=1.4, ms=10, label="真ん中の8割の日"); ax.text(m["q10"] - 1.5, top * 1.08, "%s〜%s%%" % (fix(m["q10"], 1), fix(m["q90"], 1)), ha="right", va="center", fontsize=9)
    ax.axvspan(45, 55, color=BLUE, alpha=.22, lw=0, label="書いた割合（45〜55%）"); ax.set_xlim(0, 100); ax.set_ylim(0, top * 1.2); ax.set_xlabel("真上から見た割合（%）"); ax.set_ylabel("日の割合（%）"); ax.legend(frameon=False, fontsize=9, loc="upper right", bbox_to_anchor=(1.03, .93)); ax.set_title("「半分」と書いた%s日の、真上から見た割合" % format(m["days"], ","), fontsize=12)
    fig.tight_layout(); save(fig, "a3764_half_days.png", SRC + "。20,000日。日ごとの割合の見込みは5〜80%から均等に引いた")

    # ---- 図2：置き方を変える ----
    fig, ax = plt.subplots(figsize=(9.2, 4.4)); pos = np.arange(len(modes))[::-1]
    for i, (p, (k, r)) in enumerate(zip(pos, modes)):
        ax.plot([r["q10"], r["q90"]], [p, p], color=INK, lw=1.4, marker="|", ms=10, label="真ん中の8割の日" if i == 0 else None); ax.plot(r["true"][0], p, "o", ms=10, color=GREEN if i == 0 else GRAY, label=["平均（主な場）", "平均（置き方を変えた場）"][i] if i < 2 else None)
        ax.text(r["true"][0], p + .22, fix(r["true"][0], 1) + "%", ha="center", fontsize=9.5)
    ax.axvspan(45, 55, color=BLUE, alpha=.22, lw=0, label="書いた割合（45〜55%）"); ax.set_yticks(pos); ax.set_yticklabels([k for k, _ in modes]); ax.set_ylim(-.6, len(modes) - .3); ax.set_xlim(0, 100); ax.set_xlabel("「半分」と書いた日の、真上から見た割合（%）"); ax.legend(frameon=False, fontsize=9, loc="center right"); ax.set_title("日の割合の置き方より、雲の形と大きさで大きく動く", fontsize=12)
    save(fig, "a3764_modes.png", SRC + "。雲の形・大きさ・厚みを変えた4つは10,000日、ほかは20,000日")

    # ---- 図3：逆から見る ----
    fig, ax = plt.subplots(figsize=(8.2, 4.4)); h = S[t]; n = np.histogram(h, bins)[0] / len(h) * 100
    ax.bar(bins[:-1] + 2.5, n, width=4.6, color=BLUE, label="日の割合"); ax.axvline(h.mean(), color=INK, lw=1.8, label="平均%s%%" % fix(h.mean())); ax.axvspan(45, 55, color=GREEN, alpha=.25, lw=0, label="真上から見た割合（45〜55%）")
    ax.set_xlim(0, 100); ax.set_ylim(0, n.max() * 1.15); ax.set_xlabel("見上げた割合（空の%）"); ax.set_ylabel("日の割合（%）"); ax.legend(frameon=False, fontsize=9, loc="upper left"); ax.set_title("真上から見て半分の%s日を見上げると" % format(len(h), ","), fontsize=12)
    save(fig, "a3764_reverse.png", SRC + "。20,000日のうち、真上から見た割合が45%以上55%未満だった日")


if __name__ == "__main__":
    main()
