"""3736 丸さで並べた順と、長さと幅の比で並べた順とで、前後が逆になる石の組は、磨く前と120回当たったあととで何%ずつなのか？（石の角の取れ方）

でたらめな形の石の断面を200個ずつ50かご、300回まで磨き、2つの順で前後が逆になる組の割合を数える。乱数の種は、形と当たる向きが 3729。
"""
import csv, json, math, time
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from common import *

NO = 3736
SRC = "出典：作成者が置いた架空のデータ（記事3736。架空の石の断面、乱数の種 3729）"
N = BASKETS * STONES
REMAKE = [1, 2, 3, 4, 5]                                       # 作り直し5通り（場の種 372901〜372905）
RULES = [("①欠け0.1%", dict(scale=.5)), ("②欠け0.4%", dict(scale=2)), ("③面が5つ", dict(faces=5)), ("④面が9つ", dict(faces=9)),
         ("⑤2割の回は面ごと欠ける", dict(flat=.2)), ("⑥そのときの広さの0.2%", dict(rest=True))]
FINER = [("0.2%（主な場）", {}), ("0.1%", dict(scale=.5)), ("0.05%", dict(scale=.25))]   # 欠けを細かくした場


def check_field():
    got = rounded(field_check())
    assert got == FIELD_EXPECTED, "共通の場の確かめの値が合わない"
    return {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}


def clean(x):
    """json に書ける形にする（小数は小数10桁で切りそろえる）"""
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
    """小数4桁で書き、読み直して全部の行の列の数が同じことを確かめる"""
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, lineterminator="\n"); w.writerow(head)
        for r in rows:
            w.writerow([round_half_up(v, 4) if isinstance(v, (float, np.floating)) else v for v in r])
    with open(path, encoding="utf-8", newline="") as f:
        assert {len(r) for r in csv.reader(f)} == {len(head)} and len(set(head)) == len(head)


def fix(v, nd=1):
    """図の中の数字。小数の桁をそろえる"""
    return f"{round_half_up(v, nd):.{nd}f}"


def seed_of(k):
    """場の種。k＝0 は主な場、1〜5 は作り直し"""
    return FIELD_SEED * 100 + k if k else FIELD_SEED


def own_seed(k):
    """この場面だけで使う乱数の種"""
    return NO * 100 + k if k else NO


def world(k=0, faces=FACES, **_):
    return random_stones(N, seed=seed_of(k), faces=faces)


def lack(p):
    """円に足りない分（100−丸さ）の、かごごとの平均"""
    return basket_mean(100 - roundness(*p))


def span(vs):
    return [min(vs), max(vs)]


# ---- 照らし合わせ用の素朴な作り：1個ずつ、線の深さを二分法で探して切る ----
def _clip(p, c, s, t):
    o = []
    for i in range(len(p)):
        a, b = p[i], p[(i + 1) % len(p)]; ha = a[0] * c + a[1] * s - t; hb = b[0] * c + b[1] * s - t
        if ha <= 0:
            o.append(a)
        if ha < 0 < hb or hb < 0 < ha:
            q = ha / (ha - hb); o.append((a[0] + q * (b[0] - a[0]), a[1] + q * (b[1] - a[1])))
    return o


def _area(p):
    return sum(p[i][0] * p[(i + 1) % len(p)][1] - p[i][1] * p[(i + 1) % len(p)][0] for i in range(len(p))) / 2


def _around(p):
    return sum(math.dist(p[i], p[(i + 1) % len(p)]) for i in range(len(p)))


def _round(p):
    return 400 * math.pi * _area(p) / _around(p) ** 2


def _cut(p, angle, cut):
    c, s = math.cos(angle), math.sin(angle); a0 = _area(p); hs = [x * c + y * s for x, y in p]; lo, hi = min(hs), max(hs)
    for _ in range(60):
        m = (lo + hi) / 2
        if a0 - _area(_clip(p, c, s, m)) > cut:
            lo = m
        else:
            hi = m
    return _clip(p, c, s, (lo + hi) / 2)


MARKS = (0, 30, 60, 90, 120, 150, 180, 200, 220, 240, 260, 280, 300)
SOME = (0, 120, 200, 300)
SKIPS = (0, .1, .5, 1)                                          # 丸さの差がこれ以内（ポイント）の組を外す


def go(k=0, scale=1, flat=0.0, rest=False, faces=FACES, marks=SOME):
    """marks は0.2%の回数で書く（欠けを細かくした場では、同じ重さの所を見る）"""
    m = {t: round(t / scale) for t in marks}
    _, kept = tumble(world(k, faces), [CHIP * scale] * max(m.values()), seed=seed_of(k), flat=flat, rest=rest, marks=tuple(m.values()))
    return {t: kept[i] for t, i in m.items()}


def scores(p):
    """かご×石の、丸さと、長さと幅の比"""
    return roundness(*p).reshape(-1, STONES), slimness(*p).reshape(-1, STONES)


def flips(sc, skip=0.0):
    """かごごとの、2つの順で前後が逆になる組の割合（%）。丸さは大きいほど上、比は小さいほど上"""
    i, j = np.triu_indices(STONES, 1); o = []
    for x, y in zip(*sc):
        d = x[i] - x[j]; ok = np.abs(d) > skip; o.append(((d * (y[i] - y[j])) > 0)[ok].mean() * 100)
    return np.array(o)


def gap_table(sc):
    """丸さの差の大きさごとの、全部の組に占める割合と、逆になる割合（%）"""
    i, j = np.triu_indices(STONES, 1); d = np.abs(sc[0][:, i] - sc[0][:, j]).ravel(); f = ((sc[0][:, i] - sc[0][:, j]) * (sc[1][:, i] - sc[1][:, j]) > 0).ravel(); rows = []
    for lo, hi in ((0, .5), (.5, 1), (1, 2), (2, 1000)):
        m = (d > lo) & (d <= hi) if lo else d <= hi; rows.append({"from": lo, "to": hi, "share_of_pairs": float(m.mean() * 100), "flipped": float(f[m].mean() * 100), "share_of_flipped": float((m & f).sum() / f.sum() * 100)})
    return rows


def summary(m):
    f = {t: flips(scores(p)) for t, p in m.items()}
    return {t: mean_band(x) for t, x in f.items()} | {"diff": mean_band(f[0] - f[120]), "back": mean_band(f[300] - f[200]), "baskets_down": int((f[0] > f[120]).sum()), "baskets_back": int((f[300] > f[200]).sum())}


def naive_check(sc0, sc1):
    """別の数え方：丸さの順に並べ、比の並びの中で、順が入れちがう組を1つずつ数える（かご3つ）"""
    out = []
    for sc in (sc0, sc1):
        g = flips(sc)
        for b in range(3):
            y = [float(sc[1][b][i]) for i in np.argsort(-sc[0][b])]; c = sum(1 for i in range(STONES) for j in range(i) if y[j] > y[i]); out.append(abs(c / (STONES * (STONES - 1) / 2) * 100 - g[b]))
    ties = sum(int(STONES - len(np.unique(r))) for sc in (sc0, sc1) for a in sc for r in a)
    return {"baskets": 3, "max_gap": max(out), "same": max(out) < 1e-9, "ties": ties}


def main():
    out = {"field_check": check_field()}; m = go(marks=MARKS); sc = {t: scores(p) for t, p in m.items()}; out["naive_check"] = naive_check(sc[0], sc[120]); assert out["naive_check"]["same"], out
    out["pairs_per_basket"] = STONES * (STONES - 1) // 2; f = {t: flips(x) for t, x in sc.items()}
    out["main"] = {t: mean_band(x) for t, x in f.items()}; out["diff"] = mean_band(f[0] - f[120]); out["baskets_down"] = int((f[0] > f[120]).sum()); out["back_200_to_300"] = mean_band(f[300] - f[200]); out["baskets_back"] = int((f[300] > f[200]).sum())
    low = min(f, key=lambda t: f[t].mean()); out["lowest"] = {"hit": low, "flips": mean_band(f[low])}; out["near_lowest"] = {t: mean_band(f[t] - f[low]) for t in (150, 180, 200, 220, 240)}
    out["spread"] = {t: {"round": float(x[0].mean()), "slim": float(x[1].mean()), "sd_round": float(x[0].std()), "sd_slim": float(x[1].std())} for t, x in sc.items()}
    out["skip"] = {t: {q: mean_band(flips(sc[t], q)) for q in SKIPS} for t in (0, 120, 200, 300)}; out["by_gap"] = {t: gap_table(sc[t]) for t in (0, 120, 300)}
    # 上位10個（1かご200個）の顔ぶれの重なり
    out["top10_both"] = {t: mean_band([len(set(np.argsort(-a)[:10]) & set(np.argsort(b)[:10])) for a, b in zip(*sc[t])]) for t in (0, 120, 300)}
    out["finer"] = {n: summary(go(**kw)) for n, kw in FINER}; out["rules"] = {n: summary(go(**kw)) for n, kw in RULES}; out["remake"] = [summary(go(k)) for k in REMAKE]
    R = out["remake"]; out["remake_range"] = {t: span([r[t][0] for r in R]) for t in SOME} | {"diff": span([r["diff"][0] for r in R]), "back": span([r["back"][0] for r in R]), "baskets_down": span([r["baskets_down"] for r in R]), "baskets_back": span([r["baskets_back"] for r in R])}
    # 図2のかご：平均と同じ向き（磨いたあとに逆の組が減った）のかごのうち、番号のいちばん小さいもの
    b = int(np.flatnonzero(f[0] > f[120])[0]); out["picture"] = {"basket": b + 1, "before": float(f[0][b]), "after": float(f[120][b])}
    dump(f"a{NO}_main.json", out)

    wcsv(RES / "by_hits.csv", ["hits", "loss_pct", "flipped_pct", "flipped_low", "flipped_high", "mean_round", "sd_round", "mean_slimness", "sd_slimness"], [[t, 100 * CHIP * t, *out["main"][t], *[out["spread"][t][i] for i in ("round", "sd_round", "slim", "sd_slim")]] for t in MARKS])
    wcsv(RES / "by_gap.csv", ["hits", "round_gap_from", "round_gap_to", "share_of_pairs_pct", "flipped_pct", "share_of_flipped_pct"], [[t, r["from"], r["to"] if r["to"] < 1000 else "", r["share_of_pairs"], r["flipped"], r["share_of_flipped"]] for t, g in out["by_gap"].items() for r in g])
    wcsv(RES / "checks.csv", ["kind", "case", "flipped_0", "flipped_120", "flipped_200", "flipped_300", "down_0_to_120", "down_low", "down_high"],
         [[k, n, *[g[t][0] for t in SOME], *g["diff"]] for k, z in (("欠けの大きさ", out["finer"].items()), ("決まり", out["rules"].items()), ("作り直し", [(str(seed_of(j)), r) for j, r in zip(REMAKE, R)])) for n, g in z])
    wcsv(DATA / "basket_flips.csv", ["basket", *[f"hits_{t}" for t in SOME]], [[i + 1, *[float(f[t][i]) for t in SOME]] for i in range(BASKETS)])

    M = out["main"]; fig, ax = plt.subplots(figsize=(7.4, 4.4)); y = np.array([M[t] for t in MARKS]); ax.fill_between(MARKS, y[:, 1], y[:, 2], color=LIGHT, lw=0); ax.plot(MARKS, y[:, 0], "o-", color=BLUE, lw=2, ms=5)
    for t in (0, 120, low, 300):
        ax.annotate(f"{fix(M[t][0])}%", (t, M[t][0]), xytext=(0, 11), textcoords="offset points", ha="left" if t == 0 else "center", fontsize=11)
    ax.axhline(50, color=INK, ls=":", lw=1.2)
    for n, mk in (("0.1%", "s"), ("0.05%", "^")):
        ax.plot(SOME, [out["finer"][n][t][0] for t in SOME], mk + "--", color=GRAY, lw=1, ms=5)
    ax.set_xlim(-12, 312); ax.set_ylim(0, 56); ax.set_xlabel("0.2%ずつ当たった回数（細かい欠けの場は、同じ重さの所に描く）"); ax.set_ylabel("前後が逆になる組の割合（%）"); ax.set_title("逆の組は磨くと減るが、磨き続けるとまた増える", loc="left")
    ax.legend(handles=[Line2D([], [], color=BLUE, marker="o", label="主な場（1回に0.2%欠ける）"), Patch(color=LIGHT, label="平均の幅"), Line2D([], [], color=GRAY, marker="s", ls="--", label="1回に0.1%欠ける"), Line2D([], [], color=GRAY, marker="^", ls="--", label="1回に0.05%欠ける"), Line2D([], [], color=INK, ls=":", label="2つの順に関わりがないとき（50%）")], frameon=False, fontsize=9, loc="lower left")
    save(fig, f"a{NO}_answer.png", SRC)

    fig, axs = plt.subplots(1, 2, figsize=(9, 4.1))
    for ax, t, n in zip(axs, (0, 120), ("磨く前", "120回後")):
        ax.scatter(sc[t][0][b], sc[t][1][b], s=16, color=LIGHT, ec=BLUE, lw=.6, label="石1個"); ax.set_xlabel("丸さ（%）→ 大きいほど上の順"); ax.set_title(f"{n}：逆の組 {fix(f[t][b])}%", loc="left", fontsize=12); ax.legend(frameon=False, fontsize=9.5, loc="upper right")
    axs[0].set_ylabel("長さと幅の比（下ほど上の順）"); fig.tight_layout()
    save(fig, f"a{NO}_scatter.png", SRC + f"\nかご{b + 1}の200個。逆の組が磨いたあとに減ったかごのうち、番号のいちばん小さいもの。左右で軸の範囲は違う", y=-.01)

    fig, axs = plt.subplots(1, 2, figsize=(9, 4), sharey=True); lab = ["0.5以内", "0.5〜1", "1〜2", "2より大"]
    for ax, t, n in zip(axs, (0, 120), ("磨く前", "120回後")):
        g = out["by_gap"][t]; h = [r["flipped"] for r in g]; ax.bar(range(4), h, .62, color=BLUE, label="逆になる割合")
        for i, r in enumerate(g):
            ax.text(i, h[i] + 1, f"{fix(h[i])}%", ha="center", va="bottom", fontsize=10.5)
        ax.set_xticks(range(4)); ax.set_xticklabels([f"{l}\n（組の{fix(r['share_of_pairs'], 0)}%）" for l, r in zip(lab, g)], fontsize=9.5); ax.set_title(n, loc="left", fontsize=12); ax.set_xlabel("2個の丸さの差（ポイント）"); ax.legend(frameon=False, fontsize=9.5, loc="upper right")
    axs[0].set_ylim(0, 60); axs[0].set_ylabel("前後が逆になる組の割合（%）"); fig.tight_layout()
    save(fig, f"a{NO}_gap.png", SRC, y=-.01)


if __name__ == "__main__":
    main()
