"""3733 出た角ばかりが当たる石と、平らな面が長さの分だけ当たって面ごと薄く欠ける石とでは、2割軽くなったときの丸さは何ポイント違うのか？（石の角の取れ方）

でたらめな形の石の断面10,000個に、広さの0.2%の欠けを100回当てる。当たる所が、いつもいちばん出た角の場と、まわりの長さの分だけ選ばれた面の場を比べる。面に当たる向きのずれと、2つがまざる割合も変える。乱数の種は、形と当たる向きが 3729、この場面だけのもの（面に当たる向きのずれ）が 3733。
"""
import csv, json, math, time
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from common import *

NO = 3733
SRC = "出典：作成者が置いた架空のデータ（記事3733。架空の石の断面、乱数の種 3729）"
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


TILTS = (0, 1, 5, 10, 20)                                       # 面に直角な向きからのずれ（±度）
MIX = (0, .1, .25, .5, .75, 1.0)                                # 面が当たる回の割合


def go(k=0, flat=0.0, scale=1, rest=False, faces=FACES, marks=(100,), s=None):
    """石を100回（scale で割る）当てる。marks は0.2%の回数で書く"""
    s = s or world(k, faces); T = round(HITS / scale); T = max(T, round(max(marks) / scale))
    end, kept = tumble(s, [CHIP * scale] * T, seed=seed_of(k), flat=flat, rest=rest, marks=tuple(round(m / scale) for m in marks))
    return {m: kept[round(m / scale)] for m in marks}


def tilted(deg, k=0, scale=1, s=None):
    """全部の回で面を選び、面に直角な向きから±deg 度（一様）ずれて当たる。ずれの分だけ、面の一部が浅く欠ける"""
    v, m = s or world(k); ex = np.random.default_rng([own_seed(k), 1])
    for _ in range(round(HITS / scale)):
        u = ex.random((2, len(m)))
        v, m = chip_once(v, m, face_angle(v, m, u[0]) + np.radians(deg) * (2 * u[1] - 1), np.full(len(m), CHIP * scale))
    return v, m


def below(p, s):
    """始めより丸さが下がった石の割合（%）"""
    return float((roundness(*p) < roundness(*s)).mean() * 100)


def corner_vs_flat(k=0, **kw):
    """全部の回が角と、全部の回が面の、2割軽くなったときの丸さと差"""
    s = world(k, kw.get("faces", FACES)); a, b = [go(k, f, s=s, **kw)[100] for f in (0.0, 1.0)]
    x, y = basket_mean(roundness(*a)), basket_mean(roundness(*b))
    return {"start": float(roundness(*s).mean()), "corner": mean_band(x), "flat": mean_band(y), "diff": mean_band(x - y), "flat_below_start_pct": below(b, s)}


def naive_check(n=6):
    """面ごと欠ける場（ずれ0度）と±5度ずれる場を、素朴な作りで切り直して丸さを比べる"""
    out = {}
    for deg in (0, 5):
        s = random_stones(); fast = roundness(*tilted(deg, s=s))[:n]; ex = np.random.default_rng([NO, 1]); us = [ex.random((2, N))[:, :n] for _ in range(HITS)]; gap = 0
        for i in range(n):
            p = [tuple(q) for q in s[0][i]]
            for u in us:
                L = [math.dist(p[j], p[(j + 1) % len(p)]) for j in range(len(p))]; x = u[0, i] * sum(L); j = 0
                while x >= L[j] and j < len(p) - 1:
                    x -= L[j]; j += 1
                e = (p[(j + 1) % len(p)][0] - p[j][0], p[(j + 1) % len(p)][1] - p[j][1])
                g = math.atan2(-e[0], e[1]) + math.radians(deg) * (2 * u[1, i] - 1); p = _cut(p, g, CHIP); p = [q for j, q in enumerate(p) if math.dist(q, p[j - 1]) > 1e-9]
                c, z = math.cos(g), math.sin(g); h = [q[0] * c + q[1] * z for q in p]; top = [j for j in range(len(p)) if h[j] > max(h) - 1e-9]
                j = max(top, key=lambda j: p[j][1] * c - p[j][0] * z); p = p[j:] + p[:j]      # 角の数え始めを、切り口の端にそろえる
            gap = max(gap, abs(_round(p) - fast[i]))
        out[f"tilt{deg}"] = gap
    return {"stones": n, "max_gap_round": out, "all_below_1e-6": max(out.values()) < 1e-6}


def main():
    out = {"field_check": check_field(), "naive_check": naive_check()}; assert out["naive_check"]["all_below_1e-6"], out
    s = world(); r0 = roundness(*s); base = go(marks=(50, 100, 150), s=s); face = go(flat=1.0, marks=(50, 100, 150), s=s); x = basket_mean(roundness(*base[100]))
    out["main"] = {"start": mean_band(basket_mean(r0)), "start_slim": float(slimness(*s).mean()), "corner": mean_band(x), "flat": mean_band(basket_mean(roundness(*face[100]))),
                   "diff": mean_band(x - basket_mean(roundness(*face[100])))}
    out["path"] = {n: {t: {"round": float(roundness(*p).mean()), "slim": float(slimness(*p).mean()), "corners": float(p[1].mean()), "below_start_pct": below(p, s)} for t, p in q.items()} for n, q in (("corner", base), ("flat", face))}
    tilt = {}
    for d in TILTS:
        p = tilted(d, s=s); y = basket_mean(roundness(*p)); tilt[d] = {"round": mean_band(y), "diff": mean_band(x - y), "below_start_pct": below(p, s), "corners": float(p[1].mean())}
    out["tilt"] = tilt
    mix = {}
    for f in MIX:
        p = base[100] if f == 0 else face[100] if f == 1 else go(flat=f, s=s)[100]; y = basket_mean(roundness(*p)); mix[f] = {"round": mean_band(y), "diff": mean_band(x - y), "below_start_pct": below(p, s)}
    out["mix"] = mix
    # 始めの丸さで4つに分ける
    q = np.argsort(np.argsort(r0)) * 4 // N; a, b = roundness(*base[100]), roundness(*face[100])
    out["by_start_quarter"] = [{"start": float(r0[q == i].mean()), "corner": float(a[q == i].mean()), "flat": float(b[q == i].mean())} for i in range(4)]
    # 欠けを細かくする・決まりを変える・作り直す
    out["finer"] = {}
    for n, kw in FINER:
        r = corner_vs_flat(**kw); z = world(); t = tilted(5, scale=kw.get("scale", 1), s=z); h = go(flat=.75, s=z, **kw)[100]
        r |= {"tilt5_round": mean_band(basket_mean(roundness(*t))), "tilt5_below_start_pct": below(t, z), "mix75_round": mean_band(basket_mean(roundness(*h))), "mix75_below_start_pct": below(h, z)}; out["finer"][n] = r
    out["rules"] = {n: corner_vs_flat(**kw) for n, kw in RULES if "flat" not in kw}
    out["remake"] = []
    for k in REMAKE:
        r = corner_vs_flat(k); z = world(k)
        for d in (1, 5, 10, 20):
            p = tilted(d, k, s=z); r[f"tilt{d}_round"] = float(roundness(*p).mean()); r[f"tilt{d}_below_start_pct"] = below(p, z)
        r["mix75_round"] = float(roundness(*go(k, .75, s=z)[100]).mean()); out["remake"].append(r)
    R = out["remake"]; out["remake_range"] = {"start": span([r["start"] for r in R]), "corner": span([r["corner"][0] for r in R]), "flat": span([r["flat"][0] for r in R]), "diff": span([r["diff"][0] for r in R]),
                                              "flat_below_start_pct": span([r["flat_below_start_pct"] for r in R]), "mix75_round": span([r["mix75_round"] for r in R]),
                                              **{f"tilt{d}_{w}": span([r[f"tilt{d}_{w}"] for r in R]) for d in (1, 5, 10, 20) for w in ("round", "below_start_pct")}}
    # 図3の石：角ばかりで丸さが上がり、面ばかりで下がった石のうち、番号のいちばん小さいもの
    one = int(np.flatnonzero((a > r0) & (b < r0))[0]); out["picture"] = {"stone": one + 1, "start": float(r0[one]), "corner": float(a[one]), "flat": float(b[one])}
    dump(f"a{NO}_main.json", out)

    wcsv(RES / "tilt.csv", ["tilt_deg", "round_pct", "round_low", "round_high", "diff_pt", "diff_low", "diff_high", "below_start_pct", "mean_corners"],
         [[d, *v["round"], *v["diff"], v["below_start_pct"], v["corners"]] for d, v in tilt.items()])
    wcsv(RES / "mix.csv", ["flat_share_pct", "round_pct", "round_low", "round_high", "diff_pt", "diff_low", "diff_high", "below_start_pct"],
         [[f * 100, *v["round"], *v["diff"], v["below_start_pct"]] for f, v in mix.items()])
    wcsv(RES / "checks.csv", ["kind", "case", "start_pct", "corner_pct", "flat_pct", "diff_pt", "diff_low", "diff_high", "flat_below_start_pct"],
         [[k, n, v["start"], v["corner"][0], v["flat"][0], *v["diff"], v["flat_below_start_pct"]] for k, g in (("欠けの大きさ", out["finer"].items()), ("決まり", out["rules"].items()), ("作り直し", [(str(seed_of(j)), r) for j, r in zip(REMAKE, R)])) for n, v in g])
    wcsv(DATA / "path.csv", ["hit_place", "hits", "round_pct", "slimness", "mean_corners", "below_start_pct"],
         [[{"corner": "出た角", "flat": "面ごと"}[n], t, v["round"], v["slim"], v["corners"], v["below_start_pct"]] for n, g in out["path"].items() for t, v in g.items()])
    st = float(r0.mean())

    fig, ax = plt.subplots(figsize=(7.6, 4.3)); xs = np.arange(6); vals = [out["main"]["corner"][0]] + [tilt[d]["round"][0] for d in TILTS[::-1]]
    ax.scatter(xs, vals, color=[BLUE] + [ORANGE] * 5, s=90, zorder=3)
    for x1, v in zip(xs, vals):
        ax.annotate(f"{fix(v)}%", (x1, v), xytext=(0, 10 if v > st else -20), textcoords="offset points", ha="center", fontsize=11)
    ax.axhline(st, color=INK, ls=":", lw=1.3); ax.set_xticks(xs); ax.set_xticklabels(["出た角\nだけ"] + [f"面\n±{d}度" for d in TILTS[::-1][:-1]] + ["面\nぴったり"]); ax.set_ylim(84, 98); ax.set_xlim(-.6, 5.6)
    ax.set_ylabel("2割軽くなったときの丸さ（%）\n（軸は84%から）"); ax.set_title("面にほぼぴったり当たる場だけ、丸さが始めより下がる", loc="left")
    ax.legend(handles=[Line2D([], [], color=BLUE, marker="o", ls="", ms=9, label="出た角が当たる"), Line2D([], [], color=ORANGE, marker="o", ls="", ms=9, label="面が当たる（±は当たる向きのずれ）"), Line2D([], [], color=INK, ls=":", label=f"始めの丸さ {fix(st)}%")], loc="upper center", bbox_to_anchor=(.5, -.17), ncol=3, frameon=False, fontsize=9)
    save(fig, f"a{NO}_answer.png", SRC, y=-.13)

    fig, ax = plt.subplots(figsize=(7.2, 4.2)); y = [mix[f]["round"][0] for f in MIX]; ax.plot([f * 100 for f in MIX], y, color=ORANGE, lw=2, zorder=1)
    ax.scatter([f * 100 for f in MIX], y, color=[BLUE] + [ORANGE] * 5, s=48, zorder=2); ax.axhline(st, color=INK, ls=":", lw=1.3)
    for f, v in zip(MIX, y):
        ax.annotate(fix(v), (f * 100, v), xytext=(0, 9 if v > st else -18), textcoords="offset points", ha="center", fontsize=10)
    ax.set_xlim(-5, 106); ax.set_ylim(84, 98); ax.set_xlabel("面ごと欠ける回の割合（%）"); ax.set_ylabel("2割軽くなったときの丸さ（%）\n（軸は84%から）"); ax.set_title("4分の3が面でも、平均の丸さは始めより上がる", loc="left")
    ax.legend(handles=[Line2D([], [], color=BLUE, marker="o", ls="", label="出た角だけ"), Line2D([], [], color=ORANGE, marker="o", label="面の回がまざる"), Line2D([], [], color=INK, ls=":", label=f"始めの丸さ {fix(st)}%")], frameon=False, fontsize=9.5, loc="lower left")
    save(fig, f"a{NO}_mix.png", SRC)

    fig, axs = plt.subplots(1, 3, figsize=(9, 3.6), sharex=True, sharey=True)
    for ax, p, c, t, r in zip(axs, (s, base[100], face[100]), (INK, BLUE, ORANGE), ("始め", "出た角だけ・100回後", "面ごとだけ・100回後"), (r0, a, b)):
        z = p[0][one, :p[1][one]]; z0 = s[0][one, :s[1][one]]; ax.add_patch(plt.Polygon(z0, fill=False, ec=INK, ls=":", lw=1.1)); ax.add_patch(plt.Polygon(z, fc=c if c != INK else "none", ec=c, alpha=.85, lw=1.5))
        ax.set_title(f"{t}\n丸さ {fix(r[one])}%", fontsize=11); ax.set_aspect("equal"); ax.set_xticks([]); ax.set_yticks([]); ax.spines[:].set_visible(False)
    z = s[0][one]; axs[0].set_xlim(z[:, 0].min() - .06, z[:, 0].max() + .06); axs[0].set_ylim(z[:, 1].min() - .06, z[:, 1].max() + .06)
    fig.legend(handles=[Line2D([], [], color=INK, ls=":", label="始めの形"), Patch(color=BLUE, label="出た角だけ"), Patch(color=ORANGE, label="面ごとだけ")], loc="lower center", ncol=3, frameon=False, fontsize=9.5, bbox_to_anchor=(.5, -.04))
    save(fig, f"a{NO}_stone.png", SRC + f"\n石は{one + 1}個め。角だけで丸さが上がり、面だけで下がった石のうち、番号のいちばん小さいもの。縦横の目盛りは同じ", y=-.07)


if __name__ == "__main__":
    main()
