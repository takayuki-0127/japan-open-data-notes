"""3980：香りが続くと感じる線が上がる鼻で、香る時間が何割になるか"""
import csv, json
from common import *

NO = 3980
SRC = f"出典：作成者が置いた架空の花の香りの場（記事{NO}、場の乱数の種{FIELD_SEED}・場面の乱数の種{NO}）"
AGAIN = [NO * 100 + i for i in range(1, 6)]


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
    got = rounded(field_check())
    out = {"field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}, **out}
    with open(RES / f"a{NO}_main.json", "w", encoding="utf-8") as f: json.dump(tidy(out), f, ensure_ascii=False, indent=1)
    print("共通の場の確かめ", out["field_check"]["all_equal"])


def draw_picks(runs, n=2000):
    """幅のために、通りを引き直す番号"""
    return np.random.default_rng([NO, 1]).integers(0, runs, (n, runs))


def ends(b):
    return [float(np.quantile(b, q)) for q in (.025, .975)]


D4 = (5, 10, 15, 20)          # 答えに使うのは始めの3つ。20mは比べのため
UP, TAU = 3.0, 20.0           # 感じる線は、慣れきると（1＋3）倍。慣れは20秒の速さで動く
SETTINGS = {"向きのゆれ10度": ({}, {"turn": 10.}, LINE), "向きのゆれ35度": ({}, {"turn": 35.}, LINE),
            "風の変わる速さ60秒": ({"change": 60.}, {}, LINE), "かたまりごとの横流れなし": ({}, {"side": 0.}, LINE),
            "1mごとの広がり0.08m": ({}, {"spread": .08}, LINE), "1mごとの広がり0.16m": ({}, {"spread": .16}, LINE),
            "香ると書く線0.01（花の量2倍と同じ）": ({}, {}, .01), "線0.04（花の量半分と同じ）": ({}, {}, .04),
            "刻み0.5秒": ({"dt": .5}, {}, LINE), "刻み0.25秒": ({"dt": .25}, {}, LINE), "0.5秒ごとに半分ずつ放す": ({"dt": .5, "every": .5}, {}, LINE)}


def felt(c, dt=1.0, line=LINE, up=UP, tau=TAU, by="線を超えた", keep=False):
    """慣れる鼻。慣れ（0〜1）は始めが0で、tau 秒の速さで1か0へ近づき、感じる線を（1＋up×慣れ）倍にする。
    その刻みの濃さを読んでから、慣れを動かす。keep なら感じる線も返す"""
    a = np.zeros((c.shape[0], c.shape[2])); h = np.zeros(c.shape, bool); g = 1 - np.exp(-dt / tau); lines = np.zeros(c.shape) if keep else None
    for t in range(c.shape[1]):
        now = line * (1 + up * a); h[:, t] = c[:, t] > now
        if keep: lines[:, t] = now
        if by == "線を超えた": to = c[:, t] > line
        elif by == "自分が香ると感じた": to = h[:, t]
        else: to = np.minimum(c[:, t] / (line * (1 + up)), 1)
        a += g * (to - a)
    return (h, lines) if keep else h


def compare(c, dt=1.0, line=LINE, **k):
    """慣れない鼻・慣れる鼻の香る時間（%）と、その割合（%）"""
    h = (c > line).mean((0, 1)) * 100; s = felt(c, dt, line, **k).mean((0, 1)) * 100
    r = {}
    for i, d in enumerate(D4): r.update({f"{d}m割合": float(100 * s[i] / h[i]), f"{d}m慣れない": float(h[i]), f"{d}m慣れる": float(s[i]), f"{d}m減り": float(h[i] - s[i])})
    return r


def by_loop(x):
    """別の作り：1か所・1通りを、1秒ずつ数だけで進める"""
    a, n, g = 0.0, 0, 1 - np.exp(-1 / TAU)
    for v in x:
        if v > LINE * (1 + UP * a): n += 1
        a = a + (1 - a) * g if v > LINE else a - a * g
    return n


def main():
    air = make_air(NO); c = smell(air, downwind(D4)); h = c > LINE; s, lines = felt(c, keep=True); pick = draw_picks(RUNS); rows, out = [], {}
    b = 100 * s.mean(1)[pick].mean(1) / h.mean(1)[pick].mean(1); base = compare(c); each = lambda q, i: 100 * q[:, :, i].mean(1)
    for i, d in enumerate(D4):
        first = lambda q: q[:, :60, i].mean(); last = lambda q: q[:, -60:, i].mean(); ok = h[:, :, i].any(1)
        rows.append({"距離m": d, "慣れない鼻%": base[f"{d}m慣れない"], "慣れる鼻%": base[f"{d}m慣れる"], "割合%": base[f"{d}m割合"], "割合の幅の下": ends(b[:, i])[0], "割合の幅の上": ends(b[:, i])[1],
                     "減ったポイント": base[f"{d}m減り"], "慣れない鼻の±": spread_of(each(h, i))[1], "慣れる鼻の±": spread_of(each(s, i))[1],
                     "通りごとの割合の平均%": float(100 * np.mean(s[ok, :, i].mean(1) / h[ok, :, i].mean(1))),
                     "始めの1分の割合%": float(100 * first(s) / first(h)), "終わりの1分の割合%": float(100 * last(s) / last(h)),
                     "線を超えた秒の濃さの真ん中": float(np.median(c[:, :, i][h[:, :, i]])), "線を超えた秒のうち4倍の線も超えた%": pct(c[:, :, i][h[:, :, i]] > 4 * LINE),
                     "ならした感じる線": float(lines[:, :, i].mean())})
    out["main"] = rows; write_csv(RES / "main.csv", rows)
    out["loop_check"] = {f"{d}m": {"loop": [by_loop(c[r, :, i]) for r in range(5)], "fast": [int(q) for q in s[:5, :, i].sum(1)]} for i, d in enumerate(D4)}
    minute = [{"分": m + 1, **{f"{d}m": float(100 * s[:, m * 60:m * 60 + 60, i].mean() / h[:, m * 60:m * 60 + 60, i].mean()) for i, d in enumerate(D4)}} for m in range(20)]
    write_csv(DATA / "by_minute.csv", minute)
    again = [{"種": q, **compare(smell(make_air(q), downwind(D4)))} for q in AGAIN]
    out["remake"] = {k: {"values": [r[k] for r in again], "mean": float(np.mean([r[k] for r in again]))} for k in list(again[0])[1:]}

    ways = [{"慣れの決め方": f"線が最大{1+u:g}倍", "最大の倍率": f"{1+u:g}", **compare(c, up=u)} for u in (.5, 1., 2., 3., 5., 10.)]
    ways += [{"慣れの決め方": f"慣れの速さ{t:g}秒", "最大の倍率": "4", **compare(c, tau=t)} for t in (5., 120.)]
    ways += [{"慣れの決め方": "自分が香ると感じた秒だけ慣れる", "最大の倍率": "4", **compare(c, by="自分が香ると感じた")}, {"慣れの決め方": "濃さに合わせて慣れる（線の4倍で1）", "最大の倍率": "4", **compare(c, by="濃さに合わせる")}]
    out["ways"] = ways; write_csv(RES / "ways.csv", ways)
    sets = [{"変えた決まり": "もと", **base}]
    for name, (draw, kw, line) in SETTINGS.items():
        a = make_air(NO, **draw) if draw else air; e = c if not draw and not kw else smell(a, downwind(D4), **kw); sets.append({"変えた決まり": name, **compare(e, a["dt"], line)})
    out["settings"] = sets; write_csv(RES / "settings.csv", sets)
    small = [min((5, 10, 15), key=lambda d: r[f"{d}m割合"]) for r in ways + sets]; drop = [max((5, 10, 15), key=lambda d: r[f"{d}m減り"]) for r in ways + sets]
    out["lowest_share_place"] = {"割合がいちばん低い所": sorted(set(small)), "15mの減ったポイントがいちばんでない決まり": [r.get("変えた決まり") or r["慣れの決め方"] for r, q in zip(ways + sets, drop) if q != 15]}
    figures(c, h, s, lines, out, ways); finish(out)


def figures(c, h, s, lines, out, ways):
    k = 1; a, b = h[:, :, k].mean(1), s[:, :, k].mean(1); a5, b5 = h[:, :300, k].mean(1), s[:, :300, k].mean(1)
    i = int(np.argmin(np.abs(a - a.mean()) + np.abs(b - b.mean()) + np.abs(a5 - a.mean()) + np.abs(b5 - b.mean()))); out["shown_run"] = i + 1
    fig, ax = plt.subplots(figsize=(9.4, 4.8)); t = np.arange(1, 301); x = c[i, :300, k]
    ax.plot(t, x, color=BLUE, lw=1.3, label="濃さ"); ax.axhline(LINE, color=BROWN, ls=":", lw=1.8, label="香ると書く線（慣れない鼻）"); ax.plot(t, lines[i, :300, k], color=ORANGE, lw=2, label="慣れる鼻の感じる線")
    ax.set_ylim(0, x.max() / .82); ax.set_xlim(0, 300); top = ax.get_xaxis_transform()
    for y, q, col, name in ((.93, h[i, :300, k], LIGHT, "慣れない鼻"), (.86, s[i, :300, k], ORANGE, "慣れる鼻")):
        ax.fill_between(t, y, y + .05, where=q, step="mid", color=col, transform=top, lw=0); ax.text(303, y + .025, name, transform=top, va="center", fontsize=9.5)
    ax.set_xlabel("数え始めてからの秒数"); ax.set_ylabel("濃さ（木が1秒に放す量を1とした、1立方mあたり）", fontsize=10); ax.legend(frameon=False, ncol=3, fontsize=9.5, loc="upper center", bbox_to_anchor=(.5, -.13))
    ax.set_title(f"風下10m：香りが続くと感じる線が上がる（平均に近い{i+1}通り目の始めの5分）", fontsize=12.5); save(fig, f"a{NO}_one_run.png", SRC, y=-.08)

    rows = out["main"][:3]; fig, ax = plt.subplots(figsize=(7.8, 4.8)); p = np.arange(3)
    ax.bar(p - .19, [r["慣れない鼻%"] for r in rows], .36, color=BLUE, label="慣れない鼻"); ax.bar(p + .19, [r["慣れる鼻%"] for r in rows], .36, color=ORANGE, label="慣れる鼻（感じる線が最大4倍）")
    for u, r in zip(p, rows):
        ax.text(u - .19, r["慣れない鼻%"] + 1.2, f"{round_half_up(r['慣れない鼻%'], 1):.1f}%", ha="center", fontsize=10); ax.text(u + .19, r["慣れる鼻%"] + 1.2, f"{round_half_up(r['慣れる鼻%'], 1):.1f}%", ha="center", fontsize=10)
    ax.set_xticks(p, [f"風下{r['距離m']}m\n（慣れない鼻の{round_half_up(r['割合%'] / 10, 1):.1f}割）" for r in rows]); ax.set_ylim(0, 100); ax.set_ylabel("香る時間（%）"); ax.legend(frameon=False, loc="upper right")
    ax.set_title("この慣れ方では、割合で見て15mがいちばん減る"); save(fig, f"a{NO}_main.png", SRC)

    fig, ax = plt.subplots(figsize=(8.2, 5)); style = {"1.5": "-", "2": "--", "3": "-.", "4": "-", "6": ":", "11": (0, (1, 3))}
    for r in ways[:6]:
        m = r["最大の倍率"]; y = [r[f"{d}m割合"] for d in (5, 10, 15)]; ax.plot((5, 10, 15), y, "o", ls=style[m], color=ORANGE if m == "4" else GRAY, lw=2.6 if m == "4" else 1.8)
        ax.text(15.3, y[-1] + {"6": 3.5, "11": -.7}.get(m, 0), f"最大{m}倍" + ("（もと）" if m == "4" else ""), va="center", fontsize=10, color=ORANGE if m == "4" else INK)
    ax.set_xlim(4.3, 17.6); ax.set_xticks((5, 10, 15), ["風下5m", "風下10m", "風下15m"]); ax.set_ylim(-5, 103); ax.set_ylabel("慣れる鼻の香る時間（慣れない鼻を100として）")
    ax.set_title("何割になるかは、感じる線が何倍まで上がるかで大きく動く"); save(fig, f"a{NO}_strength.png", SRC)


if __name__ == "__main__":
    main()
