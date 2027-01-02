"""3978：香りが続く1回の長さと、とぎれている1回の長さ（風下5m・15m・25m）"""
import csv, json
from common import *

NO = 3978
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


D3 = (5, 15, 25)
SETTINGS = {"向きのゆれ10度": ({}, {"turn": 10.}, LINE), "向きのゆれ35度": ({}, {"turn": 35.}, LINE),
            "風の変わる速さ10秒": ({"change": 10.}, {}, LINE), "風の変わる速さ60秒": ({"change": 60.}, {}, LINE),
            "かたまりごとの横流れなし": ({}, {"side": 0.}, LINE), "1mごとの広がり0.08m": ({}, {"spread": .08}, LINE),
            "1mごとの広がり0.16m": ({}, {"spread": .16}, LINE), "香ると書く線0.01（花の量2倍と同じ）": ({}, {}, .01)}
BINS = ((1, 2), (3, 5), (6, 10), (11, 20), (21, 40), (41, 80), (81, 1200))


def both(h, dt=1.0):
    """距離ごとの、続く秒・とぎれの秒の平均"""
    r = {}
    for k, d in enumerate(D3):
        on, off = lengths(h[:, :, k])[0], lengths(h[:, :, k], False)[0]
        r[f"{d}m続く"] = float(on.mean() * dt); r[f"{d}mとぎれ"] = float(off.mean() * dt)
    return r


def joined(h, short):
    """short 秒以下のとぎれ（20分の端にかかるものは除く）を、香った秒とみなす"""
    h = h.copy()
    for k in range(h.shape[2]):
        for row in h[:, :, k]:
            b = np.flatnonzero(np.diff(row)) + 1; b = np.r_[0, b, len(row)]
            for u, v in zip(b[1:-2], b[2:-1]):
                if not row[u] and v - u <= short: row[u:v] = True
    return h


def by_loop(h):
    """別の作り：1秒ずつたどって、続いた長さを書き出す"""
    on, off = [], []
    for row in h:
        now, n = bool(row[0]), 0
        for x in row:
            if bool(x) == now: n += 1
            else: (on if now else off).append(n); now, n = bool(x), 1
        (on if now else off).append(n)
    return float(np.mean(on)), float(np.mean(off))


def main():
    air = make_air(NO); c = smell(air, downwind(D3)); h = c > LINE; pick = draw_picks(RUNS); rows, dist, out = [], [], {}
    for k, d in enumerate(D3):
        for name, value in (("続く", True), ("とぎれ", False)):
            n, cut = lengths(h[:, :, k], value); per = np.array([len(lengths(r[None], value)[0]) for r in h[:, :, k]]); sec = (h[:, :, k] == value).sum(1)
            b = sec[pick].sum(1) / per[pick].sum(1)
            rows.append({"距離m": d, "どちら": name, "平均の秒": float(n.mean()), "幅の下": ends(b)[0], "幅の上": ends(b)[1], "真ん中の秒": float(np.median(n)),
                         "回の数": len(n), "1通り20分あたりの回": len(n) / RUNS, "20分の端で切れた割合": pct(cut), "端の回を除いた平均": float(n[~cut].mean()), "2秒以下の割合": pct(n <= 2),
                         "全体の時間の割合": pct(h[:, :, k] == value)})
            dist += [{"距離m": d, "どちら": name, "長さ": f"{u}〜{v}秒" if v < 1200 else f"{u}秒以上", "回の割合": pct((n >= u) & (n <= v))} for u, v in BINS]
    out["main"] = rows; write_csv(RES / "main.csv", rows); write_csv(DATA / "length_share.csv", dist)
    out["ratio_15_over_5"] = {"続く": rows[2]["平均の秒"] / rows[0]["平均の秒"], "とぎれ": rows[3]["平均の秒"] / rows[1]["平均の秒"]}
    out["loop_check"] = {f"{d}m": {"loop": by_loop(h[:20, :, k]), "fast": [float(lengths(h[:20, :, k], v)[0].mean()) for v in (True, False)]} for k, d in enumerate(D3)}
    again = [{"種": s, **both(smell(make_air(s), downwind(D3)) > LINE)} for s in AGAIN]
    names = list(again[0])[1:]; out["remake"] = {n: {"values": [r[n] for r in again], "mean": float(np.mean([r[n] for r in again]))} for n in names}
    out["one_hour_70runs"] = both(smell(make_air(NO, 70, 60), downwind(D3)) > LINE)
    out["joined"] = [{"つなぐ長さ": f"{g}秒以下", **both(joined(h, g))} for g in (2, 5)]

    # 放す間（every）と、動かす・読む刻み（dt）
    fine = []
    for name, dt, every, runs in (("もと", 1., 1., 200), ("刻みだけ細かく", .5, 1., 200), ("刻みだけ細かく", .25, 1., 200),
                                  ("放す間も細かく", 1., 1., 50), ("放す間も細かく", .5, .5, 50), ("放す間も細かく", .25, .25, 50), ("放す間も細かく", .125, .125, 50)):
        g = h if name == "もと" else smell(make_air(NO, runs, dt=dt, every=every), downwind(D3)) > LINE
        r = {"どちら": name, "刻み（秒）": f"{dt:g}", "放す間（秒）": f"{every:g}", "通り": runs, **both(g, dt)}
        for k, d in enumerate(D3): r[f"{d}m香る時間%"] = pct(g[:, :, k])
        off = lengths(g[:, :, 0], False)[0] * dt; r["5mとぎれのうち2秒以下%"] = pct(off <= 2); fine.append(r)
    out["fine"] = fine; write_csv(RES / "fine.csv", fine)

    sets = [{"変えた決まり": "もと", **both(h)}]
    for name, (draw, kw, line) in SETTINGS.items():
        g = smell(make_air(NO, **draw) if draw else air, downwind(D3), **kw) > line
        r = {"変えた決まり": name, **both(g), "25mとぎれが端で切れた割合": pct(lengths(g[:, :, 2], False)[1])}; sets.append(r)
    sets[0]["25mとぎれが端で切れた割合"] = rows[5]["20分の端で切れた割合"]
    out["settings"] = sets; write_csv(RES / "settings.csv", sets)
    figures(c, h, out, again, dist, fine); finish(out)


def figures(c, h, out, again, dist, fine):
    rows = out["main"]; on, off = [r for r in rows if r["どちら"] == "続く"], [r for r in rows if r["どちら"] == "とぎれ"]
    # 1通りを見せる：3か所とも、続く秒・とぎれの秒の平均が全体の平均にいちばん近い通り
    gap = [sum(abs(np.log(lengths(h[i:i + 1, :, k], v)[0].mean() / rows[2 * k + (not v)]["平均の秒"])) if (h[i, :, k] == v).any() else 9 for k in range(3) for v in (True, False)) for i in range(RUNS)]
    i = int(np.argmin(gap)); out["shown_run"] = i + 1
    fig, ax = plt.subplots(3, 1, figsize=(9.2, 6.6), sharex=True); t = np.arange(1, 1201) / 60
    for k, d in enumerate(D3):
        x = ax[k]; x.fill_between(t, 0, 1, where=h[i, :, k], step="mid", color=LIGHT, transform=x.get_xaxis_transform(), lw=0)
        x.plot(t, c[i, :, k], color=BLUE, lw=1); x.axhline(LINE, color=BROWN, ls=":", lw=1.6); x.set_ylim(0, 1.06 * c[i, :, k].max()); x.set_xlim(0, 20)
        x.set_title(f"風下{d}m（香ったのは{len(lengths(h[i:i+1, :, k])[0])}回）", loc="left", fontsize=11.5); x.set_ylabel("濃さ")
    ax[2].text(20.05, LINE, "香ると\n書く線", color=BROWN, va="center", fontsize=9); ax[2].set_xlabel("数え始めてからの時間（分）"); ax[2].set_xticks(range(0, 21, 5))
    fig.suptitle(f"20分のうち香っている秒（水色の帯）。続く・とぎれの長さが\n平均にいちばん近い{i+1}通り目。縦の目盛りは段ごとに違う", fontsize=12, y=1.0); fig.tight_layout()
    save(fig, f"a{NO}_one_run.png", SRC)

    fig, ax = plt.subplots(figsize=(8.2, 4.9))
    for j, (group, col, name) in enumerate(((on, BLUE, "続く1回の長さ"), (off, PURPLE, "とぎれ1回の長さ"))):
        x = np.arange(3) + (j - .5) * .38; ax.bar(x, [r["平均の秒"] for r in group], .34, color=col, label=name)
        for k, r in enumerate(group):
            top = max(r["幅の上"], r["平均の秒"]); ax.plot([x[k]] * 2, [r["幅の下"], r["幅の上"]], color=INK, lw=1.4)
            ax.text(x[k], top + 1.2, f"{round_half_up(r['平均の秒'], 1):.1f}秒", ha="center", fontsize=10.5)
            ax.plot(np.full(5, x[k] + .1), [q[f"{D3[k]}m{r['どちら']}"] for q in again], "o", ms=4, color=GRAY, mec="white", mew=.4)
    ax.plot([], [], "o", color=GRAY, ms=5, label="場を作り直した5通り"); ax.plot([], [], color=INK, lw=1.4, label="平均の95%の幅")
    ax.set_xticks(range(3), [f"風下{d}m" for d in D3]); ax.set_ylabel("1回の長さの平均（秒）"); ax.set_ylim(0, 68); ax.legend(frameon=False, loc="upper left")
    ax.set_title("1秒に1つ放す場では、遠いほど長くなるのはとぎれ")
    save(fig, f"a{NO}_main.png", SRC)

    f = [r for r in fine if r["どちら"] == "放す間も細かく"]; fig, ax = plt.subplots(1, 3, figsize=(10, 4.2), sharey=True); p = np.arange(4)
    for k, d in enumerate(D3):
        for name, col, up in (("続く", BLUE, 1), ("とぎれ", PURPLE, 1)):
            y = [r[f"{d}m{name}"] for r in f]; ax[k].plot(p, y, "o-", color=col, lw=2, label=name)
            for u, v in zip(p, y): ax[k].text(u - .06, v + 2.8, f"{round_half_up(v, 1):.1f}", ha="center", fontsize=9, color=col)
        ax[k].set_xticks(p, [r["放す間（秒）"] for r in f]); ax[k].set_title(f"風下{d}m", fontsize=12); ax[k].set_ylim(0, 78); ax[k].set_xlim(-.35, 3.35); ax[k].set_xlabel("かたまりを放す間（秒）")
    ax[0].set_ylabel("1回の長さの平均（秒）"); ax[0].legend(frameon=False, loc="upper left"); fig.suptitle("5mの「続く秒」は、放す間を細かくするほど延びる（50通り）", fontsize=13, y=1.02)
    save(fig, f"a{NO}_puff_interval.png", SRC, y=-.04)

    fig, ax = plt.subplots(2, 3, figsize=(10.4, 6), sharey=True, sharex=True); lab = [f"{u}〜{v}" if v < 1200 else f"{u}〜" for u, v in BINS]
    for j, (name, col) in enumerate((("続く", BLUE), ("とぎれ", PURPLE))):
        for k, d in enumerate(D3):
            y = [r["回の割合"] for r in dist if r["距離m"] == d and r["どちら"] == name]; ax[j, k].bar(range(7), y, color=col, width=.8); ax[j, k].set_title(f"風下{d}m・{name}", fontsize=11.5)
            for u, v in enumerate(y): ax[j, k].text(u, v + .8, f"{round_half_up(v, 0):.0f}", ha="center", fontsize=9)
            ax[j, k].set_xticks(range(7), lab, rotation=45, fontsize=9)
        ax[j, 0].set_ylabel("回の割合（%）")
    for k in range(3): ax[1, k].set_xlabel("1回の長さ（秒）")
    fig.suptitle("1回の長さの分かれ方：5mのとぎれは2秒以下が多い", fontsize=13); fig.tight_layout()
    save(fig, f"a{NO}_length_share.png", SRC)


if __name__ == "__main__":
    main()
