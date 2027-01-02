"""3976 香った瞬間に風の来る方を向くと、左右20度の中に花の木がある割合"""
import csv, json, math
from common import *

NO = 3976
SRC = f"出典：作成者が置いた架空の場（記事{NO}、乱数の種 {NO}）"
SPOTS = (5, 10, 20, 25)
PAST = (1, 5, 10, 20, 30, 40, 60)
r2 = lambda v: round_half_up(v, 2)
r4 = lambda v: round_half_up(v, 4)


def write_csv(path, head, rows):
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f, lineterminator="\n"); w.writerow(head); w.writerows(rows)
    with open(path, newline="", encoding="utf-8") as f:
        assert len({len(r) for r in csv.reader(f)}) == 1


def past_mean(air, sec, turn=TURN):
    """その秒を入れて、直前 sec 秒の風の向きの平均（数える時間だけ）"""
    full, _ = wind(air, turn=turn); q = int(round(sec / air["dt"])); n = full.shape[1] - int(round(air["life"] / air["dt"]))
    s = np.cumsum(np.hstack([np.zeros((len(full), 1)), full]), axis=1); return ((s[:, q:] - s[:, :-q]) / q)[:, -n:]


def look(c, air, line=LINE, turn=TURN, edge=20):
    """立つ所ごとの、香った秒・香らない秒に木が左右 edge 度の中にある%。直前20秒をならした向きでも出す"""
    d, _ = wind_now(air, turn=turn); near = np.abs(d) < edge; slow = np.abs(past_mean(air, 20, turn)) < edge; out = {"any_time": r4(pct(near)), "any_time_past20": r4(pct(slow))}
    for k, m in enumerate(SPOTS):
        h = c[:, :, k] > line; out[f"{m}m"] = {"scent": r4(pct(near[h])), "no_scent": r4(pct(near[~h])), "scent_past20": r4(pct(slow[h]))}
    return out


def redraw(h, near):
    """香った秒を全部合わせた割合を、通りを引き直した95%の幅つきで。通りごとの割合の平均も"""
    a, b = (h & near).sum(1), h.sum(1); i = np.random.default_rng(1).integers(0, len(b), (2000, len(b))); q = 100 * a[i].sum(1) / b[i].sum(1); ok = b > 0
    return {"pooled": r4(100 * a.sum() / b.sum()), "low": r4(np.quantile(q, .025)), "high": r4(np.quantile(q, .975)), "mean_of_runs": r4(100 * np.mean(a[ok] / b[ok]))}


def main():
    got = rounded(field_check()); P = downwind(SPOTS); air = make_air(NO); c = smell(air, P); res = {"もと": look(c, air)}
    many, extra = [], [[], []]
    for i in range(1, 6):
        a = make_air(NO * 100 + i); k = smell(a, P); many.append(look(k, a)); extra[0].append(k > LINE); extra[1].append(np.abs(wind_now(a)[0]) < 20)
    H, N = np.concatenate(extra[0]), np.concatenate(extra[1])
    remake = {f"{m}m": {"low": min(o[f"{m}m"]["scent"] for o in many), "high": max(o[f"{m}m"]["scent"] for o in many), "from_1000_runs": redraw(H[:, :, k], N)} for k, m in enumerate(SPOTS)}
    remake["any_time"] = {"low": min(o["any_time"] for o in many), "high": max(o["any_time"] for o in many), "from_1000_runs": r4(pct(N))}
    for line, name in ((.01, "香ると書く線0.01（花の量2倍と同じ）"), (.04, "線0.04（花の量半分と同じ）")): res[name] = look(c, air, line)
    for name, kw in (("向きのゆれ10度", {"turn": 10.}), ("向きのゆれ35度", {"turn": 35.}), ("横流れなし", {"side": 0.}), ("1mごとの広がり0.08m", {"spread": .08})):
        res[name] = look(smell(air, P, **kw), air, turn=kw.get("turn", TURN))
    for name, dr in (("風の変わる速さ10秒", {"change": 10.}), ("風の変わる速さ60秒", {"change": 60.}), ("刻み0.5秒", {"dt": .5}), ("刻み0.25秒", {"dt": .25})):
        a = make_air(NO, **dr); res[name] = look(smell(a, P), a)
    deg, _ = wind_now(air); h = c > LINE; near = np.abs(deg) < 20; main_ = {f"{m}m": redraw(h[:, :, k], near) for k, m in enumerate(SPOTS)}
    width = {str(e): {"any_time": r4(pct(np.abs(deg) < e)), **{f"{m}m": r4(pct((np.abs(deg) < e)[h[:, :, k]])) for k, m in enumerate(SPOTS)}} for e in (10, 20, 30, 45)}
    past = {}
    for s in PAST:
        b = np.abs(past_mean(air, s)) < 20; past[str(s)] = {"any_time": r4(pct(b)), **{f"{m}m": redraw(h[:, :, k], b) for k, m in enumerate(SPOTS)}}
    json.dump({"no": NO, "field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}, "runs": RUNS, "minutes": MINUTES, "within_20_main": main_, "formula_any_time": r4(100 * math.erf(20 / TURN / math.sqrt(2))),
               "by_setting": res, "remake": remake, "other_widths": width, "past_seconds": past}, open(RES / f"a{NO}_main.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    write_csv(RES / "by_setting.csv", ["置き方", *(f"{m}mの{w}" for m in SPOTS for w in ("香った秒%", "香らない秒%", "香った秒に直前20秒をならすと%")), "いつでも%", "いつでも直前20秒をならすと%"],
              [[n, *(o[f"{m}m"][w] for m in SPOTS for w in ("scent", "no_scent", "scent_past20")), o["any_time"], o["any_time_past20"]] for n, o in res.items()])
    write_csv(DATA / "within_20_by_past_seconds.csv", ["ならす秒数", *(f"{m}mで香った秒%" for m in SPOTS), "いつでも%"], [[s, *(o[f"{m}m"]["pooled"] for m in SPOTS), o["any_time"]] for s, o in past.items()])

    # 図1：香った秒に、風が何度それていたか
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.4), sharey=True); B = np.arange(-70, 71, 5)
    for ax, k, m in ((axes[0], 0, 5), (axes[1], 2, 20)):
        n = deg.size / 100; ax.axvspan(-20, 20, color=GRAY, alpha=.18, lw=0); ax.hist(deg.ravel(), B, weights=np.full(deg.size, 1 / n), histtype="step", color=BLUE, lw=1.8, label="全部の秒")
        g = deg[h[:, :, k]]; ax.hist(g, B, weights=np.full(g.size, 1 / n), color=ORANGE, alpha=.85, label="香った秒"); ax.set_title(f"風下{m}m：香った秒の約{round_half_up(main_[f'{m}m']['pooled'], 0):g}%が左右20度の中", fontsize=12); ax.set_xlabel("風の来る方と木の向きとの差（度）")
    axes[0].set_ylabel("全部の秒のうちの%"); axes[0].set_ylim(0, 14); axes[0].legend(frameon=False, fontsize=9, loc="upper left"); axes[0].text(0, 12.9, "左右20度", ha="center", fontsize=9)
    save(fig, f"a{NO}_wind_when_scented.png", SRC + "。200通り、5度ごと", y=-0.04)

    # 図2：置き方で、5m と20m の並びが入れかわる
    names = ["もと", "向きのゆれ10度", "向きのゆれ35度", "風の変わる速さ10秒", "風の変わる速さ60秒", "横流れなし", "1mごとの広がり0.08m"]; fig, ax = plt.subplots(figsize=(8.8, 4.8))
    for i, n in enumerate(names):
        o = res[n]; y = len(names) - 1 - i; a, b, z = o["5m"]["scent"], o["20m"]["scent"], o["any_time"]; ax.plot([min(a, b, z), max(a, b, z)], [y, y], color=GRAY, lw=1, zorder=1)
        ax.plot(a, y, "o", color=ORANGE, ms=9, label="風下5mで香った秒" if i == 0 else None); ax.plot(b, y, "o", mfc="white", mec=ORANGE, mew=2, ms=9, label="風下20mで香った秒" if i == 0 else None); ax.plot(z, y, "|", color=BLUE, ms=16, mew=2.5, label="いつでも" if i == 0 else None)
    ax.set_yticks(range(len(names))); ax.set_yticklabels(["主な場" if n == "もと" else n for n in names][::-1]); ax.set_xlim(0, 100); ax.set_ylim(-.6, len(names) - .4); ax.set_xlabel("風の来る方の左右20度に木がある秒（%）"); ax.legend(frameon=False, loc="lower left", fontsize=9, markerscale=.7)
    ax.set_title("5mと20mのどちらが高いかは、置き方で入れかわる"); save(fig, f"a{NO}_by_setting.png", SRC + "。200通りの香った秒を合わせた割合", y=-0.04)

    # 図3：直前何秒をならすか
    fig, ax = plt.subplots(figsize=(8.6, 4.8)); X = np.arange(len(PAST))
    for m, ls, mk in ((5, "-", "o"), (10, "--", "s"), (20, ":", "^")):
        v = [past[str(s)][f"{m}m"]["pooled"] for s in PAST]; ax.plot(X, v, color=ORANGE, ls=ls, marker=mk, lw=2, label=f"風下{m}mで香った秒")
    ax.plot(X, [past[str(s)]["any_time"] for s in PAST], color=BLUE, marker="|", ms=10, lw=1.8, label="いつでも")
    ax.set_xticks(X); ax.set_xticklabels(["その秒だけ", *(f"{s}秒" for s in PAST[1:])]); ax.set_ylim(0, 105); ax.set_xlabel("風の来る方を、直前何秒でならすか"); ax.set_ylabel("左右20度に木がある秒（%）"); ax.legend(frameon=False, loc="lower right")
    ax.set_title("風下20mで香った秒は、直前20〜30秒の風をならすと木に近い（主な場）"); save(fig, f"a{NO}_past_seconds.png", SRC + "。200通りの香った秒を合わせた割合", y=-0.04)
    print(got == FIELD_EXPECTED)
    for k, v in json.load(open(RES / f"a{NO}_main.json")).items():
        if k != "field_check": print(k, json.dumps(v, ensure_ascii=False))


if __name__ == "__main__":
    main()
