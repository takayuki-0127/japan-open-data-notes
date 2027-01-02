"""3974 短い時間だけ立って、一度も香らない回が何%あるか"""
import csv, json
from common import *

NO = 3974
SRC = f"出典：作成者が置いた架空の場（記事{NO}、乱数の種 {NO}）"
SPOTS = (15, 20, 25)
STAND = (30, 60, 120, 300)
r2 = lambda v: round_half_up(v, 2)
r4 = lambda v: round_half_up(v, 4)


def write_csv(path, head, rows):
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f, lineterminator="\n"); w.writerow(head); w.writerows(rows)
    with open(path, newline="", encoding="utf-8") as f:
        assert len({len(r) for r in csv.reader(f)}) == 1


def silent(h, sec, dt=1.0):
    """sec 秒ずつに切り、一度も香らない回。通り×回×立つ所"""
    q = int(round(sec / dt)); n = h.shape[1] // q * q
    return ~h[:, :n].reshape(len(h), -1, q, h.shape[2]).any(2)


def band(z):
    """通りごとの割合から、平均と幅（%）"""
    return [r4(v) for v in spread_of(100 * z.reshape(len(z), -1).mean(1))]


def rates(h, dt=1.0):
    return {str(d): {"time_pct": band(h[:, :, k]), **{f"{s}s": band(silent(h, s, dt)[:, :, k]) for s in STAND}} for k, d in enumerate(SPOTS)}


def main():
    got = rounded(field_check()); P = downwind(SPOTS)
    air = make_air(NO); c = smell(air, P); h = c > LINE; res = {"もと": rates(h)}
    again = [smell(make_air(NO * 100 + i), P) > LINE for i in range(1, 6)]; every = np.concatenate(again)
    each = [rates(a) for a in again]; whole = rates(every)
    remake = {str(d): {f"{s}s": {"low": min(e[str(d)][f"{s}s"][0] for e in each), "high": max(e[str(d)][f"{s}s"][0] for e in each), "mean_1000": whole[str(d)][f"{s}s"]} for s in STAND} for d in SPOTS}
    res["香ると書く線0.01（花の量2倍と同じ）"] = rates(c > .01); res["線0.04（花の量半分と同じ）"] = rates(c > .04)
    for name, kw in (("向きのゆれ10度", {"turn": 10.}), ("向きのゆれ35度", {"turn": 35.}), ("1mごとの広がり0.08m", {"spread": .08}), ("1mごとの広がり0.16m", {"spread": .16})):
        res[name] = rates(smell(air, P, **kw) > LINE)
    for name, dr in (("風の変わる速さ10秒", {"change": 10.}), ("風の変わる速さ60秒", {"change": 60.}), ("刻み0.5秒", {"dt": .5}), ("刻み0.25秒", {"dt": .25})):
        res[name] = rates(smell(make_air(NO, **dr), P) > LINE, dr.get("dt", 1.0))
    change = {t: (res["もと"] if t == 20 else res[f"風の変わる速さ{t}秒"] if t in (10, 60) else rates(smell(make_air(NO, change=float(t)), P) > LINE)) for t in (5, 10, 20, 40, 60)}
    apart = {f"{d}m": {f"{s}秒": r4(100 * (1 - h[:, :, k].mean()) ** s) for s in STAND} for k, d in enumerate(SPOTS)}   # 1秒ずつ別々に決まると見た式
    # 続けて立つのと、離れた時に1分ずつ立つのと（主な場と、別の種の1,000通り）
    split = {}
    for name, g in (("200通り", h), ("別の種の1,000通り", every)):
        z = silent(g, 60)                                               # 通り×20回×立つ所
        two = z[:, :10] & z[:, 10:]; five = np.stack([z[:, i::4].all(1) for i in range(4)], 1)
        split[name] = {f"{d}m": {"2分続けて": band(silent(g, 120)[:, :, k]), "1分を10分おきに2回": band(two[:, :, k]),
                                 "5分続けて": band(silent(g, 300)[:, :, k]), "1分を4分おきに5回": band(five[:, :, k]),
                                 "1分ずつ別々と見た式・2回": r4(100 * z[:, :, k].mean() ** 2), "1分ずつ別々と見た式・5回": r4(100 * z[:, :, k].mean() ** 5)} for k, d in enumerate(SPOTS)}
    # 始める秒を1秒ずつずらして数える別の数え方（1分）
    cum = np.cumsum(np.concatenate([np.zeros((RUNS, 1, 3), int), h.astype(int)], 1), 1); slide = (cum[:, 60:] - cum[:, :-60]) == 0
    sliding = {f"{d}m": band(slide[:, :, k]) for k, d in enumerate(SPOTS)}
    z = silent(h, 60); per_run = z.sum(1); runs = {f"{d}m": {"香らない1分が1回もない通り": int((per_run[:, k] == 0).sum()), "5回以上ある通り": int((per_run[:, k] >= 5).sum()), "いちばん多い通りの回数": int(per_run[:, k].max())} for k, d in enumerate(SPOTS)}
    json.dump({"no": NO, "field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}, "runs": RUNS, "minutes": MINUTES, "one_minute_stands": RUNS * MINUTES,
               "silent_pct": res, "remake": remake, "by_change_seconds": {str(k): v for k, v in change.items()}, "formula_each_second_apart": apart, "together_or_split": split,
               "sliding_one_minute": sliding, "silent_minutes_per_run": runs}, open(RES / f"a{NO}_main.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    write_csv(RES / "by_setting.csv", ["置き方", "立つ所（m）", "香る時間%", *(f"{s}秒立って一度も香らない%" for s in STAND), "1分の値の幅±"],
              [[n, d, o[str(d)]["time_pct"][0], *(o[str(d)][f"{s}s"][0] for s in STAND), o[str(d)]["60s"][1]] for n, o in res.items() for d in SPOTS])
    write_csv(DATA / "silent_by_change.csv", ["風の変わる速さ（秒）", *(f"{d}mの{w}" for d in SPOTS for w in ("香る時間%", "1分立って一度も香らない%"))],
              [[t, *(o[str(d)][w][0] for d in SPOTS for w in ("time_pct", "60s"))] for t, o in change.items()])

    # 図1：20m と25m の帯（香らない回の数と香る時間が平均に近い通り）
    a = np.abs(per_run[:, 1:] - per_run[:, 1:].mean(0)) / per_run[:, 1:].std(0) + np.abs(h[:, :, 1:].mean(1) - h[:, :, 1:].mean((0, 1))) / h[:, :, 1:].mean(1).std(0)
    run = int(np.argmin(a.sum(1))); fig, ax = plt.subplots(figsize=(10, 3.4))
    for y, k in ((1, 1), (0, 2)):
        for s in np.flatnonzero(h[run, :, k]): ax.add_patch(plt.Rectangle((s / 60, y - .3), 1 / 60, .6, color=LIGHT, lw=0))
        ax.add_patch(plt.Rectangle((0, y - .3), 20, .6, fill=False, ec=GRAY, lw=.8))
        for m in np.flatnonzero(z[run, :, k]): ax.add_patch(plt.Rectangle((m, y - .38), 1, .76, fill=False, ec=ORANGE, lw=2, zorder=3))
    ax.set_yticks([1, 0]); ax.set_yticklabels([f"風下20m（枠は{per_run[run, 1]}つ）", f"風下25m（枠は{per_run[run, 2]}つ）"]); ax.set_xlim(-.1, 20.1); ax.set_ylim(-.55, 1.55); ax.set_xticks(range(0, 21, 2)); ax.set_xlabel("分")
    ax.spines["left"].set_visible(False); ax.tick_params(axis="y", length=0); ax.set_title("水色＝香っている秒、だいだいの枠＝一度も香らない1分")
    save(fig, f"a{NO}_strip.png", SRC + f"。香る時間と、香らない1分の数が平均に近い{run + 1}通り目", y=-.1)

    # 図2：立つ時間ごと
    fig, ax = plt.subplots(figsize=(8, 4.8)); X = np.arange(len(STAND))
    for k, (d, ls, mk) in enumerate(((20, "-", "o"), (25, "--", "s"))):
        v = [res["もと"][str(d)][f"{s}s"][0] for s in STAND]; ax.plot(X, v, color=BLUE, ls=ls, marker=mk, lw=2.2, label=f"風下{d}m（数えた値）")
        for i, q in enumerate(v): ax.annotate(f"{r2(q):.2f}%" if q else "800回のうち0回", (i, q), xytext=(6, 7) if d == 25 or i < 2 else (6, -16) if q else (-34, -20), textcoords="offset points", fontsize=9)
    ax.plot(X, [apart["25m"][f"{s}秒"] for s in STAND], color=INK, ls=":", lw=1.6, zorder=3, label="風下25m（1秒ずつ別々に決まると見た式）")
    ax.set_xticks(X); ax.set_xticklabels(["30秒", "1分", "2分", "5分"]); ax.set_xlim(-.2, 3.4); ax.set_ylim(-7, 60); ax.set_xlabel("立つ時間"); ax.set_ylabel("一度も香らない回（%）"); ax.legend(frameon=False, fontsize=9)
    ax.set_title("1秒ずつ別々と見るとほぼ0%、数えると1分立っても香らない回が残る"); save(fig, f"a{NO}_by_stand.png", SRC + "。200通りを区切って数えた", y=-0.04)

    # 図3：風の変わる速さ
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.4)); T = list(change)
    for ax, w, t, top in ((axes[0], "time_pct", "香る時間（%）", 60), (axes[1], "60s", "1分立って一度も香らない回（%）", 60)):
        for d, ls, mk, at in ((20, "-", "o", ((-9, 9), (-22, 9), (4, 8))), (25, "--", "s", ((3, -15), (-32, 7), (4, 8)))):
            if w == "time_pct": at = ((4, 8),) * 3
            v = [change[q][str(d)][w][0] for q in T]; ax.plot(T, v, color=GRAY, ls=ls, marker=mk, lw=2, label=f"風下{d}m"); ax.plot(20, change[20][str(d)][w][0], mk, color=BLUE, ms=9, zorder=3)
            for q, xy in zip((0, 2, 4), at): ax.annotate(f"{round_half_up(v[q], 1):g}%", (T[q], v[q]), xytext=xy, textcoords="offset points", fontsize=9)
        ax.set_xticks(T); ax.set_xlim(2, 68); ax.set_ylim(0, top); ax.set_title(t, fontsize=12); ax.set_xlabel("風の変わる速さ（秒。小さいほど早く変わる）")
    axes[1].legend(frameon=False, loc="upper left"); fig.suptitle("風がゆっくり変わるほど、香る時間は少し減り、香らない回は大きく増える", y=1.01)
    save(fig, f"a{NO}_by_change.png", SRC + "。青い印は主な場の20秒", y=-0.04)
    print(got == FIELD_EXPECTED)
    for k, v in json.load(open(RES / f"a{NO}_main.json")).items():
        if k != "field_check": print(k, json.dumps(v, ensure_ascii=False))


if __name__ == "__main__":
    main()
