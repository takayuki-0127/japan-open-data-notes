"""記事3668：止まって詰まった列が歩き出すまで"""
import csv, json, resource, time
import common
from common import *

SRC = "出典：作成者が置いた架空の場（乱数の種 3657）"
SEEDS = [365701, 365702, 365703, 365704, 365705]
# 確かめの置き方：名前、歩き方で変える値、広がり方で変える値、刻み（秒）
PLACES = [("先読みなし", dict(ahead=0.0), {}, .1), ("気づくまで0.3秒", dict(notice=0.3), {}, .1), ("広がり方の平均1.2秒", {}, dict(mean=1.2), .1),
          ("止まるときの間1.0m", dict(stand=1.0), {}, .1), ("ゆるめる時間0.5秒", dict(down=0.5), {}, .1), ("速める時間0.8秒", dict(up=0.8), {}, .1),
          ("毎秒0.2mより遅いと「止まる」", dict(stop_speed=0.2), {}, .1), ("広がり方の人ごとの差なし", {}, dict(sd=0.0), .1), ("刻み0.05秒", {}, {}, .05)]
MAIN = ("場のまま（主）", {}, {}, .1)
OUT = {}


def pack(t):
    """値・幅の下・幅の上を並べて残す"""
    return [float(x) for x in t]


def write_csv(path, rows):
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, list(rows[0]), lineterminator="\n"); w.writeheader()
        for x in rows:
            w.writerow({k: repr(round(float(v), 6)) if isinstance(v, (float, np.floating)) else v for k, v in x.items()})


def check():
    got = rounded(field_check())
    OUT["field_check"] = {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}
    print("共通の場の確かめ", got == FIELD_EXPECTED, flush=True)


def finish(name, t0):
    with open(RES / name, "w", encoding="utf-8") as f:
        json.dump(OUT, f, ensure_ascii=False, indent=1)
    print("%.0f秒 最大%dMB" % (time.time() - t0, resource.getrusage(resource.RUSAGE_SELF).ru_maxrss // 1024))


def say(x, nd):
    """図の中の数字（四捨五入）"""
    return "%.*f" % (nd, round_half_up(x, nd))


def spread_range(rows):
    """作り直しの、いちばん小さい値といちばん大きい値"""
    return {k: [min(x[k] for x in rows), max(x[k] for x in rows)] for k in list(rows[0])[1:]}


def err(b):
    """［値・下・上］の並びから、図の幅の線の長さを出す"""
    b = np.array(b); return [b[:, 0] - b[:, 1], b[:, 2] - b[:, 0]]


def start(people=PEOPLE, seed=FIELD_SEED, place=MAIN, stop=None, keep=False):
    """先頭が stop 秒（書かなければ180秒＋人数の秒）止まって歩き出す。先頭が歩き出した時から、それぞれの人が動くまでの秒。
    first＝初めて毎秒0.1m以上になった時、final＝そのあと止まり直した人は、最後に動き出した時。again＝止まり直したか"""
    _, wk, sk, common.DT = place; z, _, _, y = draw_field(seed); lim, spr = limits(z, people), spreads(y, people, **sk); slow = wk.get("stop_speed", STOP_SPEED)
    a, b = int(steps_of(60)), int(steps_of(60 + (stop or 180 + people))); go = np.ones((b + int(steps_of(40 + 3 * people)), RUNS), bool); go[a:b] = False; F, G, H, one = [], [], [], None; size = 1000 // people
    for i in range(0, RUNS, size):
        j = slice(i, min(i + size, RUNS)); k = j.stop - i; w = walk(lim[j], spr[j], go[:, j], trace=() if stop else range(k), **wk); G.append((w["restart"] - b) * common.DT); H.append(w["length"][b - 1])
        if not stop:
            F.append((w["vs"][b:] >= slow).argmax(0) * common.DT)
            if keep and i == 0: one = w["xs"][b - 50:b + 600, 0] - w["xs"][b - 1, 0, 0]
        del w
    common.DT = .1; G = np.concatenate(G); F = np.concatenate(F) if F else None
    return {"final": np.maximum(G, 0), "first": F, "formula": np.cumsum(spr, 1), "before": np.concatenate(H), "one": one}


def look(S):
    f, g, q = S["first"][:, -1], S["final"][:, -1], S["formula"][:, -1]; d = g - q
    return {"final": pack(mean_band(g)), "first": pack(mean_band(f)), "formula": float(q.mean()), "gap_to_formula": pack(mean_band(d)), "gap_sd": float(d.std(ddof=1)), "again_pct": float((g > f + 1e-9).mean() * 100), "length_before": float(S["before"].mean())}


def main():
    t0 = time.time(); check(); S = start(keep=True); OUT["main"] = look(S); OUT["main"]["p10_p90"] = [float(q_inv(S["final"][:, -1], k)) for k in (.1, .9)]; OUT["guess_notice_only"] = {"sec": NOTICE * 39}; print("主", OUT["main"], round(time.time() - t0), flush=True)
    N = start(place=PLACES[0])
    who = [{"person": i + 1, "counted": float(S["final"][:, i].mean()), "formula": float(S["formula"][:, i - 1].mean()), "no_look_ahead": float(N["final"][:, i].mean()), "no_look_ahead_first": float(N["first"][:, i].mean())} for i in range(1, 40)]; OUT["by_person"] = who; write_csv(RES / "by_person.csv", who)
    write_csv(DATA / "runs_restart.csv", [{"run": i + 1, "counted": float(S["final"][i, -1]), "formula": float(S["formula"][i, -1]), "no_look_ahead": float(N["final"][i, -1]), "no_look_ahead_first": float(N["first"][i, -1])} for i in range(RUNS)])
    ppl = []
    for n in (10, 20, 40, 80):
        r = OUT["main"] if n == 40 else look(start(n)); ppl.append({"people": n, "counted": r["final"][0], "low": r["final"][1], "high": r["final"][2], "formula": r["formula"], "per_person": r["final"][0] / (n - 1)})
    OUT["by_people"] = ppl; write_csv(RES / "by_people.csv", ppl); print(ppl, flush=True)
    OUT["after_short_stop"] = {"%d秒" % k: pack(mean_band(start(stop=k)["final"][:, -1])) for k in (20, 60)}
    rows = []
    for p in [MAIN] + PLACES:
        r = OUT["main"] if p is MAIN else look(N if p is PLACES[0] else start(place=p)); rows.append({"setting": p[0], "counted": r["final"][0], "low": r["final"][1], "high": r["final"][2], "first": r["first"][0], "formula": r["formula"], "gap": r["gap_to_formula"][0], "gap_low": r["gap_to_formula"][1], "gap_high": r["gap_to_formula"][2], "again_pct": r["again_pct"]}); print(rows[-1], flush=True)
    OUT["by_setting"] = rows; write_csv(RES / "by_setting.csv", rows); re = []
    for s in SEEDS: r = look(start(seed=s)); re.append({"seed": s, "counted": r["final"][0], "formula": r["formula"], "gap": r["gap_to_formula"][0]})
    OUT["remake"] = {"runs": re, "range": spread_range(re)}; print(OUT["remake"]["range"], round(time.time() - t0), flush=True)
    # ---- 図1：1つ目の列の位置 ----
    X = (np.arange(-50, 600) + 1) / 10; P = S["one"]; fig, ax = plt.subplots(figsize=(9.6, 5.4)); f = S["first"][0]
    for i in range(1, 40): ax.plot(X, P[:, i], color=LIGHT, lw=1, label="あとに続く39人の位置" if i == 1 else None)
    ax.plot(X, P[:, 0], color=INK, lw=2, label="先頭の位置"); ax.plot(f[1:], [P[49 + int(steps_of(t)), i] for i, t in zip(range(1, 40), f[1:])], "o", color=BLUE, ms=4.5, label="動き出した時")
    ax.set(xlim=(-5, 55), ylim=(-36, 62), xlabel="先頭が歩き出してからの秒", ylabel="先頭が止まった所からの位置（m）"); ax.legend(frameon=False, loc="upper left"); ax.set_title("1つ目の列では、40番目の人が%s秒後に動き出す" % say(S["final"][0, -1], 1)); save(fig, "a3668_first_line.png", SRC + "。200通りの1つ目の列。40人・先頭は毎秒1.1m")
    OUT["first_line"] = {"final": float(S["final"][0, -1]), "first": float(f[-1]), "formula": float(S["formula"][0, -1])}
    # ---- 図2：列の中の順 ----
    fig, ax = plt.subplots(figsize=(9.2, 5.2)); X = [r["person"] for r in who]; ax.plot(X, [r["no_look_ahead"] for r in who], color=BROWN, lw=2, label="先読みなし（最後に動き出した時）"); ax.plot(X, [r["no_look_ahead_first"] for r in who], color=BROWN, lw=1.5, ls="--", label="先読みなし（初めて動いた時）")
    ax.plot(X, [r["counted"] for r in who], "o-", color=BLUE, ms=4.5, label="先を読んで歩くこの場"); ax.plot(X, [r["formula"] for r in who], color=INK, ls=":", lw=1.8, label="式（広がり方の合計）", zorder=5); ax.plot(X, [NOTICE * (k - 1) for k in X], color=GRAY, lw=1.8, label="気づく0.5秒×人数の見込み")
    ax.set(xlim=(0, 41), ylim=(0, 64), xlabel="前から何番目の人か", ylabel="先頭が歩き出してから動くまでの秒", xticks=(2, 10, 20, 30, 40)); ax.legend(frameon=False, loc="upper left"); ax.set_title("この場では1人あたり約0.9秒ずつ遅れ、式とほぼ重なる"); save(fig, "a3668_by_person.png", SRC + "。40人の列・200通りの平均")
    # ---- 図3：置き方 ----
    fig, ax = plt.subplots(figsize=(9.6, 5.2)); n = len(rows)
    for i, r in enumerate(rows):
        y = n - 1 - i; c = BLUE if i == 0 else BROWN if i == 1 else GRAY; ax.plot([r["formula"], r["counted"]], [y, y], color=c, lw=1.4, zorder=1); ax.plot(r["counted"], y, "o", color=c, ms=9, zorder=3); ax.plot(r["formula"], y, "|", color=INK, ms=18, mew=2, zorder=4); ax.text(63, y, "%s秒" % say(r["counted"], 1), va="center", fontsize=10.5)
    ax.plot([], [], "o", color=INK, ms=8, label="数えた値（右の数字）"); ax.plot([], [], "|", color=INK, ms=14, mew=2, label="式（広がり方の合計）"); ax.set(yticks=range(n), yticklabels=[r["setting"] for r in rows][::-1], xlim=(0, 62), ylim=(-.6, n - .4), xlabel="40番目の人が動くまでの秒"); ax.legend(frameon=False, ncol=2, loc="upper center", bbox_to_anchor=(.45, -.13)); ax.set_title("置き方を変えると、式から離れる場がある")
    save(fig, "a3668_by_setting.png", SRC + "。場のままから1つだけ変えた。40人の列・200通りの平均", y=-.07); finish("a3668_main.json", t0)


if __name__ == "__main__":
    main()
