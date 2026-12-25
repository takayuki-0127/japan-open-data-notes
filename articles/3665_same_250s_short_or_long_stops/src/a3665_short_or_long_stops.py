"""記事3665：先頭の止まる時間の合計が同じ250秒で、短い止まりと長い止まりを比べる"""
import csv, json, resource, time
import common
from common import *

SRC = "出典：作成者が置いた架空の場（乱数の種 3657・3665）"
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


SPLITS = [(5, 50), (10, 25), (25, 10), (50, 5), (250, 1)]   # 1回の秒、回数（合計はどれも250秒）
SHORT, LONG = (5, 50), (50, 5)


def split(sec, times, seed=FIELD_SEED, tag=0, place=MAIN):
    """先頭が sec 秒ずつ times 回止まる30分。止まる時は、この場面の乱数の前から times 個を使う"""
    _, wk, sk, common.DT = place; z, _, _, y = draw_field(seed)
    u = np.random.default_rng([3665, tag]).random((RUNS, 50))[:, :times]
    w = walk(limits(z), spreads(y, **sk), lead_plan(u, np.full((RUNS, times), float(sec))), **wk); common.DT = .1
    return {"stopped": w["stopped"], "last": w["stopped"][:, -1], "length": w["length"].mean(0)}


def look(W):
    s = W["last"]
    return {"last": pack(mean_band(s)), "second": pack(mean_band(W["stopped"][:, 0])), "all39": pack(mean_band(W["stopped"].mean(1))), "length": pack(mean_band(W["length"])),
            "p10": float(q_inv(s, .1)), "p50": float(q_inv(s, .5)), "p90": float(q_inv(s, .9)), "never_pct": float((s == 0).mean() * 100), "over_lead_pct": float((s > 250).mean() * 100)}


def times_of(a, b):
    """a÷b。b がどの列でも0なら出せない"""
    return pack(ratio_band(a, b)) if b.any() else None


def main():
    t0 = time.time(); check(); W = {s: split(*s) for s in SPLITS}; A, B = W[SHORT], W[LONG]
    OUT["splits"] = {"%d秒×%d回" % s: look(W[s]) for s in SPLITS}
    OUT["main"] = {"times_last": times_of(B["last"], A["last"]), "gap_last": pack(mean_band(B["last"] - A["last"])), "times_second": times_of(B["stopped"][:, 0], A["stopped"][:, 0]), "times_all39": times_of(B["stopped"].mean(1), A["stopped"].mean(1)),
                   "gap_length": pack(mean_band(B["length"] - A["length"])), "runs_short_is_longer": int((A["last"] >= B["last"]).sum())}
    print("主", rounded({"5x50": OUT["splits"]["5秒×50回"]["last"], "50x5": OUT["splits"]["50秒×5回"]["last"], "倍": OUT["main"]["times_last"]}), round(time.time() - t0), flush=True)
    write_csv(DATA / "runs_last_person.csv", [{"run": i + 1, **{"%ds_x%d" % s: float(W[s]["last"][i]) for s in SPLITS}} for i in range(RUNS)])
    who = [{"person": i + 2, "short_5s_x50": float(A["stopped"][:, i].mean()), "long_50s_x5": float(B["stopped"][:, i].mean()), "times": float(B["stopped"][:, i].mean() / A["stopped"][:, i].mean())} for i in range(39)]
    OUT["by_person"] = who; write_csv(RES / "by_person.csv", who)
    N = {s: split(*s, place=PLACES[0]) for s in SPLITS}; OUT["no_look_ahead"] = {"%d秒×%d回" % s: look(N[s]) for s in SPLITS}; OUT["no_look_ahead_runs_short_is_longer"] = int((N[SHORT]["last"] >= N[LONG]["last"]).sum())
    write_csv(RES / "by_split.csv", [{"stop_sec": s[0], "times": s[1], **{a + k: v for a, X in (("", W), ("no_look_ahead_", N)) for k, v in zip(("last", "low", "high"), mean_band(X[s]["last"]))}, "never_pct": float((W[s]["last"] == 0).mean() * 100)} for s in SPLITS])
    # ---- 刻みを細かくする ----
    F05, F025 = (("刻み0.05秒", {}, {}, .05), ("刻み0.025秒", {}, {}, .025)); G = {}
    for p in (F05, F025):
        for s in SPLITS: G[p[3], s] = split(*s, place=p)["last"]; print(p[0], s, G[p[3], s].mean(), round(time.time() - t0), flush=True)
    OUT["by_step"] = [{"stop_sec": s[0], "times": s[1], "step_0.1": float(W[s]["last"].mean()), "step_0.05": float(G[.05, s].mean()), "step_0.025": float(G[.025, s].mean())} for s in SPLITS]; write_csv(RES / "by_step.csv", OUT["by_step"])
    # ---- 置き方を変える ----
    rows = []
    for p in [MAIN] + PLACES + [F025, ("先読みなし・刻み0.05秒", dict(ahead=0.0), {}, .05)]:
        a, b = (A, B) if p is MAIN else (N[SHORT], N[LONG]) if p is PLACES[0] else ({"last": G[p[3], SHORT]}, {"last": G[p[3], LONG]}) if p[0] in (F05[0], F025[0]) else (split(*SHORT, place=p), split(*LONG, place=p)); r = times_of(b["last"], a["last"]); x, y = mean_band(a["last"]), mean_band(b["last"])
        rows.append({"setting": p[0], "short": x[0], "short_low": x[1], "short_high": x[2], "long": y[0], "long_low": y[1], "long_high": y[2], "times": r[0] if r else "", "low": r[1] if r else "", "high": r[2] if r else ""}); print(rows[-1], flush=True)
    OUT["by_setting"] = rows; write_csv(RES / "by_setting.csv", rows)
    re = []
    for i, s in enumerate(SEEDS):
        a, b = (split(*x, seed=s, tag=101 + i)["last"] for x in (SHORT, LONG)); re.append({"seed": s, "short": float(a.mean()), "long": float(b.mean()), "times": float(b.mean() / a.mean())})
    OUT["remake"] = {"runs": re, "range": spread_range(re)}; print(OUT["remake"]["range"], round(time.time() - t0), flush=True)
    # ---- 図1：1回の長さと、いちばん後ろの人の止まる秒 ----
    fig, ax = plt.subplots(figsize=(9, 5.2)); X = np.arange(5)
    for V, key, c, nm in ((N, "no_look_ahead", BROWN, "先読みなし（逆の例）"), (W, "splits", BLUE, "先を読んで歩くこの場（刻み0.1秒）")):
        b = [OUT[key]["%d秒×%d回" % s]["last"] for s in SPLITS]; ax.errorbar(X, [t[0] for t in b], yerr=err(b), color=c, lw=2, ecolor=INK, elinewidth=1, capsize=3, zorder=2)
        for x, t, s in zip(X, b, SPLITS):
            ax.plot(x, t[0], "o", ms=9, mec=c, mfc="w" if V is W and s == LONG else c, mew=2, zorder=3); ax.annotate(say(t[0], 1), (x, t[0]), xytext=(0, 13 if V is N or s[0] < 25 else -21), textcoords="offset points", ha="center", color=c, fontsize=10.5)
        ax.plot([], [], "o-", color=c, lw=2, label=nm)
    ax.plot(X, [r["step_0.025"] for r in OUT["by_step"]], "o--", color=GRAY, lw=1.3, ms=5, label="この場で刻みを0.025秒に細かくした", zorder=1)
    for x, r in zip(X[:2], OUT["by_step"]): ax.annotate(say(r["step_0.025"], 1), (x, r["step_0.025"]), xytext=(9, 7 if x == 0 else -7), textcoords="offset points", color=INK, fontsize=9.5)
    ax.axhline(250, color=INK, lw=1.2, label="先頭が止まる合計（250秒）")
    ax.set(xticks=X, xticklabels=["%d秒×%d回" % s for s in SPLITS], ylim=(0, 440), xlim=(-.4, 4.4), xlabel="先頭の止まり方（合計はどれも250秒）", ylabel="いちばん後ろの人が止まる秒"); ax.legend(frameon=False, loc="lower right", bbox_to_anchor=(1.02, .0)); ax.set_title("先を読むこの場では短い止まりほど後ろで減り、先読みなしでは逆")
    save(fig, "a3665_by_split.png", SRC + "。40人の列・30分・200通り。細い線は95%の幅。50秒×5回の点は白抜き")
    # ---- 図2：列の中の順と、200通りの散らばり ----
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(11.5, 4.6), gridspec_kw=dict(width_ratios=(1.25, 1), wspace=.28)); P = [r["person"] for r in who]
    ax.plot(P, [r["long_50s_x5"] for r in who], "o-", color=BLUE, mfc="w", ms=4.5, label="50秒×5回"); ax.plot(P, [r["short_5s_x50"] for r in who], "o-", color=BLUE, ms=4.5, label="5秒×50回"); ax.axhline(250, color=INK, lw=1.2, label="先頭（250秒）")
    ax.set(ylim=(0, 270), xlabel="前から何番目の人か", ylabel="止まる秒（200通りの平均）", xticks=(2, 10, 20, 30, 40)); ax.legend(frameon=False, loc="lower left"); ax.set_title("2番目の人ではあまり違わない")
    e = np.arange(0, 261, 10); bx.hist(A["last"], e, color=BLUE, label="5秒×50回"); bx.hist(B["last"], e, histtype="step", color=BLUE, lw=2, label="50秒×5回"); bx.set(xlabel="いちばん後ろの人が止まる秒", ylabel="列の数（200通りの中）", xlim=(0, 260)); bx.legend(frameon=False, loc="upper center"); bx.set_title("5秒×50回は、列ごとの開きが大きい")
    save(fig, "a3665_by_person.png", SRC + "。先を読んで歩くこの場。40人の列・30分・200通り")
    # ---- 図3：置き方 ----
    fig, ax = plt.subplots(figsize=(9.6, 5.8)); n = len(rows)
    for i, r in enumerate(rows):
        y = n - 1 - i; c = BLUE if i == 0 else BROWN if r["setting"].startswith("先読みなし") else GRAY; ax.plot([r["short"], r["long"]], [y, y], color=c, lw=1.5, zorder=1); ax.plot(r["short"], y, "o", color=c, ms=9, zorder=3); ax.plot(r["long"], y, "o", mfc="w", mec=c, mew=2, ms=9, zorder=3)
        ax.text(412, y, say(r["short"], 1) + "秒と" + say(r["long"], 1) + "秒", va="center", fontsize=10.5, color=c if c != GRAY else INK)
    ax.plot([], [], "o", color=INK, ms=8, label="5秒×50回"); ax.plot([], [], "o", mfc="w", mec=INK, mew=2, ms=8, label="50秒×5回"); ax.axvline(250, color=INK, lw=1.2, label="先頭（250秒）"); ax.text(412, n - .35, "5秒×50回と50秒×5回", fontsize=9, ha="left", color=INK)
    ax.set(yticks=range(n), yticklabels=[r["setting"] for r in rows][::-1], xlim=(-10, 405), ylim=(-.6, n - .4), xlabel="いちばん後ろの人が止まる秒"); ax.legend(frameon=False, ncol=3, loc="upper center", bbox_to_anchor=(.45, -.12)); ax.set_title("歩き方の置き方で、0秒にも先頭より長くもなる", pad=16)
    save(fig, "a3665_by_setting.png", SRC + "。場のままから1つだけ変えた（いちばん下は2つ）。40人の列・30分・200通りの平均", y=-.06); finish("a3665_main.json", t0)


if __name__ == "__main__":
    main()
