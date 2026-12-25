"""記事3666：列が決めた長さを超えたら先頭が待つ"""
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


FAST = 1.3                                # この場面の先頭の速さ（毎秒m）
LINES = [None, 100, 90, 85, 80, 75]       # 先頭が待つ線（m）


def run(line, lead=FAST, seed=FIELD_SEED, place=MAIN, back=5.0, trace=()):
    """列が line（m）を超えたら先頭が待ち、back m 縮んだら歩き出す30分"""
    _, wk, sk, common.DT = place; z, u, sec, y = draw_field(seed)
    w = walk(limits(z), spreads(y, **sk), lead_plan(u, sec), lead=lead, wait=line, wait_back=back, trace=trace, **wk); common.DT = .1
    o = {"longest": w["length"].max(0), "mean": w["length"].mean(0), "go": w["x"][:, 0], "waited": w["waited"], "last": w["stopped"][:, -1]}
    if len(trace):
        o["one"] = w["length"][:, trace[0]].copy()
    return o


def cut(a, b):
    """平均どうしで、a が b より何%小さいか（値・幅の下・幅の上）"""
    r, lo, hi = ratio_band(a, b); return [100 * (1 - r), 100 * (1 - hi), 100 * (1 - lo)]


def row(line, W, base):
    m = W["waited"] > 0; c, d = cut(W["longest"], base["longest"]), cut(W["go"], base["go"])
    return {"line": line or "", "longest": pack(mean_band(W["longest"])), "go": pack(mean_band(W["go"])), "shrink_pct": c, "less_go_pct": d, "waited_sec": pack(mean_band(W["waited"])), "waited_runs_pct": float(m.mean() * 100),
            "longest_of_waited_runs": float(W["longest"][m].mean()) if m.any() else None, "longest_max": float(W["longest"].max()), "mean_length": pack(mean_band(W["mean"])), "last_stopped": pack(mean_band(W["last"]))}


def brief(W, base):
    return {"shrink": cut(W["longest"], base["longest"])[0], "less_go": cut(W["go"], base["go"])[0]}


def main():
    t0 = time.time(); check(); W = {k: run(k, trace=[0]) for k in LINES}; Z = W[None]
    R = [row(k, W[k], Z) for k in LINES]; OUT["main"] = R; OUT["formula_usual_length"] = {"1.3": usual_length(lead=1.3), "1.1": usual_length()}
    OUT["runs_order"] = {str(k): {"longest_not_shorter": int((W[k]["longest"] >= Z["longest"]).sum()), "go_not_less": int((W[k]["go"] >= Z["go"]).sum())} for k in LINES[1:]}
    OUT["no_wait_longest"] = {"p10": float(q_inv(Z["longest"], .1)), "p50": float(q_inv(Z["longest"], .5)), "p90": float(q_inv(Z["longest"], .9))}
    print("主", [rounded({"最大": r["longest"], "進む": r["go"], "縮": r["shrink_pct"], "減": r["less_go_pct"]}) for r in R], round(time.time() - t0), flush=True)
    flat = [{"line_m": r["line"], **{k + s: r[k][j] for k in ("longest", "go", "shrink_pct", "less_go_pct", "waited_sec", "mean_length", "last_stopped") for j, s in enumerate(("", "_low", "_high"))}, "waited_runs_pct": r["waited_runs_pct"]} for r in R]; write_csv(RES / "by_line.csv", flat)
    write_csv(DATA / "runs_longest_and_go.csv", [{"run": i + 1, **{"%s_%s" % (k, "nowait" if l is None else l): float(W[l][k][i]) for l in (None, 100, 85) for k in ("longest", "go", "waited")}} for i in range(RUNS)])
    one = [{"sec": (i + 1) // 10, **{"nowait" if l is None else "line%d" % l: float(W[l]["one"][i]) for l in (None, 100, 85)}} for i in range(9, 18000, 10)]; write_csv(DATA / "first_line_length.csv", one)
    OUT["first_line"] = {"nowait" if l is None else str(l): {"longest": float(W[l]["longest"][0]), "go": float(W[l]["go"][0]), "waited": float(W[l]["waited"][0])} for l in (None, 100, 85)}
    # ---- 先頭の速さ ----
    sp = []
    for v in (1.1, 1.2, 1.25):
        b = run(None, v)
        for l in (100, 85):
            w = run(l, v); sp.append({"lead": v, "line": l, "nowait_longest": float(b["longest"].mean()), "nowait_longest_max": float(b["longest"].max()), "longest": float(w["longest"].mean()), **brief(w, b), "waited_runs_pct": float((w["waited"] > 0).mean() * 100)})
    OUT["by_lead_speed"] = sp; write_csv(RES / "by_lead_speed.csv", sp); print(sp, round(time.time() - t0), flush=True)
    # ---- 何m縮んだら歩き出すか ----
    bk = [{"back": k, "line": l, **brief(w, Z), "waited_sec": float(w["waited"].mean())} for k in (2., 5., 10.) for l in (100, 85) for w in [W[l] if k == 5 else run(l, back=k)]]
    OUT["by_back"] = bk; write_csv(RES / "by_back.csv", bk); print(bk, flush=True)
    # ---- 置き方 ----
    rows = []
    for p in [MAIN] + PLACES:
        b, h, e = (Z, W[100], W[85]) if p is MAIN else [run(l, place=p) for l in (None, 100, 85)]; x, y = brief(h, b), brief(e, b); rows.append({"setting": p[0], "nowait_longest": float(b["longest"].mean()), "shrink_100": x["shrink"], "less_go_100": x["less_go"], "shrink_85": y["shrink"], "less_go_85": y["less_go"]}); print(rows[-1], flush=True)
    OUT["by_setting"] = rows; write_csv(RES / "by_setting.csv", rows); re = []
    for s in SEEDS:
        b, h, e = [run(l, seed=s) for l in (None, 100, 85)]; x, y = brief(h, b), brief(e, b); re.append({"seed": s, "nowait_longest": float(b["longest"].mean()), "nowait_go": float(b["go"].mean()), "shrink_100": x["shrink"], "less_go_100": x["less_go"], "shrink_85": y["shrink"], "less_go_85": y["less_go"]})
    OUT["remake"] = {"runs": re, "range": spread_range(re)}; print(OUT["remake"]["range"], round(time.time() - t0), flush=True)
    # ---- 図1：1つ目の列の長さ ----
    fig, ax = plt.subplots(figsize=(10, 4.8)); X = [r["sec"] / 60 for r in one]
    for k, c, ls, nm in (("nowait", BLUE, "-", "待たない"), ("line100", ORANGE, "-", "100mを超えたら待つ"), ("line85", ORANGE, (0, (3, 1.2)), "85mを超えたら待つ")):
        ax.plot(X, [r[k] for r in one], color=c, ls=ls, lw=1.7, label=nm)
    for v in (100, 85): ax.axhline(v, color=INK, lw=.9, ls=":")
    ax.set(ylim=(0, None), xlim=(0, 30), xlabel="歩き始めてからの分", ylabel="列の長さ（m）"); ax.legend(frameon=False, loc="lower left", ncol=3); ax.set_title("1つ目の列の長さ（先頭は毎秒1.3m）"); save(fig, "a3666_first_line.png", SRC + "。200通りの1つ目の列。点線は100mと85mの線")
    # ---- 図2：線ごと ----
    fig, axs = plt.subplots(1, 2, figsize=(11.5, 4.6), gridspec_kw=dict(wspace=.28)); X = np.arange(6); nm = ["待たない"] + ["%dm" % k for k in LINES[1:]]
    for ax, k, yl, tt, pc in ((axs[0], "longest", "いちばん長いときの列（m）", "いちばん長いとき", "shrink_pct"), (axs[1], "go", "先頭が進む距離（m）", "30分で進む距離", "less_go_pct")):
        for x, r, l in zip(X, R, LINES):
            ax.bar(x, r[k][0], .62, color=BLUE if l is None else ORANGE if l == 100 else "w", edgecolor=BLUE if l is None else ORANGE if l in (100, 85) else GRAY, lw=1.8)
            ax.text(x, r[k][2] + (2 if k == "longest" else 35), ("" if l is None else "−" + say(r[pc][0], 1) + "%\n") + ("{:,}".format(int(round_half_up(r[k][0], 0))) if k == "go" else say(r[k][0], 1)), ha="center", va="bottom", fontsize=9.5)
        b = [r[k] for r in R]; ax.errorbar(X, [t[0] for t in b], yerr=err(b), fmt="none", ecolor=INK, elinewidth=1, capsize=3); ax.set(xticks=X, xticklabels=nm, ylabel=yl, ylim=(0, 145 if k == "longest" else 2450), xlabel="先頭が待つ線"); ax.set_title(tt)
    for c, f, t in ((BLUE, BLUE, "待たない"), (ORANGE, ORANGE, "100mの線"), (ORANGE, "w", "85mの線"), (GRAY, "w", "ほかの線（参考）")): axs[0].bar(0, 0, color=f, edgecolor=c, lw=1.8, label=t)
    fig.legend(*axs[0].get_legend_handles_labels(), frameon=False, ncol=4, loc="upper center", bbox_to_anchor=(.5, 1.03)); fig.subplots_adjust(top=.86); save(fig, "a3666_by_line.png", SRC + "。先頭は毎秒1.3m。40人の列・30分・200通りの平均。細い線は95%の幅")
    # ---- 図3：置き方 ----
    fig, axs = plt.subplots(1, 2, figsize=(11.5, 4.9), sharey=True, gridspec_kw=dict(wspace=.08)); n = len(rows)
    for ax, k, t in ((axs[0], "shrink", "いちばん長いときの縮み（%）"), (axs[1], "less_go", "進む距離の減り（%）")):
        for i, r in enumerate(rows):
            y = n - 1 - i; c = ORANGE if i == 0 else BROWN if i == 1 else GRAY; a, b = r[k + "_100"], r[k + "_85"]; ax.plot([a, b], [y, y], color=c, lw=1.4, zorder=1); ax.plot(a, y, "o", color=c, ms=8, zorder=3); ax.plot(b, y, "o", mfc="w", mec=c, mew=2, ms=8, zorder=3)
            ax.annotate(say(b, 1), (b, y), xytext=(9, 0), textcoords="offset points", va="center", fontsize=9.5)
        ax.set(xlim=(0, 40 if k == "shrink" else 20), xlabel=t, ylim=(-.6, n - .4)); ax.set_title(t[:-3])
    axs[0].set(yticks=range(n), yticklabels=[r["setting"] for r in rows][::-1]); axs[0].plot([], [], "o", color=INK, ms=8, label="100mの線"); axs[0].plot([], [], "o", mfc="w", mec=INK, mew=2, ms=8, label="85mの線（数字）"); fig.legend(*axs[0].get_legend_handles_labels(), frameon=False, ncol=2, loc="lower center", bbox_to_anchor=(.5, -.07))
    save(fig, "a3666_by_setting.png", SRC + "。先頭は毎秒1.3m。場のままから1つだけ変えた。200通りの平均どうしの割り算", y=-.07); finish("a3666_main.json", t0)


if __name__ == "__main__":
    main()
