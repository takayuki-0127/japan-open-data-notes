"""3783 の確かめ（2）：場所を25cmおきにした値（300の庭）と、場の決まりと刻みを1つ変えた値（150の庭・10日おき）。重いので、主な計算と分けて流す。"""
import json, time
from matplotlib.lines import Line2D
from scene import *

MODES = {"①北緯30度": dict(lat=30.0), "②北緯40度": dict(lat=40.0), "③塀なし": dict(wall=0.0), "④家の高さ5〜9m": dict(height=(5.0, 9.0)), "⑤家を2m遠くに": dict(gap=(3.0, 6.0)),
         "⑥4つの側の全部に家": dict(four=True), "⑦地面で調べる": dict(pot=0.0), "⑧高さ60cmで調べる": dict(pot=0.6), "⑨太陽が10度より上": dict(low=10.0),
         "10分刻み": dict(step=10.0), "2.5分刻み": dict(step=2.5), "1.25分刻み": dict(step=1.25), "場所を25cmおき": dict(grid=0.25)}
ONE = (LINE,)


def main():
    t0 = time.time(); out = {}; say = lambda n: print(n, round(time.time() - t0), round(time.process_time()), flush=True)
    out["grid25"] = points(collect(grid=.25, lines=ONE)); say("場所を25cmおき")
    cases = []
    for n, m in {"共通の場": {}, **MODES}.items(): cases.append({"case": n, **points(collect(every=10, runs=150, lines=ONE, **m))}); say(n)
    out["cases_150yards_every10"] = cases
    json.dump(out, open(RES / "a3783_check_rules.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    wcsv(RES / "cases.csv", cases)

    # 図4：決まりを変えた値
    fig, ax = plt.subplots(figsize=(10, 5.6)); y = np.arange(len(cases))[::-1]
    for yy, r in zip(y, cases):
        ax.plot([r["p10"], r["p50"]], [yy, yy], color=INK if yy == y[0] else GRAY, lw=2, zorder=1); ax.plot(r["p10"], yy, "o", color=GOLD, ms=9); ax.plot(r["p50"], yy, "s", mfc="white", mec=INK, mew=1.6, ms=8.5)
        ax.text((r["p10"] + r["p50"]) / 2, yy + .16, f"{round_half_up(round(r['diff'], 9), 1)}日", ha="center", fontsize=8.8)
    ax.set_yticks(y); ax.set_yticklabels([r["case"] for r in cases], fontsize=9.5); ax.set_xlim(180, 375); ax.set_ylim(-.6, len(cases) - .2); ax.set_xlabel("4時間以上当たる日数（1年あたり）")
    ax.legend(handles=[Line2D([], [], color=GOLD, marker="o", ls="", ms=9, label="少ない1割（10%点）"), Line2D([], [], mfc="white", mec=INK, marker="s", ls="", ms=8, label="真ん中（50%点）")], frameon=False, fontsize=9.5, loc="lower center", bbox_to_anchor=(.5, -.24), ncol=2)
    ax.set_title("決まりや刻みを1つ変えた値（150の庭・10日おきで比べる。日数は約10日刻み）", fontsize=12); save(fig, "a3783_cases.png", SRC, y=-.06)
    say("done")


if __name__ == "__main__":
    main()
