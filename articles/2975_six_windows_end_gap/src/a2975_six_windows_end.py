"""2975 頭の音の行で6つの窓口に分けたとき、多い窓口と少ない窓口の終わる時刻の差（受付の窓口）"""
import json, time
from common import *
from matplotlib.patches import Patch
from matplotlib.lines import Line2D

NO = 2975
SRC = f"出典：作成者が置いた架空のデータ（記事{NO}、乱数の種 2973）"
REMADE = (297501, 297502, 297503)         # 場を作り直す確かめの種


def R(x, nd=4):
    """四捨五入。計算の細かいずれで5の手前に落ちないよう、先に小数9桁にそろえる"""
    return round_half_up(round(float(x), 9), nd)


def band(t):
    return [R(z) for z in t]


def mb(v):
    """1,000回の平均と幅"""
    return band(mean_band(v))


def swing(v):
    """1回の催しの10%点と90%点"""
    return [R(q_inv(v, .1)), R(q_inv(v, .9))]


def write_csv(path, rows):
    with open(path, "w", encoding="utf-8") as f:
        ks = list(rows[0]); f.write(",".join(ks) + "\n")
        for r in rows:
            f.write(",".join("" if r[k] is None else str(r[k]) for k in ks) + "\n")


def field():
    """共通の場の確かめの値との照らし合わせ"""
    got = rounded(field_check())
    assert got == FIELD_EXPECTED
    return {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}


def dump(out):
    with open(RES / f"a{NO}_main.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)


M = 60.0
IDLE = "#ffffff"


def run_cut(F, m, k):
    """区切り m（行ごとの窓口）で k の窓口を流し、催しごとに、来た人がいちばん多い窓口と少ない窓口を取り出す（同じ人数なら番号の若い方）"""
    win = m[F["row"]]; w, e = serve_lines(F["arr"], win, F["svc"], k); c = window_counts(win, k); r = np.arange(len(c)); hi, lo = c.argmax(1), c.argmin(1)
    work = np.stack([np.where(win == j, F["svc"], 0).sum(1) for j in range(k)], 1) / M; end = e / M              # end は開けてからの分
    g = {"hi": end[r, hi] - 120, "lo": end[r, lo] - 120, "n_hi": c[r, hi], "n_lo": c[r, lo], "work_hi": work[r, hi], "work_lo": work[r, lo], "idle_hi": end[r, hi] - work[r, hi], "idle_lo": end[r, lo] - work[r, lo],
         "last": end.max(1) - 120, "end": end - 120, "count": c, "wait": w}
    g["gap"] = g["hi"] - g["lo"]; g["guess"] = (g["n_hi"] - g["n_lo"]) * 20 / M; return g


def item(kind, name, cut, g):
    a, b = mb(g["gap"]), mb(g["guess"]); s = swing(g["gap"])
    return {"kind": kind, "name": name, "cut": cut, "gap_min": a[0], "lo": a[1], "hi": a[2], "q10": s[0], "q90": s[1], "guess_min": b[0], "end_most_min": mb(g["hi"])[0], "end_least_min": mb(g["lo"])[0], "idle_most_min": mb(g["idle_hi"])[0], "idle_least_min": mb(g["idle_lo"])[0], "gap_over_guess": band(boot_band(lambda x, y: x / y, g["gap"], g["guess"]))[0]}


def main():
    t0 = time.time(); out = {"field_check": field()}
    F = make_field(); m = best_cut(6); g = run_cut(F, m, 6); w1, e1 = serve_one(F["arr"], F["svc"], 6)
    out["main"] = {"cut": cut_text(m), "window_share_pct": [R(100 * z) for z in cut_loads(m[None], SHARES)[0]], "end_most_min": mb(g["hi"]), "end_least_min": mb(g["lo"]), "gap_min": mb(g["gap"]), "gap_swing": swing(g["gap"]), "people_most": mb(g["n_hi"]), "people_least": mb(g["n_lo"]),
                   "guess_people_x20s_min": mb(g["guess"]), "gap_over_guess": band(boot_band(lambda x, y: x / y, g["gap"], g["guess"])), "guess_minus_gap_min": mb(g["guess"] - g["gap"]),
                   "work_most_min": mb(g["work_hi"]), "work_least_min": mb(g["work_lo"]), "work_gap_min": mb(g["work_hi"] - g["work_lo"]), "idle_most_min": mb(g["idle_hi"]), "idle_least_min": mb(g["idle_lo"]), "idle_gap_min": mb(g["idle_lo"] - g["idle_hi"]),
                   "last_window_is_other_pct": mb(100. * (g["last"] > g["hi"] + 1e-9)), "last_end_min": mb(g["last"]), "least_ends_first_pct": mb(100. * (g["lo"] <= g["end"].min(1) + 1e-9)), "gap_last_minus_first_min": mb(g["end"].max(1) - g["end"].min(1)), "gap_is_minus_pct": R(100 * (g["gap"] < 0).mean()),
                   "one_line_last_end_min": mb(e1.max(1) / M - 120), "one_line_window_gap_min": mb((e1.max(1) - e1.min(1)) / M)}
    assert np.allclose(g["gap"], (g["work_hi"] - g["work_lo"]) - (g["idle_lo"] - g["idle_hi"]))
    W = [{"window": j + 1, "rows": cut_text(m).split("｜")[j], "share_pct": R(100 * SHARES[m == j].sum()), "people": mb(g["count"][:, j])[0], "end_min": mb(g["end"][:, j])[0], "lo": mb(g["end"][:, j])[1], "hi": mb(g["end"][:, j])[2], "is_most_pct": R(100 * (g["count"].argmax(1) == j).mean()), "is_least_pct": R(100 * (g["count"].argmin(1) == j).mean())} for j in range(6)]
    write_csv(RES / "by_window.csv", W); out["by_window"] = W
    V = [item("主な場", "主な場", cut_text(m), g)]
    for name, mm in (("区切り：先の行を2つずつ", np.array([0, 0, 1, 1, 2, 2, 3, 3, 4, 5])), ("区切り：後の行を2つずつ", np.array([0, 1, 2, 2, 3, 3, 4, 4, 5, 5]))): V.append(item("区切り", name, cut_text(mm), run_cut(F, mm, 6)))
    for k in (4, 5, 8, 10): V.append(item("窓口の数", f"窓口{k}", cut_text(best_cut(k)), run_cut(F, best_cut(k), k)))
    for kind, name, kw in (("来方", "2時間に均した来方", dict(peak_share=.25)), ("来方", "最後の30分に7割", dict(peak_share=.7)), ("受付の時間", "受付の平均15秒", dict(svc_mean=15.)), ("受付の時間", "受付の平均30秒", dict(svc_mean=30.)), ("受付の時間", "受付が全員20秒", dict(svc_log_sd=0.)), ("受付の時間", "ばらつき大（対数の幅1）", dict(svc_log_sd=1.))):
        G = make_field(**kw); x = run_cut(G, m, 6); sec = kw.get("svc_mean", 20.); x["guess"] = (x["n_hi"] - x["n_lo"]) * sec / M; V.append(item(kind, name, cut_text(m), x))
    write_csv(RES / "variants.csv", V); out["variants"] = V
    rem = []
    for s in REMADE: x = run_cut(make_field(s), m, 6); z = mb(x["gap"]); rem.append({"seed": s, "gap_min": z[0], "lo": z[1], "hi": z[2], "end_most_min": mb(x["hi"])[0], "end_least_min": mb(x["lo"])[0]})
    write_csv(RES / "remade_fields.csv", rem); out["remade_fields"] = rem
    write_csv(DATA / "runs_gap.csv", [{"run": i + 1, "people_most": int(g["n_hi"][i]), "people_least": int(g["n_lo"][i]), "end_most_min": R(g["hi"][i]), "end_least_min": R(g["lo"][i]), "gap_min": R(g["gap"][i])} for i in range(RUNS)])
    dump(out); o = out["main"]

    # 図1：窓口ごとの終わる時刻
    fig, ax = plt.subplots(figsize=(8.8, 4.5)); x = np.arange(6); y = [z["end_min"] for z in W]; ax.bar(x, y, color=[BLUE] + [LIGHT] * 5, width=.62); ax.errorbar(x, y, yerr=[[z["end_min"] - z["lo"] for z in W], [z["hi"] - z["end_min"] for z in W]], fmt="none", ecolor=INK, lw=1)
    ax.axhline(o["one_line_last_end_min"][0], color=ORANGE, lw=2, ls="--")
    for i, z in enumerate(y): ax.text(i, z + 1.6, f"{R(z, 1):.1f}分後", ha="center", fontsize=10, bbox=dict(fc="white", ec="none", pad=1, alpha=.85))
    ax.set_xticks(x); ax.set_xticklabels([f"{z['rows']}\n{R(z['people'], 0):.0f}人" for z in W]); ax.set_ylim(0, 60); ax.set_ylabel("最後の人が終わる時刻（開始の何分後）"); ax.set_title("開始のあとも、人数の多い窓口は40分以上続く")
    ax.legend(handles=[Patch(color=BLUE, label="名簿の割合がいちばん大きい窓口"), Patch(color=LIGHT, label="ほかの窓口"), Line2D([], [], color=ORANGE, lw=2, ls="--", label="1列にしたとき、全部が終わる時刻")], frameon=False, fontsize=9, ncol=3, loc="upper center"); save(fig, f"a{NO}_end_by_window.png", SRC + "。窓口6つ、1,000回の平均", y=-.04)

    # 図2：開けてから終わるまでの内訳
    fig, ax = plt.subplots(figsize=(9.2, 3.7))
    for i, (n, wk, idl, col) in enumerate((("いちばん多い窓口", o["work_most_min"][0], o["idle_most_min"][0], BLUE), ("いちばん少ない窓口", o["work_least_min"][0], o["idle_least_min"][0], LIGHT))):
        ax.barh(i, wk, color=col, height=.5); ax.barh(i, idl, left=wk, color=IDLE, ec=INK, hatch="//", lw=.8, height=.5); ax.text(wk / 2, i, f"受付 {R(wk, 1):.1f}分", ha="center", va="center", color="white" if i == 0 else INK, fontsize=10.5)
        ax.text(wk + idl / 2, i, f"{R(idl, 1):.1f}分", ha="center", va="center", fontsize=10.5, bbox=dict(fc="white", ec="none", pad=1.5)); ax.text(wk + idl + 1.5, i, f"開始の{R(wk + idl - 120, 1):.1f}分後", va="center", fontsize=10.5)
    ax.axvline(120, color=INK, ls=":", lw=1.4); ax.set_yticks([0, 1]); ax.set_yticklabels([f"いちばん多い窓口\n（{R(o['people_most'][0], 0):.0f}人）", f"いちばん少ない窓口\n（{R(o['people_least'][0], 0):.0f}人）"]); ax.set_ylim(1.5, -.5); ax.set_xlim(0, 195); ax.set_xticks(range(0, 181, 30)); ax.set_xlabel("受付を開けてからの分")
    ax.legend(handles=[Patch(color=BLUE, label="受付をしていた時間（多い窓口）"), Patch(color=LIGHT, label="受付をしていた時間（少ない窓口）"), Patch(fc=IDLE, ec=INK, hatch="//", label="手が空いていた時間の合計"), Line2D([], [], color=INK, ls=":", lw=1.4, label="開始の時刻")], frameon=False, fontsize=9, ncol=2, loc="lower center", bbox_to_anchor=(.47, 1.0)); ax.set_title("少ない窓口は、手の空いた時間がまざって終わりが延びる", pad=46)
    save(fig, f"a{NO}_work_and_idle.png", SRC + "。空いた時間は、とぎれとぎれの分を後ろにまとめて描いた", y=-.05)

    # 図3：置き方を変える
    fig, ax = plt.subplots(figsize=(9, 5.4)); y = np.arange(len(V)); ax.barh(y, [z["gap_min"] for z in V], color=[BLUE] + [PURPLE] * (len(V) - 1), hatch="", height=.62, ec="white")
    for i, b in enumerate(ax.patches): b.set_hatch("//" if i else "")
    ax.errorbar([z["gap_min"] for z in V], y, xerr=[[z["gap_min"] - z["lo"] for z in V], [z["hi"] - z["gap_min"] for z in V]], fmt="none", ecolor=INK, lw=1); ax.plot([z["guess_min"] for z in V], y, "D", color=GRAY, ms=6)
    for i, z in enumerate(V): ax.text(z["gap_min"] + 1.3, i, f"{R(z['gap_min'], 1):.1f}分", va="center", fontsize=9.5)
    ax.set_yticks(y); ax.set_yticklabels([z["name"] for z in V]); ax.invert_yaxis(); ax.set_xlim(0, 135); ax.set_xlabel("いちばん多い窓口が、いちばん少ない窓口より遅く終わる分数（分）")
    ax.legend(handles=[Patch(color=BLUE, label="主な場（窓口6）"), Patch(fc=PURPLE, hatch="//", ec="white", label="置き方を変えた場"), Line2D([], [], color=GRAY, marker="D", ls="", label="人数の差×受付の平均")], frameon=False, fontsize=9.5, ncol=3, loc="lower center", bbox_to_anchor=(.42, 1.0)); ax.set_title("試したどの置き方でも、終わる時刻の差は「人数の差×受付の時間」より小さい", pad=32, x=.4, fontsize=12.5)
    save(fig, f"a{NO}_variants.png", SRC + "。1,000回の平均")
    print("秒", round(time.time() - t0, 1))


if __name__ == "__main__":
    main()
