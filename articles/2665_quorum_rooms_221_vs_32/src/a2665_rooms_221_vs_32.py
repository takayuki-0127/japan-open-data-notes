"""2665 5台を3部屋に2・2・1台と分けるのと、2部屋に3・2台と分けるのとで、1部屋が止まったとき過半数が残るのはどちらで、1年で止まる時間は何分違うのか？（台の多数決）

企画156の共通の場（場の種2661）の M1〜M5。部屋は make_field(seed=2665, n=3, p=0.001)（直すまで平均120分）の部屋1〜3。
分け方A（2・2・1）：部屋1＝M1・M2、部屋2＝M3・M4、部屋3＝M5。分け方B（3・2）：部屋1＝M1〜M3、部屋2＝M4・M5。
部屋が止まると中の台は全部止まる。止まっている台が3台以上の分を全体が止まっている分とする。
確かめ：部屋の止まり0.01%（seed 266501）・0.5%（seed 266502）、部屋を作り直す（seed 266501〜266505、p＝0.1%）、部屋なしの5台。
部屋の置き方ごとの数え方は、台だけの区切りを一度作り、部屋の始まり・終わりを足して区切り直す（速くするため）。
主な場（部屋 seed 2665）の最初の2,500年で、common.py の system_stats_all と年ごとの値が同じになることを照らす。
"""
import csv
import json
import time
from itertools import product
import numpy as np
import matplotlib.pyplot as plt
from common import (make_field, take, count_sweep, iter_chunks, system_stats_all, system_stats, down_frac, formula_down, down_thr,
                    field_check, FIELD_EXPECTED, q_inv, round_half_up, T_YEAR, P_DOWN,
                    RES, DATA, save, BLUE, ORANGE, GRAY, INK, LIGHT, GREEN)

NO = 2665
SRC = f"出典：作成者が置いた架空のデータ（記事{NO}）。企画156の共通の場（M1〜M5、乱数 seed 2661）と部屋の止まり（seed 2665）"
THR = down_thr(5)          # 3台以上止まると全体が止まる
LAYOUT = {"A": [[0, 1], [2, 3], [4]], "B": [[0, 1, 2], [3, 4]]}
NAME = {"A": "分け方A（2・2・1）", "B": "分け方B（3・2）"}
R = round_half_up


def formula_rooms(sizes, p, q):
    """式：台も部屋も独立に止まっているとき（台 p、部屋 q）、止まっている台が THR 台以上の割合"""
    from math import comb
    n = sum(sizes)
    tot = 0.0
    for st in product([0, 1], repeat=len(sizes)):
        pr = np.prod([q if s else 1 - q for s in st])
        k_room = sum(sz for sz, s in zip(sizes, st) if s)
        rest = n - k_room
        need = max(0, THR - k_room)
        tot += pr * sum(comb(rest, j) * p ** j * (1 - p) ** (rest - j) for j in range(need, rest + 1))
    return tot


CHUNK = 2500


def machine_base(F5):
    """台だけの区切り（machine_down と同じ作り）を、年を2,500年ずつに切って一度だけ作る。
    部屋の置き方ごとに、部屋の区切りを足して使う"""
    T = F5["T"]
    out = []
    for y0, S in iter_chunks(F5, None, None, CHUNK):
        out.append({"y0": y0, "key": S["t0"] + S["year"] * (T + 1), "state": S["down"], "years": S["years"], "T": T})
    return out


def run_chunk(B0, Rm, layout, detail):
    T, years, y0 = B0["T"], B0["years"], B0["y0"]
    yoff = np.arange(years, dtype=np.int64) * (T + 1)
    nr = len(layout)
    rk = []
    for j in range(nr):
        st, en = Rm["start"][y0:y0 + years, j], Rm["end"][y0:y0 + years, j]
        ok = en > st
        ks = np.sort((st + yoff[:, None])[ok]); ke = np.sort((en + yoff[:, None])[ok])
        rk.append((ks, ke))
    U = np.unique(np.concatenate([B0["key"], yoff + T] + [a for kk in rk for a in kk]))
    yr = U // (T + 1)
    seg = np.nonzero(yr[1:] == yr[:-1])[0]
    Useg = U[seg]
    length = U[seg + 1] - Useg
    year = yr[seg]
    del U, yr
    idx = np.searchsorted(B0["key"], Useg, "right") - 1
    down = B0["state"][idx]
    rd = np.zeros((len(seg), nr), dtype=bool)
    for j, (ks, ke) in enumerate(rk):
        rd[:, j] = (np.searchsorted(ks, Useg, "right") - np.searchsorted(ke, Useg, "right")) > 0
        for i in layout[j]:
            down[:, i] |= rd[:, j]
    cnt = down.sum(1)
    del down
    r = system_stats({"year": year, "length": length, "cnt": cnt, "years": years, "T": T}, THR)
    r["ep_year"] = r["ep_year"] + y0
    if detail:
        w = length
        sysd = cnt >= THR
        nrd = rd.sum(1)
        room_only = np.zeros(len(w), dtype=np.int64)
        for j, mem in enumerate(layout):
            room_only += rd[:, j] * len(mem)
        r["breakdown"] = {"no_room": int((w * (sysd & (nrd == 0))).sum()),
                          "room_plus_machine": int((w * (sysd & (nrd >= 1) & (room_only < THR))).sum()),
                          "room_alone": int((w * (sysd & (nrd >= 1) & (room_only >= THR))).sum()),
                          "two_rooms": int((w * (sysd & (nrd >= 2))).sum())}
        r["room_min"] = np.array([(w * rd[:, j]).sum() for j in range(nr)])
        r["room_sys"] = np.array([(w * (rd[:, j] & sysd)).sum() for j in range(nr)])
    return r


def run(B0, Rm, layout, detail=False):
    """部屋つきで全体の止まりを数える。台だけの区切りに部屋の始まり・終わりを足して区切り直す
    （machine_down に部屋を組として渡したときと同じ区切り・同じ値になる。main で照らす）。detail なら内わけも数える"""
    rs = [run_chunk(b, Rm, layout, detail) for b in B0]
    minutes = np.concatenate([r["minutes"] for r in rs])
    out = {"minutes": minutes, "count": np.concatenate([r["count"] for r in rs]),
           "ep_len": np.concatenate([r["ep_len"] for r in rs]),
           "ep_year": np.concatenate([r["ep_year"] for r in rs]), "frac": minutes.sum() / (len(minutes) * T_YEAR)}
    if detail:
        out["breakdown"] = {k: sum(r["breakdown"][k] for r in rs) for k in rs[0]["breakdown"]}
        out["room_min"] = sum(r["room_min"] for r in rs)
        out["room_sys"] = sum(r["room_sys"] for r in rs)
    return out


def summ(r):
    m, ep = r["minutes"], r["ep_len"]
    return {"min_mean": R(m.mean(), 4), "frac_pct": R(r["frac"] * 100, 6), "count_mean": R(r["count"].mean(), 4),
            "ep_len_mean": R(ep.mean(), 4), "ep_len_med": float(q_inv(ep, .5)), "ep_len_p90": float(q_inv(ep, .9)),
            "zero_years_pct": R((m == 0).mean() * 100, 2), "min_p50": float(q_inv(m, .5)),
            "min_p90": float(q_inv(m, .9)), "min_p99": float(q_inv(m, .99)), "min_max": float(m.max())}


def main():
    t0 = time.time()
    F = make_field()
    got = field_check(F)
    out = {"field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}}
    F5 = take(F, range(5)); del F

    # 部屋なしの5台
    r0 = system_stats(count_sweep(F5), THR)
    # 主な場：部屋 seed 2665、0.1%
    B0 = machine_base(F5)
    Rm = make_field(seed=NO, n=3, p=0.001)
    room_frac = down_frac(Rm)
    res = {k: run(B0, Rm, LAYOUT[k], detail=True) for k in ("A", "B")}
    # 照らし：common.py の system_stats_all（部屋を組として渡す道）と、年ごとの分・回数・1回の長さが同じか
    # （重いので最初の2,500年で照らす）
    same = {}
    yy = slice(0, CHUNK)
    Fc = {**F5, "start": F5["start"][yy], "end": F5["end"][yy]}
    for k in ("A", "B"):
        ref = system_stats_all(Fc, THR, groups=[((Rm["start"][yy, j], Rm["end"][yy, j]), mem) for j, mem in enumerate(LAYOUT[k])])
        ne = int((res[k]["ep_year"] < CHUNK).sum())
        same[k] = bool(np.array_equal(ref["minutes"], res[k]["minutes"][yy]) and np.array_equal(ref["count"], res[k]["count"][yy])
                       and np.array_equal(ref["ep_len"], res[k]["ep_len"][:ne]))
    out["same_as_system_stats_all_first2500y"] = same
    main_ = {"indep_5": summ(r0), "indep_5_formula_min": R(formula_down(5, P_DOWN) * T_YEAR, 4),
             "room_down_frac_pct": [R(x * 100, 4) for x in room_frac],
             "room_down_min_mean": [R(x * T_YEAR, 4) for x in room_frac]}
    for k in ("A", "B"):
        r = res[k]
        bd = {kk: R(v / len(r["minutes"]), 4) for kk, v in r["breakdown"].items()}
        bd_share = {kk: R(v / r["minutes"].sum() * 100, 2) for kk, v in r["breakdown"].items()}
        main_[k] = dict(summ(r), breakdown_min_mean=bd, breakdown_share_pct=bd_share,
                        room_down_min_mean=[R(x / len(r["minutes"]), 4) for x in r["room_min"]],
                        room_sys_down_share_pct=[R(s / m * 100, 2) if m > 0 else None for s, m in zip(r["room_sys"], r["room_min"])],
                        formula_min=R(formula_rooms([len(g) for g in LAYOUT[k]], P_DOWN, 0.001) * T_YEAR, 4))
    main_["diff_min_B_minus_A"] = R(res["B"]["minutes"].mean() - res["A"]["minutes"].mean(), 4)
    main_["ratio_B_over_A"] = R(res["B"]["minutes"].mean() / res["A"]["minutes"].mean(), 4)
    main_["formula_diff_min"] = R(main_["B"]["formula_min"] - main_["A"]["formula_min"], 4)
    main_["A_over_indep5"] = R(res["A"]["minutes"].mean() / r0["minutes"].mean(), 4)
    main_["A_over_indep5_formula"] = R(main_["A"]["formula_min"] / (formula_down(5, P_DOWN) * T_YEAR), 4)
    # 作りどおり：1部屋だけが止まったとき残る台の数と、過半数（3台）が残るか
    left = {k: [{"room": j + 1, "in_room": len(g), "left": 5 - len(g), "majority_left": 5 - len(g) >= 3}
                for j, g in enumerate(LAYOUT[k])] for k in ("A", "B")}
    main_["one_room_down_left"] = left
    out["main"] = main_

    # 確かめ：部屋の止まり 0.01%・0.5%（seed は 企画の詳しい決まり の見込みと同じ 266501・266502）
    robust = []
    for q, sd in ((0.0001, 266501), (0.001, NO), (0.005, 266502)):
        Rq = Rm if sd == NO else make_field(seed=sd, n=3, p=q)
        a = res["A"] if sd == NO else run(B0, Rq, LAYOUT["A"])
        b = res["B"] if sd == NO else run(B0, Rq, LAYOUT["B"])
        robust.append({"room_p_pct": q * 100, "room_seed": sd, "A_min": R(a["minutes"].mean(), 4), "B_min": R(b["minutes"].mean(), 4),
                       "diff_min": R(b["minutes"].mean() - a["minutes"].mean(), 4),
                       "A_formula_min": R(formula_rooms([2, 2, 1], P_DOWN, q) * T_YEAR, 4),
                       "B_formula_min": R(formula_rooms([3, 2], P_DOWN, q) * T_YEAR, 4),
                       "A_zero_years_pct": R((a["minutes"] == 0).mean() * 100, 2), "B_zero_years_pct": R((b["minutes"] == 0).mean() * 100, 2)})
    out["robust_room_p"] = robust
    # 確かめ：部屋を作り直す（266501〜266505、p＝0.1%）
    reseed = []
    for sd in [NO * 100 + k for k in range(1, 6)]:
        Rq = make_field(seed=sd, n=3, p=0.001)
        a = run(B0, Rq, LAYOUT["A"]); b = run(B0, Rq, LAYOUT["B"])
        reseed.append({"room_seed": sd, "A_min": R(a["minutes"].mean(), 4), "B_min": R(b["minutes"].mean(), 4),
                       "diff_min": R(b["minutes"].mean() - a["minutes"].mean(), 4),
                       "room_down_frac_pct": [R(x * 100, 4) for x in down_frac(Rq)]})
    out["reseed_rooms"] = reseed
    out["reseed_range"] = {k: [min(x[k] for x in reseed), max(x[k] for x in reseed)] for k in ("A_min", "B_min", "diff_min")}

    with open(RES / f"a{NO}_main.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    with open(RES / "robust.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["kind", "room_p_pct", "room_seed", "A_min", "B_min", "diff_min", "A_formula_min", "B_formula_min"])
        for x in robust:
            w.writerow(["room_p", x["room_p_pct"], x["room_seed"], x["A_min"], x["B_min"], x["diff_min"], x["A_formula_min"], x["B_formula_min"]])
        for x in reseed:
            w.writerow(["reseed_rooms", 0.1, x["room_seed"], x["A_min"], x["B_min"], x["diff_min"], "", ""])
    with open(DATA / "yearly_minutes.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["year", "A_221", "B_32", "no_room_5"])
        for i in range(len(r0["minutes"])):
            w.writerow([i + 1, int(res["A"]["minutes"][i]), int(res["B"]["minutes"][i]), int(r0["minutes"][i])])

    # 図1：1年の平均の止まる分と内わけ
    fig, ax = plt.subplots(figsize=(7.6, 4.2))
    cats = [("no_room", "部屋は止まっていない（台だけで3台以上）", GRAY),
            ("room_plus_machine", "部屋が止まり、ほかの台も止まっている", BLUE),
            ("room_alone", "止まった部屋の台だけで3台以上", ORANGE)]
    for i, k in enumerate(("A", "B")):
        left_ = 0.0
        for c, lab, col in cats:
            v = main_[k]["breakdown_min_mean"][c]
            ax.barh(i, v, left=left_, color=col, label=lab if i == 0 else None, height=0.55)
            left_ += v
        ax.text(left_ + 8, i, f"{main_[k]['min_mean']:,.3f}分", va="center", fontsize=10)
    ax.set_yticks([0, 1]); ax.set_yticklabels([NAME["A"], NAME["B"]]); ax.invert_yaxis()
    ax.set_xlim(0, max(main_["B"]["min_mean"], 1) * 1.18)
    ax.set_xlabel("全体が止まった分（1年の平均、分）")
    ax.set_title("5台を部屋に分けたときの、全体が止まった分と内わけ（部屋の止まり0.1%）")
    ax.legend(loc="upper right", fontsize=8.5, frameon=False)
    save(fig, f"a{NO}_minutes_breakdown.png", SRC)

    # 図2：年ごとの止まった分の分布（上から数えた割合）
    fig, ax = plt.subplots(figsize=(7.6, 4.2))
    for key, lab, col in (("A", NAME["A"], BLUE), ("B", NAME["B"], ORANGE), ("0", "部屋なしの5台", GRAY)):
        m = np.sort(r0["minutes"] if key == "0" else res[key]["minutes"])
        xs = np.unique(m)
        ys = 1 - np.searchsorted(m, xs, side="left") / len(m)   # その分以上の年の割合
        ax.step(xs, ys * 100, where="post", color=col, label=lab)
    ax.set_xscale("symlog", linthresh=10); ax.set_yscale("log")
    ax.set_xlim(0, 10000); ax.set_ylim(0.009, 110)
    ax.set_xlabel("1年に全体が止まった分（分、10分より上は対数の目盛り）")
    ax.set_ylabel("その分以上止まった年の割合（%、対数）")
    ax.set_title("年ごとの全体が止まった分（1年を10,000回）")
    ax.legend(frameon=False, fontsize=9)
    save(fig, f"a{NO}_yearly_ccdf.png", SRC)

    # 図3：部屋の止まりの割合を変えた確かめ
    fig, ax = plt.subplots(figsize=(7.6, 4.2))
    xs = np.arange(len(robust)); wd = 0.36
    ax.bar(xs - wd / 2, [x["A_min"] for x in robust], wd, color=BLUE, label=NAME["A"])
    ax.bar(xs + wd / 2, [x["B_min"] for x in robust], wd, color=ORANGE, label=NAME["B"])
    for i, x in enumerate(robust):
        ax.text(i - wd / 2, x["A_min"] * 1.15, f"{x['A_min']:,.2f}", ha="center", fontsize=8.5)
        ax.text(i + wd / 2, x["B_min"] * 1.15, f"{x['B_min']:,.2f}", ha="center", fontsize=8.5)
    ax.set_yscale("log"); ax.set_ylim(1, 20000)
    ax.set_xticks(xs); ax.set_xticklabels([f"部屋の止まり{x['room_p_pct']:g}%" for x in robust])
    ax.set_ylabel("全体が止まった分（1年の平均、分、対数）")
    ax.set_title("部屋の止まりの割合を変えたとき（台は1%）")
    ax.legend(frameon=False, fontsize=9, loc="upper left")
    save(fig, f"a{NO}_room_p_robust.png", SRC.replace("（seed 2665）", "（seed 2665、0.01% は266501、0.5% は266502）"))
    print(json.dumps({k: out[k] for k in ("same_as_system_stats_all_first2500y", "robust_room_p", "reseed_range")}, ensure_ascii=False, indent=1)[:6000])
    print("all_equal", out["field_check"]["all_equal"])
    print("run_sec", round(time.time() - t0, 1))


if __name__ == "__main__":
    main()
