"""1384 締め切りまでの余裕の少ない順と、締め切りの近い順は、どれだけ同じ順番になり、遅れはどちらが小さいのか？（架空のデータ）

作成者が置いた架空の工房（B工房）。朝の時点で、仕事の札が20件たまっている。1か所で1件ずつこなす。
札には作業の時間と締め切りが書いてある（作業の時間の見込みは本当の時間と同じに置いた）。
余裕＝締め切りまでの時間−作業の時間。全部の札が朝にそろっていて、どの時点で数えても「締め切りまでの時間」から
同じ経過時間が引かれるだけなので、余裕の少ない順は途中で並べ直しても変わらない（作りどおり）。
並べ方：締め切りの近い順／余裕の少ない順／遅れる件数がいちばん少なくなる並べ方（締め切りの近い順に入れていき、
遅れが出たらそれまでで作業の時間がいちばん長い仕事を最後に回す、という手順で求める。件数の最小になることが知られている）。
確かめ：作業の時間のばらつき（3通り）× 締め切りの位置（3通り）× 締め切りの散らばり（3通り）＝27通り。
"""
import json
import time
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from common import RES, DATA, save, BLUE, ORANGE, GRAY, INK, LIGHT, GREEN

SEED = 1384
SRC = "架空の工房の仕事の札（作成者が置いた分布からの乱数、seed 1384）"
N = 20
P_MEAN = 30.0
BASE = dict(cv=0.8, center=0.7, width=0.8)
DAYS = 4000
DAYS_CHECK = 1000


def make_days(rng, days, cv, center, width):
    s = np.sqrt(np.log(1 + cv ** 2))
    m = np.log(P_MEAN) - s * s / 2
    p = rng.lognormal(m, s, (days, N))
    P = p.sum(axis=1, keepdims=True)
    d = P * rng.uniform(center - width / 2, center + width / 2, (days, N))
    return p, d


def finish(p, order):
    rows = np.arange(p.shape[0])[:, None]
    po = p[rows, order]
    c = np.cumsum(po, axis=1)
    comp = np.empty_like(p)
    comp[rows, order] = c
    return comp


def min_late_order(p, d):
    """遅れる件数がいちばん少なくなる並べ方（1日ずつ）"""
    D, n = p.shape
    out = np.empty((D, n), dtype=int)
    for i in range(D):
        deadline = np.argsort(d[i], kind="stable")
        kept, t, moved = [], 0.0, []
        for j in deadline:
            kept.append(j)
            t += p[i, j]
            if t > d[i, j]:
                k = max(kept, key=lambda x: p[i, x])
                kept.remove(k)
                t -= p[i, k]
                moved.append(k)
        out[i] = kept + moved
    return out


def metrics(p, d, comp):
    lat = comp - d
    return dict(late=(lat > 1e-9).sum(axis=1), max_late=np.maximum(lat.max(axis=1), 0),
                tardy=np.maximum(lat, 0).sum(axis=1), mean_finish=comp.mean(axis=1))


def agreement(d, s):
    """同じ向きに並んだ組の割合・同じ位置の仕事の割合・まったく同じ順の日"""
    n = d.shape[1]
    iu = np.triu_indices(n, 1)
    dd = np.sign(d[:, iu[0]] - d[:, iu[1]])
    ss = np.sign(s[:, iu[0]] - s[:, iu[1]])
    pair = (dd == ss).mean(axis=1)
    o1 = np.argsort(d, axis=1, kind="stable")
    o2 = np.argsort(s, axis=1, kind="stable")
    pos = (o1 == o2).mean(axis=1)
    same = (o1 == o2).all(axis=1)
    return pair, pos, same, o1, o2


def r(x, k=4):
    return float(round(float(x), k))


def summ(m):
    return {"late_jobs": r(m["late"].mean(), 3), "zero_late_day_pct": r((m["late"] == 0).mean() * 100, 2),
            "max_late_min": r(m["max_late"].mean(), 2), "tardy_total_min": r(m["tardy"].mean(), 1),
            "mean_finish_min": r(m["mean_finish"].mean(), 2)}


def evaluate(p, d):
    s = d - p
    pair, pos, same, o_deadline, o_ls = agreement(d, s)
    o_ml = min_late_order(p, d)
    me = metrics(p, d, finish(p, o_deadline))
    ml = metrics(p, d, finish(p, o_ls))
    mm = metrics(p, d, finish(p, o_ml))
    return pair, pos, same, o_deadline, o_ls, o_ml, me, ml, mm


def main():
    t0 = time.time()
    rng = np.random.default_rng(SEED)
    out = {"setting": {"jobs_per_day": N, "p_mean_min": P_MEAN, **BASE, "days": DAYS, "pairs_per_day": N * (N - 1) // 2,
                       "deadline": "その日の作業の時間の合計×一様（center−width/2〜center+width/2）"}}

    p, d = make_days(rng, DAYS, **BASE)
    pair, pos, same, o_deadline, o_ls, o_ml, me, ml, mm = evaluate(p, d)
    base = {
        "pair_same_pct": r(pair.mean() * 100, 2),
        "pair_same_pct_p10": r(np.percentile(pair, 10) * 100, 2),
        "pair_same_pct_p90": r(np.percentile(pair, 90) * 100, 2),
        "same_position_pct": r(pos.mean() * 100, 2),
        "identical_day_pct": r(same.mean() * 100, 2),
        "first_job_same_pct": r((o_deadline[:, 0] == o_ls[:, 0]).mean() * 100, 2),
        "deadline": summ(me), "slack": summ(ml), "min_late": summ(mm),
        "slack_more_late_day_pct": r((ml["late"] > me["late"]).mean() * 100, 2),
        "slack_fewer_late_day_pct": r((ml["late"] < me["late"]).mean() * 100, 2),
        "same_late_day_pct": r((ml["late"] == me["late"]).mean() * 100, 2),
        "deadline_max_le_slack_all_days": bool((me["max_late"] <= ml["max_late"] + 1e-9).all()),
        "slack_max_larger_day_pct": r((ml["max_late"] > me["max_late"] + 1e-9).mean() * 100, 2),
        "slack_tardy_smaller_day_pct": r((ml["tardy"] < me["tardy"] - 1e-9).mean() * 100, 2),
        "slack_finish_smaller_day_pct": r((ml["mean_finish"] < me["mean_finish"] - 1e-9).mean() * 100, 2),
        "min_late_le_both_all_days": bool(((mm["late"] <= me["late"]) & (mm["late"] <= ml["late"])).all()),
    }
    # 余裕の少ない順で、締め切りの近い順より前に出た仕事の作業の時間
    rows = np.arange(DAYS)[:, None]
    pos_e = np.empty_like(o_deadline); pos_e[rows, o_deadline] = np.arange(N)
    pos_l = np.empty_like(o_ls); pos_l[rows, o_ls] = np.arange(N)
    fw = pos_l < pos_e
    bk = pos_l > pos_e
    base["moved_forward_mean_min"] = r(p[fw].mean(), 2)
    base["moved_back_mean_min"] = r(p[bk].mean(), 2)
    base["not_moved_mean_min"] = r(p[(~fw) & (~bk)].mean(), 2)
    base["work_total_min"] = r(p.sum(axis=1).mean(), 1)
    out["base"] = base

    pd.DataFrame([{"order": "締め切りの近い順", **summ(me)}, {"order": "余裕の少ない順", **summ(ml)},
                  {"order": "遅れる件数が最少の並べ方", **summ(mm)}]).to_csv(RES / "base_orders.csv", index=False)

    # 確かめ：作業の時間をそろえると（ばらつき0）同じ順になる
    pe, de = make_days(rng, 500, 1e-9, BASE["center"], BASE["width"])
    pr, _, sm, *_ = agreement(de, de - pe)
    out["equal_times_identical_day_pct"] = r(sm.mean() * 100, 2)

    # 27通り
    rows_ = []
    for cv in [0.3, 0.8, 1.5]:
        for c in [0.4, 0.55, 0.7]:
            for w in [0.2, 0.5, 0.8]:
                pp, dd = make_days(rng, DAYS_CHECK, cv, c, w)
                a, ps, sm, _, _, _, e, l, m = evaluate(pp, dd)
                rows_.append({"cv": cv, "center": c, "width": w,
                              "pair_same_pct": r(a.mean() * 100, 2), "identical_day_pct": r(sm.mean() * 100, 2),
                              "deadline_late": r(e["late"].mean(), 3), "slack_late": r(l["late"].mean(), 3),
                              "min_late": r(m["late"].mean(), 3),
                              "deadline_max_late": r(e["max_late"].mean(), 1), "slack_max_late": r(l["max_late"].mean(), 1),
                              "deadline_tardy": r(e["tardy"].mean(), 1), "slack_tardy": r(l["tardy"].mean(), 1),
                              "slack_minus_deadline_late": r(l["late"].mean() - e["late"].mean(), 3),
                              "slack_better_late_days": int((l["late"] < e["late"]).sum()),
                              "slack_better_max_days": int((l["max_late"] < e["max_late"] - 1e-9).sum()),
                              "slack_better_tardy_days": int((l["tardy"] < e["tardy"] - 1e-9).sum()),
                              "slack_better_finish_days": int((l["mean_finish"] < e["mean_finish"] - 1e-9).sum())})
    ck = pd.DataFrame(rows_)
    ck.to_csv(RES / "settings.csv", index=False)
    out["settings"] = {
        "n": len(ck),
        "pair_same_min": r(ck["pair_same_pct"].min(), 2), "pair_same_max": r(ck["pair_same_pct"].max(), 2),
        "slack_more_late_n": int((ck["slack_minus_deadline_late"] > 0).sum()),
        "slack_fewer_late_n": int((ck["slack_minus_deadline_late"] < 0).sum()),
        "late_diff_min": r(ck["slack_minus_deadline_late"].min(), 3), "late_diff_max": r(ck["slack_minus_deadline_late"].max(), 3),
        "slack_max_late_larger_n": int((ck["slack_max_late"] > ck["deadline_max_late"]).sum()),
        "slack_tardy_smaller_n": int((ck["slack_tardy"] < ck["deadline_tardy"]).sum()),
        "days_total": int(len(ck) * DAYS_CHECK),
        "slack_better_days_any_metric": int(ck[["slack_better_late_days", "slack_better_max_days",
                                                "slack_better_tardy_days", "slack_better_finish_days"]].values.sum()),
    }

    # データ
    i = 0
    pd.DataFrame({"job": np.arange(1, N + 1), "minutes": np.round(p[i], 2), "deadline_min": np.round(d[i], 1),
                  "slack_min": np.round(d[i] - p[i], 1),
                  "deadline_pos": pos_e[i] + 1, "slack_pos": pos_l[i] + 1,
                  "deadline_finish": np.round(finish(p[i:i + 1], o_deadline[i:i + 1])[0], 1),
                  "slack_finish": np.round(finish(p[i:i + 1], o_ls[i:i + 1])[0], 1)}).to_csv(DATA / "example_day.csv", index=False)
    pd.DataFrame({"day": np.arange(1, 501), "pair_same_pct": np.round(pair[:500] * 100, 2),
                  "deadline_late": me["late"][:500], "slack_late": ml["late"][:500], "min_late": mm["late"][:500],
                  "deadline_max_late": np.round(me["max_late"][:500], 1),
                  "slack_max_late": np.round(ml["max_late"][:500], 1)}).to_csv(DATA / "days_500.csv", index=False)
    out["example"] = {"pair_same_pct": r(pair[i] * 100, 2), "deadline_late": int(me["late"][i]), "slack_late": int(ml["late"][i]),
                      "deadline_max_late": r(me["max_late"][i], 1), "slack_max_late": r(ml["max_late"][i], 1)}

    # 図1：基本の3つの並べ方
    fig, axs = plt.subplots(1, 3, figsize=(10.5, 4.0))
    names = ["締め切りの\n近い順", "余裕の\n少ない順", "遅れる件数\nが最少"]
    cols = [BLUE, ORANGE, GREEN]
    for ax, key, lab in zip(axs, ["late_jobs", "max_late_min", "tardy_total_min"],
                            ["遅れた仕事（件）", "いちばん大きい遅れ（分）", "遅れの合計（分）"]):
        v = [base["deadline"][key], base["slack"][key], base["min_late"][key]]
        ax.bar(range(3), v, color=cols)
        for k_, x in enumerate(v):
            ax.text(k_, x, f"{x:g}", ha="center", va="bottom", fontsize=9)
        ax.set_xticks(range(3), names, fontsize=9)
        ax.set_ylim(0, max(v) * 1.18)
        ax.set_title(lab, fontsize=11)
    fig.suptitle("1日の平均（基本の置き方、4,000日）", fontsize=12, y=1.05)
    save(fig, "a1384_base_orders.png", SRC)

    # 図2：例の1日の順番
    fig, ax = plt.subplots(figsize=(5.6, 5.0))
    ax.scatter(pos_e[i] + 1, pos_l[i] + 1, s=20 + p[i] * 2.0, color=BLUE, alpha=0.7)
    ax.plot([1, N], [1, N], color=GRAY, lw=0.8)
    ax.set_xlim(0, N + 1); ax.set_ylim(0, N + 1)
    ax.set_xticks([1, 5, 10, 15, 20]); ax.set_yticks([1, 5, 10, 15, 20])
    ax.set_xlabel("締め切りの近い順での順番")
    ax.set_ylabel("余裕の少ない順での順番")
    ax.set_title("例の1日（点の大きさは作業の時間）", fontsize=12)
    save(fig, "a1384_example_day.png", SRC)

    # 図3：27通り
    fig, ax = plt.subplots(figsize=(7.4, 4.6))
    mk = {0.3: "o", 0.8: "s", 1.5: "^"}
    for cv in [0.3, 0.8, 1.5]:
        sub = ck[ck["cv"] == cv]
        ax.scatter(sub["pair_same_pct"], sub["slack_minus_deadline_late"], marker=mk[cv], s=40,
                   label=f"作業の時間のばらつき {cv}", color={0.3: GREEN, 0.8: BLUE, 1.5: ORANGE}[cv])
    ax.axhline(0, color=INK, lw=0.8)
    ax.set_xlabel("同じ向きに並んだ組の割合（%）")
    ax.set_ylabel("遅れた件数の差（件、余裕の順−締め切りの順）")
    ax.set_title("27通りの置き方（各1,000日）：差はどれも0より大きかった", fontsize=12)
    ax.legend(frameon=False, fontsize=9)
    save(fig, "a1384_settings.png", SRC)

    out["run_sec"] = round(time.time() - t0, 1)
    with open(RES / "a1384_main.json", "w", encoding="utf-8") as f:
        json.dump({k: v for k, v in out.items() if k != "run_sec"}, f, ensure_ascii=False, indent=1)
    print(json.dumps(out, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
