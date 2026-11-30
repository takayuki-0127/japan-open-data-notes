"""A1758 断られた処理を100ms後に1回やり直すと、最後まで断られる処理はどれだけ減り、断られる回数と使用量の最大はどう動くのか"""
import json, time
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from common import (make_field, check_field, run_limited, usage_ms, max_mean, first_ge, save, FIG, RES, DATA,
                    BLUE, ORANGE, GRAY, INK, LIGHT, GREEN, SKIP_MS, HOUR_MS, HOURS)

SCENE_SEED = 1758   # この場面は乱数を使わない（場の処理の列に決まりを当てるだけ）
LIMIT = 2048
DELAY = 100
SRC = "出典：架空のアプリ1つと台1つの処理の列200時間（作成者が置いた値。共通の場 seed 1749）"


def one(hours, limit, delay, keep_detail=False, base_ok=None, with_usage=True):
    """200時間を流して数える。数えるのは60秒以後に来た処理（元の来た時刻で数える）"""
    rows, det = [], []
    for h, (t, mb, d) in enumerate(hours):
        r = run_limited(t, mb, d, limit, delay)
        ok, rt, org = r["ok"], r["retry"], r["orig"]
        cnt = t[org] >= SKIP_MS
        first_bad = (~ok) & (~rt) & cnt
        retry_ok = ok & rt & cnt
        retry_bad = (~ok) & rt & cnt
        if with_usage:
            u = usage_ms(r["time"][ok], r["mb"][ok], r["rel"][ok])
            mx, mn = max_mean(u)
            near = float((u[SKIP_MS:] > limit - 100).mean() * 100)
        else:
            mx = mn = near = np.nan
        final_bad = int(first_bad.sum() - retry_ok.sum()) if delay is not None else int(first_bad.sum())
        row = {"hour": h + 1, "first_rejected": int(first_bad.sum()), "retry_passed": int(retry_ok.sum()),
               "retry_rejected": int(retry_bad.sum()), "final_rejected": final_bad,
               "rejections_total": int(first_bad.sum() + retry_bad.sum()), "max_mb": mx, "mean_mb": mn,
               "near_limit_ms_pct": near, "retry_start_after_hour": int((rt & (r["time"] >= HOUR_MS)).sum()),
               "retry_passed_incl_first60s": int((ok & rt).sum())}
        rows.append(row)
        if keep_detail:
            idx = np.flatnonzero(first_bad)
            # やり直しの成否を元の番号で引く
            okr = {int(o): bool(k) for o, k in zip(org[rt], ok[rt])}
            for i in idx:
                o = int(org[i])
                det.append({"hour": h + 1, "arrive_ms": int(t[o]), "rem_ms": int(t[o] % 1000), "mb": int(mb[o]),
                            "dur_ms": int(d[o]), "retry_passed": okr.get(o) if delay is not None else None,
                            "rejected_without_retry": None if base_ok is None else bool(not base_ok[h][o])})
    return pd.DataFrame(rows), pd.DataFrame(det)


def orig_ok(hours, limit):
    """やり直しなしで、元の処理ごとに通ったか"""
    res = []
    for t, mb, d in hours:
        r = run_limited(t, mb, d, limit, None)
        res.append(r["ok"])
    return res


def summ(df):
    return {"first_rejected": int(df["first_rejected"].sum()), "retry_passed": int(df["retry_passed"].sum()),
            "retry_rejected": int(df["retry_rejected"].sum()), "final_rejected": int(df["final_rejected"].sum()),
            "rejections_total": int(df["rejections_total"].sum()),
            "final_rejected_per_hour": float(df["final_rejected"].mean()),
            "rejections_per_hour": float(df["rejections_total"].mean()),
            "hours_with_final_rejected": int((df["final_rejected"] > 0).sum()),
            "max_mean": float(df["max_mb"].mean()),
            "max_q50": first_ge(df["max_mb"], 0.5) if df["max_mb"].notna().all() else None,
            "max_q90": first_ge(df["max_mb"], 0.9) if df["max_mb"].notna().all() else None, "max_max": float(df["max_mb"].max()),
            "use_mean": float(df["mean_mb"].mean()), "near_limit_ms_pct": float(df["near_limit_ms_pct"].mean()),
            "retry_start_after_hour": int(df["retry_start_after_hour"].sum()),
            "retry_passed_incl_first60s": int(df["retry_passed_incl_first60s"].sum())}


def main():
    t0 = time.time()
    hours = make_field()
    fc = check_field(hours)
    out = {"field_check": {"expected": fc["expected"], "got": fc["got"], "all_match": fc["all_match"]},
           "limit_mb": LIMIT, "delay_ms": DELAY, "counted": "60秒以後に来た処理（元の来た時刻）"}
    # 確かめ：断るたびに後ろを直す作りが、通った処理だけから数え直した使用量と同じか（2つの時間、上限1,722MB・100ms後）
    chk = []
    for h in [0, 5]:
        t, mb, d = hours[h]
        r = run_limited(t, mb, d, 1722, 100)
        okk = r["ok"]; m2 = np.where(okk, r["mb"], 0)
        ns = int(r["rel"].max()) // 1000 + 2
        fr = np.concatenate([[0], np.cumsum(np.bincount(r["rel"] // 1000, weights=m2, minlength=ns))])
        u2 = 300 + np.cumsum(m2) - fr[r["time"] // 1000 + 1]
        chk.append({"hour": h + 1, "same_u_for_passed": bool(np.array_equal(u2[okk], r["u"][okk])),
                    "all_rejected_over_limit": bool(((u2 + r["mb"])[~okk] > 1722).all())})
    out["impl_check"] = chk
    nl = np.array(fc["hourly_max"])
    out["no_limit"] = {"max_mean": float(nl.mean()), "use_mean": float(np.mean(fc["hourly_mean"])),
                       "hours_max_over_limit": int((nl > LIMIT).sum())}
    base_ok = orig_ok(hours, LIMIT)
    d0, det0 = one(hours, LIMIT, None, keep_detail=True)
    d1, det1 = one(hours, LIMIT, DELAY, keep_detail=True, base_ok=base_ok)
    s0, s1 = summ(d0), summ(d1)
    out["no_retry"], out["retry"] = s0, s1
    # 同じ時間どうしの比べ
    same = d0[["hour", "final_rejected", "max_mb", "mean_mb"]].merge(
        d1[["hour", "final_rejected", "rejections_total", "max_mb", "mean_mb"]], on="hour", suffixes=("_no", "_retry"))
    same.to_csv(RES / "hourly_no_vs_retry.csv", index=False)
    out["compare"] = {
        "final_rejected_change_pct": float((s1["final_rejected"] / s0["final_rejected"] - 1) * 100),
        "rejections_change_pct": float((s1["rejections_total"] / s0["first_rejected"] - 1) * 100),
        "hours_final_down": int((same["final_rejected_retry"] < same["final_rejected_no"]).sum()),
        "hours_final_same": int((same["final_rejected_retry"] == same["final_rejected_no"]).sum()),
        "hours_final_up": int((same["final_rejected_retry"] > same["final_rejected_no"]).sum()),
        "hours_rejections_up": int((same["rejections_total"] > same["final_rejected_no"]).sum()),
        "hours_max_up": int((same["max_mb_retry"] > same["max_mb_no"]).sum()),
        "hours_max_same": int((same["max_mb_retry"] == same["max_mb_no"]).sum()),
        "hours_max_down": int((same["max_mb_retry"] < same["max_mb_no"]).sum()),
        "max_diff_mean": float((same["max_mb_retry"] - same["max_mb_no"]).mean()),
        "use_mean_diff": float((same["mean_mb_retry"] - same["mean_mb_no"]).mean()),
        "hours_any_rejected_no_retry": int((same["final_rejected_no"] > 0).sum()),
    }
    # 1回目に断られた処理のうち、やり直しがなければ通っていた（やり直しの量に押し出された）もの
    det1.to_csv(DATA / "first_rejected_with_retry.csv", index=False)
    det0.to_csv(DATA / "rejected_no_retry.csv", index=False)
    out["pushed_out"] = {"first_rejected_but_ok_without_retry": int((det1["rejected_without_retry"] == False).sum()),
                         "pushed_out_retry_passed": int(((det1["rejected_without_retry"] == False) & (det1["retry_passed"] == True)).sum())}
    # 直前の片付けからの経過（100msごと）でのやり直しの成否
    det1["bin"] = det1["rem_ms"] // 100
    g = det1.groupby("bin").agg(first_rejected=("rem_ms", "size"), retry_passed=("retry_passed", "sum"))
    g = g.reindex(range(10), fill_value=0)
    g["retry_pass_pct"] = np.where(g["first_rejected"] > 0, g["retry_passed"] / g["first_rejected"].clip(lower=1) * 100, np.nan)
    g.index = [f"{100*i}〜{100*i+99}" for i in g.index]
    g.to_csv(RES / "retry_by_remainder.csv")
    cross = det1["rem_ms"] >= 1000 - DELAY
    out["by_remainder"] = {"rem_ge900_first_rejected": int(cross.sum()), "rem_ge900_pass_pct": float(det1.loc[cross, "retry_passed"].mean() * 100),
                           "rem_lt900_first_rejected": int((~cross).sum()), "rem_lt900_pass_pct": float(det1.loc[~cross, "retry_passed"].mean() * 100),
                           "rem_ge900_share_pct": float(cross.mean() * 100),
                           "rem_0_799_first_rejected": int((det1["rem_ms"] < 800).sum()),
                           "rem_0_799_retry_passed": int(det1.loc[det1["rem_ms"] < 800, "retry_passed"].sum()),
                           "table": {k: {kk: (None if (isinstance(vv, float) and np.isnan(vv)) else vv) for kk, vv in v.items()}
                                     for k, v in g.to_dict(orient="index").items()}}
    # 確かめ：やり直すまでの時間・上限
    rb = []
    for lim, dl in [(LIMIT, None), (LIMIT, 50), (LIMIT, 100), (LIMIT, 200), (LIMIT, 500), (LIMIT, 1000),
                    (2152, None), (2152, 100), (1722, None), (1722, 100)]:
        if (lim, dl) == (LIMIT, None):
            s = s0
        elif (lim, dl) == (LIMIT, DELAY):
            s = s1
        else:
            s = summ(one(hours, lim, dl, with_usage=False)[0])
        rb.append({"limit_mb": lim, "delay_ms": "なし" if dl is None else dl, **s})
    rb = pd.DataFrame(rb)
    for lim in rb["limit_mb"].unique():
        none = rb[(rb["limit_mb"] == lim) & (rb["delay_ms"] == "なし")].iloc[0]
        k = rb["limit_mb"] == lim
        rb.loc[k, "final_change_vs_none_pct"] = (rb.loc[k, "final_rejected"] / none["final_rejected"] - 1) * 100
        rb.loc[k, "rejections_change_vs_none_pct"] = (rb.loc[k, "rejections_total"] / none["rejections_total"] - 1) * 100
    rb.to_csv(RES / "robust_delay_limit.csv", index=False)
    out["robust"] = [{k: (None if (isinstance(v, float) and np.isnan(v)) else v) for k, v in r.items()} for r in rb.to_dict(orient="records")]
    d0.to_csv(DATA / "hourly_no_retry.csv", index=False)
    d1.to_csv(DATA / "hourly_retry_100ms.csv", index=False)
    json.dump(out, open(RES / "a1758_main.json", "w"), ensure_ascii=False, indent=1, default=float)

    # 図1：件数の比べ
    fig, ax = plt.subplots(figsize=(7.2, 4.2))
    labels = ["断られた回数\n（やり直しの分を含む）", "最後まで断られた処理"]
    v0 = [s0["first_rejected"], s0["final_rejected"]]
    v1 = [s1["rejections_total"], s1["final_rejected"]]
    x = np.arange(2)
    b0 = ax.bar(x - 0.2, v0, 0.38, color=GRAY, label="やり直しなし")
    b1 = ax.bar(x + 0.2, v1, 0.38, color=BLUE, label="100ms後に1回やり直す")
    for bars in (b0, b1):
        for b in bars:
            ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 15, f"{int(b.get_height()):,}", ha="center", fontsize=10)
    ax.set_xticks(x); ax.set_xticklabels(labels); ax.set_ylim(0, max(v1 + v0) * 1.18)
    ax.set_ylabel("200時間の合計（件）"); ax.legend(frameon=False, loc="upper right")
    ax.set_title("上限2,048MB：やり直すと最後まで断られる処理は減り、断られた回数は増えた")
    save(fig, "a1758_counts.png", SRC)

    # 図2：直前の片付けからの経過ごとのやり直しの成否
    fig, ax = plt.subplots(figsize=(7.6, 4.2))
    xs = np.arange(10)
    ax.bar(xs, g["first_rejected"], color=LIGHT, label="1回目に断られた処理")
    ax.bar(xs, g["retry_passed"], color=BLUE, label="そのうち、やり直しで通った処理")
    for i in xs:
        if g["first_rejected"].iloc[i] > 0:
            ax.text(i, g["first_rejected"].iloc[i] + 3, f"{g['retry_pass_pct'].iloc[i]:.1f}%", ha="center", fontsize=9)
    ax.set_xticks(xs); ax.set_xticklabels(g.index, rotation=30, fontsize=9)
    ax.set_xlabel("来た時刻の、直前の片付けからの経過（ms）"); ax.set_ylabel("200時間の件数")
    ax.set_ylim(0, g["first_rejected"].max() * 1.15)
    ax.legend(frameon=False, loc="upper left")
    ax.set_title("900ms以後に断られた処理は、やり直しが次の片付けのあとに回る")
    save(fig, "a1758_by_remainder.png", SRC, y=-0.1)

    # 図3：やり直すまでの時間を変えた確かめ
    r2 = rb[(rb["limit_mb"] == LIMIT)].copy()
    fig, ax = plt.subplots(figsize=(7.2, 4.2))
    lab = [str(v) if v != "なし" else "なし" for v in r2["delay_ms"]]
    xs = np.arange(len(r2))
    ax.bar(xs - 0.2, r2["rejections_total"].where(r2["delay_ms"] != "なし", r2["first_rejected"]), 0.38, color=GRAY, label="断られた回数")
    ax.bar(xs + 0.2, r2["final_rejected"], 0.38, color=BLUE, label="最後まで断られた処理")
    for i, (a, b) in enumerate(zip(r2["rejections_total"].where(r2["delay_ms"] != "なし", r2["first_rejected"]), r2["final_rejected"])):
        ax.text(i - 0.2, a + 12, f"{int(a):,}", ha="center", fontsize=8.5)
        ax.text(i + 0.2, b + 12, f"{int(b):,}", ha="center", fontsize=8.5)
    ax.set_xticks(xs); ax.set_xticklabels(["なし" if v == "なし" else f"{v:,}ms後" for v in r2["delay_ms"]])
    ax.set_xlabel("やり直すまでの時間"); ax.set_ylabel("200時間の合計（件）")
    ax.set_ylim(0, r2["rejections_total"].max() * 1.15); ax.legend(frameon=False, loc="upper right")
    ax.set_title("やり直すまでの時間を変えた確かめ（上限2,048MB）")
    save(fig, "a1758_robust_delay.png", SRC)
    print("done", round(time.time() - t0, 1))


if __name__ == "__main__":
    main()
