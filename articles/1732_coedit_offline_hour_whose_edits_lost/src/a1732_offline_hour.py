"""1732 1人が1時間つながらずに、つながったときにまとめて送ると、消えるのはその人の編集なのか、ほかの人の編集なのか（企画78の共通の場）"""
import json, time
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from common import (save, DATA, RES, BLUE, ORANGE, GRAY, INK, LIGHT, GREEN, make_field, make_edits, conflicts,
                    field_check, qpoint, send_times, N_DAYS, INTERVAL, DELAY, DAY_SEC)

SEED = 1732
OFF_TERM = 0                     # P01
OFF_START, OFF_END = 7200.0, 10800.0   # 11:00〜12:00（9:00 からの秒）
N_SETS = 200
SRC = "出典：架空の共有の表（企画78の共通の場、作成者が乱数で作成、共通の場 seed 1725、場面 seed 1732）"
t0 = time.time()

fd = make_field()
chk, cf0, sm0 = field_check(fd)
if not chk["matches_field_values"]:
    raise SystemExit("共通の場の確かめの値と合わない: " + json.dumps(chk, ensure_ascii=False))


def schedules(fd, off_term=None, start=OFF_START, end=OFF_END):
    """端末ごとの送る時刻。off_term は start 以上 end 未満の送る回をなくし、end ちょうどにまとめて送る"""
    S = [send_times(fd["phi"][k]) for k in range(fd["n_term"])]
    if off_term is not None and end > start:
        s = S[off_term]
        s = s[(s < start) | (s >= end)]
        if end < DAY_SEC:
            s = np.unique(np.append(s, end))
        S[off_term] = s
    return S


def conflicts_S(fd, S):
    """共通の場の衝突の数え方（common.conflicts と同じ）を、端末ごとの送る時刻 S を与えて数える"""
    ed = fd["edits"]; nt = fd["n_term"]
    flat = np.concatenate([S[k] + k * 1e5 for k in range(nt)])
    raw = np.concatenate(S)
    ends = np.cumsum([s.size for s in S])
    t, term = ed["t"], ed["term"]
    send = raw[np.searchsorted(flat, t + term * 1e5, "left")]
    arr = send + DELAY
    # 受け取りまでの長さは「送るまでの間＋0.2秒＋相手が次に送るまでの間」より長くならないので、
    # 送る時刻の間（0時からの最初の回を含む）のいちばん長いもの×2＋0.2秒より離れた組は衝突にならない
    gap = max(float(np.diff(np.concatenate([[0.0], s])).max()) for s in S)
    W = 2 * gap + DELAY + 1e-6
    key = (ed["day"].astype(np.int64) * fd["n_rows"] + (ed["row"] - 1)) * fd["n_cols"] + ed["col"]
    o = np.lexsort((term, ed["tms"], key))
    ks, ts = key[o], t[o]
    A, B = [], []
    idx = np.arange(ks.size - 1)
    d = 1
    while idx.size:
        idx = idx[idx + d < ks.size]
        idx = idx[(ks[idx + d] == ks[idx]) & (ts[idx + d] - ts[idx] < W)]
        A.append(o[idx]); B.append(o[idx + d]); d += 1
    a = np.concatenate(A); b = np.concatenate(B)
    keep = term[a] != term[b]
    a, b = a[keep], b[keep]
    tb = term[b]
    j = np.searchsorted(flat, arr[a] + tb * 1e5, "left")
    ok = j < ends[tb]
    recv = np.full(a.size, np.inf)
    recv[ok] = raw[j[ok]]
    c = t[b] < recv
    a, b = a[c], b[c]
    a_first = (arr[a] < arr[b]) | ((arr[a] == arr[b]) & (term[a] < term[b]))
    loser = np.where(a_first, a, b)       # 先に着いて上書きされた方
    winner = np.where(a_first, b, a)
    return {"pair_a": a, "pair_b": b, "loser": loser, "winner": winner, "lost": np.unique(loser), "arr": arr}


def tally(fd, cf, off_term=OFF_TERM):
    ed = fd["edits"]; term = ed["term"]
    own = term == off_term
    lost = np.zeros(term.size, bool); lost[cf["lost"]] = True
    # 本当の時刻で後の編集が消えたもの（上書きした編集より本当は後に書いた）
    later_lost = np.zeros(term.size, bool)
    lt = cf["loser"][cf["loser"] == cf["pair_b"]]
    later_lost[lt] = True
    # ほかの人の消えた編集のうち、off_term の編集に上書きされたもの
    by_off = np.zeros(term.size, bool)
    by_off[cf["loser"][term[cf["winner"]] == off_term]] = True
    by_other = np.zeros(term.size, bool)
    by_other[cf["loser"][term[cf["winner"]] != off_term]] = True
    r = {"own_edits": int(own.sum()), "own_lost": int((lost & own).sum()),
         "own_lost_pct": float(100 * (lost & own).sum() / own.sum()),
         "others_edits": int((~own).sum()), "others_lost": int((lost & ~own).sum()),
         "others_lost_pct": float(100 * (lost & ~own).sum() / (~own).sum()),
         "others_lost_by_off_term": int((by_off & ~own).sum()),
         "others_lost_by_others_only": int((by_other & ~by_off & ~own).sum()),
         "lost_total": int(lost.sum()), "lost_pct": float(100 * lost.mean()),
         "later_lost_total": int(later_lost.sum()),
         "later_lost_own": int((later_lost & own).sum()), "later_lost_others": int((later_lost & ~own).sum()),
         "pairs": int(cf["pair_a"].size),
         "pairs_with_off_term": int(((term[cf["pair_a"]] == off_term) | (term[cf["pair_b"]] == off_term)).sum())}
    return r, lost, later_lost


# ---- 既定の送り方が common.conflicts と同じになることの確かめ ----
cf_base = conflicts_S(fd, schedules(fd))
same_as_common = bool(np.array_equal(cf_base["lost"], np.sort(cf0["lost"]))
                      and cf_base["pair_a"].size == cf0["pair_a"].size)
cf_off = conflicts_S(fd, schedules(fd, OFF_TERM))
base, lost_b, later_b = tally(fd, cf_base)
off, lost_o, later_o = tally(fd, cf_off)

# ---- 時刻の帯ごと（編集を書いた時刻、1時間ずつ）の消えた編集 ----
ed = fd["edits"]
hour = np.minimum((ed["t"] // 3600).astype(int), 7)
own = ed["term"] == OFF_TERM
hrows = []
for h in range(8):
    m = hour == h
    hrows.append({"hour_from": f"{9 + h}:00", "own_edits": int((m & own).sum()), "others_edits": int((m & ~own).sum()),
                  "own_lost_base": int((m & own & lost_b).sum()), "own_lost_off": int((m & own & lost_o).sum()),
                  "others_lost_base": int((m & ~own & lost_b).sum()), "others_lost_off": int((m & ~own & lost_o).sum()),
                  "later_lost_base": int((m & later_b).sum()), "later_lost_off": int((m & later_o).sum())})
hours = pd.DataFrame(hrows)

# ---- 確かめ1：つながらない時間の長さ（11:00 から 0・15・30・60・120分） ----
lrows = []
for mins in [0, 15, 30, 60, 120]:
    cf = conflicts_S(fd, schedules(fd, OFF_TERM, OFF_START, OFF_START + 60 * mins)) if mins else cf_base
    r, _, _ = tally(fd, cf)
    lrows.append({"offline_min": mins, **r})
lengths = pd.DataFrame(lrows)

# ---- 確かめ2：つながらない1時間の時刻（10・11・14・15時台） ----
srows = []
for st in [3600.0, 7200.0, 18000.0, 21600.0]:
    r, _, _ = tally(fd, conflicts_S(fd, schedules(fd, OFF_TERM, st, st + 3600)))
    srows.append({"offline_from": f"{9 + int(st // 3600)}:00", **r})
starts = pd.DataFrame(srows)

# ---- 確かめ3：つながらない端末を P01〜P20 のどれにしても向きが同じか（送り方の決まりの確かめ。人を比べるためではない） ----
trows = []
for k in range(fd["n_term"]):
    rb, _, _ = tally(fd, cf_base, k)
    ro, _, _ = tally(fd, conflicts_S(fd, schedules(fd, k)), k)
    trows.append({"offline_terminal": f"P{k + 1:02d}", "own_lost_pct_base": rb["own_lost_pct"],
                  "own_lost_pct_off": ro["own_lost_pct"], "others_lost_pct_base": rb["others_lost_pct"],
                  "others_lost_pct_off": ro["others_lost_pct"],
                  "others_lost_by_off_term": ro["others_lost_by_off_term"], "own_lost_off": ro["own_lost"]})
terms = pd.DataFrame(trows)
terms_sum = {"own_down_count": int((terms.own_lost_pct_off < terms.own_lost_pct_base).sum()),
             "others_up_count": int((terms.others_lost_pct_off > terms.others_lost_pct_base).sum()),
             "others_lost_gt_own_lost_count": int((terms.others_lost_by_off_term > terms.own_lost_off).sum()),
             "own_change_pt_min": float((terms.own_lost_pct_off - terms.own_lost_pct_base).min()),
             "own_change_pt_max": float((terms.own_lost_pct_off - terms.own_lost_pct_base).max()),
             "others_change_pt_min": float((terms.others_lost_pct_off - terms.others_lost_pct_base).min()),
             "others_change_pt_max": float((terms.others_lost_pct_off - terms.others_lost_pct_base).max())}

# ---- 確かめ4：同じ作り方の250日を200組（種1732の生成器1つから続けて引く。P01 を11:00〜12:00 につながらなくする） ----
rng = np.random.default_rng(SEED)
mrows = []
for s in range(N_SETS):
    f2 = make_edits(rng)
    rb, _, _ = tally(f2, conflicts_S(f2, schedules(f2)))
    ro, _, _ = tally(f2, conflicts_S(f2, schedules(f2, OFF_TERM)))
    mrows.append({"set": s + 1, "own_lost_pct_base": rb["own_lost_pct"], "own_lost_pct_off": ro["own_lost_pct"],
                  "others_lost_pct_base": rb["others_lost_pct"], "others_lost_pct_off": ro["others_lost_pct"],
                  "own_lost_base": rb["own_lost"], "own_lost_off": ro["own_lost"],
                  "others_lost_base": rb["others_lost"], "others_lost_off": ro["others_lost"],
                  "others_lost_by_off_term_off": ro["others_lost_by_off_term"],
                  "later_lost_base": rb["later_lost_total"], "later_lost_off": ro["later_lost_total"]})
sets = pd.DataFrame(mrows)


def qs(v):
    v = np.asarray(v, float)
    return {"mean": float(v.mean()), "q10": float(qpoint(v, 0.1)), "q50": float(qpoint(v, 0.5)),
            "q90": float(qpoint(v, 0.9)), "min": float(v.min()), "max": float(v.max())}


sets_sum = {c: qs(sets[c]) for c in sets.columns if c != "set"}
sets_sum["own_change_pt"] = qs(sets.own_lost_pct_off - sets.own_lost_pct_base)
sets_sum["others_change_pt"] = qs(sets.others_lost_pct_off - sets.others_lost_pct_base)
sets_sum["own_extra_lost"] = qs(sets.own_lost_off - sets.own_lost_base)
sets_sum["others_extra_lost"] = qs(sets.others_lost_off - sets.others_lost_base)
sets_sum["own_down_or_same_sets"] = int((sets.own_lost_off <= sets.own_lost_base).sum())
sets_sum["own_down_sets"] = int((sets.own_lost_off < sets.own_lost_base).sum())
sets_sum["others_up_sets"] = int((sets.others_lost_off > sets.others_lost_base).sum())
sets_sum["others_extra_gt_own_extra_sets"] = int(((sets.others_lost_off - sets.others_lost_base)
                                                  > (sets.own_lost_off - sets.own_lost_base)).sum())

# ---- 保存 ----
summary = pd.DataFrame([{"rule": "base", **base}, {"rule": "P01_offline_11_12", **off}])
summary.to_csv(RES / "base_vs_offline.csv", index=False)
hours.to_csv(RES / "lost_by_hour.csv", index=False)
lengths.to_csv(RES / "by_offline_length.csv", index=False)
starts.to_csv(RES / "by_offline_start.csv", index=False)
terms.to_csv(RES / "by_offline_terminal.csv", index=False)
sets.to_csv(RES / "sets200.csv", index=False)
# P01 の送る時刻（1日、既定とつながらないとき）
Sb, So = schedules(fd), schedules(fd, OFF_TERM)
pd.DataFrame({"send_sec_from_9": np.concatenate([Sb[0], So[0]]),
              "rule": ["base"] * Sb[0].size + ["offline_11_12"] * So[0].size}).to_csv(DATA / "p01_send_times.csv", index=False)
d0 = ed["day"] == 0
pd.DataFrame({"time_ms_from_9": ed["tms"][d0], "terminal": [f"P{k + 1:02d}" for k in ed["term"][d0]],
              "row": ed["row"][d0], "col": ed["col"][d0] + 1}).to_csv(DATA / "field_day1_edits.csv", index=False)

h11 = hours.iloc[2]
headline = {"lost_total_increase": off["lost_total"] - base["lost_total"],
            "others_lost_increase": off["others_lost"] - base["others_lost"],
            "own_lost_change": off["own_lost"] - base["own_lost"],
            "own_lost_pct_change_pt": off["own_lost_pct"] - base["own_lost_pct"],
            "others_lost_pct_change_pt": off["others_lost_pct"] - base["others_lost_pct"],
            "later_lost_increase": off["later_lost_total"] - base["later_lost_total"],
            "later_lost_increase_hour11": int(h11.later_lost_off - h11.later_lost_base),
            "others_lost_hour11_ratio": float(h11.others_lost_off / h11.others_lost_base),
            "hours13_16_others_lost": [int(hours.others_lost_base[4:].sum()), int(hours.others_lost_off[4:].sum())],
            "hours13_16_own_lost": [int(hours.own_lost_base[4:].sum()), int(hours.own_lost_off[4:].sum())]}
out = {"field_check": chk, "base_equals_common": same_as_common, "headline": headline, "base": base, "offline": off,
       "p01_sends_per_day": {"base": int(Sb[0].size), "offline": int(So[0].size)},
       "by_offline_length": lrows, "by_offline_start": srows, "by_offline_terminal_summary": terms_sum,
       "sets200": sets_sum}

# ---- 図1：消えた編集の割合（P01 とほかの19台、既定とつながらないとき） ----
fig, ax = plt.subplots(figsize=(7, 4.2))
x = np.arange(2); w = 0.36
vb = [base["own_lost_pct"], base["others_lost_pct"]]; vo = [off["own_lost_pct"], off["others_lost_pct"]]
ax.bar(x - w / 2, vb, width=w, color=LIGHT, label="ふだんどおり60秒ごとに送る")
ax.bar(x + w / 2, vo, width=w, color=ORANGE, label="P01 が11:00〜12:00 につながらず、12:00 にまとめて送る")
for i in range(2):
    ax.text(i - w / 2, vb[i] + 0.01, f"{vb[i]:.3f}%", ha="center", fontsize=9)
    ax.text(i + w / 2, vo[i] + 0.01, f"{vo[i]:.3f}%", ha="center", fontsize=9)
ax.set_xticks(x, ["つながらない端末（P01）の編集", "ほかの19台の編集"])
ax.set_ylim(0, 0.65); ax.set_ylabel("上書きで消えた編集の割合（250日）")
ax.set_title("まとめて送ると、消える割合が増えたのはほかの19台の編集だった")
ax.legend(fontsize=8.5, frameon=False, loc="upper left")
save(fig, "a1732_lost_share_own_vs_others.png", SRC)

# ---- 図2：書いた時刻の帯ごとの消えた編集（ほかの19台、P01） ----
fig, ax = plt.subplots(figsize=(7.4, 4.2))
xh = np.arange(8); w = 0.2
ax.bar(xh - 1.5 * w, hours.others_lost_base, width=w, color=LIGHT, label="ほかの19台・ふだん")
ax.bar(xh - 0.5 * w, hours.others_lost_off, width=w, color=ORANGE, label="ほかの19台・P01 がつながらない")
ax.bar(xh + 0.5 * w, hours.own_lost_base, width=w, color=GRAY, label="P01・ふだん")
ax.bar(xh + 1.5 * w, hours.own_lost_off, width=w, color=BLUE, label="P01・つながらない")
ax.set_xticks(xh, [f"{9 + h}時台" for h in range(8)], fontsize=9)
ax.set_ylim(0, None); ax.set_ylabel("消えた編集の数（250日）")
ax.axvspan(1.5, 2.5, color=GRAY, alpha=0.12)
ax.set_title("つながらなかった11時台に書いたほかの台の編集が、多く消えた")
ax.legend(fontsize=8, frameon=False, loc="upper right")
save(fig, "a1732_lost_by_hour.png", SRC)

# ---- 図3：つながらない時間の長さごとの、消えた編集の割合 ----
fig, ax = plt.subplots(figsize=(7, 4.2))
ax.plot(lengths.offline_min, lengths.own_lost_pct, marker="o", color=BLUE, label="P01 の編集")
ax.plot(lengths.offline_min, lengths.others_lost_pct, marker="s", color=ORANGE, label="ほかの19台の編集")
for _, r in lengths.iterrows():
    if r.offline_min not in (0, 60, 120):
        continue
    up_own = r.own_lost_pct > r.others_lost_pct
    ax.text(r.offline_min, r.own_lost_pct + (0.03 if up_own else -0.06), f"{r.own_lost_pct:.3f}%", fontsize=8.5,
            color=BLUE, ha="center")
    ax.text(r.offline_min, r.others_lost_pct + (-0.06 if up_own else 0.03), f"{r.others_lost_pct:.3f}%", fontsize=8.5,
            color=ORANGE, ha="center")
ax.set_xticks([0, 15, 30, 60, 120]); ax.set_xlim(-5, 135)
ax.set_ylim(0, 1.05)
ax.set_xlabel("P01 がつながらない時間（11:00 から、分）"); ax.set_ylabel("上書きで消えた編集の割合（250日）")
ax.set_title("つながらない時間が長いほど、ほかの台の編集が多く消えた")
ax.legend(fontsize=9, frameon=False, loc="upper left")
save(fig, "a1732_by_offline_length.png", SRC)

json.dump(out, open(RES / "a1732_main.json", "w"), ensure_ascii=False, indent=1,
          default=lambda o: o.item() if hasattr(o, "item") else str(o))
print(json.dumps({k: out[k] for k in ["base_equals_common", "base", "offline", "p01_sends_per_day",
                                      "by_offline_terminal_summary", "sets200"]}, ensure_ascii=False, indent=1, default=float))
print(hours.to_string()); print(lengths.to_string()); print(starts.to_string())
print("run_sec", round(time.time() - t0, 1))
