"""1781 書き換えに合わせて測ると、描く時間の違う2つの設定の差は、平均のコマ数と下位1%でどれだけ見えなくなるのか"""
import json, time, csv
import numpy as np
from common import (plt, save, RES, DATA, BLUE, ORANGE, GRAY, INK, LIGHT, GREEN, iter_field, frames_nowait, field_check,
                    FIELD_EXPECTED, HEAVY_P, LOG_SD, REFRESH_60, dur_us, low1_fps, q_inv, round_half_up)

t0 = time.time()
SRC = "出典：作成者が置いた架空のゲームの場面と描く時間（企画82の共通の場、場の種1773。1,000回、AとBは同じ乱数）"
REFRESH_120 = np.floor(np.arange(1, 7201) * 1_000_000 / 120 + 0.5).astype(np.int64)

# 描く時間の置き方（どれも60秒とも同じ中央値。場の同じ乱数 z・u・s を使う）
SETTINGS = [
    ("m10", 10.0, HEAVY_P, "60"), ("m12", 12.0, HEAVY_P, "60"), ("m13", 13.0, HEAVY_P, "60"), ("m14", 14.0, HEAVY_P, "60"),
    ("m15", 15.0, HEAVY_P, "60"), ("m16", 16.0, HEAVY_P, "60"), ("m18", 18.0, HEAVY_P, "60"),
    ("m12_nh", 12.0, 0.0, "60"), ("m14_nh", 14.0, 0.0, "60"),
    ("m12_120", 12.0, HEAVY_P, "120"), ("m14_120", 14.0, HEAVY_P, "120"),
]
GRIDS = {"60": REFRESH_60, "120": REFRESH_120}
# 比べる組（A, B, 名前）
PAIRS = [
    ("main", "m12", "m14", "A 12ms と B 14ms（この場面）"),
    ("b13", "m12", "m13", "A 12ms と 13ms"),
    ("b15", "m12", "m15", "A 12ms と 15ms"),
    ("b16", "m12", "m16", "A 12ms と 16ms"),
    ("b18", "m12", "m18", "A 12ms と 18ms"),
    ("a10", "m10", "m12", "10ms と 12ms"),
    ("a14_16", "m14", "m16", "14ms と 16ms"),
    ("no_heavy", "m12_nh", "m14_nh", "12ms と 14ms・重い処理なし"),
    ("hz120", "m12_120", "m14_120", "12ms と 14ms・書き換え120Hz"),
]

fc = field_check()
if fc != FIELD_EXPECTED:
    raise SystemExit(f"共通の場の確かめの値と合わない: {fc}")


def vsync_frames(d, grid):
    """書き換えに合わせる：描き終わり f 以後（以上）の最初の書き換えの時刻に出し、その時刻に次を描き始める。
    出た時刻が60,000,000µs以下のコマの、出た時刻の配列を返す"""
    g = [0] + grid.tolist()
    sh = []
    j, t = 0, 0
    last = len(g) - 1
    for x in d.tolist():
        f = t + x
        while j <= last and g[j] < f:
            j += 1
        if j > last:
            break
        sh.append(g[j]); t = g[j]
    if len(sh) == len(d):
        raise RuntimeError("乱数が足りない")
    return np.array(sh, dtype=np.int64)


val = {k: dict(nw_fps=[], nw_low=[], vs_fps=[], vs_low=[], vs_long=[]) for k, *_ in SETTINGS}
for r, (z, u, s) in enumerate(iter_field()):
    for key, med, hp, gk in SETTINGS:
        if gk == "60":
            st, en, d, sec, idx = frames_nowait(z, u, s, medians=(med,) * 6, heavy_p=hp)
            val[key]["nw_fps"].append(len(d) / 60); val[key]["nw_low"].append(low1_fps(d))
        sh = vsync_frames(dur_us(med, z, u, s, LOG_SD, hp), GRIDS[gk])
        gap = np.diff(np.concatenate([[0], sh]))                       # 表示の間隔（最初のコマは0から）
        val[key]["vs_fps"].append(len(sh) / 60); val[key]["vs_low"].append(low1_fps(gap))
        val[key]["vs_long"].append(float((gap > 25_000).mean() * 100))   # 表示の間隔が25ms（60Hz の書き換え1.5回分）を超えた割合
# 120Hz の組の待たずに出す値は60Hz と同じ（待たずに出す設定の数え方は書き換えによらない）
for k120, k60 in [("m12_120", "m12"), ("m14_120", "m14")]:
    val[k120]["nw_fps"] = val[k60]["nw_fps"]; val[k120]["nw_low"] = val[k60]["nw_low"]
V = {k: {m: np.array(x, dtype=float) for m, x in d.items()} for k, d in val.items()}


def summ(x):
    x = np.asarray(x, dtype=float)
    return dict(mean=float(x.mean()), sd=float(x.std(ddof=1)), q10=float(q_inv(x, 0.1)), q50=float(q_inv(x, 0.5)),
                q90=float(q_inv(x, 0.9)), min=float(x.min()), max=float(x.max()))


set_rows = []
for key, med, hp, gk in SETTINGS:
    v = V[key]
    set_rows.append(dict(setting=key, median_ms=med, heavy_p=hp, refresh_hz=int(gk),
                         nowait_fps_mean=float(v["nw_fps"].mean()), nowait_low1_mean=float(v["nw_low"].mean()),
                         vsync_fps_mean=float(v["vs_fps"].mean()), vsync_low1_mean=float(v["vs_low"].mean()),
                         vsync_long_gap_pct_mean=float(v["vs_long"].mean())))

pair_rows = []
pair_detail = {}
for pk, a, b, label in PAIRS:
    A, B = V[a], V[b]
    d = {}
    for m in ["nw_fps", "nw_low", "vs_fps", "vs_low"]:
        d[m] = A[m] - B[m]                                        # 同じ回どうしの差（A−B）
    hid_fps = (1 - d["vs_fps"].mean() / d["nw_fps"].mean()) * 100
    hid_low = (1 - d["vs_low"].mean() / d["nw_low"].mean()) * 100
    row = dict(pair=pk, label=label, a=a, b=b,
               nowait_fps_a=float(A["nw_fps"].mean()), nowait_fps_b=float(B["nw_fps"].mean()), nowait_fps_diff=float(d["nw_fps"].mean()),
               nowait_fps_diff_pct=float((A["nw_fps"].mean() / B["nw_fps"].mean() - 1) * 100),
               vsync_fps_a=float(A["vs_fps"].mean()), vsync_fps_b=float(B["vs_fps"].mean()), vsync_fps_diff=float(d["vs_fps"].mean()),
               vsync_fps_diff_pct=float((A["vs_fps"].mean() / B["vs_fps"].mean() - 1) * 100),
               fps_hidden_pct=float(hid_fps),
               nowait_low1_a=float(A["nw_low"].mean()), nowait_low1_b=float(B["nw_low"].mean()), nowait_low1_diff=float(d["nw_low"].mean()),
               nowait_low1_diff_pct=float((A["nw_low"].mean() / B["nw_low"].mean() - 1) * 100),
               vsync_low1_a=float(A["vs_low"].mean()), vsync_low1_b=float(B["vs_low"].mean()), vsync_low1_diff=float(d["vs_low"].mean()),
               vsync_low1_diff_pct=float((A["vs_low"].mean() / B["vs_low"].mean() - 1) * 100),
               low1_hidden_pct=float(hid_low),
               fps_remaining_pct=float(100 - hid_fps), low1_remaining_pct=float(100 - hid_low),
               runs_nowait_fps_a_higher=int((d["nw_fps"] > 0).sum()), runs_vsync_fps_a_higher=int((d["vs_fps"] > 0).sum()),
               runs_nowait_low1_a_higher=int((d["nw_low"] > 0).sum()), runs_vsync_low1_a_higher=int((d["vs_low"] > 0).sum()),
               runs_vsync_low1_a_not_higher=int((d["vs_low"] <= 0).sum()))
    pair_rows.append(row)
    if pk == "main":
        pair_detail = {m: summ(x) for m, x in d.items()}
        main_d = d

P = {x["pair"]: x for x in pair_rows}
m = P["main"]
main = dict(
    field_check=dict(expected=FIELD_EXPECTED, got=fc, match=True),
    runs=1000,
    main=m, main_diff_per_run=pair_detail,
    settings=set_rows, pairs=pair_rows,
    rounded=dict(nw_fps_a=round_half_up(m["nowait_fps_a"], 3), nw_fps_b=round_half_up(m["nowait_fps_b"], 3), nw_fps_diff=round_half_up(m["nowait_fps_diff"], 3),
                 vs_fps_a=round_half_up(m["vsync_fps_a"], 3), vs_fps_b=round_half_up(m["vsync_fps_b"], 3), vs_fps_diff=round_half_up(m["vsync_fps_diff"], 3),
                 fps_hidden_pct=round_half_up(m["fps_hidden_pct"], 2),
                 nw_low_a=round_half_up(m["nowait_low1_a"], 3), nw_low_b=round_half_up(m["nowait_low1_b"], 3), nw_low_diff=round_half_up(m["nowait_low1_diff"], 3),
                 vs_low_a=round_half_up(m["vsync_low1_a"], 3), vs_low_b=round_half_up(m["vsync_low1_b"], 3), vs_low_diff=round_half_up(m["vsync_low1_diff"], 3),
                 low1_hidden_pct=round_half_up(m["low1_hidden_pct"], 2)),
)


def wcsv(path, rr):
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rr[0].keys()))
        w.writeheader()
        for x in rr:
            w.writerow({k: (f"{v:.6f}" if isinstance(v, float) else v) for k, v in x.items()})


run_rows = [dict(run=i + 1, nowait_fps_a=V["m12"]["nw_fps"][i], nowait_fps_b=V["m14"]["nw_fps"][i],
                 nowait_low1_a=V["m12"]["nw_low"][i], nowait_low1_b=V["m14"]["nw_low"][i],
                 vsync_fps_a=V["m12"]["vs_fps"][i], vsync_fps_b=V["m14"]["vs_fps"][i],
                 vsync_low1_a=V["m12"]["vs_low"][i], vsync_low1_b=V["m14"]["vs_low"][i]) for i in range(1000)]
wcsv(DATA / "runs_1000_a12_b14.csv", run_rows)
wcsv(RES / "settings.csv", set_rows)
wcsv(RES / "pairs.csv", pair_rows)

# ---- 図1：AとBの平均のコマ数と下位1%（2つの設定で） ----
fig, axes = plt.subplots(1, 2, figsize=(11, 4.6))
for ax, (ka, kb, ttl) in zip(axes, [("fps_a", "fps_b", "平均のコマ数"), ("low1_a", "low1_b", "下位1%のコマ数")]):
    nwa, nwb = m["nowait_" + ka], m["nowait_" + kb]; vsa, vsb = m["vsync_" + ka], m["vsync_" + kb]
    x = np.arange(2); w = 0.36
    ax.bar(x - w / 2, [nwa, vsa], w, color=BLUE, label="A（中央値12ms）")
    ax.bar(x + w / 2, [nwb, vsb], w, color=ORANGE, label="B（中央値14ms）")
    top = max(nwa, nwb, vsa, vsb)
    for xi, (pa, pb) in enumerate([(nwa, nwb), (vsa, vsb)]):
        ax.text(xi - w / 2, pa + top * 0.015, f"{pa:.3f}", ha="center", fontsize=8)
        ax.text(xi + w / 2, pb + top * 0.015, f"{pb:.3f}", ha="center", fontsize=8)
        ax.text(xi, top * 1.09, f"差 {pa - pb:+.3f}", ha="center", fontsize=9, color=INK)
    ax.set_xticks(x, ["待たずに出す", "書き換えに合わせる"])
    ax.set_ylim(0, top * 1.18); ax.set_ylabel("1秒あたりのコマ数（1,000回の平均）"); ax.set_title(ttl)
h_, l_ = axes[0].get_legend_handles_labels()
fig.legend(h_, l_, frameon=False, fontsize=9, loc="upper center", ncol=2, bbox_to_anchor=(0.5, 1.0))
fig.suptitle("書き換えに合わせて測ると、AとBの差が縮んで見える", y=1.07)
save(fig, "a1781_a_vs_b.png", SRC)

# ---- 図2：Bの中央値を動かしたときの差（Aは12ms） ----
fig, axes = plt.subplots(1, 2, figsize=(11, 4.4))
bks = ["b13", "main", "b15", "b16", "b18"]; bx = [13, 14, 15, 16, 18]
for ax, (kn, kv, ttl) in zip(axes, [("nowait_fps_diff", "vsync_fps_diff", "平均のコマ数の差（A−B）"),
                                    ("nowait_low1_diff", "vsync_low1_diff", "下位1%のコマ数の差（A−B）")]):
    a1 = [P[k][kn] for k in bks]; a2 = [P[k][kv] for k in bks]
    ax.plot(bx, a1, "o-", color=BLUE, label="待たずに出す")
    ax.plot(bx, a2, "o-", color=ORANGE, label="書き換えに合わせる")
    for xi, y1, y2 in zip(bx, a1, a2):
        ax.text(xi, y1 + max(a1) * 0.03, f"{y1:.2f}", ha="center", fontsize=7.5, color=BLUE)
        ax.text(xi, y2 - max(a1) * 0.07, f"{y2:.2f}", ha="center", fontsize=7.5, color=ORANGE)
    ax.axhline(0, color=INK, lw=0.8)
    ax.set_xticks(bx, [f"{v}ms" for v in bx]); ax.set_xlabel("B の中央値（A は12ms）")
    ax.set_ylabel("コマ数の差（1,000回の平均）"); ax.set_title(ttl)
    ax.set_ylim(min(0, min(a1 + a2)) - max(a1) * 0.12, max(a1 + a2) * 1.15)
    ax.legend(frameon=False, fontsize=8.5, loc="upper left")
fig.suptitle("B を重くするほど差は開くが、合わせる設定では差がいつも小さく見える", y=1.02)
save(fig, "a1781_gap_by_b.png", SRC)

# ---- 図3：合わせる設定で残る差の割合（置き方を変えた確かめ） ----
fig, ax = plt.subplots(figsize=(9.5, 4.8))
order = ["main", "b13", "b15", "b16", "b18", "a10", "a14_16", "no_heavy", "hz120"]
y = np.arange(len(order))[::-1]; h = 0.38
rf = [P[k]["fps_remaining_pct"] for k in order]; rl = [P[k]["low1_remaining_pct"] for k in order]
ax.barh(y + h / 2, rf, h, color=BLUE, label="平均のコマ数")
ax.barh(y - h / 2, rl, h, color=ORANGE, label="下位1%のコマ数")
for i in range(len(order)):
    ax.text(max(rf[i], 0) + 3, y[i] + h / 2, f"{rf[i]:.2f}%", va="center", fontsize=8)
    ax.text(max(rl[i], 0) + 3, y[i] - h / 2, f"{rl[i]:.2f}%", va="center", fontsize=8)
ax.axvline(100, color=GRAY, lw=1, ls="--")
ax.text(102, y[0] + 0.55, "100%＝差が同じ", color=GRAY, fontsize=8)
ax.set_yticks(y, [P[k]["label"] for k in order], fontsize=8.5)
ax.set_xlim(0, max(rf + rl) * 1.15); ax.set_ylim(-0.7, len(order) - 0.1)
ax.set_xlabel("合わせる設定で測った差 ÷ 待たずに出す設定で測った差（%）")
ax.set_title("置き方を変えた確かめ：差がどれだけ残るか（100%未満は縮んで見える）", fontsize=12)
ax.legend(frameon=False, fontsize=9, loc="center right")
save(fig, "a1781_remaining_variants.png", SRC)

run_sec = round(time.time() - t0, 1)
with open(RES / "a1781_main.json", "w", encoding="utf-8") as f:
    json.dump(main, f, ensure_ascii=False, indent=1)
print(json.dumps(main["rounded"], ensure_ascii=False, indent=1))
print(json.dumps(pair_detail, ensure_ascii=False, indent=1))
for x in set_rows:
    print({k: (round(v, 3) if isinstance(v, float) else v) for k, v in x.items()})
for x in pair_rows:
    print({k: (round(v, 3) if isinstance(v, float) else v) for k, v in x.items()})
print("sec", run_sec)
