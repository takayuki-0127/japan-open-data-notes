"""共通：フォント・保存先・企画141の共通の場（場の種2481）"""
from pathlib import Path
import heapq, logging, warnings
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
warnings.filterwarnings("ignore")
logging.getLogger("matplotlib.font_manager").setLevel(logging.ERROR)
for f in font_manager.findSystemFonts():
    if "NotoSansCJK" in f or "NotoSans-CJK" in f:
        font_manager.fontManager.addfont(f)
plt.rcParams.update({"font.family": ["Noto Sans CJK JP", "IPAexGothic", "Yu Gothic", "Meiryo", "sans-serif"],
                     "axes.spines.top": False, "axes.spines.right": False, "font.size": 11, "axes.titlesize": 13,
                     "figure.dpi": 150, "savefig.bbox": "tight"})
ROOT = Path(__file__).resolve().parents[1]
DATA, SQL, FIG, RES = ROOT / "data", ROOT / "src", ROOT / "figures", ROOT / "results"
FIG.mkdir(exist_ok=True); RES.mkdir(exist_ok=True); DATA.mkdir(exist_ok=True)
BLUE, ORANGE, GRAY, INK, LIGHT, GREEN = "#2a78d6", "#eb6834", "#a3a29c", "#0b0b0b", "#a9c9ef", "#3aa07a"


def save(fig, name, source, y=-0.02):
    fig.text(0.01, y, source, fontsize=7.5, color=GRAY, ha="left", va="top")
    fig.savefig(FIG / name)
    plt.close(fig)


# ---------------- 企画141 共通の場（場の種2481） ----------------
# 架空の倉庫の、運搬の車が1台しか通れない狭い通路。入口（x=0m）と奥（x=L）の2つの端がある。
# 行き＝入口→奥（荷を積んでいる）、帰り＝奥→入口（空）。行きと帰りの車は別々に、でたらめな間隔で端に来る。
FIELD_SEED = 2481
DAYS = 30                      # 30日
DAY_SEC = 8 * 3600             # 1日8時間（0〜28,800秒）に車が端に来る。来た車は全部通り抜けるまで数える
N_EXP = 1500                   # 1日・向きごとに引く「間隔のもと」（平均1の指数の乱数）の数
LENGTH = 120.0                 # 通路の長さ（m）
SPEED_GO = 1.5                 # 行き（荷あり）の速さ（m/秒）
SPEED_BACK = 2.0               # 帰り（空）の速さ（m/秒）
HEADWAY = 5                    # 同じ向きの車が同じ区間に入る間を5秒以上あける
TRIPS_PER_H = 20               # 1時間の往復の数（行き20台・帰り20台）
BAYS = ()                      # すれ違える場所の位置（m）。共通の場はなし
RULE = "fcfs"                  # 先に待ち始めた方が先（同じ秒なら行きが先）

FIELD_EXPECTED = {             # field_check() の値（KBRIEF_141.md の「共通の場の確かめの値」）
    "day1_go_E_first3": [1.0646, 3.1537, 0.2014], "day1_back_E_first3": [0.474, 1.3515, 0.2616], "day1_go_arr_first5": [192, 759, 796, 930, 994], "day1_back_arr_first5": [85, 329, 376, 484, 486], "n_go": 4725, "n_back": 4850, "day1_n_go": 143, "day1_n_back": 172, "mean_wait": 24.4749, "mean_wait_go": 22.1638, "mean_wait_back": 26.7264, "share_wait0": 0.5862, "max_wait": 391, "wait_day_min": 130.1928, "day1_wait_first5": [0, 0, 0, 11, 0],
}


def q_inv(x, q):
    """分位点：小さい順に並べて累積の割合が初めて q 以上になる値（補間しない）"""
    return np.quantile(np.asarray(x), q, method="inverted_cdf")


def round_half_up(x, nd):
    from decimal import Decimal, ROUND_HALF_UP
    return float(Decimal(repr(float(x))).quantize(Decimal(1).scaleb(-nd), rounding=ROUND_HALF_UP))


def rhu_int(x):
    """整数への四捨五入（0.5 は上へ）。x は 0 以上"""
    return np.floor(np.asarray(x, dtype=float) + 0.5 + 1e-9).astype(np.int64)


def make_field(seed=FIELD_SEED, days=DAYS, n_exp=N_EXP):
    """場を作る。乱数を引く順番：1日目から順に、日ごとに
    ① 行きの間隔のもと：平均1の指数の乱数 n_exp 個、② 帰りの間隔のもと：同じく n_exp 個。
    返り値：E_go (days, n_exp), E_back (days, n_exp)"""
    rng = np.random.default_rng(seed)
    E_go = np.empty((days, n_exp)); E_back = np.empty((days, n_exp))
    for d in range(days):
        E_go[d] = rng.standard_exponential(n_exp)
        E_back[d] = rng.standard_exponential(n_exp)
    return E_go, E_back


def arrivals_from(E, per_h, day_sec=DAY_SEC):
    """1日分の、端に来る時刻（秒の整数）。間隔＝E×3600/per_h、来る時刻＝間隔の累積を四捨五入。day_sec 未満だけ残す"""
    if per_h <= 0:
        return np.zeros(0, np.int64)
    t = np.cumsum(E) * 3600.0 / per_h
    if t[-1] < day_sec:
        raise RuntimeError("間隔のもとが足りない（N_EXP を増やす）")
    t = rhu_int(t)
    return t[t < day_sec]


def arrivals(field, go_per_h=TRIPS_PER_H, back_per_h=None, days=None):
    """日ごとの (行きの来る時刻, 帰りの来る時刻) のリスト。back_per_h を省くと go_per_h と同じ。
    同じ場の乱数を、来る量に合わせて伸び縮みさせて使う（来る量を変えた比べは同じ乱数で行う）"""
    E_go, E_back = field
    back_per_h = go_per_h if back_per_h is None else back_per_h
    nd = E_go.shape[0] if days is None else days
    return [(arrivals_from(E_go[d], go_per_h), arrivals_from(E_back[d], back_per_h)) for d in range(nd)]


def node_offsets(length, bays, v_go, v_back):
    """端と、すれ違える場所の位置。行きは入口からの距離÷速さ、帰りは奥からの距離÷速さを四捨五入した秒（区間の時間はその差）"""
    xs = np.array([0.0] + sorted(float(b) for b in bays) + [float(length)])
    return xs, rhu_int(xs / v_go), rhu_int((length - xs) / v_back)


def simulate_day(go_t, back_t, length=LENGTH, bays=BAYS, v_go=SPEED_GO, v_back=SPEED_BACK,
                 headway=HEADWAY, rule=RULE, wait_at_end=False, wait_at_entrance=False):
    """1日を数える（できごとを時刻の順に進める。時刻は秒の整数）。
    通路は「端・すれ違える場所」で区間に分かれる。車は区間ごとに進み、次の区間に入ってよいかを
    区間の手前（端か、すれ違える場所）で確かめる。入ってよいのは：
      ① その区間に向かいの車がいない
      ② 同じ向きの車がその区間に入ってから headway 秒たっている
      ③ その区間を待つ車の中で順番が先頭（rule="fcfs"：待ち始めた時刻の早い順、同じ秒なら行きが先、
         それも同じなら来た順。rule="loaded"：荷を積んだ行きが先、その中で待ち始めた順）
    先頭が入ったら、続く車も同じ向きなら②を満たし次第入る（向かいの車が先頭に来たら止まる）。
    wait_at_end=True：すれ違える場所を使わない（両端で、通路の中に向かいの車がいなくなるまで待つ。
      すれ違える場所なしと同じ結果になる＝作りどおり）。
    wait_at_entrance=True：入口（x=0）の行きの車だけ、通路の中（区間の中か、すれ違える場所で待っている所）に
      帰りの車が1台でもいる間は入らない（その間は順番を持たず、後ろの車の邪魔をしない）。帰りの車と、
      通路に入ったあとの行きの車は、ふつうどおりすれ違える場所まで進んで待つ。
    返り値 dict：dir（+1 行き／−1 帰り）、arr（端に来た時刻）、exit（反対の端を出た時刻）、
      wait（待った秒＝exit−arr−止まらずに走る秒）、stops（止まった区間の手前の数）、
      bay_second（すれ違える場所で待ち始めたとき、そこにすでに待つ車がいた回の数。1日の合計）"""
    if wait_at_end:
        bays = ()
    xs, off_go, off_back = node_offsets(length, bays, v_go, v_back)
    K1 = len(xs) - 1                     # 区間の数
    run_go, run_back = int(off_go[-1]), int(off_back[0])
    n_go, n_back = len(go_t), len(back_t)
    n = n_go + n_back
    vdir = np.concatenate([np.ones(n_go, np.int64), -np.ones(n_back, np.int64)])
    varr = np.concatenate([go_t, back_t]).astype(np.int64)
    vexit = np.full(n, -1, np.int64); vstops = np.zeros(n, np.int64)
    occ = [[0, 0] for _ in range(K1)]    # 区間ごとの [行きの台数, 帰りの台数]
    last_in = [[-10**9, -10**9] for _ in range(K1)]
    pend = [[] for _ in range(K1)]       # 区間ごとの待つ車：(順番の鍵, 車の番号)
    node_wait = [[] for _ in range(K1 + 1)]   # 端・すれ違える場所ごとの、待っている車
    req_t = np.zeros(n, np.int64); req_seq = np.zeros(n, np.int64); vnode = np.zeros(n, np.int64)
    bay_second = 0
    back_inside = 0                      # 通路の中にいる帰りの車の台数
    ev = []
    seq = 0
    for i in range(n):                   # 端に来る
        node = 0 if vdir[i] == 1 else K1
        heapq.heappush(ev, (int(varr[i]), 0, i, i, node)); seq = max(seq, i + 1)
    while ev:
        t = ev[0][0]
        touched = set(); newreq = []
        while ev and ev[0][0] == t:
            _, kind, _, i, node = heapq.heappop(ev)
            if kind == 1:                # 間をあける待ちが明けた
                touched.add(node); continue
            D = vdir[i]
            if D == 1:
                if node > 0:
                    occ[node - 1][0] -= 1; touched.add(node - 1)
                if node == K1:
                    vexit[i] = t; continue
                s = node
            else:
                if node < K1:
                    occ[node][1] -= 1; touched.add(node)
                if node == 0:
                    vexit[i] = t; back_inside -= 1; continue
                s = node - 1
            req_t[i] = t; req_seq[i] = seq; seq += 1; vnode[i] = node
            key = (t, 0 if D == 1 else 1, int(req_seq[i])) if rule == "fcfs" else \
                  (0 if D == 1 else 1, t, int(req_seq[i]))
            pend[s].append((key, i)); node_wait[node].append(i); touched.add(s); newreq.append(i)
        for s in sorted(touched):
            if not pend[s]:
                continue
            pend[s].sort()
            p = 0
            while p < len(pend[s]):
                key, i = pend[s][p]
                D = vdir[i]; di = 0 if D == 1 else 1
                if wait_at_entrance and D == 1 and vnode[i] == 0 and back_inside > 0:
                    p += 1; continue
                if occ[s][1 - di] > 0:
                    break
                ready = last_in[s][di] + headway
                if t < ready:
                    heapq.heappush(ev, (int(ready), 1, seq, -1, s)); seq += 1
                    break
                pend[s].pop(p)
                occ[s][di] += 1; last_in[s][di] = t
                node = vnode[i]
                if D == -1 and node == K1:
                    back_inside += 1
                node_wait[node].remove(i)
                if t > req_t[i]:
                    vstops[i] += 1
                nxt = node + 1 if D == 1 else node - 1
                dt = (off_go[nxt] - off_go[node]) if D == 1 else (off_back[nxt] - off_back[node])
                heapq.heappush(ev, (t + int(dt), 0, seq, i, nxt)); seq += 1
        for i in newreq:                 # すれ違える場所で待ち始めた車
            node = vnode[i]
            if 0 < node < K1 and i in node_wait[node]:
                if any((req_t[w], req_seq[w]) < (req_t[i], req_seq[i]) for w in node_wait[node]):
                    bay_second += 1
    free = np.where(vdir == 1, run_go, run_back)
    wait = vexit - varr - free
    return dict(dir=vdir, arr=varr, exit=vexit, wait=wait, stops=vstops, bay_second=bay_second)


def simulate_oneway(go_t, back_t, period=600, length=LENGTH, v_go=SPEED_GO, v_back=SPEED_BACK, headway=HEADWAY):
    """一方通行の向きを period 秒ごとに切りかえる決まり（すれ違える場所は使わない）。
    1日の始まり（0秒）から period 秒は行きだけ、次の period 秒は帰りだけ、…とくり返す。
    車は自分の向きの時間に入り、その時間が終わるまでに反対の端を出られるときだけ入る（出られないなら次の自分の時間まで待つ）。
    同じ向きは来た順に、前の車から headway 秒あけて入る。返り値は simulate_day と同じ形（stops・bay_second は 0）"""
    out = []
    for D, ts, v in ((1, go_t, v_go), (-1, back_t, v_back)):
        run = int(rhu_int(length / v))
        start_ofs = 0 if D == 1 else period
        enter = np.empty(len(ts), np.int64); prev = -10**9
        for k, a in enumerate(ts):
            t = max(int(a), prev + headway)
            while True:
                c = (t - start_ofs) % (2 * period)   # 自分の時間の始まりからの秒
                if t - start_ofs < 0:
                    t = start_ofs; continue
                if c < period and c + run <= period:
                    break
                t = t - c + 2 * period             # 次の自分の時間の始まり
            enter[k] = t; prev = t
        out.append((np.full(len(ts), D, np.int64), np.asarray(ts, np.int64), enter + run, enter - ts))
    vdir = np.concatenate([o[0] for o in out]); varr = np.concatenate([o[1] for o in out])
    vexit = np.concatenate([o[2] for o in out]); wait = np.concatenate([o[3] for o in out])
    return dict(dir=vdir, arr=varr, exit=vexit, wait=wait, stops=(wait > 0).astype(np.int64), bay_second=0)


def run(field=None, go_per_h=TRIPS_PER_H, back_per_h=None, days=None, oneway=None, **kw):
    """30日をまとめて数える。返り値 dict：日ごとの結果をつないだ dir・arr・exit・wait・stops・day（0始まり）と、
    bay_second（30日の合計）、done_go_in_day（日ごとの、8時間のうちに奥を出た行きの台数）"""
    field = make_field() if field is None else field
    res = []
    for d, (g, b) in enumerate(arrivals(field, go_per_h, back_per_h, days)):
        r = simulate_oneway(g, b, period=oneway, **kw) if oneway else simulate_day(g, b, **kw)
        r["day"] = np.full(len(r["dir"]), d, np.int64)
        res.append(r)
    out = {k: np.concatenate([r[k] for r in res]) for k in ("dir", "arr", "exit", "wait", "stops", "day")}
    out["bay_second"] = int(sum(r["bay_second"] for r in res))
    out["done_go_in_day"] = np.array([int(((r["dir"] == 1) & (r["exit"] <= DAY_SEC)).sum()) for r in res])
    return out


def field_check(field=None):
    """共通の場の確かめの値（120m・すれ違える場所なし・1時間20往復・先に待ち始めた方が先・30日）"""
    field = make_field() if field is None else field
    E_go, E_back = field
    a = arrivals(field)
    r = run(field)
    w = r["wait"]; g = r["dir"] == 1
    d1 = r["day"] == 0
    got = {
        "day1_go_E_first3": [round_half_up(v, 4) for v in E_go[0, :3]],
        "day1_back_E_first3": [round_half_up(v, 4) for v in E_back[0, :3]],
        "day1_go_arr_first5": [int(v) for v in a[0][0][:5]],
        "day1_back_arr_first5": [int(v) for v in a[0][1][:5]],
        "n_go": int(g.sum()), "n_back": int((~g).sum()),
        "day1_n_go": int((d1 & g).sum()), "day1_n_back": int((d1 & ~g).sum()),
        "mean_wait": round_half_up(w.mean(), 4),
        "mean_wait_go": round_half_up(w[g].mean(), 4),
        "mean_wait_back": round_half_up(w[~g].mean(), 4),
        "share_wait0": round_half_up((w == 0).mean(), 4),
        "max_wait": int(w.max()),
        "wait_day_min": round_half_up(w.sum() / DAYS / 60, 4),
        "day1_wait_first5": [int(v) for v in w[d1 & g][:5]],
    }
    return got


if __name__ == "__main__":
    import json, time
    t0 = time.time()
    got = field_check()
    print(json.dumps(got, ensure_ascii=False))
    print("all_equal", got == FIELD_EXPECTED)
    print("sec", round(time.time() - t0, 2))
