"""共通：フォント・保存先・企画162の共通の場（場の種2733）"""
from pathlib import Path
import logging, warnings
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

# ---------------- 企画162 共通の場（場の種2733） ----------------
# 架空のゲームの画面。遊ぶ人の印（点）が動き、カメラ（画面の真ん中）がそれを追う。
# 長さは架空の単位（画面は横16・縦9）。時間は秒。
FIELD_SEED = 2733
N_REC = 10                      # 動きの記録 10通り
REC_SEC = 60.0                  # 各60秒
SCREEN = (16.0, 9.0)            # 画面の大きさ 横16・縦9（架空の単位）
WALK, RUN = 4.0, 8.0            # 歩く 1秒4単位、走る 1秒8単位（横向き）
JUMP_H, JUMP_T = 3.0, 0.8       # 跳ぶ：上へ3単位、0.8秒で戻る（山なり）
SEG_RANGE = (1.0, 4.0)          # 1つの動きの長さ 1.0〜4.0秒（0.1秒に四捨五入）
JUMP_P = 0.5                    # 歩く・走るの動きのうち跳ぶものの割合
DT60, DT30 = 1 / 60, 1 / 30     # 1秒60コマ・30コマのコマの時間
JIT_RANGE = (0.014, 0.020)      # 揺れるコマの時間 14〜20ms（一様）
KIND_NAMES = ("止まる", "歩く", "走る")
MOVE_EPS = 0.001                # 「画面が動いた」とする1コマの動きの下限（単位）
NEAR = 0.1                      # 「戻った」とする距離（単位）

FIELD_EXPECTED = {              # field_check() の値（KBRIEF_162.md の「共通の場の確かめの値」）
    "segments_total": 246, "rec1_first5_dur": [3.7, 1.1, 3.6, 2.1, 1.9], "rec1_first5_kind": [0, 1, 0, 0, 2],
    "rec1_first5_dir": [-1, -1, -1, -1, -1], "jumps_total": 84, "time_share_kind_pct": [34.85, 28.8, 36.35],
    "starts_from_stop": 51, "stops_from_run": 30, "rec1_x_at_10s": -4.4, "rec1_y_max": 3.0,
    "lerp10_mean_lag": 0.6359, "lerp10_max_lag": 1.8283, "lerp10_shake_x": 2.338, "lerp10_shake_y": 4.6249,
    "spring_mean_lag": 0.7798, "window_mean_lag": 2.4147, "lerp10_frames": 3601,
    "jitter2733_first3_dt_ms": [19.4711, 16.3503, 19.9481],
}


def q_inv(x, q):
    """分位点：小さい順に並べて累積の割合が初めて q 以上になる値（補間しない）"""
    return np.quantile(np.asarray(x), q, method="inverted_cdf")


def round_half_up(x, nd):
    from decimal import Decimal, ROUND_HALF_UP
    return float(Decimal(repr(float(x))).quantize(Decimal(1).scaleb(-nd), rounding=ROUND_HALF_UP))


def _r1(x):
    """0.1 に四捨五入（floor(x×10＋0.5)÷10）"""
    return np.floor(np.asarray(x) * 10 + 0.5) / 10


# ---- 動きの記録 ----
def record_from(segs, jumps=(), sec=REC_SEC):
    """動きの記録を作る。segs：[(長さ秒, 横の速さ), ...]（足りない分は最後の速さで60秒まで延ばす）。
    jumps：跳び始めの時刻（秒）の並び。返り値 dict：t0・t1（区切り）、vx（横の速さ）、x0（区切りの横の位置）、jumps"""
    t, out = 0.0, []
    for d, v in segs:
        if t >= sec - 1e-9:
            break
        d = min(d, sec - t)
        out.append((t, round(t + d, 9), float(v)))
        t = round(t + d, 9)
    if t < sec - 1e-9:
        out.append((t, sec, out[-1][2] if out else 0.0))
    t0 = np.array([a for a, _, _ in out]); t1 = np.array([b for _, b, _ in out]); vx = np.array([v for _, _, v in out])
    x0 = np.concatenate([[0.0], np.cumsum(vx * (t1 - t0))[:-1]])
    return {"t0": t0, "t1": t1, "vx": vx, "x0": x0, "jumps": np.asarray(jumps, float), "sec": sec}


def make_records(seed=FIELD_SEED, n=N_REC, sec=REC_SEC):
    """10通りの動きの記録を作る。乱数を引く順番（記録1から順に、1つの動きごとにこの5つを、使わなくても全部引く）：
    ① 長さ：一様 1.0〜4.0秒 → 0.1秒に四捨五入
    ② 種類：整数 0〜2（0 止まる・1 歩く 4単位/秒・2 走る 8単位/秒）
    ③ 向き：整数 0〜1 → 0 は左（−1）、1 は右（＋1）
    ④ 跳ぶか：一様 0〜1。歩く・走るで 0.5 未満なら、この動きの中で1回跳ぶ
    ⑤ 跳ぶ時刻：一様 0〜1。跳び始め＝動きの始め＋⑤×(長さ−0.8) を0.01秒に四捨五入（長さは必ず0.8以上）
    動きの長さの合計が60秒に届いたら、その記録を終える（最後の動きは60秒で切る）。"""
    rng = np.random.default_rng(seed)
    recs = []
    for _ in range(n):
        t, segs, jumps, kinds, dirs = 0.0, [], [], [], []
        while t < sec - 1e-9:
            d = float(_r1(rng.uniform(*SEG_RANGE)))
            k = int(rng.integers(0, 3))
            s = int(rng.integers(0, 2)) * 2 - 1
            uj = rng.uniform(); jo = rng.uniform()
            d = min(d, round(sec - t, 6))
            sp = (0.0, WALK, RUN)[k] * s
            segs.append((d, sp)); kinds.append(k); dirs.append(s)
            if k > 0 and uj < JUMP_P and d >= JUMP_T:
                js = t + np.floor(jo * (d - JUMP_T) * 100 + 0.5) / 100
                if js + JUMP_T <= sec + 1e-9:
                    jumps.append(round(js, 6))
            t = round(t + d, 6)
        r = record_from(segs, jumps, sec)
        r["kind"] = np.array(kinds); r["dir"] = np.array(dirs)
        recs.append(r)
    return recs


def positions(rec, t):
    """時刻 t（配列）の印の位置（…×2：横・縦）。横は区切りごとの一定の速さ、縦は跳ぶ間だけ 3×4s(1−s)（s＝跳んでからの時間÷0.8）"""
    t = np.asarray(t, float)
    i = np.clip(np.searchsorted(rec["t1"], t, side="left"), 0, len(rec["t0"]) - 1)
    x = rec["x0"][i] + rec["vx"][i] * (t - rec["t0"][i])
    y = np.zeros_like(t)
    for js in rec["jumps"]:
        s = (t - js) / JUMP_T
        m = (s > 0) & (s < 1)
        y = np.where(m, JUMP_H * 4 * s * (1 - s), y)
    return np.stack([x, y], axis=-1)


# 決まった動き（場面で使う）
def rec_walk(v=WALK):            # まっすぐ歩く（60秒）
    return record_from([(REC_SEC, v)])


def rec_run(v=RUN):              # まっすぐ走る
    return record_from([(REC_SEC, v)])


def rec_run_stop(v=RUN, t_stop=10.0):   # t_stop 秒まで走り、急に止まる
    return record_from([(t_stop, v), (REC_SEC - t_stop, 0.0)])


def rec_pace(v=WALK, half=3.0):  # 行き来して歩く（右へ half 秒、左へ half 秒、くり返し）
    return record_from([(half, v if k % 2 == 0 else -v) for k in range(int(np.ceil(REC_SEC / half)))])


# ---- コマの時刻 ----
def frame_times(mode="60", reps=1, seed=None, sec=REC_SEC):
    """コマの時刻（reps×K、最初のコマは0秒）と、60秒以内のコマの印（mask）。
    mode："60"（1/60秒ずつ）、"30"（1/30秒ずつ）、"jitter"（コマの時間を一様 14〜20ms で reps×K 個引く、種は seed）"""
    if mode in ("60", "30"):
        dt = DT60 if mode == "60" else DT30
        K = int(round(sec / dt)) + 1
        T = np.tile(np.arange(K) * dt, (reps, 1))
        return T, np.ones_like(T, bool)
    rng = np.random.default_rng(seed)
    K = int(np.ceil(sec / JIT_RANGE[0])) + 1
    dts = rng.uniform(*JIT_RANGE, (reps, K - 1))
    T = np.concatenate([np.zeros((reps, 1)), np.cumsum(dts, 1)], 1)
    return T, T <= sec + 1e-9


# ---- 追いかけ方 ----
def lerp_frac(a, dt, fix=False):
    """毎コマ詰める割合。fix=True ならコマの時間に合わせて直す：1−(1−a)^(dt÷(1/60))（a は1/60秒のときの割合）"""
    return 1 - (1 - a) ** (dt / DT60) if fix else np.full_like(dt, a)


def follow(P, T, method):
    """カメラ（画面の真ん中）を1コマずつ動かす。P：印の位置（R×K×2）、T：コマの時刻（R×K）。返り値 C（R×K×2）。
    最初のコマはカメラ＝印の位置、速さ0。各コマで、そのコマの時刻の印の位置を見てカメラを動かし、そのあとで遅れを測る。
    method（dict）：
      {"kind":"lerp", "a":0.1, "ay":None, "fix":False, "lead":0.0}
         毎コマ、カメラと目当ての点の差の a を詰める（ay は縦だけ別の割合）。lead＞0 なら目当て＝印＋横に lead×動く向き
         （動く向き＝そのコマの印の横の動きの符号。止まっているコマは0で、先回りしない）
      {"kind":"spring", "omega":10.0, "zeta":1.0}
         ばねのように追う：速さ += (ω²×(印−カメラ) − 2ζω×速さ)×dt（ω＝ばねの強さ omega、ζ＝止まり具合 zeta）、カメラ += 速さ×dt（この順。縦横とも）
      {"kind":"window", "w":4.0, "a":0.1}
         横 w の枠（真ん中から±w/2）の中では横に動かない。出た分（はみ出し）の a を毎コマ詰める。縦はふつうに a を詰める"""
    P = np.asarray(P, float); T = np.asarray(T, float)
    R, K, _ = P.shape
    C = np.empty_like(P); C[:, 0] = P[:, 0]
    vel = np.zeros((R, 2))
    kind = method.get("kind", "lerp")
    a = method.get("a", 0.1); ay = method.get("ay", None); fix = method.get("fix", False)
    lead = method.get("lead", 0.0)
    for k in range(1, K):
        dt = T[:, k] - T[:, k - 1]
        p = P[:, k]; c = C[:, k - 1]
        if kind == "lerp":
            ax = lerp_frac(a, dt, fix)
            ayy = lerp_frac(a if ay is None else ay, dt, fix)
            tx = p[:, 0]
            if lead:
                tx = tx + lead * np.sign(np.round(P[:, k, 0] - P[:, k - 1, 0], 12))
            C[:, k, 0] = c[:, 0] + ax * (tx - c[:, 0])
            C[:, k, 1] = c[:, 1] + ayy * (p[:, 1] - c[:, 1])
        elif kind == "spring":
            om, ze = method.get("omega", 10.0), method.get("zeta", 1.0)
            vel = vel + (om * om * (p - c) - 2 * ze * om * vel) * dt[:, None]
            C[:, k] = c + vel * dt[:, None]
        elif kind == "window":
            hw = method.get("w", 4.0) / 2
            d = p[:, 0] - c[:, 0]
            ex = d - np.clip(d, -hw, hw)
            C[:, k, 0] = c[:, 0] + a * ex
            C[:, k, 1] = c[:, 1] + a * (p[:, 1] - c[:, 1])
        else:
            raise ValueError(kind)
    return C


METHODS10 = [   # 場面12 などで比べる10通りの追いかけ方（名前, method）
    ("毎コマ5%", {"kind": "lerp", "a": 0.05}),
    ("毎コマ10%", {"kind": "lerp", "a": 0.10}),
    ("毎コマ20%", {"kind": "lerp", "a": 0.20}),
    ("毎コマ30%", {"kind": "lerp", "a": 0.30}),
    ("毎コマ50%", {"kind": "lerp", "a": 0.50}),
    ("ばね 強さ10・止まり1.0", {"kind": "spring", "omega": 10.0, "zeta": 1.0}),
    ("ばね 強さ10・止まり0.5", {"kind": "spring", "omega": 10.0, "zeta": 0.5}),
    ("ばね 強さ5・止まり1.0", {"kind": "spring", "omega": 5.0, "zeta": 1.0}),
    ("枠4＋毎コマ10%", {"kind": "window", "w": 4.0, "a": 0.10}),
    ("毎コマ10%＋先回り1", {"kind": "lerp", "a": 0.10, "lead": 1.0}),
]
SPRING0 = {"kind": "spring", "omega": 10.0, "zeta": 1.0}   # ばねの既定
WINDOW0 = {"kind": "window", "w": 4.0, "a": 0.10}           # 枠の既定
LERP10 = {"kind": "lerp", "a": 0.10}                         # 毎コマ10%（既定）


def run(recs, mode="60", method=LERP10, reps=1, seed=None):
    """記録（1つか並び）を、コマの時刻の置き方 mode で追う。返り値 dict：P・C・T・mask（R×K…。R＝記録の数×reps）"""
    recs = recs if isinstance(recs, (list, tuple)) else [recs]
    T, M = frame_times(mode, reps=reps, seed=seed)
    Ts = np.concatenate([T] * len(recs)); Ms = np.concatenate([M] * len(recs))
    P = np.concatenate([np.stack([positions(r, np.minimum(T[i], r["sec"])) for i in range(reps)]) for r in recs])
    C = follow(P, Ts, method)
    return {"P": P, "C": C, "T": Ts, "mask": Ms}


# ---- 数える量 ----
def lag(S):
    """遅れ：印と画面の真ん中の距離（縦横の距離、R×K）"""
    return np.linalg.norm(S["P"] - S["C"], axis=-1)


def cam_speed(S):
    """画面の速さ（1コマの動き÷コマの時間、R×(K−1)×2）。k 番目は k から k+1 コマへの動き"""
    return np.diff(S["C"], axis=1) / np.diff(S["T"], axis=1)[..., None]


def shake(S, axis=0, t_from=0.0, t_to=REC_SEC):
    """揺れ：画面の速さがコマからコマへ変わった量の絶対値を足し、その間の秒数で割った値（単位/秒を1秒あたり）。
    axis=0 横、1 縦。t_from〜t_to の間のコマ（変わりを見る真ん中のコマの時刻で決める）だけ数える。R 個の値を返す"""
    v = cam_speed(S)[..., axis]
    dv = np.abs(np.diff(v, axis=1))
    tm = S["T"][:, 1:-1]
    m = (tm > t_from) & (tm <= t_to) & S["mask"][:, 2:]
    return (dv * m).sum(1) / (t_to - t_from)


def moving_share(S, axis=0):
    """画面が動いたコマの割合（1コマの動きの絶対値が MOVE_EPS を超えたコマ÷全部のコマ）"""
    st = np.abs(np.diff(S["C"][..., axis], axis=1))
    m = S["mask"][:, 1:]
    return ((st > MOVE_EPS) & m).sum(1) / m.sum(1)


def events(rec, kind="start"):
    """記録の中の出来事の時刻。kind="start"：止まる→歩く・走る（動き出し）、"run_start"：止まる→走る（走り出し）、
    "stop"：走る→止まる（急に止まる）、"turn"：横の向きが入れかわる区切り（どちらも動いている）"""
    vx = rec["vx"]; t0 = rec["t0"]; out = []
    for i in range(1, len(vx)):
        a, b = vx[i - 1], vx[i]
        if kind == "start" and a == 0 and b != 0: out.append(t0[i])
        if kind == "run_start" and a == 0 and abs(b) == RUN: out.append(t0[i])
        if kind == "stop" and abs(a) == RUN and b == 0: out.append(t0[i])
        if kind == "turn" and a * b < 0: out.append(t0[i])
    return np.array(out)


def start_delay_frames(S, row, t_ev, direction, dist=NEAR, cap=2.0):
    """動き出しの遅れ（コマ）：出来事の時刻 t_ev のあと、画面が印の動く向きに dist（0.1単位）動いたコマまでのコマの数。
    cap 秒たっても届かなければ nan"""
    T = S["T"][row]; cx = S["C"][row, :, 0]
    k0 = int(np.searchsorted(T, t_ev - 1e-9))
    if k0 == 0 or k0 >= len(T):
        return np.nan
    base = cx[k0 - 1] if k0 > 0 else cx[0]
    kend = int(np.searchsorted(T, t_ev + cap + 1e-9))
    mv = (cx[k0:kend] - base) * direction
    hit = np.nonzero(mv >= dist)[0]
    return float(hit[0] + 1) if len(hit) else np.nan


def field_check(recs=None):
    """共通の場の確かめの値（10通りの記録・1秒60コマ）"""
    recs = make_records() if recs is None else recs
    kinds = np.concatenate([r["kind"] for r in recs])
    durs = np.concatenate([r["t1"] - r["t0"] for r in recs])
    S = run(recs, "60", LERP10)
    L = lag(S)
    Ssp = run(recs, "60", SPRING0); Swn = run(recs, "60", WINDOW0)
    p1 = positions(recs[0], np.linspace(0, 60, 6001))
    got = {
        "segments_total": int(len(kinds)),
        "rec1_first5_dur": [round_half_up(x, 1) for x in durs[:5]],
        "rec1_first5_kind": [int(x) for x in recs[0]["kind"][:5]],
        "rec1_first5_dir": [int(x) for x in recs[0]["dir"][:5]],
        "jumps_total": int(sum(len(r["jumps"]) for r in recs)),
        "time_share_kind_pct": [round_half_up(durs[kinds == k].sum() / durs.sum() * 100, 4) for k in range(3)],
        "starts_from_stop": int(sum(len(events(r, "start")) for r in recs)),
        "stops_from_run": int(sum(len(events(r, "stop")) for r in recs)),
        "rec1_x_at_10s": round_half_up(positions(recs[0], np.array([10.0]))[0, 0], 4),
        "rec1_y_max": round_half_up(p1[:, 1].max(), 4),
        "lerp10_mean_lag": round_half_up(L.mean(), 4),
        "lerp10_max_lag": round_half_up(L.max(), 4),
        "lerp10_shake_x": round_half_up(shake(S, 0).mean(), 4),
        "lerp10_shake_y": round_half_up(shake(S, 1).mean(), 4),
        "spring_mean_lag": round_half_up(lag(Ssp).mean(), 4),
        "window_mean_lag": round_half_up(lag(Swn).mean(), 4),
        "lerp10_frames": int(S["T"].shape[1]),
        "jitter2733_first3_dt_ms": [round_half_up(x * 1000, 4) for x in np.diff(frame_times("jitter", 1, FIELD_SEED)[0][0, :4])],
    }
    return got


if __name__ == "__main__":
    import json, time
    t0 = time.time()
    got = field_check()
    print(json.dumps(got, ensure_ascii=False))
    print("all_equal", got == FIELD_EXPECTED)
    print("sec", round(time.time() - t0, 2))
