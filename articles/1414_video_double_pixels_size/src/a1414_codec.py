"""作成者が置いた架空の動画と、作成者が書いた簡単な圧縮の模型（1413〜1415 で共通の中身）

架空の動画：大きな絵（ゆるい明暗・板の形・細かい模様）を作り、その上を窓（1コマ）が動いて写す。
窓の動き（横に流す速さ）と、上を動く丸い板の速さで「動きの量」を置く。コマごとに粒（でたらめな揺らぎ）を足す。
絵は作成者が置いた2倍（または4倍）の細かさで作り、2×2（4×4）画素の平均で1コマの画素にする。

圧縮の模型：
  全体を持つコマ：8×8画素のかたまりごとに、濃淡を波の成分に分け、刻みで丸める。
  前のコマとの差だけを持つコマ：かたまりごとに、前のコマ（圧縮して戻したもの）の中で上下左右 R 画素以内の
    いちばん似た所を探し（差の絶対値の合計が最も小さい所）、その差を波の成分に分けて刻みで丸める。
    1画素きざみで探したあと、見つけた所のまわり半画素の8か所（隣どうしの平均で作る）も見る。
    探した所より、かたまりをそのまま持つほうが差の絶対値の合計が小さければ、そのかたまりは全体を持つ形にする。
  刻み＝Q×（1＋0.25×(u＋v)）（u, v は波の細かさ 0〜7）。Q が大きいほど粗い。
  量の数え方（作成者が置いた目安）：0でない値1つにつき 2×floor(log2|値|)＋1 ビット＋符号1ビット＋位置2ビット。
    かたまりごとに、値があるかの印1ビット、値があれば終わりの印2ビット。
    差だけを持つコマでは、かたまりごとに形の印1ビットと、動きの向き（半画素きざみの横・縦それぞれ 2×floor(log2(2|m|＋1))＋1 ビット）。
    コマごとの頭に32ビット。
"""
import numpy as np

B = 8
ALPHA = 0.25
_u = np.arange(B)
SHAPE = 1 + ALPHA * (_u[:, None] + _u[None, :])  # (8, 8)
_k = np.arange(B)
C = np.sqrt(2 / B) * np.cos(np.pi * (2 * _k[None, :] + 1) * _k[:, None] / (2 * B))
C[0] /= np.sqrt(2)


# ---------- 架空の動画 ----------
def smooth_noise(rng, h, w, sigma):
    """でたらめな値を、幅 sigma 画素の山の形でならしたもの（標準偏差1にそろえる）"""
    z = rng.normal(0, 1, (h, w))
    fy = np.fft.fftfreq(h)[:, None]
    fx = np.fft.rfftfreq(w)[None, :]
    g = np.exp(-2 * (np.pi * sigma) ** 2 * (fx ** 2 + fy ** 2))
    s = np.fft.irfft2(np.fft.rfft2(z) * g, s=(h, w))
    return s / (s.std() + 1e-12)


def make_world(rng, h, w, detail, sup):
    """大きな絵。detail は細かい模様の振れ幅（0〜255の値で）。sup は1コマの1画素あたりの絵の画素（2なら2×2）"""
    img = 128 + 35 * smooth_noise(rng, h, w, 24 * sup)
    img += 6 * smooth_noise(rng, h, w, 4 * sup)
    yy, xx = np.mgrid[0:h, 0:w]
    n_obj = int(w / (40 * sup)) + 2
    for _ in range(n_obj):
        v = rng.uniform(40, 220)
        cx, cy = rng.uniform(0, w), rng.uniform(0, h)
        sz = rng.uniform(5, 16) * sup
        if rng.random() < 0.5:
            m = (np.abs(xx - cx) < sz) & (np.abs(yy - cy) < sz * rng.uniform(0.5, 1.5))
        else:
            m = (xx - cx) ** 2 + (yy - cy) ** 2 < sz ** 2
        img[m] = 0.3 * img[m] + 0.7 * v
    if detail > 0:
        img += detail * smooth_noise(rng, h, w, 0.6 * sup)
    return img


def box_down(a, f):
    if f == 1:
        return a
    t = a.shape[:-2]
    h, w = a.shape[-2] // f, a.shape[-1] // f
    return a[..., :h * f, :w * f].reshape(*t, h, f, w, f).mean(axis=(-3, -1))


def render_segment(rng, n, H, W, pan, obj_speed, detail, sup=2, out_sups=None):
    """1つの場面（n コマ）。pan・obj_speed は1コマあたり、1コマの画素で。
    out_sups を与えると、同じ場面をその縮め方（絵の画素の何個を1画素にするか）ごとに返す"""
    Hm, Wm = H * sup, W * sup
    step = int(round(pan * sup))
    world_w = Wm + step * n + 8 * sup
    world = make_world(rng, Hm, world_w, detail, sup)
    # 動く丸い板
    k_obj = 2
    ob = []
    for _ in range(k_obj):
        ob.append({"x": rng.uniform(0, Wm), "y": rng.uniform(0.2, 0.8) * Hm, "r": rng.uniform(6, 12) * sup,
                   "ang": rng.uniform(0, 2 * np.pi), "v": rng.uniform(60, 220)})
    yy, xx = np.mgrid[0:Hm, 0:Wm]
    frames = np.empty((n, Hm, Wm))
    for t in range(n):
        f = world[:, t * step:t * step + Wm].copy()
        for o in ob:
            ox = (o["x"] + np.cos(o["ang"]) * obj_speed * sup * t) % Wm
            oy = (o["y"] + np.sin(o["ang"]) * obj_speed * sup * t) % Hm
            m = (xx - ox) ** 2 + (yy - oy) ** 2 < o["r"] ** 2
            f[m] = o["v"]
        frames[t] = f
    if out_sups is None:
        return box_down(frames, sup)
    return {s: box_down(frames, s) for s in out_sups}


def add_grain(rng, frames, sigma):
    if sigma <= 0:
        return np.clip(frames, 0, 255)
    return np.clip(frames + rng.normal(0, sigma, frames.shape), 0, 255)


# ---------- 圧縮の模型 ----------
def to_blocks(f):
    H, W = f.shape
    return f.reshape(H // B, B, W // B, B).transpose(0, 2, 1, 3).reshape(-1, B, B)


def from_blocks(b, H, W):
    return b.reshape(H // B, W // B, B, B).transpose(0, 2, 1, 3).reshape(H, W)


def coef_bits(qc):
    """qc: (..., nblk, 8, 8) の整数。かたまりごとのビット数"""
    a = np.abs(qc)
    nz = a > 0
    lg = np.zeros(a.shape)
    lg[nz] = np.floor(np.log2(a[nz]))
    per = np.where(nz, 2 * lg + 1 + 1 + 2, 0.0).sum(axis=(-2, -1))
    anyv = nz.any(axis=(-2, -1))
    return per + 1 + 2 * anyv


def mv_bits(m):
    return 2 * np.floor(np.log2(2 * np.abs(m) + 1)) + 1


_SHIFTS = {}


def shifts(R):
    if R not in _SHIFTS:
        s = [(dy, dx) for dy in range(-R, R + 1) for dx in range(-R, R + 1)]
        s.sort(key=lambda d: (abs(d[0]) + abs(d[1]), d))
        _SHIFTS[R] = s
    return _SHIFTS[R]


def upsample2(a):
    """画素のあいだに、隣どうしの平均を入れて縦横2倍にする（半画素の位置を作る）"""
    h, w = a.shape
    u = np.empty((2 * h - 1, 2 * w - 1))
    u[::2, ::2] = a
    u[1::2, ::2] = (a[:-1] + a[1:]) / 2
    u[::2, 1::2] = (a[:, :-1] + a[:, 1:]) / 2
    u[1::2, 1::2] = (a[:-1, :-1] + a[1:, :-1] + a[:-1, 1:] + a[1:, 1:]) / 4
    return u


_IDX = {}


def block_index(H, W):
    if (H, W) not in _IDX:
        nby, nbx = H // B, W // B
        by, bx = np.meshgrid(np.arange(nby), np.arange(nbx), indexing="ij")
        i = np.arange(B)
        yy = (by.ravel()[:, None, None] * B + i[None, :, None])
        xx = (bx.ravel()[:, None, None] * B + i[None, None, :])
        _IDX[(H, W)] = (yy, xx)
    return _IDX[(H, W)]


def predict(cur, ref, R, half=True):
    """かたまりごとに、ref の中で上下左右 R 画素以内のいちばん似た所を探す（1画素きざみで探し、
    half=True なら、見つけた所のまわり半画素の8か所も見る）"""
    H, W = cur.shape
    pad = np.pad(ref, R + 1, mode="edge")
    P = R + 1
    nblk = (H // B) * (W // B)
    cb = to_blocks(cur)
    sh = np.array(shifts(R))
    win = np.lib.stride_tricks.sliding_window_view(pad, (H, W))
    cands = win[P + sh[:, 0], P + sh[:, 1]]  # (ns, H, W)
    sads = np.abs(cur[None] - cands).reshape(len(sh), H // B, B, W // B, B).sum(axis=(2, 4)).reshape(len(sh), nblk)
    j = np.argmin(sads, axis=0)  # 同じ差なら動きの小さいほう（並べた順で先のもの）
    ar = np.arange(nblk)
    best = sads[j, ar]
    yy, xx = block_index(H, W)
    pred = pad[yy + P + sh[j, 0][:, None, None], xx + P + sh[j, 1][:, None, None]]
    my = 2 * sh[j, 0]
    mx = 2 * sh[j, 1]
    if half:
        up = upsample2(pad)
        by0, bx0 = my.copy(), mx.copy()
        for hy in (-1, 0, 1):
            for hx in (-1, 0, 1):
                if hy == 0 and hx == 0:
                    continue
                ty = 2 * (yy + P) + (by0 + hy)[:, None, None]
                tx = 2 * (xx + P) + (bx0 + hx)[:, None, None]
                cand = up[ty, tx]
                sad = np.abs(cb - cand).sum(axis=(1, 2))
                better = sad < best
                if better.any():
                    best[better] = sad[better]
                    pred[better] = cand[better]
                    my[better] = by0[better] + hy
                    mx[better] = bx0[better] + hx
    mvb = mv_bits(my) + mv_bits(mx)
    # かたまりをそのまま持つほうが差が小さければ、全体を持つ形にする
    intra_sad = np.abs(cb - cb.mean(axis=(1, 2), keepdims=True)).sum(axis=(1, 2))
    intra = intra_sad < best
    return pred, mvb, intra


def encode(frames, gop, R, choose_q, q_list, half=True):
    """frames: (T, H, W)。gop: 全体を持つコマを置く間隔（コマ）。choose_q(t, is_I, bits_by_q) → q_list の番号。
    戻り値：コマごとのビット数・元との差（二乗平均の平方根）・使った Q"""
    T, H, W = frames.shape
    q_list = np.asarray(q_list, float)
    steps = q_list[:, None, None, None] * SHAPE[None, None]  # (nq,1,8,8)
    bits = np.zeros(T)
    err = np.zeros(T)
    qs = np.zeros(T)
    ref = None
    for t in range(T):
        cur = frames[t]
        cb = to_blocks(cur)
        is_I = (t % gop == 0)
        if is_I:
            base = np.full_like(cb, 128.0)
            side = np.zeros(cb.shape[0])
        else:
            pred, mvb, intra = predict(cur, ref, R, half)
            base = pred.copy()
            base[intra] = 128.0
            side = 1 + np.where(intra, 0, mvb)
        resid = cb - base
        coef = C @ resid @ C.T  # (nblk,8,8)
        qc = np.round(coef[None] / steps)  # (nq,nblk,8,8)
        bq = coef_bits(qc).sum(axis=1) + side.sum() + 32  # (nq,)
        j = choose_q(t, is_I, bq)
        rec_b = base + C.T @ (qc[j] * steps[j]) @ C
        rec = np.clip(from_blocks(rec_b, H, W), 0, 255)
        bits[t] = bq[j]
        err[t] = np.sqrt(np.mean((rec - cur) ** 2))
        qs[t] = q_list[j]
        ref = rec
    return bits, err, qs


def encode_const(frames, gop, R, Q, half=True):
    return encode(frames, gop, R, lambda t, i, b: 0, [Q], half)
