"""先刚体对齐、再比较两个网格。用来判断差异是"整体摆放位置不同"还是"形状真的不同"。

用法（在 tactile-recon 文件夹里）：

    python scripts/align_check.py 我的结果.ply 作者结果.ply

做法：两个网格都换算成毫米，各随机抽 3 万个点。先把两边的中心对齐，再从 24 个方向
（立方体的 24 种朝向加 200 个随机方向）各做一次 ICP，取误差最小的那个。最后用全部顶点算对齐后的双向距离。
对齐前后的数都打出来：
如果对齐后变得和 almond、peanut 一样小（约 0.01 mm），说明两个网格形状相同，只是坐标系不同；
如果对齐后还是很大，说明形状本身就不一样（配准漂了或丢了帧）。
"""
import itertools
import os
import sys

import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from tactile.metrics.mesh_compare import load_vertices_mm  # noqa: E402


def kabsch(src, dst):
    """求旋转 R、平移 t，使 R @ src + t 和 dst 最接近（逐点对应）。"""
    cs, cd = src.mean(0), dst.mean(0)
    H = (src - cs).T @ (dst - cd)
    U, _, Vt = np.linalg.svd(H)
    D = np.diag([1, 1, np.sign(np.linalg.det(Vt.T @ U.T))])
    R = Vt.T @ D @ U.T
    return R, cd - R @ cs


def icp(src, tree, dst, R, t, iters=40):
    for _ in range(iters):
        moved = src @ R.T + t
        d, idx = tree.query(moved)
        keep = d < np.percentile(d, 90)
        R, t = kabsch(src[keep], dst[idx[keep]])
    d, _ = tree.query(src @ R.T + t)
    return R, t, float(d.mean())


def cube_rotations():
    mats = []
    for perm in itertools.permutations(range(3)):
        for signs in itertools.product([1, -1], repeat=3):
            M = np.zeros((3, 3))
            for i, (p, s) in enumerate(zip(perm, signs)):
                M[i, p] = s
            if np.isclose(np.linalg.det(M), 1):
                mats.append(M)
    return mats


def stats(a, b):
    d1, _ = cKDTree(b).query(a)
    d2, _ = cKDTree(a).query(b)
    return d1.mean(), d2.mean(), d1.mean() + d2.mean()


def main():
    mine, ref = load_vertices_mm(sys.argv[1]), load_vertices_mm(sys.argv[2])
    rng = np.random.default_rng(0)
    s = mine[rng.choice(len(mine), min(30000, len(mine)), replace=False)]
    r = ref[rng.choice(len(ref), min(30000, len(ref)), replace=False)]
    tree = cKDTree(r)

    a, b, c = stats(mine, ref)
    print(f"对齐前：我→作者 {a:.4f} mm，作者→我 {b:.4f} mm，Chamfer {c:.4f} mm")

    # 起始方向：立方体 24 种朝向 + 200 个随机方向（近似球形的物体容易卡在局部最优）
    starts = cube_rotations() + list(Rotation.random(200, random_state=0).as_matrix())
    small = s[:5000]
    best = None
    for R0 in starts:
        t0 = r.mean(0) - R0 @ s.mean(0)
        R, t, err = icp(small, tree, r, R0, t0, iters=20)
        if best is None or err < best[2]:
            best = (R, t, err)
    R, t, _ = best
    # 用更多点、更多轮再精修一次
    s2 = mine[rng.choice(len(mine), min(100000, len(mine)), replace=False)]
    r2 = ref[rng.choice(len(ref), min(100000, len(ref)), replace=False)]
    R, t, _ = icp(s2, cKDTree(r2), r2, R, t, iters=100)
    angle = np.degrees(np.linalg.norm(Rotation.from_matrix(R).as_rotvec()))
    print(f"对齐用的刚体变换：转角 {angle:.2f}°，平移 {np.linalg.norm(t):.3f} mm")

    a, b, c = stats(mine @ R.T + t, ref)
    print(f"对齐后：我→作者 {a:.4f} mm，作者→我 {b:.4f} mm，Chamfer {c:.4f} mm")


if __name__ == "__main__":
    main()
