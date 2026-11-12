"""比较两个网格的顶点距离：双向最近点距离（Chamfer 距离）。

本文件只做几何比较，不读写项目文件夹里的其他内容。所有长度单位都是毫米（mm）。
用 scipy 的 cKDTree 找最近点，一百多万个顶点也能直接算，不需要随机抽样。
"""
import numpy as np
import trimesh
from scipy.spatial import cKDTree


def _vertices_of(mesh):
    """从 trimesh.load() 读出来的对象里取出顶点，返回 (N, 3) 数组。

    trimesh.load() 可能返回三种东西：Trimesh（带面）、PointCloud（只有顶点）、
    Scene（文件里有好几个物体）。这里统一取成一个顶点数组，方便后面算距离。
    """
    if isinstance(mesh, trimesh.Scene):
        parts = [g.vertices for g in mesh.geometry.values() if hasattr(g, "vertices")]
        if not parts:
            raise ValueError("网格文件里没有任何顶点")
        return np.concatenate([np.asarray(p) for p in parts], axis=0)
    if hasattr(mesh, "vertices"):
        return np.asarray(mesh.vertices)
    raise ValueError("读不出顶点：{}".format(type(mesh).__name__))


def load_vertices_mm(path):
    """读一个网格文件的顶点，返回 float64 的 (N, 3) 数组，单位 mm。

    用 trimesh.load(path, process=False) 读，不合并顶点、不删面，保证顶点数和文件里一致。

    单位判断：每个文件单独看自己的包围盒，最长边小于 1.0 就当作米，乘 1000。
    作者的网格单位是米，我们自己的网格单位是毫米，所以必须按文件各自判断；
    如果只按第一个文件判断，另一个文件没换算，平均误差会被算成 20 mm。

    :param path: 网格文件路径（.ply 等 trimesh 能读的格式）。
    :return: (N, 3) 的 float64 数组，单位 mm。
    """
    mesh = trimesh.load(path, process=False)
    vertices = _vertices_of(mesh).astype(np.float64)
    if vertices.size == 0:
        raise ValueError("网格文件里没有顶点：{}".format(path))

    extent = vertices.max(axis=0) - vertices.min(axis=0)
    if float(extent.max()) < 1.0:
        # 最长边不到 1 mm，不可能是毫米单位的物体，按米处理
        vertices = vertices * 1000.0
    return vertices


def _distance_stats(distances):
    """算一组距离的平均、中位数、95 百分位、最大值，原样返回 float。"""
    distances = np.asarray(distances, dtype=np.float64)
    return {
        "mean": float(np.mean(distances)),
        "median": float(np.median(distances)),
        "p95": float(np.percentile(distances, 95)),
        "max": float(np.max(distances)),
    }


def compare_meshes(mine_path, ref_path):
    """比较两个网格：双向最近点距离，返回一行指标。

    对 mine 的每个顶点，在 ref 的顶点里找最近的一个，记下距离；
    反过来对 ref 的每个顶点，在 mine 里找最近的一个，也记下距离。
    两个方向分开统计，是因为两个网格的顶点数和采样密度常常不一样。

    center_offset_mm 是两个网格包围盒中心的距离，用来快速看整体有没有错位。

    :param mine_path: 我的网格（毫米网格，load_vertices_mm 里会再判断一次单位）。
    :param ref_path: 作者的网格（米网格，load_vertices_mm 里会再判断一次单位）。
    :return: 字典，键见下面 result；所有数字保留 4 位小数（顶点数是整数）。
    """
    mine = load_vertices_mm(mine_path)
    ref = load_vertices_mm(ref_path)

    # cKDTree(ref) 建一次树，就能查 mine 里每个点到 ref 的最近距离
    mine_to_ref, _ = cKDTree(ref).query(mine, k=1)
    ref_to_mine, _ = cKDTree(mine).query(ref, k=1)

    stats_mine = _distance_stats(mine_to_ref)
    stats_ref = _distance_stats(ref_to_mine)

    center_mine = (mine.min(axis=0) + mine.max(axis=0)) / 2.0
    center_ref = (ref.min(axis=0) + ref.max(axis=0)) / 2.0
    center_offset = float(np.linalg.norm(center_mine - center_ref))

    result = {
        "n_vertices_mine": int(len(mine)),
        "n_vertices_ref": int(len(ref)),
        "center_offset_mm": center_offset,
        "mine_to_ref_mean_mm": stats_mine["mean"],
        "mine_to_ref_median_mm": stats_mine["median"],
        "mine_to_ref_p95_mm": stats_mine["p95"],
        "mine_to_ref_max_mm": stats_mine["max"],
        "ref_to_mine_mean_mm": stats_ref["mean"],
        "ref_to_mine_median_mm": stats_ref["median"],
        "ref_to_mine_p95_mm": stats_ref["p95"],
        "ref_to_mine_max_mm": stats_ref["max"],
        # Chamfer 距离：两个方向平均距离之和，越小说明两个网格越贴合
        "chamfer_mm": stats_mine["mean"] + stats_ref["mean"],
    }
    # 所有浮点数统一保留 4 位小数，避免表里出现一长串数字
    return {key: (value if isinstance(value, int) else round(float(value), 4))
            for key, value in result.items()}
