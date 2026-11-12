"""mesh_compare 的自动检查：完全相同、毫米/米两种单位、整体平移 0.1 mm。

运行：在 tactile-recon 文件夹里 `python -m pytest tests/test_mesh_compare.py -q`
"""
import numpy as np
import pytest
import trimesh

from tactile.metrics.mesh_compare import compare_meshes, load_vertices_mm


def _make_plane(n=100, spacing=0.05, shift=(0.0, 0.0, 0.0), scale=1.0):
    """造一个 n×n 的平面网格（z=0），返回 (顶点, 面)。

    :param n: 每边多少个顶点，总顶点数是 n*n。
    :param spacing: 相邻顶点间距，单位 mm。
    :param shift: 三个方向的整体平移，单位 mm。
    :param scale: 坐标整体乘多少，用来造"米"单位的网格（传 0.001）。
    """
    axis = (np.arange(n) - (n - 1) / 2.0) * spacing
    grid_x, grid_y = np.meshgrid(axis, axis, indexing="xy")
    vertices = np.column_stack([
        grid_x.ravel(),
        grid_y.ravel(),
        np.zeros(n * n),
    ])
    vertices = (vertices + np.asarray(shift, dtype=np.float64)) * scale

    # 每个小方格切成两个三角形
    index = np.arange(n * n).reshape(n, n)
    a = index[:-1, :-1].ravel()
    b = index[:-1, 1:].ravel()
    c = index[1:, :-1].ravel()
    d = index[1:, 1:].ravel()
    faces = np.column_stack([
        np.concatenate([a, a]),
        np.concatenate([b, d]),
        np.concatenate([c, c]),
    ])
    return vertices, faces


def _write_plane(path, **kwargs):
    """造一个平面网格并写成 PLY，返回文件路径（字符串）。"""
    vertices, faces = _make_plane(**kwargs)
    mesh = trimesh.Trimesh(vertices=vertices, faces=faces, process=False)
    mesh.export(str(path), file_type="ply")
    return str(path)


def test_identical_mm_meshes_have_zero_chamfer(tmp_path):
    """两个完全相同的毫米网格，两个方向的平均距离和 Chamfer 都等于 0。"""
    mine = _write_plane(tmp_path / "mine.ply")
    ref = _write_plane(tmp_path / "ref.ply")

    result = compare_meshes(mine, ref)

    assert result["n_vertices_mine"] == 100 * 100
    assert result["n_vertices_ref"] == 100 * 100
    assert result["mine_to_ref_mean_mm"] == 0.0
    assert result["ref_to_mine_mean_mm"] == 0.0
    assert result["chamfer_mm"] == 0.0


@pytest.mark.parametrize("mm_first", [True, False])
def test_mm_and_meter_meshes_are_the_same(tmp_path, mm_first):
    """同一个网格，一个存毫米、一个存米（坐标除以 1000），两个方向都要自动换算。

    毫米文件分别放在第一个和第二个参数位置各测一次，防止只按第一个文件判断单位。
    """
    mm_path = _write_plane(tmp_path / "mm.ply", n=100, spacing=0.02, scale=1.0)
    m_path = _write_plane(tmp_path / "m.ply", n=100, spacing=0.02, scale=0.001)

    # 先确认读取函数自己就把单位换算对了（两个文件的顶点范围应该一样大）
    mm_extent = np.ptp(load_vertices_mm(mm_path), axis=0).max()
    m_extent = np.ptp(load_vertices_mm(m_path), axis=0).max()
    assert abs(mm_extent - m_extent) < 1e-6

    if mm_first:
        result = compare_meshes(mm_path, m_path)
    else:
        result = compare_meshes(m_path, mm_path)

    assert result["chamfer_mm"] < 1e-6
    assert result["mine_to_ref_mean_mm"] < 1e-6
    assert result["ref_to_mine_mean_mm"] < 1e-6


def test_shifted_by_0p1mm(tmp_path):
    """第二个网格整体沿 z 平移 0.1 mm，两个方向的平均距离都约等于 0.1。"""
    # 网格足够密：100×100，间距 0.05 mm，平移后每个点仍能对上原来那个点
    mine = _write_plane(tmp_path / "mine.ply", n=100, spacing=0.05)
    ref = _write_plane(tmp_path / "ref.ply", n=100, spacing=0.05, shift=(0.0, 0.0, 0.1))

    result = compare_meshes(mine, ref)

    assert abs(result["mine_to_ref_mean_mm"] - 0.1) < 1e-3
    assert abs(result["ref_to_mine_mean_mm"] - 0.1) < 1e-3
    assert abs(result["chamfer_mm"] - 0.2) < 2e-3
