"""按接口约定读写项目文件夹 projects/<项目名>/ 里的文件。

所有写到文件里的长度都是 mm。本文件只管格式，不做任何算法。
"""
import csv
import datetime
import logging
import os
import subprocess

import numpy as np
import trimesh
import yaml

from tactile.io.paths import REPO_ROOT, data_root, rel_to_data_root

logger = logging.getLogger("tactile.io")

POSE_HEADER = ["kid", "group", "kept"] + [f"t{r}{c}" for r in range(3) for c in range(4)]
EDGE_HEADER = ["kid_a", "kid_b", "type", "accepted"]
KEYFRAME_HEADER = ["kid", "fid", "trial", "n_contact"]
FRAME_POSE_HEADER = ["fid", "kid_ref", "group", "kept", "valid"] + [f"t{r}{c}" for r in range(3) for c in range(4)]


# ---------- 项目文件夹 ----------

def project_dir(name):
    """项目名 → 项目文件夹绝对路径（数据根目录/projects/<项目名>）。"""
    return os.path.join(data_root(), "projects", name)


def make_project_dirs(proj_dir):
    """建好项目文件夹以及 local/、registration/、logs/ 三个子文件夹。"""
    for sub in ["local", "registration", "logs"]:
        os.makedirs(os.path.join(proj_dir, sub), exist_ok=True)


def git_short_hash():
    """取代码仓库最新一次提交的短哈希，取不到返回 None。"""
    try:
        out = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=REPO_ROOT,
                             capture_output=True, text=True, timeout=5)
        return out.stdout.strip() or None
    except Exception:
        return None


def write_project_yaml(proj_dir, input_dir, mm_per_px, width, height):
    """写 project.yaml（接口约定 4.1）。raw 字段写相对数据根目录的路径。"""
    info = {
        "raw": rel_to_data_root(input_dir),
        "created": datetime.datetime.now().strftime("%Y-%m-%dT%H:%M:%S"),
        "code_version": git_short_hash(),
        "mm_per_px": float(mm_per_px),
        "width": int(width),
        "height": int(height),
    }
    with open(os.path.join(proj_dir, "project.yaml"), "w") as f:
        yaml.safe_dump(info, f, allow_unicode=True, sort_keys=False)


def write_config_used(proj_dir, config):
    """把本次实际用的完整参数原样写进 config_used.yaml。"""
    with open(os.path.join(proj_dir, "config_used.yaml"), "w") as f:
        yaml.safe_dump(config, f, allow_unicode=True, sort_keys=False)


# ---------- local/：关键帧局部形貌 ----------

def write_keyframe_npz(path, H_mm, G, N, L, C):
    """写一个关键帧的 kf_XXXX.npz（接口约定 4.2）。H 必须已经是 mm。"""
    np.savez_compressed(
        path,
        H=np.asarray(H_mm, dtype=np.float32),
        G=np.asarray(G, dtype=np.float32),
        N=np.asarray(N, dtype=np.float32),
        L=np.asarray(L, dtype=np.float32),
        C=np.asarray(C, dtype=bool),
    )


def read_keyframe_npz(path):
    """读一个关键帧 npz，返回字典 {H, G, N, L, C}。"""
    with np.load(path) as data:
        return {k: data[k] for k in ["H", "G", "N", "L", "C"]}


def keyframe_npz_path(proj_dir, kid):
    """关键帧 npz 的路径：local/kf_0000.npz。"""
    return os.path.join(proj_dir, "local", f"kf_{kid:04d}.npz")


def write_keyframes_csv(path, rows):
    """写 keyframes.csv。rows 是字典列表，键为 kid、fid、trial、n_contact。"""
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=KEYFRAME_HEADER)
        writer.writeheader()
        for row in rows:
            writer.writerow({k: int(row[k]) for k in KEYFRAME_HEADER})


def read_keyframes_csv(path):
    """读 keyframes.csv，返回字典列表（值都是 int）。"""
    with open(path, "r", newline="") as f:
        return [{k: int(v) for k, v in row.items()} for row in csv.DictReader(f)]


# ---------- registration/ ----------

def orthonormalize_rotation(R):
    """把 3×3 矩阵正交化成严格的旋转矩阵（用 SVD）。

    配准算出来的 R 会有很小的数值误差，直接写文件后读回来可能不满足
    R^T R = I。这里用 U @ Vt 把它投影到最近的旋转矩阵上：
    如果 det(U @ Vt) 是 -1（成了镜像），把 U 最后一列取反再算一次。

    :param R: 3×3 矩阵。
    :return: 正交化后的 3×3 矩阵。
    """
    R = np.asarray(R, dtype=np.float64)
    U, _, Vt = np.linalg.svd(R)
    R_fixed = U @ Vt
    if np.linalg.det(R_fixed) < 0:
        # 行列式是 -1 说明成了镜像，把 U 最后一列取反再算
        U = U.copy()
        U[:, -1] *= -1
        R_fixed = U @ Vt
    return R_fixed


def write_poses_csv(path, poses):
    """写 poses.csv（接口约定 4.3）。

    poses 是字典列表，键为 kid、group、kept、T（4×4，平移单位 mm）。只存 T 的前 3 行。
    """
    with open(path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(POSE_HEADER)
        for p in poses:
            T = np.asarray(p["T"], dtype=np.float64)
            # 写之前先把旋转部分正交化成严格旋转矩阵，平移不动
            R = T[:3, :3]
            R_fixed = orthonormalize_rotation(R)
            max_change = float(np.max(np.abs(R_fixed - R)))
            if max_change > 1e-3:
                logger.warning("位姿 kid=%s 的旋转部分正交化前后差 %.3g，配准结果可能有问题",
                               p.get("kid"), max_change)
            T_fixed = T.copy()
            T_fixed[:3, :3] = R_fixed
            # 用 17 位有效数字，读回来还能保持 1e-12 量级的正交性
            values = [f"{v:.17g}" for v in T_fixed[:3, :].flatten()]
            writer.writerow([int(p["kid"]), int(p["group"]), int(p["kept"])] + values)


def read_poses_csv(path):
    """读 poses.csv，返回字典列表，键为 kid、group、kept、T（4×4 float64）。"""
    poses = []
    with open(path, "r", newline="") as f:
        for row in csv.DictReader(f):
            T = np.eye(4)
            T[:3, :] = np.array([float(row[f"t{r}{c}"]) for r in range(3) for c in range(4)]).reshape(3, 4)
            poses.append({"kid": int(row["kid"]), "group": int(row["group"]),
                          "kept": int(row["kept"]), "T": T})
    return poses


def write_frame_poses_csv(path, rows, n_frames):
    """写逐帧位姿 frame_poses.csv / frame_poses_odometry.csv（接口约定 4.3，v0.5）。

    :param rows: 字典列表，键为 fid、kid_ref、group、kept、valid、T（4×4，平移 mm）。只含跟踪成功的帧。
    :param n_frames: 视频总帧数。rows 里没有的帧补一行 valid=0（kid_ref、group 填 -1，kept 填 0，位姿填单位阵）。
    """
    by_fid = {int(r["fid"]): r for r in rows}
    with open(path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(FRAME_POSE_HEADER)
        for fid in range(n_frames):
            r = by_fid.get(fid)
            if r is None:
                writer.writerow([fid, -1, -1, 0, 0] + [f"{v:.17g}" for v in np.eye(4)[:3, :].flatten()])
                continue
            T = np.asarray(r["T"], dtype=np.float64).copy()
            T[:3, :3] = orthonormalize_rotation(T[:3, :3])
            writer.writerow([fid, int(r["kid_ref"]), int(r["group"]), int(r["kept"]), int(r["valid"])]
                            + [f"{v:.17g}" for v in T[:3, :].flatten()])


def read_frame_poses_csv(path):
    """读 frame_poses.csv / frame_poses_odometry.csv，返回字典列表，键为 fid、kid_ref、group、kept、valid、T。"""
    rows = []
    with open(path, "r", newline="") as f:
        for row in csv.DictReader(f):
            T = np.eye(4)
            T[:3, :] = np.array([float(row[f"t{r}{c}"]) for r in range(3) for c in range(4)]).reshape(3, 4)
            rows.append({k: int(row[k]) for k in ["fid", "kid_ref", "group", "kept", "valid"]} | {"T": T})
    return rows


def write_edges_csv(path, edges):
    """写 edges.csv。edges 是字典列表，键为 kid_a、kid_b、type（odometry/loop）、accepted（0/1）。"""
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=EDGE_HEADER)
        writer.writeheader()
        for e in edges:
            writer.writerow({"kid_a": int(e["kid_a"]), "kid_b": int(e["kid_b"]),
                             "type": e["type"], "accepted": int(e["accepted"])})


def read_edges_csv(path):
    """读 edges.csv，返回字典列表。"""
    with open(path, "r", newline="") as f:
        return [{"kid_a": int(r["kid_a"]), "kid_b": int(r["kid_b"]), "type": r["type"],
                 "accepted": int(r["accepted"])} for r in csv.DictReader(f)]


def write_mesh_ply(path, vertices_mm, faces):
    """用 trimesh 写二进制 PLY 网格。vertices_mm 单位 mm，faces 是三角形顶点下标。

    process=False：不合并重复顶点、不删面，保证顶点和面与输入一一对应。
    """
    mesh = trimesh.Trimesh(vertices=np.asarray(vertices_mm, dtype=np.float64),
                           faces=np.asarray(faces, dtype=np.int64), process=False)
    mesh.export(path, file_type="ply", encoding="binary")
    logger.info("网格已写出 %s（%d 个顶点，%d 个面）", path, len(mesh.vertices), len(mesh.faces))
