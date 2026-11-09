"""配准用到的几何小工具。从 GelSLAM 的 gelslam/utils.py 移植，算法逐行照抄。

去掉了：Logger 类（改用 logging）、open3d（pointcloud2mesh 改成只返回顶点和三角形）。
单位说明（和 GelSLAM 内部一致）：点云单位是【米】，高度图 H 单位是【像素】，
GTSAM 里平移用【毫米】。写文件时由 session.py 统一换算成 mm。
"""
import cv2
import numpy as np
from normalflow.utils import wide_remap
from scipy.ndimage import binary_erosion, distance_transform_edt


def mask2weight(C):
    """接触掩码 → 权重图：离接触边缘越远权重越接近 1，边缘附近平滑降到 0（utils.py 第 47 行）。"""
    l = C.shape[0] / 60.0
    W = (np.tanh(distance_transform_edt(C) / l - 3) + 1) / 2.0 * C
    return W.astype(np.float32)


def get_backproj_weights(W_tar, pointcloud_ref, tar_T_ref, ppmm):
    """把参考帧点云投到目标帧上，取目标帧对应位置的权重（最近邻）。utils.py 第 59 行。

    :param W_tar: (h, w) 目标帧权重图。
    :param pointcloud_ref: (N, 3) 参考帧点云，米。
    :param tar_T_ref: 4×4，参考帧 → 目标帧，平移单位米。
    :param ppmm: 每像素多少毫米（GelSLAM 的命名）。
    :return: (N,) 每个参考点拿到的权重。
    """
    remapped_pointcloud_ref = np.dot(tar_T_ref[:3, :3], pointcloud_ref.T).T + tar_T_ref[:3, 3]
    remapped_xx_ref = remapped_pointcloud_ref[:, 0] * 1000.0 / ppmm + W_tar.shape[1] / 2 - 0.5
    remapped_yy_ref = remapped_pointcloud_ref[:, 1] * 1000.0 / ppmm + W_tar.shape[0] / 2 - 0.5
    W_tar_backproj = wide_remap(W_tar, remapped_xx_ref, remapped_yy_ref, mode=cv2.INTER_NEAREST)[:, 0]
    return W_tar_backproj


def get_backproj_weights_and_pointcloud(H_tar, W_tar, pointcloud_ref, tar_T_ref, ppmm, dist_threshold):
    """把参考帧点云投到目标帧上，取目标帧的权重和高度，换回参考帧坐标。utils.py 第 86 行。

    高度差超过 dist_threshold（米）的点权重置 0。
    :return: (weights (N,1), pointcloud (N,3) 米)。
    """
    ref_T_tar = np.linalg.inv(tar_T_ref)
    remapped_pointcloud_ref = np.dot(tar_T_ref[:3, :3], pointcloud_ref.T).T + tar_T_ref[:3, 3]
    remapped_xx_ref = remapped_pointcloud_ref[:, 0] * 1000.0 / ppmm + H_tar.shape[1] / 2 - 0.5
    remapped_yy_ref = remapped_pointcloud_ref[:, 1] * 1000.0 / ppmm + H_tar.shape[0] / 2 - 0.5
    H_tar_backproj = wide_remap(H_tar, remapped_xx_ref, remapped_yy_ref)[:, 0]
    weights_tar_backproj = wide_remap(W_tar, remapped_xx_ref, remapped_yy_ref)[:, 0].reshape(-1, 1)
    pointcloud_tar_backproj = np.stack(
        (
            remapped_pointcloud_ref[:, 0],
            remapped_pointcloud_ref[:, 1],
            H_tar_backproj * ppmm / 1000.0,
        ),
        axis=-1,
    )
    pointcloud_tar_backproj = np.dot(ref_T_tar[:3, :3], pointcloud_tar_backproj.T).T + ref_T_tar[:3, 3]
    # 去掉离得太远的点。注意：原代码用 dist[0] 做归一化（见报告"疑似 bug"），这里照抄不改
    dist = np.abs(pointcloud_ref[:, 2] - pointcloud_tar_backproj[:, 2])
    dist = dist / dist[0] * np.linalg.norm(pointcloud_ref[0] - pointcloud_tar_backproj[0])
    weights_tar_backproj[dist > dist_threshold, 0] = 0.0
    return weights_tar_backproj, pointcloud_tar_backproj


def pointcloud2faces(C):
    """按接触掩码生成三角形（utils.py 第 137 行 pointcloud2mesh 的建面部分，逻辑原样保留）。

    每个接触像素是一个顶点，顶点顺序 = C 中 True 像素按行优先的顺序。
    像素 (r,c)、(r+1,c)、(r,c+1) 都接触 → 上三角；再加上 (r+1,c+1) 也接触 → 下三角。
    :return: (M, 3) int32 三角形顶点下标。
    """
    O = np.zeros_like(C, dtype=np.int32)
    O[np.where(C)] = np.arange(np.sum(C))
    O_padded = np.pad(O, ((0, 1), (0, 1)), mode="constant", constant_values=-1)
    C_padded = np.pad(C, ((0, 1), (0, 1)), mode="constant", constant_values=False)
    index1 = np.where(C)
    index2 = (index1[0] + 1, index1[1])
    index3 = (index1[0], index1[1] + 1)
    index4 = (index1[0] + 1, index1[1] + 1)
    upper_faces = np.stack([O_padded[index1], O_padded[index2], O_padded[index3]], axis=-1)
    mask_upper_faces = np.logical_and(C_padded[index2], C_padded[index3])
    lower_faces = np.stack([O_padded[index2], O_padded[index4], O_padded[index3]], axis=-1)
    mask_lower_faces = np.logical_and(mask_upper_faces, C_padded[index4])
    faces = np.concatenate([upper_faces[mask_upper_faces], lower_faces[mask_lower_faces]], axis=0)
    return faces


def pointcloud2mesh(pointcloud, C):
    """点云 + 接触掩码 → (顶点, 三角形)。代替原版返回 open3d 网格的写法。

    点云可以是整张图展开的 (h*w, 3)，也可以是只含接触点的 (N, 3)。单位不变（传进来是米就是米）。
    原版还会算顶点法向（只影响显示），这里不算。
    """
    if len(pointcloud) == C.shape[0] * C.shape[1]:
        pointcloud = pointcloud[C.flatten()]
    return pointcloud, pointcloud2faces(C)


def matrix_in_mm(T_m):
    """4×4 矩阵平移部分 米 → 毫米。"""
    T_mm = T_m.copy()
    T_mm[:3, 3] *= 1000
    return T_mm


def matrix_in_m(T_mm):
    """4×4 矩阵平移部分 毫米 → 米。"""
    T_m = T_mm.copy()
    T_m[:3, 3] /= 1000
    return T_m


def laplacian2gray(L):
    """曲率图 [-0.7, 0.7] → 灰度图 [0, 255]，给 SIFT 用。"""
    L = ((L + 0.7) / 1.4) * 255
    return L.astype(np.uint8)


def get_sift_features(L, C, sift):
    """在曲率图的接触区域里提 SIFT 特征，去掉离接触边缘太近的。utils.py 第 212 行。

    :return: (关键点列表, 描述子 (N,128) 或 None)。
    """
    ys, xs = np.where(C)
    min_x, max_x = np.min(xs), np.max(xs)
    min_y, max_y = np.min(ys), np.max(ys)
    gray_L = laplacian2gray(L)
    kp, des = sift.detectAndCompute(gray_L[min_y: max_y + 1, min_x: max_x + 1], None)
    if des is None:
        return [], None
    erode_size = max(C.shape[0] // 48, 1)
    eroded_C = binary_erosion(C, structure=np.ones((erode_size, erode_size)))
    filtered_kp = []
    filtered_des = []
    for k, d in zip(kp, des):
        k.pt = (k.pt[0] + min_x, k.pt[1] + min_y)
        if eroded_C[int(k.pt[1]), int(k.pt[0])]:
            filtered_kp.append(k)
            filtered_des.append(d)
    filtered_des = np.array(filtered_des)
    if len(filtered_des) == 0:
        filtered_kp = []
        filtered_des = None
    return filtered_kp, filtered_des


def M2T(M, w, h, ppmm):
    """2D 相似变换（SIFT+RANSAC 得到的 2×3 矩阵）→ 3D 位姿（只有绕 z 转和 xy 平移，米）。utils.py 第 249 行。"""
    tx = (M[0, 2] + (M[0, 0] * w / 2 + M[0, 1] * h / 2) - w / 2) * ppmm / 1000.0
    ty = (M[1, 2] + (M[1, 0] * w / 2 + M[1, 1] * h / 2) - h / 2) * ppmm / 1000.0
    scale = np.sqrt(M[0, 0] ** 2 + M[0, 1] ** 2)
    T = np.array(
        [
            [M[0, 0] / scale, M[0, 1] / scale, 0, tx],
            [M[1, 0] / scale, M[1, 1] / scale, 0, ty],
            [0, 0, 1, 0],
            [0, 0, 0, 1],
        ],
        dtype=np.float32,
    )
    return T
