"""数据根目录：默认是代码仓库旁边的 ../TactileData，可以用环境变量 TACTILE_DATA 覆盖。"""
import os

# tactile-recon 仓库根目录（本文件在 tactile/io/ 下，往上三层）
REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def data_root():
    """返回数据根目录的绝对路径。

    优先用环境变量 TACTILE_DATA；没设的话用仓库旁边的 ../TactileData。
    """
    root = os.environ.get("TACTILE_DATA")
    if root:
        return os.path.abspath(os.path.expanduser(root))
    return os.path.abspath(os.path.join(REPO_ROOT, "..", "TactileData"))


def rel_to_data_root(path):
    """把路径写成相对数据根目录的形式；不在数据根目录下的，返回绝对路径。"""
    path = os.path.abspath(path)
    root = data_root()
    if os.path.commonpath([path, root]) == root:
        return os.path.relpath(path, root)
    return path


def resolve_in_data_root(path):
    """相对路径按数据根目录解释，绝对路径原样返回。"""
    if os.path.isabs(path):
        return path
    return os.path.join(data_root(), path)
