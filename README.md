# tactile-recon

基于 GelSight 局部扫描的表面全局形貌重构与微小缺陷检测软件。

## 目录

| 文件夹 | 用途 |
|---|---|
| `tactile/` | 算法核心包，命令行即可跑完整流程，不含界面 |
| `app/` | 界面层，只调用 `tactile.pipeline` 和 `tactile.io` |
| `scripts/` | 命令行入口 |
| `configs/` | 全部参数 |
| `tests/` | 自动检查，主要用合成数据 |
| `third_party/` | 作者原版 gs_sdk、normalflow，不修改 |
| `docs/` | 接口约定等说明 |
| `sandbox/` | 临时试验代码，不进 git，正式代码不许引用 |

数据不在本仓库，在 `../TactileData/`。

## 环境

    conda create -n tactile python=3.12
    conda activate tactile
    pip install -r requirements.txt
