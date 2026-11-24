# 前端触发离线重建与实时进度

## 启动

使用已配置的 tactile 环境，在仓库根目录运行：

```bash
python app/main.py
```

默认地址 `http://127.0.0.1:7860`，可用 `GRADIO_SERVER_PORT` 指定端口。
数据默认读取仓库旁的 `../TactileData`，可用 `TACTILE_DATA` 指定绝对路径。
API 与 Gradio 共用一个 FastAPI 服务；Swagger 位于 `/docs`，OpenAPI 位于 `/openapi.json`。
Gradio 保持 6.31.0，未添加依赖。Gradio 页面直接调用 Engine 中与 HTTP API 相同的任务服务，每 500ms 轮询一次，避免额外的本机 HTTP 往返。
如果自行导入界面启动服务，应使用 `app.main.create_app()` 挂载完整应用；单独调用 `demo.launch()` 不会注册以下 REST 接口。

## 工作流程

1. “三维重建 → 原始数据”列出 `raw/` 直接子目录中同时有 `meta.yaml` 和 `video.avi` / `gelsight.avi` 的扫描。
2. 选择扫描，设置项目名与配置。已有同名项目时自动建议带时间戳的新名称，可点击“生成可用名称”。
3. 点击“开始重建”，后台进程执行原始 GelSLAM 流程，显示实际进度、日志和耗时。
4. 完成后自动清除项目列表的搜索与筛选，切换到项目列表、选中新项目，展示 GLB 预览及原始 PLY 下载。
5. “停止重建”会中止子进程；“重试”使用可编辑的新项目名称，保留前次日志和部分结果；“取消 / 收起进度”关闭终态提示。

Sensor 和 Registration 按帧交替执行，界面如实显示二者同时推进。Sensor 占整体进度的 45%，Registration 占 35%，Meshing 占 20%；每 50 帧、最终覆盖图和各关键帧融合时更新。整体最多到 99%，待子进程成功退出且结果文件存在后才到 100%。
帧处理进度有充分样本时显示估算剩余/总时间；最终融合阶段不提供缺少依据的倒计时。
新结果的 `runtime_s.registration` 与 `runtime_s.meshing` 分别记录，不再包含彼此。旧项目没有 Meshing 独立耗时的，仍保留原有说明。

## 接口

### GET /api/raw_scans

返回 `{"scans": [...]}`。扫描含 `name`、`path`、`created_at`、`video_path`、`meta_path`、`n_frames`、`fps`、`duration_s`、`status`、`project_name`、`error`。

`status` 为 `not_rebuilt | rebuilding | completed`。关联关系优先读取项目元数据的原始目录，也兼容同名项目；自定义项目名仍能定位回扫描。损坏元数据或视频保留在列表中并标记错误，启动前再次验证视频、标定和采集参数。

### POST /api/reconstruction/start

```json
{"input_dir":"20261123_cap_02", "project_name":"cap_v2", "config":"default.yaml"}
```

`input_dir` 接受 raw 下的目录名或该目录的绝对路径。仅允许 raw 的直接子目录，拒绝目录穿越和符号链接。项目名必须为 1–120 个 ASCII 字母、数字、下划线。
`config` 仅接受 configs 下的文件名；缺失文件会回退到 default.yaml 并写入日志，结构无效的配置会直接报错。

成功返回 HTTP **202** 和完整任务快照。任务目录采用原子创建，已有项目不覆盖；只允许 1 个任务运行，多余提交直接返回 409，不排队。进程之间通过文件锁保持同一数据根目录的并发限制。
采集页正在记录时拒绝启动离线重建。

### GET /api/reconstruction/progress/{task_id}

```json
{
  "task_id": "32位十六进制ID",
  "status": "running",
  "project_name": "cap_v2",
  "progress": 0.4086,
  "current_stage": "registration",
  "stage_progress": {"sensor": 0.5222, "registration": 0.4961, "meshing": 0},
  "stage_elapsed_s": {"sensor": 2.1, "registration": 1.8, "meshing": 0},
  "current_frame": 400,
  "total_frames": 766,
  "elapsed_s": 5.5,
  "estimated_remaining_s": 7.96,
  "logs": ["16:08:50 INFO tactile.pipeline: 已处理 400 帧，关键帧 28 个"],
  "error": null,
  "result": null
}
```

状态：`pending → running → completed / failed`，停止时 `running / pending → cancelling → cancelled`。
快照还含 `input_dir`、`project_dir`、`config`、`created_at`、`log_path`。
日志响应限制最近 200 行，完整 DEBUG 日志、错误和堆栈持续写入项目 `logs/reconstruction.log`。完成后 `result` 含实际帧数、关键帧、顶点、面数和三个阶段耗时。

### GET /api/reconstruction/active

返回 `{"task": 快照或null}`，页面刷新时据此恢复当前运行任务。

### POST /api/reconstruction/cancel/{task_id}

请求停止并立即返回快照。实际进程退出前状态为 `cancelling`，退出后为 `cancelled`。重复停止安全；已完成/失败的任务保持原终态。默认发送终止信号，3 秒未退出则强制结束。

### GET /api/reconstruction/logs/{task_id}

下载完整文本日志；日志尚未生成时返回 404。

## 错误响应

| HTTP | 含义 |
|---|---|
| 400 | 项目名、输入目录、视频/元数据/标定、配置无效 |
| 404 | 任务不存在，或日志尚未生成 |
| 409 | 已有任务运行、项目名称冲突、采集正在记录 |
| 422 | 请求缺少必要字段或 JSON 类型不符 |
| 507 | 输出磁盘可用空间不足 200 MB |
| 500 | 其他文件读写异常 |

验证错误返回 `{"detail":{"code":"project_exists","message":"项目名已存在，请修改……"}}`。后台算法异常不改变轮询 HTTP 状态，而是将任务标记为 failed，附 error 和完整日志。

## 输出与限制

项目增加 `reconstruction_task.json` 原子状态文件、`logs/reconstruction.log` 和 `registration/summary.json`。现有原始数据、旧项目、PLY 下载和算法参数保持原样。失败或停止的项目不会因残留 PLY 被误判为已完成。
服务正常退出会停止任务；子进程检测父进程丢失时退出。服务重启后将遗留运行状态标记为失败，可凭原 task_id 查询已落盘历史。运行中刷新网页可恢复任务，服务重启不恢复算法执行。
当前实现适配本项目的 macOS / Linux 环境，使用系统文件锁；不支持暂停、断点续跑或多任务排队。

## 回归检查

```bash
PYTHONDONTWRITEBYTECODE=1 python -m pytest tests/ -q -p no:cacheprovider
```

新增 `tests/test_offline_reconstruction.py`，覆盖输入校验、真实子进程、单/跨管理器并发、停止与重试、失败、配置回退、磁盘空间、状态恢复、API、回调频率及前端自动加载。
