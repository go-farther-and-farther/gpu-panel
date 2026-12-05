# gpu-panel

单文件 NVIDIA GPU、系统与推理监控面板。支持 vLLM 和 llama.cpp，可在 Windows 或 Linux 采集远端或本机的推理指标，无需前端构建。

![面板截图](screenshots/dashboard.png)

## 特性

- **单文件零构建**：一个 `gpu_panel.py`，后端只依赖 `psutil`，前端 HTML/CSS/JS 内嵌、Canvas 手绘图表
- **采样分层**：llama.cpp `/slots` 每 2s（token 速度要快）；nvidia-smi + psutil 每 10s（重，放慢）
- **实时刷新**：前台每 2 秒读取最新快照并追加到趋势图。打开页面、返回前台和前台运行每满一分钟时补拉一次历史。历史请求失败时，实时指标仍可更新。
- **采样状态**：面板在线但最新样本超过 20 秒或三个采样周期（取较大值）时，页面提示“采样已停更”并保留最后一帧。连接失败则提示“连接中断”。
- **GPU 面板**：多卡支持，利用率 / 显存 / 温度 / 功耗 / 风扇；无 NVIDIA 卡时自动隐藏 GPU 卡片，只显示系统指标
- **llama.cpp 推理区**：每个 slot 的 3s 窗口速度 / 任务平均速度 / prompt 速度 / 任务时长 / 剩余预估 / 上下文占用，MTP 投机解码标记，全局总速度
- **vLLM 推理区**：通过 `/metrics` 读取聚合解码及预填充吞吐、活跃和排队请求、共享 KV 池、平均首 token 延迟和投机解码接受率，通过 `/v1/models` 读取单请求上限。KV 池容量和满长并发只在引擎提供相应指标时显示。
- **长期工作统计**：`stats_log.jsonl` 每 60s 一拍、保留 1 年，聚合出 24 小时 / 7 天 / 30 天 / 1 年四档：
  - 输入 token（实际计算 + 缓存命中，命中率）
  - 生成 token（平均 t/s）
  - 投机解码接受率（MTP）
  - 推理忙碌时长 / GPU 活跃时长 / 平均 GPU 利用率 / 峰值温度
  - 柱状图分桶自适应（小时 / 天 / 周）+ 悬停提示 + 指标切换
- **llama-server 重启容错**：计数器变小视为重启，自动丢弃该段差分，统计不会被清零污染
- **其余**：30 分钟趋势图、sparkline、CSV 日志（可关）、断线保护、移动端适配、可选访问令牌

## 快速开始

```bash
python -m pip install -r requirements.txt
python gpu_panel.py            # 默认监听 127.0.0.1:8081，可传端口参数
```

浏览器打开 `http://127.0.0.1:8081/`。

- GPU 指标来自 `nvidia-smi`（需要 NVIDIA 驱动）
- 使用 llama.cpp 时，默认读取 `http://127.0.0.1:8080` 上的 `/slots` 和 `/metrics`。
- 使用 vLLM 时，将 `LLM_ENGINE` 设为 `vllm`，将 `LLM_URL` 设为引擎地址，省略末尾的 `/v1`。若要显示调度槽位，把 `LLM_MAX_NUM_SEQS` 设成引擎的 `--max-num-seqs`。

```bash
LLM_ENGINE=vllm LLM_URL=http://127.0.0.1:8000 LLM_MAX_NUM_SEQS=4 python gpu_panel.py
```

```powershell
$env:LLM_ENGINE = "vllm"
$env:LLM_URL = "http://127.0.0.1:8000"
$env:LLM_MAX_NUM_SEQS = "4"
python gpu_panel.py
```

## 环境变量

| 变量 | 默认值 | 说明 |
|---|---|---|
| `LLM_URL` | `http://127.0.0.1:8080` | 推理引擎地址 |
| `LLM_ENGINE` | `llamacpp` | 选择 `llamacpp` 或 `vllm` |
| `LLM_MAX_NUM_SEQS` | 空 | 可选的 vLLM 调度槽位数，需与引擎配置一致 |
| `PANEL_HOST` | `127.0.0.1` | HTTP 监听地址 |
| `SAMPLE_INTERVAL` | `2` | llama.cpp / 历史采样周期（秒） |
| `SYS_INTERVAL` | `10` | GPU / 系统采样周期（秒） |
| `MAX_HISTORY` | `900` | 内存历史条数（≈30 分钟 @2s） |
| `CSV_INTERVAL` | `10` | CSV 落盘间隔（秒），`<=0` 关闭 CSV 日志 |
| `PANEL_TOKEN` | 空 | 设置后 `/api/*` 需要 `?token=xxx` 或 `Authorization: Bearer xxx` |

## 测试

```bash
python -m unittest discover -s tests
```

离线测试覆盖历史统计和 llama.cpp 重启后计数器回退、vLLM 指标解析，以及采样停更后收到新样本的恢复行为。

## 范围与扩展

面板只读。它通过采样接口统计引擎流量和系统资源，支持 NVIDIA GPU、llama.cpp 与 vLLM。
vLLM 的实时出字是两个采样时点之间的引擎聚合吞吐。KV 池由活跃请求和缓存共用，满长并发估算可低于调度槽位数。

`GET /api/latest` 在存在样本时返回 `sample_age_s`（服务端计算的样本年龄，单位为秒）
和 `sample_stale`（是否超过停更阈值）。客户端可用这两个字段判断新鲜度，无需对齐时区或时钟。

## License

[MIT](LICENSE)
