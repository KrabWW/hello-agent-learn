# 第一章动手：智能旅行助手

备注：Codex 的实现。

这个示例对应 1.3 动手实践，用 Python 实现一个最小可运行的智能旅行助手。

## 文件

- `travel_assistant.py`：Agent 主实现
- `test_travel_assistant.py`：核心解析和 Agent Loop 测试
- `config.local.json`：本地真实配置，包含 API Key，不要提交
- `config.example.json`：配置模板，不包含真实密钥
- `requirements.txt`：真实 LLM 调用所需的可选依赖

## 实现内容

- 定义系统提示词：角色、工具、输出格式
- 实现两个工具函数：`get_weather`、`get_attraction`
- 提供 OpenAI/Anthropic 兼容客户端：`OpenAICompatibleLLM`、`AnthropicCompatibleLLM`
- 实现主循环：解析 `Thought/Action/Observation/Finish` 并驱动工具调用
- 提供离线 `ScriptedLLM`，不配置 API 也能观察 Agent Loop
- 支持从 `config.local.json` 读取 BigModel 和 Tavily 配置

## 离线运行

```powershell
python .\travel_assistant.py
python .\travel_assistant.py "周末去成都玩，帮我根据天气推荐景点。"
```

## 创建环境

```powershell
cd D:\code\learn\Hello-agent-train
uv venv .venv --python 3.14
.\.venv\Scripts\Activate.ps1
uv pip install -r .\chapter1-codex版本\requirements.txt
```

## 本地配置

真实配置放在 `config.local.json`。这个文件已被 `.gitignore` 忽略。

配置格式参考：

```json
{
  "llm": {
    "provider": "anthropic",
    "api_key": "替换为你的 BigModel API Key",
    "base_url": "https://open.bigmodel.cn/api/anthropic",
    "model": "claude-sonnet-4-20250514",
    "temperature": 0,
    "max_tokens": 1024
  },
  "tools": {
    "tavily_api_key": "替换为你的 Tavily API Key",
    "use_tavily": true
  },
  "weather": {
    "provider": "amap",
    "timeout": 6,
    "amap_api_key": "替换为你的高德 Web 服务 API Key",
    "amap_adcode_path": "assert/AMap_adcode_citycode.xlsx"
  }
}
```

## 天气源（可选）

`--real` 下，`get_weather` 按 `weather.provider` 选择数据源。
默认可配 `amap`（你已经有的高德接口），也可切回 `open-meteo` 或 `offline`。

高德配置示例：

```json
"weather": {
  "provider": "amap",
  "timeout": 6,
  "amap_api_key": "你的高德 Key",
  "amap_adcode_path": "assert/AMap_adcode_citycode.xlsx"
}
```

也可继续用 **Open-Meteo**（免 Key）：

```json
"weather": {
  "provider": "open-meteo",
  "timeout": 6
}
```

## 接入真实接口

```powershell
cd D:\code\learn\Hello-agent-train\chapter1-codex版本
python .\travel_assistant.py --real "周末去杭州玩，帮我根据天气推荐景点。"
```

## 运行测试

```powershell
python -m unittest discover -s . -p "test_*.py"
```
