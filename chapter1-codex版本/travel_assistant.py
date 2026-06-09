"""第一章动手实践：Codex 实现的智能旅行助手。

默认使用 ScriptedLLM 离线演示 Agent Loop；传入 --real 后使用本地配置里的真实接口。
"""

from __future__ import annotations

import argparse
import json
import os
import re
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import quote
from urllib.parse import urlencode
from urllib.request import urlopen
from typing import Any, Callable, Dict, Iterable, List, Protocol, Union


Message = Dict[str, str]
Tool = Callable[..., str]


SYSTEM_PROMPT = """你是一个智能旅行助手。

你可以根据用户的旅行需求，自主思考、调用工具、观察结果，并给出最终建议。

可用工具：
- get_weather(city: str)：查询城市天气
- get_attraction(city: str, weather: str)：根据城市和天气推荐景点

你必须严格使用下面两种输出格式之一。

调用工具时：
Thought: 说明你下一步为什么要调用工具
Action: 工具名称
Action Input: JSON 参数对象

完成任务时：
Thought: 说明你已经得到足够信息
Finish: 给用户的最终中文答复
"""


@dataclass(frozen=True)
class AgentAction:
    name: str
    args: Dict[str, str]


@dataclass(frozen=True)
class LLMSettings:
    provider: str
    api_key: str | None
    base_url: str | None
    model: str
    temperature: float = 0
    max_tokens: int = 1024


@dataclass(frozen=True)
class ToolSettings:
    tavily_api_key: str | None = None
    use_tavily: bool = False


@dataclass(frozen=True)
class WeatherSettings:
    provider: str = "offline"
    timeout: float = 6
    amap_api_key: str | None = None
    amap_adcode_path: str | None = None


class LLM(Protocol):
    def chat(self, messages: List[Message]) -> str:
        """Return one assistant message."""


class ScriptedLLM:
    """A deterministic LLM replacement for local demos and tests."""

    def __init__(self, replies: Iterable[str]):
        self._replies = list(replies)
        self.last_messages: List[Message] = []

    def chat(self, messages: List[Message]) -> str:
        self.last_messages = [dict(message) for message in messages]
        if not self._replies:
            return "Thought: 没有更多脚本回复。\nFinish: 抱歉，示例脚本已结束。"
        return self._replies.pop(0)


class OpenAICompatibleLLM:
    """OpenAI-compatible chat client.

    Prefer config.local.json. Environment variables are kept only as fallback.
    """

    def __init__(
        self,
        model: str | None = None,
        base_url: str | None = None,
        api_key: str | None = None,
        temperature: float = 0,
    ):
        self.model = model or os.environ.get("OPENAI_MODEL", "gpt-4o-mini")
        self.base_url = base_url or os.environ.get("OPENAI_BASE_URL")
        self.api_key = api_key or os.environ.get("OPENAI_API_KEY")
        self.temperature = temperature

    def chat(self, messages: List[Message]) -> str:
        if not self.api_key:
            raise RuntimeError("缺少 OPENAI_API_KEY，无法调用真实 LLM。")

        try:
            from openai import OpenAI
        except ImportError as exc:
            raise RuntimeError("缺少 openai 包，请先运行：pip install openai") from exc

        client_kwargs = {"api_key": self.api_key}
        if self.base_url:
            client_kwargs["base_url"] = self.base_url

        client = OpenAI(**client_kwargs)
        response = client.chat.completions.create(
            model=self.model,
            messages=messages,
            temperature=self.temperature,
        )
        return response.choices[0].message.content or ""


class AnthropicCompatibleLLM:
    """Anthropic-compatible chat client, such as BigModel's Anthropic endpoint."""

    def __init__(
        self,
        model: str,
        base_url: str,
        api_key: str,
        temperature: float = 0,
        max_tokens: int = 1024,
    ):
        self.model = model
        self.base_url = base_url
        self.api_key = api_key
        self.temperature = temperature
        self.max_tokens = max_tokens

    def chat(self, messages: List[Message]) -> str:
        try:
            from anthropic import Anthropic
        except ImportError as exc:
            raise RuntimeError("缺少 anthropic 包，请先运行：uv pip install -r requirements.txt") from exc

        client = Anthropic(api_key=self.api_key, base_url=self.base_url)
        system_prompt, chat_messages = _to_anthropic_messages(messages)
        response = client.messages.create(
            model=self.model,
            max_tokens=self.max_tokens,
            system=system_prompt,
            messages=chat_messages,
            temperature=self.temperature,
        )
        return "".join(
            block.text
            for block in response.content
            if getattr(block, "type", None) == "text" and hasattr(block, "text")
        )


def load_llm_settings(config_path: str | Path | None = None) -> LLMSettings:
    """Load real LLM settings from config.local.json, then fall back to env vars."""

    config = _read_json_config(config_path or Path(__file__).with_name("config.local.json"))
    llm_config = _section(config, "llm")
    provider = str(llm_config.get("provider") or os.environ.get("LLM_PROVIDER") or "openai").lower()
    api_key = llm_config.get("api_key") or os.environ.get("LLM_API_KEY") or os.environ.get("OPENAI_API_KEY")
    base_url = llm_config.get("base_url") or os.environ.get("LLM_BASE_URL") or os.environ.get("OPENAI_BASE_URL")
    model = (
        llm_config.get("model")
        or os.environ.get("LLM_MODEL_ID")
        or os.environ.get("OPENAI_MODEL")
        or _default_model(provider)
    )
    temperature = float(llm_config.get("temperature", 0))
    max_tokens = int(llm_config.get("max_tokens", 1024))

    return LLMSettings(
        provider=provider,
        api_key=str(api_key) if api_key else None,
        base_url=str(base_url) if base_url else None,
        model=str(model),
        temperature=temperature,
        max_tokens=max_tokens,
    )


def load_tool_settings(config_path: str | Path | None = None) -> ToolSettings:
    config = _read_json_config(config_path or Path(__file__).with_name("config.local.json"))
    tool_config = _section(config, "tools")
    tavily_api_key = tool_config.get("tavily_api_key") or os.environ.get("TAVILY_API_KEY")
    use_tavily = bool(tool_config.get("use_tavily", bool(tavily_api_key)))

    return ToolSettings(
        tavily_api_key=str(tavily_api_key) if tavily_api_key else None,
        use_tavily=use_tavily,
    )


def load_weather_settings(config_path: str | Path | None = None) -> WeatherSettings:
    config = _read_json_config(config_path or Path(__file__).with_name("config.local.json"))
    weather_config = _section(config, "weather")
    provider = str(
        weather_config.get("provider") or os.environ.get("WEATHER_PROVIDER") or "offline"
    ).lower()
    timeout = float(weather_config.get("timeout", 6))
    amap_api_key = (
        weather_config.get("amap_api_key")
        or os.environ.get("AMAP_WEATHER_API_KEY")
        or os.environ.get("AMAP_KEY")
    )
    amap_adcode_path = weather_config.get("amap_adcode_path")

    return WeatherSettings(
        provider=provider,
        timeout=timeout,
        amap_api_key=str(amap_api_key) if amap_api_key else None,
        amap_adcode_path=str(amap_adcode_path) if amap_adcode_path else None,
    )


def build_real_llm(config_path: str | Path | None = None) -> LLM:
    settings = load_llm_settings(config_path)
    if not settings.api_key:
        raise RuntimeError("缺少 api_key，请在 config.local.json 中配置。")

    if settings.provider == "anthropic":
        if not settings.base_url:
            raise RuntimeError("provider=anthropic 时必须配置 base_url。")
        return AnthropicCompatibleLLM(
            model=settings.model,
            base_url=settings.base_url,
            api_key=settings.api_key,
            temperature=settings.temperature,
            max_tokens=settings.max_tokens,
        )

    if settings.provider == "openai":
        return OpenAICompatibleLLM(
            model=settings.model,
            base_url=settings.base_url,
            api_key=settings.api_key,
            temperature=settings.temperature,
        )

    raise RuntimeError(f"不支持的 provider: {settings.provider}")


def build_tools(config_path: str | Path | None = None) -> Dict[str, Tool]:
    weather_tool = build_weather_tool(config_path)
    settings = load_tool_settings(config_path)
    if settings.use_tavily and settings.tavily_api_key:
        return {
            "get_weather": weather_tool,
            "get_attraction": lambda city, weather: get_attraction_with_tavily(
                city,
                weather,
                settings.tavily_api_key or "",
            ),
        }

    return {
        "get_weather": weather_tool,
        "get_attraction": get_attraction,
    }


def build_weather_tool(config_path: str | Path | None = None) -> Tool:
    settings = load_weather_settings(config_path)
    if settings.provider == "open-meteo":
        return lambda city: get_weather_with_open_meteo(city, timeout=settings.timeout)
    if settings.provider == "amap":
        return lambda city: get_weather_with_amap(
            city,
            api_key=settings.amap_api_key,
            timeout=settings.timeout,
            adcode_path=settings.amap_adcode_path,
        )
    if settings.provider == "offline":
        return get_weather

    raise RuntimeError(f"不支持的天气 provider: {settings.provider}")


def get_weather(city: str) -> str:
    """Return demo weather data for a city."""

    weather_by_city = {
        "北京": "北京当前天气:晴，气温26摄氏度",
        "上海": "上海当前天气:小雨，气温24摄氏度",
        "杭州": "杭州当前天气:多云，气温22摄氏度",
        "成都": "成都当前天气:阴，气温23摄氏度",
        "广州": "广州当前天气:阵雨，气温28摄氏度",
    }
    return weather_by_city.get(city, f"{city}当前天气:晴，气温24摄氏度")


def get_weather_with_open_meteo(city: str, timeout: float = 6) -> str:
    """获取真实天气：优先使用 Open-Meteo，无 Key 免费额度（当前演示默认）。"""

    try:
        geocode = _http_get_json(
            "http://geocoding-api.open-meteo.com/v1/search?"
            f"name={quote(city)}&count=1&language=zh&format=json",
            timeout=timeout,
        )
        results = geocode.get("results") if isinstance(geocode, dict) else []
        if not results:
            return f"{city}城市查询成功但未能匹配到坐标，当前未能获取具体天气。"

        result = results[0]
        latitude = result.get("latitude")
        longitude = result.get("longitude")
        if not isinstance(latitude, (int, float)) or not isinstance(longitude, (int, float)):
            return f"{city}坐标信息异常，当前未能获取具体天气。"

        forecast = _http_get_json(
            "http://api.open-meteo.com/v1/forecast?"
            f"latitude={latitude}&longitude={longitude}&current_weather=true&temperature_unit=celsius&timezone=auto",
            timeout=timeout,
        )
        current_weather = forecast.get("current_weather", {}) if isinstance(forecast, dict) else {}
        if not current_weather:
            return f"{city}实时天气返回异常，当前未能获取具体温度。"

        weather_code = current_weather.get("weathercode", 0)
        temperature = current_weather.get("temperature")
        if temperature is None:
            return f"实时天气服务返回异常，当前未能获取具体天气。"

        description = _describe_weather_code(int(weather_code))
        return f"{city}当前天气:{description}，气温{float(temperature):.0f}摄氏度（实时）"
    except Exception:
        return f"实时天气服务不可用，当前未能获取具体天气。"


def get_weather_with_amap(
    city: str,
    api_key: str | None,
    timeout: float = 6,
    adcode_path: str | None = None,
) -> str:
    """获取真实天气：优先使用高德 Web 服务天气接口。"""

    if not api_key:
        return f"高德天气未配置 key，改用本地天气预估。{get_weather(city)}"

    adcode = _resolve_amap_adcode(city, adcode_path)
    if not adcode:
        return f"{city}未匹配到 AMap 城市编码，当前未能获取具体天气。"

    try:
        query = urlencode(
            {
                "city": adcode,
                "key": api_key,
                "extensions": "base",
                "output": "JSON",
            },
            quote_via=quote,
        )
        response = _http_get_json(
            f"https://restapi.amap.com/v3/weather/weatherInfo?{query}",
            timeout=timeout,
        )
    except Exception:
        return f"高德天气服务异常，当前未能获取具体天气。"

    if (
        response.get("status") != "1"
        or response.get("infocode") != "10000"
        or not response.get("lives")
    ):
        return (
            f"高德天气返回异常（{response.get('info', '未知错误')}）"
            f"（code={response.get('infocode', 'unknown')}），当前未能获取具体天气。"
        )

    live = response["lives"][0]
    weather = live.get("weather", "阴")
    temperature = live.get("temperature", "")
    location = live.get("city", city)
    if not temperature:
        return f"{location}实时天气返回异常，当前未能获取具体温度。"

    return f"{location}当前天气:{weather}，气温{temperature}摄氏度（实时）"


def get_attraction(city: str, weather: str) -> str:
    """Recommend attractions according to city and weather."""

    attractions_by_city = {
        "北京": ["故宫", "景山公园", "国家博物馆"],
        "上海": ["外滩", "上海博物馆", "武康路"],
        "杭州": ["西湖", "灵隐寺", "中国茶叶博物馆"],
        "成都": ["武侯祠", "宽窄巷子", "成都博物馆"],
        "广州": ["陈家祠", "广东省博物馆", "沙面岛"],
    }
    attractions = attractions_by_city.get(city, ["城市博物馆", "历史街区", "当地公园"])

    if any(word in weather for word in ["雨", "阵雨", "小雨"]):
        reason = "天气可能有雨，建议优先安排室内或交通方便的景点"
    elif any(word in weather for word in ["晴", "多云"]):
        reason = "天气适合户外游览，可以安排城市经典路线"
    else:
        reason = "天气较平稳，适合安排轻松的城市游"

    return f"结合{weather}，{reason}。推荐景点：{'、'.join(attractions)}。"


def get_attraction_with_tavily(city: str, weather: str, api_key: str) -> str:
    """Search attraction recommendations with Tavily, then fall back to local data."""

    try:
        from tavily import TavilyClient
    except ImportError as exc:
        raise RuntimeError("缺少 tavily-python 包，请先运行：uv pip install -r requirements.txt") from exc

    query = f"{city} 在 {weather} 天气下适合游玩的景点推荐，并说明理由"

    try:
        client = TavilyClient(api_key=api_key)
        response = client.search(
            query=query,
            search_depth="basic",
            include_answer=True,
            max_results=5,
        )
    except Exception as exc:
        return f"Tavily 搜索失败，改用本地推荐。{get_attraction(city, weather)} 错误: {exc}"

    answer = response.get("answer")
    if answer:
        return str(answer)

    formatted_results = []
    for result in response.get("results", []):
        title = result.get("title", "未命名结果")
        content = result.get("content", "")
        formatted_results.append(f"- {title}: {content}")

    if formatted_results:
        return "根据 Tavily 搜索，为你找到以下信息:\n" + "\n".join(formatted_results)

    return get_attraction(city, weather)


AVAILABLE_TOOLS: Dict[str, Tool] = {
    "get_weather": get_weather,
    "get_attraction": get_attraction,
}


def parse_agent_reply(reply: str) -> Union[AgentAction, str]:
    """Parse a ReAct-style assistant reply.

    Returns:
        str: final answer after Finish
        AgentAction: tool call after Action and Action Input
    """

    finish = _extract_label(reply, "Finish")
    if finish is not None:
        return finish

    action = _extract_label(reply, "Action")
    action_input = _extract_label(reply, "Action Input")
    if action is None:
        raise ValueError("LLM 输出缺少 Action 或 Finish。")

    return AgentAction(action.strip(), _parse_action_input(action_input or "{}"))


class ReActTravelAgent:
    """Minimal Thought/Action/Observation travel agent."""

    def __init__(
        self,
        llm: LLM,
        tools: Dict[str, Tool] | None = None,
        system_prompt: str = SYSTEM_PROMPT,
        max_steps: int = 6,
    ):
        self.llm = llm
        self.tools = tools or AVAILABLE_TOOLS
        self.system_prompt = system_prompt
        self.max_steps = max_steps
        self.observations: List[str] = []

    def run(self, user_request: str) -> str:
        messages = [
            {"role": "system", "content": self.system_prompt},
            {"role": "user", "content": user_request},
        ]
        self.observations = []

        for _ in range(self.max_steps):
            assistant_reply = self.llm.chat(messages)
            messages.append({"role": "assistant", "content": assistant_reply})

            parsed = parse_agent_reply(assistant_reply)
            if isinstance(parsed, str):
                return parsed

            observation = self._run_tool(parsed)
            self.observations.append(observation)
            messages.append({"role": "user", "content": f"Observation: {observation}"})

        raise RuntimeError(f"超过最大循环次数 {self.max_steps}，Agent 未完成任务。")

    def _run_tool(self, action: AgentAction) -> str:
        tool = self.tools.get(action.name)
        if tool is None:
            return f"错误: 未知工具 {action.name}。"

        try:
            return tool(**action.args)
        except TypeError as exc:
            return f"错误: 工具 {action.name} 参数不匹配 - {exc}"


def build_demo_llm(question: str) -> ScriptedLLM:
    city = infer_city(question)
    weather = get_weather(city)
    attraction = get_attraction(city, weather)

    return ScriptedLLM(
        [
            f"""Thought: 我需要先了解{city}的天气，才能判断适合的游览方式。
Action: get_weather
Action Input: {{"city": "{city}"}}""",
            f"""Thought: 已经知道天气，接下来根据天气推荐景点。
Action: get_attraction
Action Input: {{"city": "{city}", "weather": "{weather}"}}""",
            f"""Thought: 天气和景点信息都已获得，可以给出最终建议。
Finish: {attraction}""",
        ]
    )


def infer_city(question: str) -> str:
    for city in ["北京", "上海", "杭州", "成都", "广州"]:
        if city in question:
            return city
    return "杭州"


def _extract_label(text: str, label: str) -> str | None:
    labels = "Thought|Action Input|Action|Observation|Finish"
    pattern = rf"(?ims)^\s*{re.escape(label)}\s*[:：]\s*(.*?)(?=^\s*(?:{labels})\s*[:：]|\Z)"
    match = re.search(pattern, text)
    if not match:
        return None
    return match.group(1).strip()


def _parse_action_input(raw_input: str) -> Dict[str, str]:
    raw_input = raw_input.strip()
    if not raw_input:
        return {}

    try:
        value = json.loads(raw_input)
    except json.JSONDecodeError:
        return {"city": raw_input.strip("\"'")}

    if isinstance(value, dict):
        return {str(key): str(val) for key, val in value.items()}
    if isinstance(value, str):
        return {"city": value}
    raise ValueError("Action Input 必须是 JSON 对象或字符串。")


def _http_get_json(url: str, timeout: float = 6) -> Dict[str, Any]:
    with urlopen(url, timeout=timeout) as response:
        text = response.read().decode("utf-8")
    return json.loads(text)


def _normalize_city(city: str) -> str:
    normalized = re.sub(r"\s+", "", city)
    if not normalized:
        return normalized
    if normalized.endswith("市"):
        return normalized[:-1]
    return normalized


_AMAP_ADCODE_CACHE: Dict[str, str] = {}
_AMAP_ADCODE_CACHE_PATH: str | None = None


def _resolve_amap_adcode(city: str, adcode_path: str | None = None) -> str:
    mapping = _load_amap_adcode_map(adcode_path)
    normalized_city = _normalize_city(city)

    if normalized_city in mapping:
        return mapping[normalized_city]
    if f"{normalized_city}市" in mapping:
        return mapping[f"{normalized_city}市"]
    return ""


def _load_amap_adcode_map(adcode_path: str | None = None) -> Dict[str, str]:
    """Load AMap city name -> adcode map from local xlsx."""

    global _AMAP_ADCODE_CACHE_PATH
    default_path = Path(__file__).resolve().parents[1] / "assert" / "AMap_adcode_citycode.xlsx"
    if adcode_path:
        candidate = Path(adcode_path)
        if not candidate.is_absolute():
            candidate = default_path.parent.parent / candidate
        path = candidate
    else:
        path = default_path
    path = path.resolve()

    cache_key = f"map:{path}"
    if _AMAP_ADCODE_CACHE_PATH == cache_key and _AMAP_ADCODE_CACHE:
        return dict(_AMAP_ADCODE_CACHE)

    if not path.exists():
        raise RuntimeError(f"未找到城市编码文件: {path}")

    try:
        import xml.etree.ElementTree as ET
        import zipfile
    except Exception as exc:  # pragma: no cover
        raise RuntimeError("解析城市编码文件失败，请检查本地依赖和文件完整性。") from exc

    with zipfile.ZipFile(path) as zf:
        shared_strings_root = ET.fromstring(zf.read("xl/sharedStrings.xml"))
        sheet_root = ET.fromstring(zf.read("xl/worksheets/sheet1.xml"))

    shared_ns = "{http://schemas.openxmlformats.org/spreadsheetml/2006/main}"
    shared_list = [node.text or "" for node in shared_strings_root.findall(f"{shared_ns}si/{shared_ns}t")]
    sheet_ns = "{http://schemas.openxmlformats.org/spreadsheetml/2006/main}"

    rows = sheet_root.findall(f".//{sheet_ns}row")
    city_map: Dict[str, str] = {}
    for row in rows:
        values: List[str] = []
        for cell in row.findall(f"{sheet_ns}c"):
            value_node = cell.find(f"{sheet_ns}v")
            if value_node is None:
                continue
            value = value_node.text or ""
            if cell.attrib.get("t") == "s":
                value = shared_list[int(value)]
            values.append(value)
        if len(values) < 2:
            continue
        if values[0] == "中文名":
            continue
        city_name = _normalize_city(values[0])
        adcode = re.sub(r"[^0-9]", "", values[1]) if len(values) > 1 else ""
        if city_name and adcode:
            city_map[city_name] = adcode

    if not city_map:
        raise RuntimeError(f"城市编码文件解析为空：{path}")

    _AMAP_ADCODE_CACHE.clear()
    _AMAP_ADCODE_CACHE.update(city_map)
    _AMAP_ADCODE_CACHE_PATH = cache_key
    return dict(city_map)


def _describe_weather_code(code: int) -> str:
    if code == 0:
        return "晴"
    if code in {1, 2, 3}:
        return "多云"
    if code in {45, 48}:
        return "阴霾"
    if 51 <= code <= 67:
        return "小雨"
    if 71 <= code <= 77:
        return "下雪"
    if 80 <= code <= 82:
        return "阵雨"
    if code in {95, 96, 99}:
        return "雷雨"
    return "天气"


def _read_json_config(config_path: str | Path) -> Dict[str, Any]:
    path = Path(config_path)
    if not path.exists():
        return {}

    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise RuntimeError(f"配置文件 JSON 格式错误: {path}") from exc

    if not isinstance(data, dict):
        raise RuntimeError(f"配置文件必须是 JSON 对象: {path}")
    return data


def _section(config: Dict[str, Any], name: str) -> Dict[str, Any]:
    section = config.get(name)
    if isinstance(section, dict):
        return section
    return config


def _default_model(provider: str) -> str:
    if provider == "anthropic":
        return "glm-5.1"
    return "gpt-4o-mini"


def _to_anthropic_messages(messages: List[Message]) -> tuple[str, List[Message]]:
    system_parts = [message["content"] for message in messages if message["role"] == "system"]
    chat_messages = [
        {"role": message["role"], "content": message["content"]}
        for message in messages
        if message["role"] in {"user", "assistant"}
    ]
    return "\n\n".join(system_parts), chat_messages


def main() -> None:
    parser = argparse.ArgumentParser(description="第一章动手实践：智能旅行助手")
    parser.add_argument(
        "question",
        nargs="?",
        default="周末去杭州玩，帮我根据天气推荐景点。",
        help="用户旅行问题",
    )
    parser.add_argument(
        "--real",
        action="store_true",
        help="使用 config.local.json 中的真实 LLM；默认使用离线 ScriptedLLM 演示",
    )
    parser.add_argument(
        "--config",
        default=str(Path(__file__).with_name("config.local.json")),
        help="本地配置文件路径",
    )
    args = parser.parse_args()

    llm: LLM = build_real_llm(args.config) if args.real else build_demo_llm(args.question)
    tools = build_tools(args.config) if args.real else AVAILABLE_TOOLS
    agent = ReActTravelAgent(llm=llm, tools=tools)
    answer = agent.run(args.question)
    print(answer)


if __name__ == "__main__":
    main()
