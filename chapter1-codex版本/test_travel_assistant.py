import unittest
import json
from pathlib import Path
from unittest.mock import patch

from travel_assistant import (
    AgentAction,
    AnthropicCompatibleLLM,
    ReActTravelAgent,
    ScriptedLLM,
    build_real_llm,
    build_tools,
    build_weather_tool,
    get_attraction,
    get_weather_with_open_meteo,
    get_weather,
    get_weather_with_amap,
    load_weather_settings,
    load_llm_settings,
    load_tool_settings,
    parse_agent_reply,
)


TEST_TMP = Path(__file__).with_name(".test-tmp")


def write_test_config(name, data):
    TEST_TMP.mkdir(exist_ok=True)
    config_path = TEST_TMP / name
    config_path.write_text(json.dumps(data), encoding="utf-8")
    return config_path


class ParseAgentReplyTest(unittest.TestCase):
    def test_parse_action_with_json_input(self):
        reply = """Thought: 先查询目的地天气。
Action: get_weather
Action Input: {"city": "杭州"}"""

        parsed = parse_agent_reply(reply)

        self.assertEqual(parsed, AgentAction("get_weather", {"city": "杭州"}))

    def test_parse_finish(self):
        reply = """Thought: 信息已经足够。
Finish: 杭州今天适合安排西湖和灵隐寺。"""

        parsed = parse_agent_reply(reply)

        self.assertEqual(parsed, "杭州今天适合安排西湖和灵隐寺。")


class TravelAgentLoopTest(unittest.TestCase):
    def test_agent_runs_tools_until_finish(self):
        llm = ScriptedLLM(
            [
                """Thought: 需要先查天气。
Action: get_weather
Action Input: {"city": "杭州"}""",
                """Thought: 有了天气后推荐景点。
Action: get_attraction
Action Input: {"city": "杭州", "weather": "杭州当前天气:多云，气温22摄氏度"}""",
                """Thought: 可以给出最终建议。
Finish: 杭州当前多云，推荐西湖、灵隐寺和中国茶叶博物馆。""",
            ]
        )
        agent = ReActTravelAgent(
            llm=llm,
            tools={
                "get_weather": get_weather,
                "get_attraction": get_attraction,
            },
        )

        answer = agent.run("周末去杭州玩，帮我规划景点。")

        self.assertIn("杭州当前多云", answer)
        self.assertEqual(agent.observations[0], "杭州当前天气:多云，气温22摄氏度")
        self.assertIn("西湖", agent.observations[1])
        self.assertTrue(any("Observation:" in item["content"] for item in llm.last_messages))


class ConfigTest(unittest.TestCase):
    def test_loads_anthropic_compatible_settings_from_json_file(self):
        config_path = write_test_config(
            "flat-config.local.json",
            {
                "provider": "anthropic",
                "base_url": "https://open.bigmodel.cn/api/anthropic",
                "api_key": "test-key",
                "model": "glm-5.1",
                "temperature": 0,
                "max_tokens": 1024,
            },
        )

        settings = load_llm_settings(config_path)

        self.assertEqual(settings.provider, "anthropic")
        self.assertEqual(settings.base_url, "https://open.bigmodel.cn/api/anthropic")
        self.assertEqual(settings.api_key, "test-key")
        self.assertEqual(settings.model, "glm-5.1")

    def test_builds_anthropic_client_from_config_file(self):
        config_path = write_test_config(
            "anthropic-config.local.json",
            {
                "provider": "anthropic",
                "base_url": "https://open.bigmodel.cn/api/anthropic",
                "api_key": "test-key",
                "model": "glm-5.1",
            },
        )

        llm = build_real_llm(config_path)

        self.assertIsInstance(llm, AnthropicCompatibleLLM)
        self.assertEqual(llm.base_url, "https://open.bigmodel.cn/api/anthropic")
        self.assertEqual(llm.api_key, "test-key")

    def test_loads_nested_local_config(self):
        config_path = write_test_config(
            "nested-config.local.json",
            {
                "llm": {
                    "provider": "anthropic",
                    "base_url": "https://open.bigmodel.cn/api/anthropic",
                    "api_key": "test-key",
                    "model": "claude-sonnet-4-20250514",
                },
                "tools": {
                    "tavily_api_key": "tvly-test",
                    "use_tavily": True,
                },
            },
        )

        llm_settings = load_llm_settings(config_path)
        tool_settings = load_tool_settings(config_path)

        self.assertEqual(llm_settings.model, "claude-sonnet-4-20250514")
        self.assertEqual(tool_settings.tavily_api_key, "tvly-test")
        self.assertTrue(tool_settings.use_tavily)

    def test_build_tools_keeps_weather_and_replaces_attraction_when_tavily_enabled(self):
        config_path = write_test_config(
            "tools-config.local.json",
            {
                "tools": {
                    "tavily_api_key": "tvly-test",
                    "use_tavily": True,
                },
            },
        )

        tools = build_tools(config_path)

        self.assertIs(tools["get_weather"], get_weather)
        self.assertNotEqual(tools["get_attraction"], get_attraction)

    def test_build_weather_tool_can_enable_open_meteo(self):
        config_path = write_test_config(
            "weather-open-meteo-config.local.json",
            {"weather": {"provider": "open-meteo", "timeout": 8}},
        )

        tools = build_tools(config_path)

        self.assertNotEqual(tools["get_weather"], get_weather)

    def test_build_weather_tool_can_enable_amap_without_path_error(self):
        config_path = write_test_config(
            "weather-amap-config.local.json",
            {"weather": {"provider": "amap", "timeout": 8}},
        )

        weather_tool = build_weather_tool(config_path)

        self.assertIn("高德天气未配置 key", weather_tool("杭州"))

    def test_load_weather_settings_defaults_to_offline(self):
        config_path = write_test_config("weather-offline-config.local.json", {})

        settings = load_weather_settings(config_path)

        self.assertEqual(settings.provider, "offline")
        self.assertEqual(settings.timeout, 6)

    @patch("travel_assistant._http_get_json")
    def test_get_weather_with_open_meteo(self, mock_http):
        mock_http.side_effect = [
            {"results": [{"latitude": 24.876, "longitude": 118.675}]},
            {"current_weather": {"temperature": 24.2, "weathercode": 0}},
        ]

        weather = get_weather_with_open_meteo("泉州", timeout=1)

        self.assertIn("泉州当前天气", weather)
        self.assertIn("晴", weather)
        self.assertIn("24", weather)

    def test_get_weather_with_amap_falls_back_without_key(self):
        weather = get_weather_with_amap("杭州", api_key=None)

        self.assertIn("杭州当前天气", weather)

    @patch("travel_assistant._http_get_json")
    def test_get_weather_with_amap_uses_local_adcode_file(self, mock_http):
        mock_http.return_value = {
            "status": "1",
            "infocode": "10000",
            "lives": [{"city": "杭州市", "weather": "晴", "temperature": "26"}],
        }

        weather = get_weather_with_amap("杭州", api_key="test-key", timeout=1)

        self.assertIn("杭州市当前天气:晴", weather)
        self.assertIn("26", weather)


if __name__ == "__main__":
    unittest.main()
