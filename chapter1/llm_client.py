"""
智能旅行助手 - LLM 客户端模块
支持 Anthropic 兼容接口 (如智谱 BigModel)
"""

from anthropic import Anthropic


class AnthropicClient:
    """用于调用 Anthropic 兼容接口的 LLM 客户端。"""

    def __init__(self, model: str, api_key: str, base_url: str):
        self.model = model
        self.client = Anthropic(api_key=api_key, base_url=base_url)

    def generate(self, prompt: str, system_prompt: str) -> str:
        """调用 LLM API 来生成回应。"""
        print("正在调用大语言模型...")
        try:
            response = self.client.messages.create(
                model=self.model,
                max_tokens=1024,
                system=system_prompt,
                messages=[
                    {"role": "user", "content": prompt},
                ],
            )
            answer = response.content[0].text
            print("大语言模型响应成功。")
            return answer
        except Exception as e:
            print(f"调用 LLM API 时发生错误: {e}")
            return "错误:调用语言模型服务时出错。"
