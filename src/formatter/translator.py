import asyncio
import os
from openai import AsyncOpenAI

client = AsyncOpenAI(
    base_url="https://llm.ai.e-infra.cz/v1",
    api_key=os.environ.get("E_INFRA_API_TOKEN", "sk-8b561b3bec4443adb064c6147868f4ec"),
)

semaphore = asyncio.Semaphore(4)

async def translate_to_english(text: str) -> str:
    async with semaphore:
        response = await client.chat.completions.create(
            model="deepseek-v3.2-thinking",
            messages=[
                {"role": "system", "content": "You are a professional translator from czech and german to english. Translate the following text to English. Preserve technical terms, formatting, and line breaks. Output only the translated text."},
                {"role": "user", "content": text}
            ],
            temperature=0.1
        )
        return response.choices[0].message.content or text
