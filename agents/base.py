import asyncio
from groq import Groq


class BaseAgent:
    def __init__(self, model: str, system_prompt: str):
        self.model = model
        self.system_prompt = system_prompt

    async def analyze(self, idea: str, api_key: str) -> str:
        """
        Exécute l'analyse avec le fournisseur Groq (free-tier).

        On utilise le client Python Groq (compatibilité OpenAI-like)
        depuis un thread via asyncio.to_thread, pour l'intégrer dans
        notre flux async existant.
        """
        client = Groq(api_key=api_key)

        def _call():
            return client.chat.completions.create(
                model=self.model,
                messages=[
                    {"role": "system", "content": self.system_prompt},
                    {"role": "user", "content": idea},
                ],
            )

        completion = await asyncio.to_thread(_call)
        return completion.choices[0].message.content or ""
