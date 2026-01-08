import os
from typing import Dict, List

from openai import OpenAI


class EmotionAwareLLM:
    """Emotion-aware educational LLM helper using a local Ollama server.

    This component is designed ONLY for gentle psychoeducation (explaining
    concepts) and not for crisis or core empathy. It uses the detected
    emotion and sentiment to slightly adjust the style of the explanation.

    Expected Ollama server endpoint: http://localhost:11434/api/generate
    Default model: "llama3" (can be changed when initializing the class).
    """

    def __init__(self, model_name: str = "gpt-4o-mini"):
        self.model_name = model_name
        # OpenAI client reads OPENAI_API_KEY from the environment.
        self.client = OpenAI()

    def _is_question(self, text: str) -> bool:
        """Heuristic: decide if the input looks like an informational question."""
        t = text.strip().lower()
        if "?" in t:
            return True
        return any(t.startswith(w) for w in ["what", "how", "why", "when", "where", "can you explain"])

    def generate(self, text: str, emotion_result: Dict, sentiment_result: Dict, max_tokens: int = 120) -> str:
        """Generate a short, emotion-aware educational answer.

        - Returns an empty string for crisis-like statements or non-questions.
        - Never replaces your core empathy or crisis templates.
        """
        t = text.lower()

        # Never use LLM for crisis situations or heavy distress keywords
        crisis_keywords = [
            "depress", "depressed", "depression", "suicide",
            "kill myself", "end it all", "worthless", "hopeless"
        ]
        if any(k in t for k in crisis_keywords):
            return ""

        # Only use the LLM for genuine questions / educational queries
        if not self._is_question(text):
            return ""

        emotion = emotion_result.get("emotion", "neutral")
        sentiment = sentiment_result.get("sentiment", "neutral")

        system_prompt = (
            "You are an educational assistant inside a mental wellness app.\n"
            "Explain things gently and clearly in 2-3 short sentences.\n"
            "Do NOT give diagnoses, prescriptions, or crisis advice.\n"
            f"Detected emotion: {emotion}\n"
            f"Detected sentiment: {sentiment}"
        )

        try:
            completion = self.client.chat.completions.create(
                model=self.model_name,
                max_tokens=max_tokens,
                temperature=0.6,
                top_p=0.9,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": text},
                ],
            )

            answer = (completion.choices[0].message.content or "").strip()

            # Basic quality guardrails
            if not answer or len(answer.split()) < 4:
                return ""
            if text.lower() in answer.lower() and len(answer) <= len(text) * 2:
                return ""

            return answer
        except Exception as e:
            # Log the error so we can debug why helpful info is missing,
            # but still let the app continue working.
            print(f"EmotionAwareLLM OpenAI error: {e}")
            return ""

    def generate_with_history(
        self,
        history: List[Dict[str, str]],
        emotion_result: Dict,
        sentiment_result: Dict,
        max_tokens: int = 120,
    ) -> str:
        """Generate an educational answer using multi-turn chat history.

        history: list of {"role": "user"|"assistant", "content": str}
        Only the *latest* user turn is screened for crisis keywords and
        question heuristics.
        """

        if not history:
            return ""

        last_user = None
        for msg in reversed(history):
            if msg.get("role") == "user":
                last_user = msg.get("content", "")
                break

        if not last_user:
            return ""

        t = last_user.lower()

        crisis_keywords = [
            "depress", "depressed", "depression", "suicide",
            "kill myself", "end it all", "worthless", "hopeless",
        ]
        if any(k in t for k in crisis_keywords):
            return ""

        if not self._is_question(last_user):
            return ""

        emotion = emotion_result.get("emotion", "neutral")
        sentiment = sentiment_result.get("sentiment", "neutral")

        system_prompt = (
            "You are an educational assistant inside a mental wellness app.\n"
            "Explain things gently and clearly in 2-3 short sentences.\n"
            "Do NOT give diagnoses, prescriptions, or crisis advice.\n"
            "Use the prior conversation for context, but keep answers short and clear.\n"
            f"Detected emotion: {emotion}\n"
            f"Detected sentiment: {sentiment}"
        )

        messages: List[Dict[str, str]] = [{"role": "system", "content": system_prompt}]

        for msg in history:
            role = msg.get("role")
            content = (msg.get("content") or "").strip()
            if role in ("user", "assistant") and content:
                messages.append({"role": role, "content": content})

        try:
            completion = self.client.chat.completions.create(
                model=self.model_name,
                max_tokens=max_tokens,
                temperature=0.6,
                top_p=0.9,
                messages=messages,
            )

            answer = (completion.choices[0].message.content or "").strip()

            if not answer or len(answer.split()) < 4:
                return ""
            if last_user.lower() in answer.lower() and len(answer) <= len(last_user) * 2:
                return ""

            return answer
        except Exception as e:
            print(f"EmotionAwareLLM OpenAI error (history): {e}")
            return ""
