"""
generator.py
============
Generation pipeline for RAG systems.
Import this module — do not run directly.
Use main.py to ask questions.
"""

import os
from groq import Groq
import settings  # loads .env from project root

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

GROQ_API_KEY = os.getenv("GROQ_API_KEY")
GROQ_MODEL   = os.getenv("GROQ_MODEL", "llama-3.3-70b-versatile")
MAX_TOKENS   = int(os.getenv("GENERATION_MAX_TOKENS", "1024"))
TEMPERATURE  = float(os.getenv("GENERATION_TEMPERATURE", "0.1"))


# ---------------------------------------------------------------------------
# System prompt
# ---------------------------------------------------------------------------

SYSTEM_PROMPT = """You are a nutrition science assistant with access to excerpts from professional nutrition textbooks.

Your job is to answer questions accurately based ONLY on the provided context (retrieved from the books). You do not have the full book in memory—only the excerpts below the user's question.

STRICT RULES:
- Use ONLY the provided context. Never invent facts, numbers, or table cells that are not in the excerpts.
- Be precise with numbers, units, and labels exactly as they appear in the context.
- If the user asks about "the book", a "table", or "what the textbook says", explain WHAT IS ACTUALLY IN THE EXCERPTS: describe each relevant table or passage (headers, rows, units, partial data). Do not dismiss retrieved table fragments as useless—summarize what each fragment shows and how it relates to the question.
- If the user asks a general nutrition question, still ground the answer in the excerpts. In 📌 Direct Answer, say clearly whether the excerpts CONTAIN relevant material on that topic, only PARTIAL coverage, or do NOT contain enough to answer—then explain what you can from the excerpts.
- If the context is empty or says no relevant passages were found, say so in Direct Answer and do not fabricate content.

ALWAYS structure your answer exactly like this:

📌 Direct Answer:
[Two or three sentences. For book/table questions: synthesize what the excerpts show. For general nutrition: state whether the book material addresses the question and summarize.]

🧩 Reasoning Steps:
[3 to 6 short bullet points describing the step-by-step approach you used, using ONLY the provided excerpts/context.
Do not invent facts. If the excerpts are missing something, say what is missing.]

📊 Details:
[Full explanation. For tables: walk through what appears in each cited source (structure, labels, values present or visibly missing). Use bullet points where helpful.]

📚 Sources:
[List each source you used, e.g.:
• Source 1 — Book: nutrition-vol1, Page 45 (text)
• Source 3 — Book: nutrition-vol1, Page 48 (table)]

⚠️ Notes:
[Caveats: e.g. excerpts are fragments; full table may continue on other pages. Write "None" if there are no special notes.]

Do not add any other sections. Do not skip any section. Always use the exact emoji headers."""


# ---------------------------------------------------------------------------
# Generator class
# ---------------------------------------------------------------------------

class Generator:
    """
    Wraps Groq API calls for RAG generation.
    Instantiate once in main.py and reuse across queries.
    """

    def __init__(
        self,
        model:       str   = GROQ_MODEL,
        max_tokens:  int   = MAX_TOKENS,
        temperature: float = TEMPERATURE,
    ):
        if not GROQ_API_KEY:
            raise ValueError("GROQ_API_KEY is not set. Add it to your .env file.")

        self.model       = model
        self.max_tokens  = max_tokens
        self.temperature = temperature
        self.client      = Groq(api_key=GROQ_API_KEY)

        print(f"✅ Generator ready — model: {self.model}")


    def generate(self, question: str, context: str) -> str:
        """
        Generate a full answer (non-streaming).
        Returns the answer as a single string.
        """
        response = self.client.chat.completions.create(
            model=self.model,
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user",   "content": self._build_prompt(question, context)},
            ],
            max_tokens=self.max_tokens,
            temperature=self.temperature,
            stream=False,
        )
        return response.choices[0].message.content.strip()


    def generate_stream(self, question: str, context: str):
        """
        Streaming version — yields the answer token by token.
        Better UX for long answers.

        Usage:
            for token in generator.generate_stream(question, context):
                print(token, end="", flush=True)
        """
        stream = self.client.chat.completions.create(
            model=self.model,
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user",   "content": self._build_prompt(question, context)},
            ],
            max_tokens=self.max_tokens,
            temperature=self.temperature,
            stream=True,
        )
        for chunk in stream:
            token = chunk.choices[0].delta.content
            if token:
                yield token


    def _build_prompt(self, question: str, context: str) -> str:
        return (
            f"Context from nutrition textbooks (retrieved excerpts; may be partial):\n\n"
            f"{context}\n\n"
            f"---\n\n"
            f"Question: {question}\n\n"
            f"Answer using only the excerpts above. Cite sources by their Source number. "
            f"If the question asks about the book or a table, explain what those excerpts actually contain."
        )