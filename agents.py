"""
agents.py
=========
Three-agent system for the Nutrition RAG.

Agent 1 — Router:        classifies every message into an intent
Agent 2 — General chat:  handles greetings, off-topic, small talk
Agent 3 — RAG supervisor: retrieves from Chroma + generates grounded answer

Import this module — do not run directly.
Use main.py or app.py to interact.
"""

import os
import re
from typing import Any, Dict, List, Literal, Optional
from groq import Groq

from retriever import Retriever
from generator import Generator
from langsmith import traceable

import settings  # loads .env from project root

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

GROQ_API_KEY    = os.getenv("GROQ_API_KEY")
AGENTS_MODEL    = os.getenv("GROQ_MODEL",  "llama-3.3-70b-versatile")

# Intent type returned by the router
Intent = Literal["nutrition", "general", "out_of_scope"]


# ---------------------------------------------------------------------------
# Agent 1 — Router
# ---------------------------------------------------------------------------

class RouterAgent:
    """
    Classifies every incoming message into one of three intents:
        - nutrition    → question about food, diet, nutrients, health, the books
        - general      → greeting, small talk, how are you, thank you
        - out_of_scope → weather, coding, news, politics, anything unrelated

    Returns the intent as a plain string. Very fast — single short API call.
    """

    SYSTEM_PROMPT = """You are a message classifier for a nutrition science assistant.

Classify the user message into exactly ONE of these categories:

nutrition    — questions about food, diet, nutrients, vitamins, minerals, calories,
                body weight, clinical nutrition, breastfeeding, metabolism,
                eating disorders, dietary guidelines, or anything health/food related.
                ALSO use nutrition when the user asks to EXPLAIN something FROM THE BOOK(S),
                TEXTBOOK, a TABLE/FIGURE in the book, or "what does the book say" — those must use RAG.

general      — greetings (hi, hello, good morning), small talk (how are you, what's up),
                thank you, goodbye, compliments, or casual conversation not about nutrition.

out_of_scope — anything unrelated to nutrition: weather, news, sports, coding,
                politics, math, history, entertainment, or any other topic.
                NEVER use out_of_scope when the user asks about a PAGE, TABLE, FIGURE,
                CHAPTER, or "the book" / textbook in this nutrition app — those are nutrition (RAG).

Reply with ONLY the single word: nutrition, general, or out_of_scope.
No punctuation. No explanation. Just one word."""

    def __init__(self):
        if not GROQ_API_KEY:
            raise ValueError("GROQ_API_KEY is not set.")
        self.client = Groq(api_key=GROQ_API_KEY)
        self.model  = AGENTS_MODEL
        print(f"   🔀 Router agent ready — model: {self.model}")

    @traceable
    def classify(self, message: str) -> Intent:
        """
        Classify the message and return its intent.
        Falls back to 'general' if the model returns an unexpected value.
        """
        # Deterministic RAG first — never trust the LLM for book/page/table questions,
        # and skip an unnecessary API call.
        if RouterAgent._should_route_to_rag(message):
            return "nutrition"

        response = self.client.chat.completions.create(
            model=self.model,
            messages=[
                {"role": "system", "content": self.SYSTEM_PROMPT},
                {"role": "user",   "content": message},
            ],
            max_tokens=10,
            temperature=0,
        )
        raw = response.choices[0].message.content.strip().lower()

        if "nutrition" in raw:
            return "nutrition"
        if "out_of_scope" in raw or "out of scope" in raw:
            return "out_of_scope"
        return "general"

    @staticmethod
    def _should_route_to_rag(message: str) -> bool:
        """Deterministic signals for questions that must use the textbook RAG pipeline."""
        m = (message or "").strip().lower()

        book_markers = (
            "from the book",
            "in the book",
            "the book",
            "textbook",
            "from this book",
            "in the textbook",
            "this book",
            "the textbook",
        )
        has_book = any(b in m for b in book_markers)

        content_markers = (
            "table",
            "tables",
            "figure",
            "figures",
            "chart",
            "graph",
            "page",
            "chapter",
            "section",
            "appendix",
        )
        has_content = any(c in m for c in content_markers)
        has_page_num = bool(re.search(r"\bpage\s*\d+", m))

        # "explain the table in page 41 from the book"
        if has_book and has_content:
            return True
        # Page-specific without saying "book" (still search the corpus)
        if has_page_num and has_content:
            return True
        # Table/figure + explain/summarize/describe (likely textbook request)
        if has_content and any(
            w in m for w in ("explain", "describe", "summarize", "summarise", "what does", "show")
        ):
            if has_book or has_page_num:
                return True

        nutrition_markers = (
            "nutrition",
            "nutrient",
            "diet",
            "food",
            "protein",
            "vitamin",
            "mineral",
            "calorie",
            "kcal",
            "meal",
            "eating",
            "breastfeed",
            "clinical",
        )
        if has_book and any(n in m for n in nutrition_markers):
            return True

        return False


# ---------------------------------------------------------------------------
# Memory-based query rewriter
# ---------------------------------------------------------------------------
class QueryRewriter:
    """
    Uses conversation history to rewrite the user's latest message into a
    standalone query for retrieval.

    This enables "agent memory" without changing the grounded-answer rules:
    the final answer is still generated ONLY from retrieved excerpts.
    """

    SYSTEM_PROMPT = """You rewrite the user's latest message into a standalone nutrition question for textbook retrieval.

Rules:
- Use the conversation history to resolve pronouns and references (e.g., "it", "that", "those", "the table above").
- Keep the rewritten question faithful to the user's meaning (do not add new facts).
- Output ONLY the rewritten question text. No quotes, no bullets, no extra commentary."""

    def __init__(self):
        if not GROQ_API_KEY:
            raise ValueError("GROQ_API_KEY is not set.")
        self.client = Groq(api_key=GROQ_API_KEY)
        self.model = AGENTS_MODEL

    @traceable
    def rewrite(
        self,
        latest_message: str,
        history: List[Dict[str, Any]],
        max_history_messages: int = 12,
    ) -> str:
        if not latest_message or not history:
            return latest_message

        trimmed = [m for m in history if m.get("role") in ("user", "assistant")][-max_history_messages:]
        lines: List[str] = []
        for m in trimmed:
            role = m.get("role")
            content = str(m.get("content", "")).strip()
            if not content:
                continue
            if role == "user":
                lines.append(f"User: {content}")
            elif role == "assistant":
                lines.append(f"Assistant: {content}")

        conversation = "\n".join(lines).strip()
        prompt = (
            f"Conversation history:\n{conversation}\n\n"
            f"Latest user message:\n{latest_message}\n\n"
            f"Rewritten standalone question:"
        )

        response = self.client.chat.completions.create(
            model=self.model,
            messages=[
                {"role": "system", "content": self.SYSTEM_PROMPT},
                {"role": "user", "content": prompt},
            ],
            max_tokens=64,
            temperature=0.0,
        )

        rewritten = (response.choices[0].message.content or "").strip()
        return rewritten or latest_message


# ---------------------------------------------------------------------------
# Agent 2 — General chat
# ---------------------------------------------------------------------------

class GeneralChatAgent:
    """
    Handles non-nutrition messages: greetings, small talk, out-of-scope queries.
    Friendly, brief, and always redirects the user back to nutrition topics.
    """

    SYSTEM_PROMPT = """You are a friendly assistant for a nutrition science application.

Your role is to handle non-nutrition messages graciously.

Rules:
- For greetings and small talk: respond warmly and briefly (1-2 sentences max).
    Always mention that you specialize in nutrition science and invite the user to ask
    a nutrition-related question.
- For out-of-scope questions (weather, coding, sports, etc.): politely explain that
    you can only help with nutrition and food science topics.
- Never answer non-nutrition questions in detail. Keep it short and friendly.
- Do not use the structured 📌/📊/📚/⚠️ format — just plain friendly text."""

    def __init__(self):
        if not GROQ_API_KEY:
            raise ValueError("GROQ_API_KEY is not set.")
        self.client = Groq(api_key=GROQ_API_KEY)
        self.model  = AGENTS_MODEL
        print(f"   💬 General chat agent ready — model: {self.model}")

    def respond(self, message: str):
        """
        Yield a streaming response for the given general/off-topic message.
        """
        stream = self.client.chat.completions.create(
            model=self.model,
            messages=[
                {"role": "system", "content": self.SYSTEM_PROMPT},
                {"role": "user",   "content": message},
            ],
            max_tokens=200,
            temperature=0.7,
            stream=True,
        )
        for chunk in stream:
            token = chunk.choices[0].delta.content
            if token:
                yield token

    @traceable
    def respond_full(self, message: str) -> str:
        """Non-streaming version — returns the full response as a string."""
        return "".join(self.respond(message))


# ---------------------------------------------------------------------------
# Agent 3 — RAG supervisor
# ---------------------------------------------------------------------------

class RAGSupervisorAgent:
    """
    Orchestrates the full RAG pipeline for nutrition questions.
    Uses the Retriever to find relevant chunks, then the Generator to answer.
    This agent is the most powerful — it has access to the books.
    """

    def __init__(self, retriever: Retriever, generator: Generator):
        self.retriever = retriever
        self.generator = generator
        print(f"   📚 RAG supervisor agent ready")

    def respond(self, question: str, top_k: int = 5):
        """
        Run the full RAG pipeline and yield the answer token by token.
        Also returns source metadata for display.

        Yields: tokens (str)
        Sets:   self.last_sources — list of source dicts after retrieval
        """
        # Retrieve relevant chunks
        results = self.retriever.search(question, top_k=top_k)
        context = self.retriever.format_context(results)

        # Store sources so caller can display them
        self.last_sources = [
            {
                "page":  r["metadata"].get("page") or r["metadata"].get("page_start") or "?",
                "type":  r["metadata"].get("content_type", "text"),
                "score": r["score"],
                "doc":   r["metadata"].get("doc_id", ""),
                "chapter": r["metadata"].get("chapter", ""),
            }
            for r in results
        ]

        # Generate streaming answer
        yield from self.generator.generate_stream(question, context)

    @traceable
    def respond_full(self, question: str, top_k: int = 5) -> str:
        """Non-streaming version — returns the full answer as a string."""
        return "".join(self.respond(question, top_k))


# ---------------------------------------------------------------------------
# Orchestrator — ties all three agents together
# ---------------------------------------------------------------------------

class NutritionAssistant:
    """
    The main entry point. Combines all three agents.

    Usage:
        assistant = NutritionAssistant()
        for token in assistant.chat("Hello!"):
            print(token, end="", flush=True)

        for token in assistant.chat("What are the protein requirements for adults?"):
            print(token, end="", flush=True)

        # After each call, check:
        print(assistant.last_intent)   # 'nutrition' | 'general' | 'out_of_scope'
        print(assistant.last_sources)  # list of sources (only for nutrition)
    """

    def __init__(self, top_k: int = 5):
        self.top_k        = top_k
        self.last_intent  = None
        self.last_sources = []

        print("\n🤖 Initializing NutritionAssistant...")

        # Load retriever + generator (shared with RAG supervisor)
        retriever = Retriever()
        generator = Generator()

        # Initialize all three agents
        self.router      = RouterAgent()
        self.rewriter    = QueryRewriter()
        self.chat_agent  = GeneralChatAgent()
        self.rag_agent   = RAGSupervisorAgent(retriever, generator)

        print("✅ NutritionAssistant ready\n")

    def chat(self, message: str, history: Optional[List[Dict[str, Any]]] = None):
        """
        Route the message to the correct agent and yield the response tokens.

        Sets self.last_intent and self.last_sources after each call.
        """
        # Step 0 (memory): rewrite follow-ups into a standalone question
        # based on the previous nutrition turns.
        effective_message = message
        if history:
            last_assistant_intent = None
            for m in reversed(history):
                if m.get("role") == "assistant":
                    last_assistant_intent = m.get("intent")
                    break

            if last_assistant_intent == "nutrition":
                effective_message = self.rewriter.rewrite(message, history)

        # Step 1: classify intent
        self.last_intent  = self.router.classify(effective_message)
        self.last_sources = []

        # Step 2: route to correct agent
        if self.last_intent == "nutrition":
            yield from self.rag_agent.respond(effective_message, self.top_k)
            self.last_sources = self.rag_agent.last_sources

        else:
            # general + out_of_scope both go to the chat agent
            yield from self.chat_agent.respond(message)

    @traceable
    def chat_full(self, message: str, history: Optional[List[Dict[str, Any]]] = None) -> str:
        """Non-streaming version — returns full answer as a string."""
        return "".join(self.chat(message, history=history))