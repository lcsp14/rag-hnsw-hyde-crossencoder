"""HyDE — Hypothetical Document Embeddings.

Gao, Ma, Lin & Callan (2022) showed that asking an LLM to *hallucinate* a
plausible answer to the user's query and then embedding that hallucination
yields a far better retrieval anchor than embedding the raw query, especially
when the query and corpus live in different lexical registers.

That's exactly our setup: the user types something like
    "dor de cabeça latejante e luz incomodando"
but the corpus speaks in
    "cefaleia pulsátil unilateral com fotofobia"

The colloquial query embedding lands far from the technical passage. The
hypothetical document — written by an LLM playing the role of a medical
manual — lands much closer.

The hypothetical doc is intentionally synthetic. We do NOT show it to the
user, and we do NOT include it in the final context to the answer-generation
LLM. Its only job is to be a better search vector.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass

from openai import OpenAI

logger = logging.getLogger(__name__)


_SYSTEM_PROMPT = (
    "Você é um redator de manuais médicos técnicos brasileiros. "
    "Escreva um parágrafo curto (3 a 5 frases) que pareça extraído de um manual "
    "ou diretriz clínica, respondendo à dúvida do paciente em linguagem técnica "
    "padrão: use terminologia clínica formal (em português), códigos CID-10 quando "
    "pertinente, nomes farmacológicos genéricos com posologias típicas, e classes "
    "terapêuticas. NÃO faça perguntas, NÃO peça mais detalhes, NÃO use marcadores "
    "ou listas. Produza APENAS o parágrafo. Não diga que é hipotético. Não use "
    "expressões coloquiais."
)

_USER_TEMPLATE = (
    "Reformule o seguinte relato/queixa coloquial em um parágrafo de manual "
    "médico, como se ele estivesse descrevendo a condição e o manejo padrão "
    "associado:\n\nQueixa: {query}"
)


@dataclass(frozen=True)
class HyDEResult:
    """Output of the HyDE transformation."""

    original_query: str
    hypothetical_document: str


class HyDETransformer:
    """Generates a hypothetical technical document for a colloquial query.

    Uses the OpenAI Chat Completions API. The model name defaults to
    ``gpt-4o-mini`` since it's fast, cheap, and more than capable of this
    rewriting task.
    """

    def __init__(
        self,
        *,
        api_key: str,
        model: str = "gpt-4o-mini",
        temperature: float = 0.3,
        max_tokens: int = 220,
    ) -> None:
        if not api_key:
            raise ValueError(
                "HyDE requires an OpenAI API key. Set OPENAI_API_KEY in .env, "
                "or run the pipeline with HyDE disabled."
            )
        self._client = OpenAI(api_key=api_key)
        self.model = model
        self.temperature = temperature
        self.max_tokens = max_tokens

    def transform(self, query: str) -> HyDEResult:
        """Generate the hypothetical document for ``query``."""
        if not query or not query.strip():
            raise ValueError("query must be a non-empty string")

        logger.info("HyDE: generating hypothetical document via %s", self.model)
        response = self._client.chat.completions.create(
            model=self.model,
            temperature=self.temperature,
            max_tokens=self.max_tokens,
            messages=[
                {"role": "system", "content": _SYSTEM_PROMPT},
                {"role": "user", "content": _USER_TEMPLATE.format(query=query)},
            ],
        )
        hypothetical = (response.choices[0].message.content or "").strip()
        if not hypothetical:
            raise RuntimeError("LLM returned an empty hypothetical document")

        return HyDEResult(original_query=query, hypothetical_document=hypothetical)
