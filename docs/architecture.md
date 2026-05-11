# Arquitetura

Pipeline em 4 estágios, cada um isolado em seu módulo. Cada estágio só conhece
a interface do anterior — fácil de testar, fácil de trocar (ex: substituir
FAISS por ChromaDB, ou OpenAI por um LLM local).

```
                    ┌────────────────────────────────────┐
                    │  Corpus (data/medical_manuals.json) │
                    └────────────────┬───────────────────┘
                                     │ load_corpus
                                     ▼
                            ┌─────────────────┐
                            │  Document[]     │
                            └────────┬────────┘
                                     │ Embedder.encode (passage)
                                     ▼
                       ┌─────────────────────────┐
                       │  HNSWVectorStore        │   ← FAISS IndexHNSWFlat
                       │  M, efConstruction, ef  │     METRIC_INNER_PRODUCT
                       │  L2-normalized vectors  │     (cos via dot product)
                       └────────┬────────────────┘
                                │
                                │
  Query coloquial               │
        │                       │
        ▼                       │
 ┌──────────────┐                │
 │ HyDETransfo. │  ──── LLM ──── ▶ "Documento Hipotético"
 │ (OpenAI)     │                │     (jargão técnico)
 └──────┬───────┘                │
        │ Embedder.encode (query)│
        ▼                       │
   query_vector                 │
        │                       │
        └────────────┬──────────┘
                     │ search(k=10)
                     ▼
            ┌──────────────────┐
            │ Top-10 candidatos│   ← funil largo
            └────────┬─────────┘
                     │ + query original
                     ▼
           ┌──────────────────────────┐
           │ CrossEncoderReranker     │   ← cross-encoder/ms-marco-MiniLM-L-6-v2
           │ score([CLS] q [SEP] d)   │     atenção profunda query×documento
           └────────┬─────────────────┘
                    ▼
              ┌──────────┐
              │  Top-3   │   ← contexto para o LLM gerador
              └──────────┘
```

## Por que essa separação importa

- **Embedder vs HNSWVectorStore** — o store não sabe nada sobre modelos; recebe
  vetores prontos. Trocar o embedding model não toca o store.
- **HyDETransformer isolado** — pode ser totalmente desligado (`--no-hyde`),
  o que permite o experimento óbvio: medir o ganho do HyDE.
- **BiEncoderRetriever** — uma fina camada que une Embedder + Store. Existe
  por uma razão: o `pipeline.py` não precisa decidir entre embeddar a query
  crua ou o documento hipotético — ele só passa o `search_text`.
- **CrossEncoderReranker** — opera sobre os candidatos já curados, não sobre
  o corpus inteiro. Isso é o que torna o cross-encoder viável em produção:
  10 pares de query×doc rodam em ms; 22 mil seriam impraticáveis a cada
  query.
- **RAGPipeline** — orquestrador puro. Não toca FAISS, não toca OpenAI,
  só compõe as peças. Fácil de mockar em testes.

## Configuração

Todos os hiperparâmetros (`M`, `ef_construction`, `ef_search`, `top_k`,
nomes de modelo) ficam em `rag/config.py` e podem ser sobrescritos via
variáveis de ambiente. Nenhum valor mágico no meio do código.

## Avaliação rápida do efeito do HyDE

```bash
python scripts/run_demo.py             # com HyDE
python scripts/run_demo.py --no-hyde   # sem HyDE
```

Compare os top-10 do bi-encoder em cada modo — em queries coloquiais com
jargão divergente do corpus, a ordem dos resultados (e o que chega ao top-3)
muda visivelmente.
