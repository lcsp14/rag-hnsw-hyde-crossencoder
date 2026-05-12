# RAG · HNSW + HyDE + Cross-Encoder
 
Pipeline de Retrieval-Augmented Generation aplicado a um corpus de manuais médicos em português, combinando três técnicas para melhorar a qualidade da recuperação além do "embedding + similaridade de cosseno" tradicional.
 
Entrega do **Laboratório 09 — Arquitetura RAG Avançada** (iCEV, 2026).
 
## Problema
 
Sistemas RAG ingênuos sofrem com dois problemas quando o usuário escreve em linguagem coloquial:
 
1. **Vocabulary mismatch**: a query "tô com dor de cabeça forte e luz incomodando" e o documento "Cefaleia migranosa com fotofobia (CID G43.0)..." falam da mesma coisa, mas vivem em regiões diferentes do espaço de embeddings.
2. **Bi-encoders são rápidos mas grosseiros**: a similaridade de cosseno entre embeddings independentes ignora a interação fina entre query e documento. Funciona bem para Top-100, ruim para Top-3.
Este projeto implementa três camadas para resolver isso:
 
| Camada | Técnica | Função |
|--------|---------|--------|
| 1 | **HNSW** (FAISS) | Busca aproximada eficiente sobre o corpus |
| 2 | **HyDE** | Reescreve a query coloquial em jargão técnico via LLM antes de vetorizar |
| 3 | **Cross-Encoder** | Rerankeia os Top-10 olhando query e documento juntos no mesmo forward pass |
 
## Arquitetura
 
```
Query coloquial
    │
    ▼
┌──────────────┐
│ HyDE         │ ──► LLM (gpt-4o-mini) ──► Documento hipotético em jargão médico
└──────┬───────┘
       │ embed(query: documento_hipotético)
       ▼
Vetor de busca
       │
       ▼
┌────────────────────────┐
│ HNSWVectorStore        │ ──► Top-10 candidatos por cosseno
│ FAISS IndexHNSWFlat    │
└──────┬─────────────────┘
       │
       ▼
┌──────────────────────────┐
│ CrossEncoderReranker     │ ──► Top-3 final
│ [CLS] query [SEP] doc    │     (rerankeado contra a query ORIGINAL,
│ MiniLM-L-6-v2            │      não a versão HyDE)
└──────────────────────────┘
```
 
Detalhes em [`docs/architecture.md`](docs/architecture.md).
 
## Stack
 
- **Embeddings**: `intfloat/multilingual-e5-small` (multilíngue, ~470 MB, roda local em CPU)
- **Vector store**: FAISS `IndexHNSWFlat` com `METRIC_INNER_PRODUCT` sobre vetores L2-normalizados (equivale a cosseno)
- **HyDE**: OpenAI `gpt-4o-mini` (com fallback `--no-hyde` que pula essa etapa)
- **Cross-encoder**: `cross-encoder/ms-marco-MiniLM-L-6-v2` (conforme spec do lab)
- **Corpus**: 22 fragmentos médicos sintéticos em pt-BR cobrindo 13 especialidades, com CID-10 e posologias realistas (`data/medical_manuals.json`)
### Hiperparâmetros HNSW
 
| Parâmetro | Valor | Override |
|-----------|-------|----------|
| `M` (grau do grafo) | 32 | `RAG_HNSW_M` |
| `ef_construction` | 200 | `RAG_HNSW_EF_CONSTRUCTION` |
| `ef_search` | 64 | `RAG_HNSW_EF_SEARCH` |
 
Análise do impacto desses parâmetros em RAM (HNSW vs. KNN exato) em [`docs/hnsw_analysis.md`](docs/hnsw_analysis.md) — atende a tarefa analítica do Passo 1 do enunciado.
 
## Como rodar
 
```bash
# 1. Setup
python -m venv .venv
source .venv/bin/activate          # Linux/Mac
# .venv\Scripts\activate           # Windows
 
pip install -r requirements.txt
 
# 2. Configurar API key (opcional — sem ela, usar --no-hyde)
cp .env.example .env
# editar .env e preencher OPENAI_API_KEY
 
# 3. Smoke test do índice
python scripts/build_index.py
 
# 4. Demo completa
python scripts/run_demo.py -q "to com dor de cabeca forte e febre"
 
# Sem chave OpenAI
python scripts/run_demo.py -q "to com dor de cabeca forte e febre" --no-hyde
 
# 5. Testes
pytest -v
```
 
A primeira execução baixa os modelos do HuggingFace (~550 MB no total) e leva alguns minutos. Da segunda em diante é instantânea (cache local).
 
## Estrutura
 
```
rag/
├── config.py          # Hiperparâmetros centralizados + overrides via env
├── data.py            # Document model + corpus loader
├── embeddings.py      # Wrapper bi-encoder com prefixos E5 (query:/passage:)
├── vector_store.py    # HNSW vector store (FAISS) com M e ef_* explícitos
├── hyde.py            # Reescrita coloquial → técnica via OpenAI
├── retriever.py       # Bi-encoder retrieval Top-K
├── reranker.py        # Cross-encoder reranking
└── pipeline.py        # Orquestra os 4 estágios end-to-end
 
scripts/
├── build_index.py     # Constrói o índice e imprime estatísticas
└── run_demo.py        # CLI completa: query → Top-10 → Top-3
 
docs/
├── architecture.md    # Diagrama do pipeline em detalhe
└── hnsw_analysis.md   # Análise de RAM: M, ef_construction, HNSW vs flat KNN
 
tests/                 # 17 testes unitários cobrindo config, data e vector store
```
 
## Decisões de projeto
 
**HyDE só na fase de retrieval, não na de rerank**. O cross-encoder pontua os candidatos contra a query *original* do usuário — o documento hipotético é só um truque para alargar o funil na primeira etapa.
 
**E5 com prefixos**. O `multilingual-e5-small` foi treinado com prefixos `query:` e `passage:` — usar sem isso degrada o recall em ~10%.
 
**`METRIC_INNER_PRODUCT` + L2-normalização**. FAISS não tem `METRIC_COSINE` nativo. Normalizando os vetores antes do `add`, o produto interno vira cosseno.
 
**Cross-encoder em inglês**. O `ms-marco-MiniLM-L-6-v2` foi treinado em inglês — em pt-BR perde performance, mas é o modelo pedido no enunciado. Para produção, trocaria por algo como `cross-encoder/mmarco-mMiniLMv2-L12-H384-v1` (multilíngue). O modelo é configurável via `RAG_CROSS_ENCODER_MODEL`.
 
**Lazy imports no `__init__.py`** (PEP 562). Permite rodar testes leves de config e data sem importar PyTorch.
 
## Status do lab
 
- [x] **Passo 1** — Corpus (22 fragmentos), embeddings, FAISS HNSW com M/ef_construction explícitos, tarefa analítica
- [x] **Passo 2** — HyDE (coloquial → técnico) via LLM
- [x] **Passo 3** — Top-10 do bi-encoder impresso no console
- [x] **Passo 4** — Cross-encoder rerankeando para Top-3
- [x] Versionamento em git com histórico realista e tag `v1.0`
## Licença
 
MIT. Ver [LICENSE](LICENSE).
 
---
 
> Partes deste laboratório foram geradas/complementadas com IA, revisadas e validadas por **Lucas César Soares Pereira**.
