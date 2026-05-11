# Impacto de `M` e `ef_construction` no consumo de RAM (HNSW vs KNN exato)

> Tarefa analítica exigida no Passo 1 do laboratório.

## Linha de base: KNN exato (busca *flat*)

Em uma busca KNN exata (ex: `faiss.IndexFlatIP`), o índice é simplesmente a matriz dos `N` vetores armazenada em memória. O custo é puramente o custo dos vetores:

$$
\text{RAM}_{\text{flat}} \approx N \cdot D \cdot 4\,\text{bytes (float32)}
$$

Sem estrutura auxiliar, sem grafo, sem listas de adjacência. Em compensação, a busca é $O(N \cdot D)$ por query — varre o corpus inteiro.

## HNSW: a estrutura adicional

O HNSW (*Hierarchical Navigable Small World*) constrói **um grafo multicamadas** sobre os mesmos vetores. Cada nó armazena uma lista de IDs de vizinhos por camada:

- **Camada 0** (a base, onde estão *todos* os vetores): cada nó tem até `M_max0 = 2 · M` vizinhos.
- **Camadas superiores** (probabilisticamente esparsas, ~`log(N)` camadas): cada nó tem até `M` vizinhos por camada em que aparece.

Cada aresta é um inteiro de 32 bits → ~4 bytes. O overhead por nó, somando todas as camadas, fica em:

$$
\text{overhead}_{\text{nó}} \approx \underbrace{2M \cdot 4}_{\text{camada 0}} + \underbrace{M \cdot \log_{\,1/m_L}(N) \cdot 4}_{\text{camadas superiores}}\,\text{bytes}
$$

Para um corpus de N vetores:

$$
\text{RAM}_{\text{HNSW}} \approx \underbrace{N \cdot D \cdot 4}_{\text{vetores}} + \underbrace{N \cdot (2M + M \cdot \log N) \cdot 4}_{\text{grafo}}
$$

Ou seja, **HNSW = RAM do flat + custo do grafo**. O índice plano é sempre menor em RAM.

### O parâmetro `M`

- `M` controla diretamente o tamanho das listas de adjacência.
- **Crescimento linear**: dobrar `M` praticamente dobra o custo do grafo.
- **Tradeoff**: `M` maior → grafo mais denso → mais saltos possíveis → **recall melhor** e latência mais previsível, **mas mais RAM**.
- Valores típicos: `M = 16` (default da maioria das libs), `M = 32` (boa qualidade), `M = 64` (alta qualidade, custoso).

### O parâmetro `ef_construction`

- `ef_construction` controla o tamanho da lista de candidatos *dinâmica* durante a **construção** do grafo. Para cada nó inserido, o algoritmo mantém uma fila de até `ef_construction` candidatos enquanto procura os melhores vizinhos.
- **Não fica no índice final**: é um buffer transitório do builder. A estrutura persistida (vetores + listas de adjacência) é a mesma independente de `ef_construction`.
- **Afeta a RAM pico durante o build**, não a RAM steady-state após o build terminar.
- **Afeta a qualidade do grafo construído**: valores maiores → vizinhos escolhidos com mais cuidado → recall melhor em queries posteriores.
- Tradeoff: tempo de build cresce ~linearmente com `ef_construction`, com retornos decrescentes em qualidade após ~100–400.

### Resumo numérico (corpus do lab: N=22, D=384)

| Configuração         | RAM dos vetores | Overhead do grafo | Total estimado |
|----------------------|-----------------|-------------------|----------------|
| Flat (KNN exato)     | 33 KB           | 0                 | **33 KB**      |
| HNSW M=16            | 33 KB           | ~2 KB             | **35 KB**      |
| HNSW M=32 *(default deste projeto)* | 33 KB           | ~4 KB             | **37 KB**      |
| HNSW M=64            | 33 KB           | ~8 KB             | **41 KB**      |

Em 22 documentos a diferença é irrisória. O efeito fica dramático em escala — em um corpus de 10 milhões de vetores 384-dim, o flat ocupa ~15 GB; HNSW com M=32 adiciona ~3 GB ao grafo (~20% de overhead). Em troca, a busca cai de O(N) para O(log N), de centenas de milissegundos para sub-milissegundo.

## Conclusão prática

| Aspecto                         | Flat (KNN exato)   | HNSW                                  |
|---------------------------------|--------------------|---------------------------------------|
| RAM                             | Mínima             | RAM_flat + ~`N·M·8` a `N·M·12` bytes  |
| Tempo de busca                  | O(N·D)             | ~O(log N · D)                         |
| Recall                          | 100% (exato)       | ~95-99% (depende de `M`, `ef_search`) |
| Tempo de construção             | O(N) trivial       | O(N · `ef_construction` · log N)      |
| RAM pico durante o build        | = RAM final        | ≈ RAM final + buffer de `ef_construction` |

**Regra de bolso**: comece com `M=16` para uso geral; suba para `M=32`–`64` se o recall medido for insuficiente. Para `ef_construction`, 100–200 é suficiente para a maioria dos casos; valores maiores só fazem sentido quando o build é raro e as queries são frequentes.

## Referências

- Malkov, Yu. A., & Yashunin, D. A. (2018). *Efficient and robust approximate nearest neighbor search using Hierarchical Navigable Small World graphs.* IEEE TPAMI.
- FAISS — [HNSW indexing wiki](https://github.com/facebookresearch/faiss/wiki/Indexing-1G-vectors)
