# Triagem de estudos por PICO — protótipo

    cd RankerApp
    pip install -r requirements.txt
    # Só se usar os modelos LLM / embeddings via API:
    export GROQ_API_KEY=...                        # modelos "(Groq)"
    export AZURE_OPENAI_API_KEY=...                # modelos "(Azure)"
    export AZURE_OPENAI_ENDPOINT=...
    export AZURE_OPENAI_DEPLOYMENT=...             # deployment de chat (padrão para todos os modelos Azure)
    export AZURE_OPENAI_DEPLOYMENT_GPT_4_1=...     # opcional: deployment próprio por modelo (gpt-4.1 -> GPT_4_1)
    export AZURE_OPENAI_EMBEDDING_DEPLOYMENT=...   # opcional (padrão: text-embedding-3-small)
    streamlit run app.py
    pytest -v                                      # testes (rodar de dentro de RankerApp/)

## Arquitetura
- `core.py`: tipos (PICO, Study), registro de componentes e `run_pipeline` (extração → embedding → re-ranking).
- `components/`: um arquivo por etapa. Cada modelo é uma classe registrada com `@register`.
- `app.py`: interface. Os menus da barra lateral são gerados automaticamente a partir do registro.

## Adicionar um modelo novo (ex.: outro embedding)
    @register("embedder", "Meu modelo", name="org/meu-modelo-hf")
    class ...   # ou só empilhe outro @register numa classe existente

Interfaces: Extractor `.extract(title, abstract) -> PICO` · Embedder `.encode(list[str]) -> ndarray normalizado`
· Reranker `.score(target: PICO, studies) -> list[float]`.

## Pendências / próximos passos
- Trocar o checkpoint do BioBERT pelo seu modelo fine-tunado de PICO.
- Cache das extrações (evita reprocessar ao trocar só o embedding).
- Coluna `relevant` no CSV para calcular Recall@k / nDCG e comparar configurações lado a lado.
