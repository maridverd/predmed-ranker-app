from dataclasses import astuple
import pandas as pd
import streamlit as st
import core
from core import PICO, Study, FIELDS, LABELS, REGISTRY, run_pipeline
import components  # noqa: F401  (registra os modelos)
from components.rerankers import LLMReranker

st.set_page_config(page_title="Triagem de estudos por PICO", layout="wide")

SAMPLE = pd.DataFrame([
    ("1", "Dapagliflozin in patients with heart failure and reduced ejection fraction",
     "We randomized 4744 adults with heart failure (NYHA II-IV) to dapagliflozin 10 mg or placebo. "
     "The primary outcome was worsening heart failure or cardiovascular death."),
    ("2", "Empagliflozin versus placebo in chronic heart failure with preserved ejection fraction",
     "5988 patients with HFpEF received empagliflozin or placebo. The primary outcome was cardiovascular "
     "death or hospitalization for heart failure."),
    ("3", "Metformin and glycemic control in adolescents with type 2 diabetes",
     "Adolescents aged 10-17 were randomized to metformin or lifestyle intervention. HbA1c was measured at 6 months."),
    ("4", "Cognitive behavioral therapy for insomnia in older adults",
     "Older adults with chronic insomnia were assigned to CBT-I or sleep hygiene education. Sleep latency was the primary outcome."),
    ("5", "Sacubitril/valsartan compared with enalapril in heart failure",
     "Patients with heart failure and reduced ejection fraction received sacubitril/valsartan or enalapril. "
     "The primary outcome was cardiovascular death or heart failure hospitalization."),
], columns=["id", "title", "abstract"])


NO_RERANKER = "Nenhum"  # rótulo registrado em components/rerankers.py (NoReranker)


@st.cache_resource(show_spinner="Carregando modelo...")
def get_component(stage, label):
    return core.build(stage, label)


def load_studies(up) -> pd.DataFrame:
    """Lê o CSV, aceita colunas em qualquer caixa/espaços e troca valores vazios por ""."""
    if not up:
        return SAMPLE.copy()
    df = pd.read_csv(up)
    df.columns = [str(col).strip().lower() for col in df.columns]
    missing = sorted({"title", "abstract"} - set(df.columns))
    if missing:
        st.error(f"O CSV precisa das colunas title e abstract. Faltando: {', '.join(missing)}. "
                 f"Colunas encontradas: {', '.join(df.columns)}.")
        st.stop()
    df[["title", "abstract"]] = df[["title", "abstract"]].fillna("").astype(str)
    empty = (df["title"].str.strip() == "") & (df["abstract"].str.strip() == "")
    if empty.any():
        st.warning(f"{int(empty.sum())} linha(s) sem título nem abstract foram ignoradas.")
        df = df[~empty].reset_index(drop=True)
    if "id" not in df:
        df["id"] = range(1, len(df) + 1)
    df["id"] = df["id"].astype(str)
    if df.empty:
        st.error("O CSV não tem nenhum estudo.")
        st.stop()
    return df


# ---------------- Sidebar: escolha de modelos ----------------
with st.sidebar:
    st.header("Pipeline")
    ext_label = st.selectbox("1. Extração de PICO", list(REGISTRY["extractor"]))
    emb_label = st.selectbox("2. Embedding / similaridade", list(REGISTRY["embedder"]))
    rr_label = st.selectbox("3. Re-ranking", list(REGISTRY["reranker"]))
    top_k = st.slider("Re-ranquear os top-k", 3, 50, 10, disabled=rr_label == NO_RERANKER)
    st.subheader("Peso de cada campo")
    weights = {f: st.slider(LABELS[f], 0.0, 1.0, 1.0, 0.1) for f in FIELDS}

# ---------------- Main ----------------
st.title("Triagem de estudos clínicos por relevância (PICO)")
st.caption("Defina o PICO da sua meta-análise, carregue os estudos e compare como cada método ranqueia.")

st.subheader("1. PICO alvo")
c = st.columns(4)
defaults = ["adults with heart failure", "SGLT2 inhibitor", "placebo",
            "cardiovascular death or heart failure hospitalization"]
target = PICO(**{f: c[i].text_area(LABELS[f], defaults[i], height=100) for i, f in enumerate(FIELDS)})

st.subheader("2. Estudos (título + abstract)")
up = st.file_uploader("CSV com colunas: title, abstract (id opcional)", type="csv")
df = load_studies(up)
st.dataframe(df, height=160, width="stretch")

# Tudo o que muda o resultado: se mudar depois de ranquear, o resultado mostrado fica desatualizado.
signature = (ext_label, emb_label, rr_label, top_k if rr_label != NO_RERANKER else None,
             tuple(weights.items()), astuple(target),
             int(pd.util.hash_pandas_object(df[["id", "title", "abstract"]], index=False).sum()))

st.subheader("3. Executar")
if st.button("Ranquear", type="primary"):
    try:
        bar = st.progress(0.0, text="Extraindo PICO dos estudos...")
        rr = None if rr_label == NO_RERANKER else get_component("reranker", rr_label)
        studies = [Study(i, t, a) for i, t, a in df[["id", "title", "abstract"]].itertuples(index=False)]
        st.session_state["result"] = run_pipeline(
            target, studies, get_component("extractor", ext_label),
            get_component("embedder", emb_label), rr, weights, top_k,
            progress=lambda p: bar.progress(p, text="Extraindo PICO dos estudos..."))
        st.session_state["cfg"] = (ext_label, emb_label, rr_label)
        st.session_state["sig"] = signature
        bar.empty()
    except Exception as e:
        for k in ("result", "cfg", "sig"):  # não mostrar o resultado anterior como se fosse deste
            st.session_state.pop(k, None)
        st.error(f"Erro: {e}")

if "result" in st.session_state:
    ranked = st.session_state["result"]
    if st.session_state.get("sig") != signature:
        st.warning("O PICO, os estudos ou a configuração mudaram desde a última execução: "
                   "o resultado abaixo é da execução anterior. Clique em **Ranquear** para atualizar.")
    st.success("Configuração: " + "  →  ".join(st.session_state["cfg"]))
    table = pd.DataFrame([{
        "Posição": i + 1, "Título": s.title, "Score (similaridade)": round(s.base_score, 3),
        "Score (re-ranking)": None if s.rerank_score is None else round(s.rerank_score, 3),
    } for i, s in enumerate(ranked)])
    st.dataframe(table, width="stretch", hide_index=True)
    failed = sum(s.rerank_score == LLMReranker.FAILED for s in ranked)
    if st.session_state["cfg"][2].startswith("LLM") and failed:
        st.caption(f"⚠️ {failed} resposta(s) do LLM sem nota 0-10 legível: marcadas com "
                   f"{LLMReranker.FAILED} e colocadas no fim do re-ranking.")
    st.download_button("Baixar CSV", table.to_csv(index=False), "ranking.csv")

    st.markdown("**Detalhes por estudo**")
    for i, s in enumerate(ranked):
        with st.expander(f"#{i+1} — {s.title}"):
            st.write(s.abstract)
            cols = st.columns(4)
            for j, f in enumerate(FIELDS):
                cols[j].markdown(f"**{LABELS[f]}**")
                cols[j].write(getattr(s.pico, f) or "—")
                if f in s.field_sims:
                    cols[j].metric("similaridade", f"{s.field_sims[f]:.2f}")
