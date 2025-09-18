import os
import tempfile
import streamlit as st
from pdfminer.high_level import extract_text

from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langchain_community.vectorstores import Chroma
from langchain.chains import RetrievalQA

import httpx

# ----------------------------------------------------
# UI: Header (kept exactly as your design)
# ----------------------------------------------------
st.set_page_config(page_title="✈️ Travel Planner", page_icon="🌍", layout="wide")

st.markdown("""
<div style="text-align:center; padding:1rem; border-radius:16px;
background:linear-gradient(135deg,#f0f9ff,#e0e7ff);
box-shadow:0 8px 20px rgba(0,0,0,.08);">
  <h1>🌍 AI Travel Planner</h1>
  <p style="opacity:.8;">Your personalized itinerary & checklist, powered by RAG</p>
</div>
""", unsafe_allow_html=True)

# ----------------------------------------------------
# Networking / Clients (TCS hackathon endpoint)
# ----------------------------------------------------
# NOTE: Use verify=False only for the hackathon lab endpoint context
http_client = httpx.Client(verify=False)

# Set your API key via env var or paste for quick tests
# os.environ["GENAILAB_API_KEY"] = "YOUR_KEY"
GENAILAB_API_KEY = os.getenv("GENAILAB_API_KEY", "YOUR_KEY")

# LLM (DeepSeek-V3) + Embeddings (text-embedding-3-large) via TCS GenAI Lab
llm = ChatOpenAI(
    base_url="https://genailab.tcs.in",
    model="azure_al/genailab-maas-DeepSeek-V3-0324",
    api_key=GENAILAB_API_KEY,
    http_client=http_client,
)

embedding_model = OpenAIEmbeddings(
    base_url="https://genailab.tcs.in",
    model="azure/genailab-maas-text-embedding-3-large",
    api_key=GENAILAB_API_KEY,
    http_client=http_client,
)

# ----------------------------------------------------
# Form (kept; added optional PDF for RAG)
# ----------------------------------------------------
with st.form("trip_form"):
    destination = st.text_input("📍 Where are you traveling?", placeholder="e.g., Tokyo, Japan")
    trip_type = st.radio("👥 Trip type", ["Individual", "Business", "Family", "Couple"])
    days = st.number_input("🗓️ Number of days", min_value=1, max_value=30, value=5)
    weather = st.checkbox("☁️ Include weather check?")
    budget = st.selectbox("💰 Budget preference", ["Economy", "Standard", "Luxury"])
    interests = st.text_input("🎯 Special interests", placeholder="e.g., history, food, hiking")
    notes = st.text_area("📝 Other notes", placeholder="Anything else to add?")
    uploaded_pdf = st.file_uploader("📎 (Optional) Upload a PDF to ground the plan (e.g., travel brief, policy, hotel list)", type="pdf")
    submitted = st.form_submit_button("✨ Generate Itinerary")

if submitted:
    if not destination:
        st.error("Please enter a destination.")
        st.stop()

    st.info("⏳ Generating your AI-powered itinerary...")

    # Build the base prompt
    base_prompt = f"""
You are a meticulous travel planner. Create a {days}-day travel itinerary for {destination}.
Trip type: {trip_type}.
Budget: {budget}.
Special interests: {interests or "general sightseeing"}.
Notes: {notes or "None"}.
{"Also include weather-based tips." if weather else ""}

Provide:
1) A structured day-by-day itinerary (morning, afternoon, evening).
2) A packing checklist tailored to the destination and trip type.
3) Practical travel tips, safety, transport and booking advice.
Make it clear, concise, and actionable.
"""

    itinerary_text = None

    # ------------------------------------------------
    # If PDF is uploaded -> RAG pipeline
    # ------------------------------------------------
    if uploaded_pdf:
        try:
            with st.spinner("📑 Indexing your PDF with embeddings (RAG)…"):
                # Save temporary PDF
                with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
                    tmp.write(uploaded_pdf.read())
                    pdf_path = tmp.name

                # Extract text
                raw_text = extract_text(pdf_path) or ""
                if not raw_text.strip():
                    st.warning("The PDF appears to contain no extractable text. Falling back to LLM-only generation.")
                    raise ValueError("Empty PDF text")

                # Chunk text
                splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
                chunks = splitter.split_text(raw_text)

                # Create vector store
                vectordb = Chroma.from_texts(
                    chunks,
                    embedding_model,
                    persist_directory="./chroma_index_travel"
                )
                vectordb.persist()

                # Build retriever + RAG chain
                retriever = vectordb.as_retriever(search_type="similarity", search_kwargs={})
                rag_chain = RetrievalQA.from_chain_type(
                    llm=llm,
                    retriever=retriever,
                    return_source_documents=True
                )

            with st.spinner("🧠 Using RAG to craft a grounded itinerary…"):
                # Use the PDF as additional grounding for the itinerary
                # Prompt the chain; RetrievalQA accepts a string "query"
                result = rag_chain.invoke(base_prompt)
                # result can be a dict depending on LC version
                if isinstance(result, dict) and "result" in result:
                    itinerary_text = result["result"]
                else:
                    itinerary_text = str(result)

        except Exception as e:
            st.warning(f"RAG failed ({e}). Falling back to direct LLM generation.")
            itinerary_text = None

    # ------------------------------------------------
    # Fallback or no PDF -> direct LLM generation
    # ------------------------------------------------
    if not itinerary_text:
        with st.spinner("🧠 Creating itinerary with LLM…"):
            # ChatOpenAI expects messages
            from langchain.schema import HumanMessage
            reply = llm.invoke([HumanMessage(content=base_prompt)])
            # reply can be a ChatResult/AIMessage depending on version
            try:
                itinerary_text = reply.content
            except AttributeError:
                itinerary_text = str(reply)

    # ------------------------------------------------
    # Display + Download
    # ------------------------------------------------
    st.subheader("🗺️ Your Itinerary")
    st.markdown(
        f"<div style='padding:1rem;border-radius:12px;background:#fff;box-shadow:0 6px 16px rgba(0,0,0,.06);'>{itinerary_text}</div>",
        unsafe_allow_html=True
    )

    st.download_button("⬇️ Download Itinerary", itinerary_text, file_name="itinerary.txt")
