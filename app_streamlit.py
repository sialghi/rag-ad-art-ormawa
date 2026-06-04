import streamlit as st
# INI BAGIAN PENTINGNYA: Kita "memanggil" fungsi dari file main_rag.py
from main_rag import buat_pipeline_rag

# --- Konfigurasi Halaman Web ---
st.set_page_config(page_title="RAG Ormawa UIN", page_icon="🎓")
st.title("🎓 Chatbot AD ART Ormawa UIN Jakarta")
st.markdown("Sistem ini membaca langsung dari dokumen AD ART Ormawa PDF.")

# Membungkus fungsi panggilan dengan st.cache_resource agar 
# PDF tidak dibaca ulang setiap kali kamu mengetik pertanyaan baru
@st.cache_resource
def inisiasi_rag():
    return buat_pipeline_rag()

# --- Memuat Pipeline ---
with st.spinner("Memuat kecerdasan buatan dan membaca dokumen..."):
    rag_chain = inisiasi_rag()

# --- Sistem Chat Interaktif ---
if "messages" not in st.session_state:
    st.session_state.messages = []

for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

if prompt := st.chat_input("Tanyakan isi dari AD ART..."):
    st.chat_message("user").markdown(prompt)
    st.session_state.messages.append({"role": "user", "content": prompt})
    
    with st.chat_message("assistant"):
        with st.spinner("Mencari jawaban di dalam PDF..."):
            jawaban = rag_chain.invoke(prompt)
            st.markdown(jawaban)
    st.session_state.messages.append({"role": "assistant", "content": jawaban})