import streamlit as st
from transformers import BlipProcessor, BlipForConditionalGeneration
from PIL import Image
import requests
import easyocr
import numpy as np
import cv2

from langchain_community.vectorstores import Chroma
from langchain_community.embeddings import SentenceTransformerEmbeddings
from langchain_community.llms import HuggingFaceHub
from langchain.chains import RetrievalQA
from langchain_openai import ChatOpenAI

# Embedding model
embedding_model = SentenceTransformerEmbeddings(model_name="all-MiniLM-L6-v2")

# ChromaDB store
persist_directory = "chroma_store"
vectorstore = Chroma(persist_directory=persist_directory, embedding_function=embedding_model)

llm = ChatOpenAI(
    base_url="https://openrouter.ai/api/v1",
    model="deepseek/deepseek-r1-0528:free",
    api_key=""
)

qa = RetrievalQA.from_chain_type(llm=llm, retriever=vectorstore.as_retriever())

# Captioning model
caption_processor = BlipProcessor.from_pretrained("Salesforce/blip-image-captioning-base")
caption_model = BlipForConditionalGeneration.from_pretrained("Salesforce/blip-image-captioning-base")

# OCR
reader = easyocr.Reader(['en'])

st.title("📸 Image RAG App")

uploaded_file = st.file_uploader("Upload an image", type=["jpg", "png", "jpeg"])
url = st.text_input("...or provide an Image URL")

if uploaded_file or url:
    if uploaded_file:
        # Open with PIL for captioning
        image = Image.open(uploaded_file)
        file_name = uploaded_file.name  

        # Convert for OCR (reset stream first)
        uploaded_file.seek(0)
        file_bytes = np.asarray(bytearray(uploaded_file.read()), dtype=np.uint8)
        img = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)
    else:
        # Open with PIL for captioning
        image = Image.open(requests.get(url, stream=True).raw)
        file_name = url  

        # Convert for OCR
        response = requests.get(url)
        img_array = np.asarray(bytearray(response.content), dtype=np.uint8)
        img = cv2.imdecode(img_array, cv2.IMREAD_COLOR)

    # Show image
    st.image(image, caption="Uploaded Image", use_column_width=True)

    # 1. Caption
    inputs = caption_processor(image, return_tensors="pt")
    out = caption_model.generate(**inputs)
    caption = caption_processor.decode(out[0], skip_special_tokens=True)

    # 2. OCR
    results = reader.readtext(img)
    extracted_text = " ".join([res[1] for res in results])

    st.write("**Caption:**", caption)
    st.write("**Extracted Text:**", extracted_text if extracted_text else "No text found")

    # 3. Store in ChromaDB
    doc_content = caption + " " + extracted_text
    vectorstore.add_texts([doc_content], metadatas=[{"source": file_name}])
    st.success("Stored in ChromaDB")

# 4. Ask questions
query = st.text_input("Ask a question about your images...")
if query:
    response = qa.run(query)
    st.write("Answer:", response)
