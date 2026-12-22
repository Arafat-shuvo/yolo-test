"""Optional Streamlit demo. Run: streamlit run demo/app.py"""
import streamlit as st
from PIL import Image
from ultralytics import YOLO

st.set_page_config(page_title="YOLO Lab",layout="wide")
st.title("YOLO Image Inference Demo")
weights=st.text_input("Model weights","yolo26n.pt")
conf=st.slider("Confidence threshold",0.01,0.99,0.25)
upload=st.file_uploader("Upload an image",type=["jpg","jpeg","png","webp"])
if upload:
    image=Image.open(upload).convert("RGB")
    st.image(image,caption="Input image",use_container_width=True)
    if st.button("Run detection"):
        with st.spinner("Running inference..."):
            model=YOLO(weights);result=model.predict(image,conf=conf,verbose=False)[0]
            st.image(result.plot(),caption="Predictions",use_container_width=True)
            st.json({"weights":weights,"confidence_threshold":conf,"detections":len(result.boxes) if result.boxes is not None else 0})
