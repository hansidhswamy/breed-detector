import cv2
import numpy as np
import streamlit as st
from tensorflow.keras.applications.mobilenet_v2 import (
    MobileNetV2,
    preprocess_input,
    decode_predictions
)
from PIL import Image

ANIMAL_KEYWORDS = {
    "dog","cat","bird","fish","shark","whale","dolphin","seal","otter","penguin",
    "sparrow","eagle","hawk","owl","falcon","pigeon","parrot","macaw","kingfisher",
    "turkey","goose","duck","swan","peacock","flamingo","heron","stork","crane",
    "horse","pony","donkey","zebra","cow","ox","buffalo","bull","calf","sheep","ram",
    "goat","pig","boar","hog","piglet","camel","llama","alpaca","yak",
    "monkey","ape","chimp","orangutan","gorilla","macaque","lemur","gibbon",
    "bear","panda","koala","sloth","anteater","armadillo","meerkat","mongoose",
    "weasel","otter","ferret","raccoon","skunk","badger","porcupine","beaver","squirrel",
    "mouse","rat","hamster","gerbil","guinea","rabbit","hare","chipmunk",
    "lion","tiger","leopard","jaguar","cheetah","cougar","panther","hyena",
    "elephant","rhino","hippopotamus","hippo","deer","elk","moose","antelope","gazelle",
    "bison","gazelle","giraffe","camel","tapir",
    "snake","viper","python","cobra","adder","lizard","gecko","iguana","skink",
    "crocodile","alligator","turtle","tortoise","frog","toad","salamander","newt",
    "butterfly","moth","bee","wasp","ant","beetle","ladybug","fly","mosquito",
    "dragonfly","grasshopper","cricket","cockroach","termite","centipede","millipede",
    "spider","scorpion","crab","lobster","shrimp","prawn","barnacle","octopus","squid","jellyfish",
    "starfish","sea_urchin","coral","urchin","clam","oyster","mussel",
    "penguin","pelican","seagull","albatross",
    "king_penguin","stingray","manta","seahorse","eel","carp"
}

def load_model():
    return MobileNetV2(weights='imagenet')

def preprocess_image(pil_image):
    pil_image = pil_image.convert("RGB")
    img = np.array(pil_image)
    img = cv2.resize(img, (224, 224))
    img = preprocess_input(img)
    img = np.expand_dims(img, axis=0)
    return img

def looks_like_animal(label):
    l = label.lower().replace('-', '_')
    for kw in ANIMAL_KEYWORDS:
        if kw in l:
            return True

    animal_suffixes = ("_dog", "_cat", "_bird", "_fish", "_shark", "_horse", "_cow", "_sheep", "_goat")
    for suf in animal_suffixes:
        if l.endswith(suf):
            return True
    return False

def classify_image(model, pil_image):
    processed = preprocess_image(pil_image)
    preds = model.predict(processed)
    decoded = decode_predictions(preds, top=20)[0]
    animal_preds = [p for p in decoded if looks_like_animal(p[1])]
    if not animal_preds:
     
        top = decoded[0]
        return [("N/A", top[1], float(top[2]))]
    return animal_preds[:5]

def main():
    st.set_page_config(page_title="Animal Detector 🐾", page_icon="🐾", layout="centered")

    st.markdown("""
    <style>
    .stApp {
        background: linear-gradient(135deg, #1e1f26, #232931, #393e46);
        color: #EEEEEE;
        font-family: 'Poppins', sans-serif;
    }
    h1 {
        text-align: center;
        color: #00ADB5;
        font-size: 2.4em;
        margin-bottom: 0.2em;
    }
    .stMarkdown p {
        text-align: center;
        font-size: 1.05em;
        color: #EEEEEE;
    }
    .stButton>button {
        display: block;
        margin: 1.0em auto;
        background-color: #00ADB5;
        color: white;
        border-radius: 10px;
        padding: 0.6em 1.2em;
        font-weight: 600;
        box-shadow: 0 0 8px #00ADB5;
    }
    .stButton>button:hover { transform: scale(1.03); }
    .stImage { border-radius: 12px; box-shadow: 0 0 12px rgba(0,0,0,0.4); }
    </style>
    """, unsafe_allow_html=True)

    st.title("🦁 Animal Detector")
    st.markdown("Upload an image to identify animals (birds, mammals, fish, insects, reptiles, amphibians, marine life, etc.).")

    @st.cache_resource
    def get_model():
        return load_model()

    model = get_model()

    uploaded_file = st.file_uploader("📸 Upload an image", type=["jpg", "jpeg", "png"])
    if uploaded_file:
        try:
            img = Image.open(uploaded_file).convert("RGB")
        except Exception:
            st.error("Couldn't read the image. Try a different file.")
            return

        st.image(img, caption="Uploaded Image", use_container_width=True)

        if st.button("🔍 Identify"):
            with st.spinner("Analyzing image..."):
                results = classify_image(model, img)
                st.subheader("Top predictions:")
                for _, label, prob in results:
                    pretty = label.replace('_', ' ').title()
                    st.markdown(f"**{pretty}** — {prob:.2%}")

if __name__ == "__main__":
    main()
