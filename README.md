---
title: Garbage Classifier App
emoji: 🗑️
colorFrom: indigo
colorTo: cyan
sdk: streamlit
sdk_version: "1.26.0"
app_file: streamlit_app.py
pinned: false
---
# 🧠 Garbage Classifier using EfficientNetV2B2

This is a machine learning app that classifies waste images into:
- 📦 Cardboard
- 🥃 Glass
- 🔩 Metal
- 📄 Paper
- 🥤 Plastic
- 🗑️ Trash

Upload or capture an image using your webcam. The model will analyze and tell you what type of garbage it is, along with prediction confidence.

> Built using **TensorFlow + Streamlit**. Deployed on **Hugging Face Spaces** 💖
> Click this website ---> https://huggingface.co/spaces/sampathkarri/garbage-classifier_app

## Run locally

Prerequisites: Python 3.8+ and Git. Install dependencies and run the Streamlit app:

```bash
python -m pip install -r requirements.txt
streamlit run app.py
```

Notes:
- The app will show a demo/fallback predictor if TensorFlow or the model file is not present.
- To enable real predictions, add the model file `garbage_classifier_efficientnetv2b2.keras` to the project root.

## Branches in this repo

- `main`: Upstream import merged (canonical upstream files).
- `improved-app`: Recommended — combines upstream code with a TF-aware loader and a demo fallback. Use this for local dev if you don't have the model.
- `fallback-version`: The original fallback-friendly implementation that runs without TensorFlow.

If you want me to merge `improved-app` into `main` or create a release with the model included, tell me and I'll proceed.
