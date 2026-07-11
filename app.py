import streamlit as st
import numpy as np
from PIL import Image
import os
import random

# Sidebar: show TensorFlow version if available
try:
    import tensorflow as _tf
    tf_version = _tf.__version__
except Exception:
    tf_version = "not installed"
st.sidebar.write(f"TensorFlow version: {tf_version}")

# Class names used by the app
class_names = ['cardboard', 'glass', 'metal', 'paper', 'plastic', 'trash']


# Load model with error handling and graceful fallback when TensorFlow or the
# model file is not available. Returns a dict describing how to predict.
@st.cache_resource
def load_model():
    model_path = "garbage_classifier_efficientnetv2b2.keras"
    try:
        import tensorflow as tf
        from tensorflow.keras.applications.efficientnet import preprocess_input
        from tensorflow.keras.preprocessing import image

        if os.path.exists(model_path):
            model = tf.keras.models.load_model(model_path)
            st.sidebar.success("✅ Model loaded successfully!")
            return {"use_tf": True, "tf_model": model, "preprocess_input": preprocess_input, "image_module": image}
        else:
            st.sidebar.warning("⚠️ Model file not found — running with demo fallback model.")
            def mock_predict(x, verbose=0):
                batch = x.shape[0]
                probs = np.random.dirichlet(np.ones(len(class_names)), size=batch)
                return probs
            return {"use_tf": False, "predict_fn": mock_predict}

    except Exception as e:
        # TensorFlow import failed or other error — provide a lightweight fallback
        st.sidebar.warning(f"⚠️ TensorFlow not available — running with demo fallback. ({e})")
        def mock_predict(x, verbose=0):
            batch = x.shape[0]
            probs = np.random.dirichlet(np.ones(len(class_names)), size=batch)
            return probs
        return {"use_tf": False, "predict_fn": mock_predict}


model = load_model()

# Title and instructions
st.title("🗑️ Garbage Classifier with Camera")
st.write("Upload an image or take a photo to classify the type of garbage.")

# Upload OR Camera input
uploaded_file = st.file_uploader("📂 Upload an image...", type=["jpg", "jpeg", "png"])
camera_file = st.camera_input("📸 Or take a photo")
image_input = camera_file if camera_file is not None else uploaded_file

# Prediction
if image_input is not None and model is not None:
    img = Image.open(image_input).convert("RGB")
    st.image(img, caption="Input Image", use_column_width=True)

    with st.spinner("🔍 Analyzing..."):
        img_resized = img.resize((224, 224))
        if model.get("use_tf"):
            image_module = model.get("image_module")
            preprocess_input = model.get("preprocess_input")
            img_array = image_module.img_to_array(img_resized)
            img_array = preprocess_input(img_array)
            img_array = np.expand_dims(img_array, axis=0)
            predictions = model.get("tf_model").predict(img_array, verbose=0)
        else:
            img_array = np.expand_dims(np.array(img_resized).astype(np.float32), axis=0)
            predictions = model.get("predict_fn")(img_array)
        predicted_class_idx = np.argmax(predictions)
        predicted_class = class_names[predicted_class_idx]
        confidence = float(predictions[0][predicted_class_idx])

    st.markdown(f"### 🧠 Prediction: **{predicted_class.title()}**")
    st.markdown(f"**Confidence:** {confidence:.2%}")

    if confidence < 0.75:
        st.warning("🤔 Confidence is low. This might be a mixed or unclear image.")
        st.info("Tip: Make sure the image is clear and focused.")

    # Show all class probabilities
    st.markdown("### 📊 All Class Probabilities:")
    for name, prob in zip(class_names, predictions[0]):
        st.write(f"**{name.title()}**: {prob:.2%}")

    # Feedback form
    with st.expander("📝 Give Feedback"):
        feedback = st.text_area("Was the prediction correct? If not, tell us the correct type or leave a suggestion.")
        if st.button("Submit Feedback"):
            st.success("💌 Thank you for your feedback!")

elif image_input is not None and model is None:
    st.error("⚠️ Model could not be loaded. Please check logs.")

# About Section
with st.expander("ℹ️ About this App"):
    st.markdown("""
    This app uses a pre-trained **EfficientNetV2-B2** model to classify waste into six categories:
    
    - 📦 Cardboard
    - 🥃 Glass
    - 🔩 Metal
    - 📄 Paper
    - 🥤 Plastic
    - 🗑️ Trash

    Built with ❤️ by Sampu using TensorFlow and Streamlit.
    """)

