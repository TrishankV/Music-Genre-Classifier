from pathlib import Path
import tempfile

import numpy as np
import streamlit as st
import torch
from pydub import AudioSegment
from tensorflow.keras.models import load_model
from torchvggish import vggish, vggish_input


BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "nmodel86.h5"
GENRE_LABELS = [
    "Blues",
    "Classical",
    "Country",
    "Disco",
    "Hip-hop",
    "Jazz",
    "Metal",
    "Pop",
    "Reggae",
    "Rock",
]


@st.cache_resource
def get_models():
    if not MODEL_PATH.is_file():
        raise FileNotFoundError(f"Classifier model not found: {MODEL_PATH}")

    classifier = load_model(MODEL_PATH, compile=False)
    embedder = vggish(postprocess=True)
    embedder.eval()
    return classifier, embedder


def extract_embedding(audio_path: Path) -> np.ndarray:
    examples = vggish_input.wavfile_to_examples(str(audio_path), return_tensor=True)
    if examples is None or len(examples) == 0:
        raise ValueError("No audio examples could be extracted from this file.")

    _, embedder = get_models()
    with torch.no_grad():
        embeddings = embedder(examples)

    return embeddings.mean(dim=0).cpu().numpy().astype(np.float32)


def predict_genre(audio_path: Path) -> tuple[str, np.ndarray]:
    embedding = extract_embedding(audio_path)
    classifier, _ = get_models()
    probabilities = classifier.predict(
        np.expand_dims(embedding, axis=0),
        verbose=0,
    )[0]
    predicted_index = int(np.argmax(probabilities))
    return GENRE_LABELS[predicted_index], probabilities


def save_uploaded_audio(uploaded_file) -> Path:
    suffix = Path(uploaded_file.name).suffix.lower()
    if suffix not in {".wav", ".mp3"}:
        raise ValueError("Please upload a WAV or MP3 file.")

    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as source:
        source.write(uploaded_file.getbuffer())
        source_path = Path(source.name)

    if suffix == ".wav":
        return source_path

    wav_path = source_path.with_suffix(".wav")
    try:
        audio = AudioSegment.from_file(source_path, format="mp3")[:30000]
        audio.export(wav_path, format="wav")
    finally:
        source_path.unlink(missing_ok=True)
    return wav_path


def main():
    st.set_page_config(
        page_title="Music genre classifier",
        page_icon=":material/music_note:",
    )
    st.title("Music genre classifier")
    st.write("Upload an MP3 or WAV file to predict its genre.")

    uploaded_file = st.file_uploader(
        "Audio file",
        type=["mp3", "wav"],
    )

    if uploaded_file is not None:
        st.audio(uploaded_file)

        try:
            audio_path = save_uploaded_audio(uploaded_file)
            with st.spinner("Analyzing the audio..."):
                predicted_genre, probabilities = predict_genre(audio_path)
            st.success(f"Predicted genre: **{predicted_genre}**")

            top_results = sorted(
                zip(GENRE_LABELS, probabilities),
                key=lambda result: result[1],
                reverse=True,
            )[:3]
            st.caption("Top predictions")
            st.dataframe(
                {
                    "Genre": [genre for genre, _ in top_results],
                    "Confidence": [round(float(score), 4) for _, score in top_results],
                },
                hide_index=True,
                width="stretch",
            )
        except Exception as error:
            st.error(f"Could not classify this audio file: {error}")
        finally:
            if "audio_path" in locals() and audio_path.exists():
                audio_path.unlink(missing_ok=True)


if __name__ == "__main__":
    main()
