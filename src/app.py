
import sys
import tempfile
from pathlib import Path

import streamlit as st

PROJECT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_DIR / "src"))

from predict import InstrumentPredictor


st.set_page_config(
    page_title="InstrumentAI",
    page_icon="🎵",
    layout="centered"
)

st.title("InstrumentAI")
st.caption("Music Instrument Recognition")
st.write(
    "Завантаж аудіофайл, щоб визначити музичні інструменти, "
    "які в ньому звучать."
)


@st.cache_resource
def load_predictor():
    return InstrumentPredictor()


uploaded_file = st.file_uploader(
    "Завантаж аудіофайл",
    type=["wav", "mp3"]
)

threshold = st.slider(
    "Поріг розпізнавання",
    min_value=0.0,
    max_value=1.0,
    value=0.5,
    step=0.05
)

if uploaded_file is not None:
    st.audio(uploaded_file.getvalue())

    if st.button("Розпізнати інструменти", type="primary"):
        temp_path = None

        try:
            predictor = load_predictor()

            suffix = Path(uploaded_file.name).suffix or ".wav"

            with tempfile.NamedTemporaryFile(
                delete=False,
                suffix=suffix
            ) as temp_file:
                temp_file.write(uploaded_file.getvalue())
                temp_path = Path(temp_file.name)

            with st.spinner("Аналізуємо аудіо..."):
                output = predictor.predict(
                    temp_path,
                    threshold=threshold
                )

            st.success("Аналіз завершено!")

            st.subheader("Результати розпізнавання")

            st.write(
                f"Тривалість запису: "
                f"{output['duration_seconds']:.1f} сек."
            )

            st.write(
                f"Проаналізовано фрагментів: "
                f"{output['windows_analyzed']}"
            )

            detected = output["detected_instruments"]

            if detected:
                st.write("**Виявлені інструменти:**")

                for item in detected:
                    score = item["score"]
                    st.write(
                        f"**{item['instrument']}** — "
                        f"{score * 100:.2f}%"
                    )
                    st.progress(score)
            else:
                st.info(
                    "Не знайдено інструментів вище заданого порогу."
                )

            with st.expander("Усі результати"):
                for item in output["results"]:
                    st.write(
                        f"{item['instrument']}: "
                        f"{item['score'] * 100:.2f}%"
                    )

        except Exception as error:
            st.error(f"Помилка під час розпізнавання: {error}")

        finally:
            if temp_path is not None:
                temp_path.unlink(missing_ok=True)
