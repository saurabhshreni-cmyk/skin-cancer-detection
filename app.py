"""Streamlit demo of the frozen MelaNet setup.

Photos are scored in memory by predict.py. This app writes no photo or result to disk.
"""
import logging
from typing import Optional

import streamlit as st

from predict import FrozenPipeline, PhotoError, Prediction

LOGGER = logging.getLogger(__name__)

UNKNOWN = "Unknown"
AGES = [UNKNOWN, *range(15, 95, 5)]  # the frozen model was fitted on ages 15 to 90, in fives
NOT_A_DIAGNOSIS = (
    "**Research demo, not a diagnosis.** It can miss skin cancer and it raises many false "
    "alarms. If a mole worries you, or is new or changing, see a doctor, whatever this page says."
)
ATTRIBUTION = """
**Data.** The models were trained on images from the International Skin Imaging Collaboration (ISIC).

- International Skin Imaging Collaboration. SIIM-ISIC 2020 Challenge Dataset.
  [doi.org/10.34970/2020-ds01](https://doi.org/10.34970/2020-ds01) (2020).
- ISIC 2018 Task 1: Codella et al., [arXiv:1902.03368](https://arxiv.org/abs/1902.03368), and
  Tschandl et al., [doi.org/10.1038/sdata.2018.161](https://doi.org/10.1038/sdata.2018.161).

**Licence.** The ISIC 2020 data is licensed under
[CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/). The trained models are shared under
the same licence, for **non-commercial use only**. ISIC and the image providers do not endorse this demo.
"""


@st.cache_resource(show_spinner="Loading the models...")
def load_pipeline() -> FrozenPipeline:
    return FrozenPipeline()


def small_text(place, text: str) -> None:
    """Small text in the full text colour. st.caption is too faint in light mode."""
    place.markdown(f":small[{text}]")


def known(choice) -> Optional[object]:
    return None if choice == UNKNOWN else choice


def show_result(result: Prediction) -> None:
    if result.flagged:
        st.warning(
            "### Flagged for review\nThe score is above the cut-off. This does **not** mean cancer: "
            "in the final test, only about 1 in 22 flagged photos was malignant."
        )
    else:
        st.info(
            "### Not flagged\nThe score is below the cut-off. This does **not** mean the lesion is "
            "safe: in the final test, 17 of 86 malignant photos were not flagged."
        )
    if not result.lesion_found:
        st.warning("No lesion was found, so the centre of the photo was used. Treat this as unreliable.")

    columns = st.columns(3)
    for column, picture, text in (
        (columns[0], result.photo, "What the model sees: the centre square"),
        (columns[1], result.crop, "The area it scored"),
        (columns[2], result.heatmap, "Grad-CAM: warmer areas raised the image score more"),
    ):
        column.image(picture)
        small_text(column, text)
    small_text(st, "Grad-CAM shows where the image model looked. It does not show that it is right.")

    with st.expander("How this was decided"):
        st.markdown(
            f"- Combined score: **{result.combined_score:.4f}**\n"
            f"- Cut-off: **{result.threshold:.6f}**, fixed before the final test\n"
            "- The combined score uses the image, age, sex and body site.\n"
            "- It is only for ranking photos. It is **not** the chance of having cancer."
        )


def show_unknown_note(pipeline: FrozenPipeline, age, sex, site) -> None:
    """Say plainly what the frozen model assumes for each unknown value."""
    filled = pipeline.filled_in()
    notes = []
    if known(age) is None:
        notes.append(f"age is treated as {filled['age']:.0f}")
    if known(sex) is None:
        notes.append(f"sex is treated as {filled['sex']}")
    if known(site) is None:
        notes.append(f"body site is treated as {filled['site']}, with a small adjustment")
    if notes:
        small_text(
            st, "Unknown details: " + "; ".join(notes) + ". This makes the result less reliable."
        )


def main() -> None:
    st.set_page_config(page_title="MelaNet research demo", layout="centered")
    st.title("MelaNet: skin lesion research demo")
    st.error(NOT_A_DIAGNOSIS)

    try:
        pipeline = load_pipeline()
    except Exception:
        LOGGER.exception("The models could not be loaded")
        st.error("The models could not be loaded, so the demo is not available.")
        st.stop()

    sexes, sites = pipeline.choices()
    with st.form("details"):
        uploaded = st.file_uploader(
            "Dermoscopic photo (JPG or PNG), with the lesion near the centre",
            type=["jpg", "jpeg", "png"],
        )
        small_text(
            st,
            "Use a close-up taken with a dermatoscope. The model has not learned ordinary phone photos. "
            "Only the centre square is used. This app does not save your photo or the result.",
        )
        columns = st.columns(3)
        age = columns[0].selectbox("Age (nearest 5)", AGES, index=None, placeholder="Choose")
        sex = columns[1].selectbox("Sex", [UNKNOWN, *sexes], index=None, placeholder="Choose")
        site = columns[2].selectbox("Body site", [UNKNOWN, *sites], index=None, placeholder="Choose")
        submitted = st.form_submit_button("Check photo", type="primary")

    if submitted:
        if uploaded is None:
            st.error("Please add a photo first.")
        elif None in (age, sex, site):
            st.error("Please choose an age, sex and body site, or pick Unknown.")
        else:
            try:
                with st.spinner("Checking the photo..."):
                    result = pipeline.predict(uploaded.getvalue(), known(age), known(sex), known(site))
            except PhotoError as error:
                st.error(str(error))
            except Exception:  # details go to the log, not to the visitor
                LOGGER.exception("The photo could not be scored")
                st.error("Something went wrong while checking this photo.")
            else:
                show_result(result)
                show_unknown_note(pipeline, age, sex, site)

    with st.expander("About the data, licence and limits"):
        st.markdown(ATTRIBUTION)


if __name__ == "__main__":
    main()
