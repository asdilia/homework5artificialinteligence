from __future__ import annotations

import traceback
from pathlib import Path

import streamlit as st

from model import Predictor


@st.cache_resource
def get_predictor(weights_path: str, device: str, model_version: float) -> Predictor:
    _ = model_version
    return Predictor(weights_path=weights_path, device=device)


def render_squares(chars: list[str]) -> None:
    boxes = "".join(
        f"<div style='width:42px;height:42px;border:2px solid #b8bdc7;border-radius:8px;"
        f"display:flex;align-items:center;justify-content:center;font-size:22px;font-weight:600;"
        f"background:#ffffff;color:#1f2430;'>{ch if ch else '&nbsp;'}</div>"
        for ch in chars
    )
    html = (
        "<div style='display:flex;flex-wrap:wrap;gap:8px;margin:6px 0 10px 0;'>"
        f"{boxes}"
        "</div>"
    )
    st.markdown(html, unsafe_allow_html=True)


def show_error(e: Exception) -> None:
    if isinstance(e, FileNotFoundError):
        st.error(f"Файл весов не найден: {e}")
    elif isinstance(e, (ValueError, TypeError)):
        st.error(f"Ошибка параметров или формата весов: {e}")
    elif isinstance(e, RuntimeError):
        st.error(f"Ошибка выполнения модели (возможно проблема с устройством): {e}")
    else:
        st.error(f"Неожиданная ошибка: {e}")
        with st.expander("Подробности ошибки"):
            st.code(traceback.format_exc())


def main() -> None:
    st.set_page_config(page_title="Name Generator", page_icon="NG", layout="wide")

    st.title("Name Generator")
    st.caption("Веб-интерфейс для генерации имен через Predictor")

    default_weights_path = str(Path(__file__).with_name("weights.pt"))
    model_file = Path(__file__).with_name("model.py")
    model_version = model_file.stat().st_mtime if model_file.exists() else 0.0

    st.sidebar.header("Параметры модели")
    weights_path = st.sidebar.text_input("Путь к файлу весов", value=default_weights_path)
    device = st.sidebar.selectbox(
        "Устройство",
        options=["cpu", "cuda"],
        index=0,
        help="Выберите cpu, если не используете GPU.",
    )

    tab1, tab2 = st.tabs(["Сэмплирование", "Квадратики"])

    with tab1:
        st.subheader("Случайная генерация")
        col1, col2, col3 = st.columns(3)
        with col1:
            num_samples = st.number_input(
                "num_samples",
                min_value=0,
                max_value=1000,
                value=20,
                step=1,
                format="%d",
                key="num_samples",
            )
        with col2:
            seed_mode = st.checkbox("Использовать seed", value=True, key="seed_mode")
            seed = st.number_input(
                "seed",
                value=2,
                step=1,
                format="%d",
                disabled=not seed_mode,
                key="seed",
            )
        with col3:
            max_len = st.number_input(
                "max_len",
                min_value=1,
                max_value=1024,
                value=32,
                step=1,
                format="%d",
                key="max_len",
            )

        if st.button("Рассчитать", type="primary", use_container_width=True, key="sample_button"):
            data = {
                "num_samples": int(num_samples),
                "seed": int(seed) if seed_mode else None,
                "max_len": int(max_len),
            }

            try:
                with st.spinner("Генерация..."):
                    predictor = get_predictor(weights_path, device, model_version)
                    result = predictor.predict(data)

                st.success(f"Сгенерировано имен: {len(result)}")

                if not result:
                    st.info("Список результатов пуст (num_samples=0).")
                else:
                    rows = [{"N": i, "Name": name} for i, name in enumerate(result, start=1)]
                    st.dataframe(rows, use_container_width=True, hide_index=True)

                    output_text = "\n".join(result)
                    st.download_button(
                        "Скачать результат (.txt)",
                        data=output_text,
                        file_name="generated_names.txt",
                        mime="text/plain",
                    )
            except Exception as e:
                show_error(e)

    with tab2:
        st.subheader("Имя по шаблону из квадратиков")
        squares_count = st.number_input(
            "Количество квадратиков",
            min_value=1,
            max_value=32,
            value=8,
            step=1,
            format="%d",
            key="squares_count",
        )
        first_letter = st.text_input(
            "Первая буква",
            value="a",
            max_chars=1,
            key="first_letter",
            help="Введите первую букву имени, остальные символы заполнит модель.",
        )

        preview = [first_letter[:1].lower() if first_letter else ""] + [""] * (int(squares_count) - 1)
        st.caption("Входной шаблон:")
        render_squares(preview)

        if st.button("Рассчитать имя по шаблону", type="primary", use_container_width=True, key="fixed_button"):
            try:
                with st.spinner("Расчет наиболее вероятного имени..."):
                    predictor = get_predictor(weights_path, device, model_version)
                    best_name = predictor.predict_most_probable_name(
                        first_letter=first_letter,
                        length=int(squares_count),
                    )

                st.success("Наиболее вероятное имя найдено")
                st.write(f"**Имя:** `{best_name}`")
                st.caption("Результат:")
                render_squares(list(best_name))
            except Exception as e:
                show_error(e)

        st.caption("Ограничение: используются только латинские буквы a-z из словаря модели.")

    st.divider()
    st.caption("Выберите один из режимов выше и нажмите соответствующую кнопку расчета.")


if __name__ == "__main__":
    main()
