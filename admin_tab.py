import re
from pathlib import Path

import pandas as pd
import streamlit as st

from database import get_all_bookings, delete_booking


# Шлях до папки з результатами аналітики
BASE_DIR = Path(__file__).resolve().parent
REPORT_DIR = BASE_DIR / "report"


# --------------------------------------------------
# СТИЛІ АДМІНПАНЕЛІ
# --------------------------------------------------

def admin_styles():
    st.markdown(
        """
        <style>
        .admin-title {
            font-family: 'Playfair Display', serif;
            font-size: 2rem;
            font-weight: 700;
            color: #1F1B1C !important;
            text-align: center;
            margin-bottom: 5px;
        }

        .admin-subtitle {
            font-family: 'Inter', sans-serif;
            color: #4A3F41 !important;
            text-align: center;
            font-size: 0.9rem;
            margin-bottom: 25px;
        }

        .admin-section {
            font-family: 'Playfair Display', serif;
            font-size: 1.35rem;
            font-weight: 700;
            color: #1F1B1C !important;
            margin-top: 15px;
            margin-bottom: 10px;
        }

        .admin-note {
            background: rgba(255,255,255,0.92);
            border: 1px solid rgba(182,118,124,0.4);
            border-radius: 14px;
            padding: 12px 16px;
            color: #292224 !important;
            font-family: 'Inter', sans-serif;
            margin-bottom: 15px;
        }

        div[data-testid="stMetric"] {
            background: rgba(255,255,255,0.92) !important;
            border: 1px solid rgba(182,118,124,0.4);
            border-radius: 16px;
            padding: 15px;
            box-shadow: 0 5px 18px rgba(35,31,32,0.05);
        }

        div[data-testid="stMetric"] label,
        div[data-testid="stMetric"] [data-testid="stMetricLabel"],
        div[data-testid="stMetric"] [data-testid="stMetricValue"],
        div[data-testid="stMetric"] [data-testid="stMetricDelta"] {
            color: #241F20 !important;
        }

        /* Читабельний текст у полях, фільтрах і списках */
        div[data-testid="stTextInput"] input,
        div[data-testid="stDateInput"] input,
        div[data-testid="stNumberInput"] input,
        div[data-testid="stSelectbox"] div[data-baseweb="select"] *,
        div[data-testid="stMultiSelect"] div[data-baseweb="select"] *,
        div[data-testid="stTextArea"] textarea {
            color: #211C1D !important;
            -webkit-text-fill-color: #211C1D !important;
        }

        div[data-testid="stTextInput"] input,
        div[data-testid="stDateInput"] input,
        div[data-testid="stNumberInput"] input,
        div[data-testid="stTextArea"] textarea,
        div[data-testid="stSelectbox"] div[data-baseweb="select"] > div,
        div[data-testid="stMultiSelect"] div[data-baseweb="select"] > div {
            background-color: rgba(255,255,255,0.96) !important;
            border-color: rgba(120,95,99,0.45) !important;
        }

        div[role="listbox"],
        div[role="listbox"] *,
        li[role="option"],
        li[role="option"] * {
            color: #211C1D !important;
            background-color: #FFFFFF !important;
        }

        li[role="option"]:hover,
        li[role="option"][aria-selected="true"] {
            background-color: #F8E8EA !important;
        }

        div[data-testid="stTextInput"] input::placeholder,
        div[data-testid="stTextArea"] textarea::placeholder {
            color: #65585B !important;
            -webkit-text-fill-color: #65585B !important;
            opacity: 1 !important;
        }

        div[data-testid="stExpander"] summary,
        div[data-testid="stExpander"] summary *,
        div[data-testid="stCheckbox"] label,
        div[data-testid="stCheckbox"] label *,
        div[data-testid="stRadio"] label,
        div[data-testid="stRadio"] label *,
        div[data-testid="stCaptionContainer"] * {
            color: #211C1D !important;
        }

        div[data-testid="stDataFrame"] {
            background: rgba(255,255,255,0.96) !important;
            border-radius: 10px;
        }

        /* Темний текст на світлому тлі для звичайних кнопок */
        div[data-testid="stButton"] button {
            color: #FFFFFF !important;
        }

        div[data-testid="stButton"] button p {
            color: #FFFFFF !important;
        }
        </style>
        """,
        unsafe_allow_html=True
    )


# --------------------------------------------------
# ЗАВАНТАЖЕННЯ ЗАПИСІВ
# --------------------------------------------------

def load_bookings():
    bookings = get_all_bookings()
    return pd.DataFrame(bookings)


# --------------------------------------------------
# ТАБЛИЦЯ ЗАПИСІВ КЛІЄНТІВ
# --------------------------------------------------

def bookings_section():
    st.markdown(
        '<div class="admin-section">✦ Записи клієнтів</div>',
        unsafe_allow_html=True
    )

    try:
        df = load_bookings()
    except Exception as error:
        st.error(f"Не вдалося завантажити записи: {error}")
        return

    if df.empty:
        st.markdown(
            '<div class="admin-note">Поки що записів немає. '
            'Нові записи з\'являться тут після бронювання процедури.</div>',
            unsafe_allow_html=True
        )
        return

    # Пошук
    search = st.text_input(
        "⌕ Пошук клієнта",
        placeholder="Введіть ім'я, телефон, зачіску або дату...",
        key="admin_booking_search"
    )

    filtered_df = df.copy()

    if search:
        mask = filtered_df.astype(str).apply(
            lambda column: column.str.contains(
                search,
                case=False,
                na=False,
                regex=False
            )
        ).any(axis=1)
        filtered_df = filtered_df[mask]

    # Фільтри
    with st.expander("✦ Фільтри записів", expanded=False):
        col1, col2, col3 = st.columns(3)

        if "master" in df.columns:
            masters = sorted(df["master"].dropna().astype(str).unique())
            with col1:
                selected_masters = st.multiselect("Майстер", masters)
            if selected_masters:
                filtered_df = filtered_df[
                    filtered_df["master"].astype(str).isin(selected_masters)
                ]

        if "hairstyle_name" in df.columns:
            hairstyles = sorted(
                df["hairstyle_name"].dropna().astype(str).unique()
            )
            with col2:
                selected_hairstyles = st.multiselect("Зачіска", hairstyles)
            if selected_hairstyles:
                filtered_df = filtered_df[
                    filtered_df["hairstyle_name"].astype(str).isin(
                        selected_hairstyles
                    )
                ]

        if "booking_date" in df.columns:
            dates = sorted(df["booking_date"].dropna().astype(str).unique())
            with col3:
                selected_dates = st.multiselect("Дата запису", dates)
            if selected_dates:
                filtered_df = filtered_df[
                    filtered_df["booking_date"].astype(str).isin(selected_dates)
                ]

    # Статистика для поточного результату пошуку/фільтрації
    total_bookings = len(filtered_df)

    total_revenue = 0
    if "price_uah" in filtered_df.columns:
        total_revenue = pd.to_numeric(
            filtered_df["price_uah"],
            errors="coerce"
        ).sum()

    col1, col2 = st.columns(2)
    col1.metric("Кількість записів", total_bookings)
    col2.metric(
        "Сума записів",
        f"{total_revenue:,.0f} грн".replace(",", " ")
    )

    # Зручні назви колонок
    column_names = {
        "id": "№",
        "client_name": "Клієнт",
        "client_phone": "Телефон",
        "hairstyle_name": "Зачіска",
        "procedure_name": "Процедура",
        "master": "Майстер",
        "booking_date": "Дата",
        "start_time": "Початок",
        "end_time": "Завершення",
        "duration_min": "Тривалість (хв)",
        "price_uah": "Вартість (грн)",
        "created_at": "Створено"
    }

    display_df = filtered_df.rename(columns=column_names)

    st.dataframe(
        display_df,
        width="stretch",
        hide_index=True
    )

    st.caption(f"Показано {len(filtered_df)} із {len(df)} записів")

    # --------------------------------------------------
    # ВИДАЛЕННЯ ЗАПИСУ
    # --------------------------------------------------
    st.markdown(
        '<div class="admin-section">✦ Керування записами</div>',
        unsafe_allow_html=True
    )

    if filtered_df.empty:
        st.info("За вибраними умовами немає записів для видалення.")
        return

    # Формуємо зрозумілі підписи, але видаляємо саме за унікальним ID.
    booking_ids = filtered_df["id"].astype(int).tolist()
    booking_labels = {
        int(row["id"]): (
            f"№{int(row['id'])} — {row.get('client_name', 'Клієнт')} | "
            f"{row.get('booking_date', '')} о {row.get('start_time', '')} | "
            f"{row.get('hairstyle_name', '')}"
        )
        for _, row in filtered_df.iterrows()
    }

    selected_booking_id = st.selectbox(
        "Оберіть запис, який потрібно видалити",
        options=booking_ids,
        format_func=lambda booking_id: booking_labels[booking_id],
        key="admin_booking_to_delete"
    )

    confirm_delete = st.checkbox(
        "Я підтверджую, що хочу видалити цей запис",
        key=f"admin_confirm_delete_{selected_booking_id}"
    )

    if st.button(
        "Видалити запис",
        type="primary",
        disabled=not confirm_delete,
        key="admin_delete_booking_button"
    ):
        try:
            deleted = delete_booking(int(selected_booking_id))
            if deleted:
                st.success(
                    f"Запис №{selected_booking_id} успішно видалено."
                )
                st.rerun()
            else:
                st.warning(
                    "Запис не знайдено. Можливо, його вже видалили."
                )
                st.rerun()
        except Exception as error:
            st.error(f"Не вдалося видалити запис: {error}")


# --------------------------------------------------
# АНАЛІТИКА МОДЕЛІ CLIP
# --------------------------------------------------

def analytics_section():
    st.markdown(
        '<div class="admin-section">✦ Аналітика моделі CLIP</div>',
        unsafe_allow_html=True
    )

    metrics_path = REPORT_DIR / "metrics.txt"
    matrix_path = REPORT_DIR / "confusion_matrix.png"
    predictions_path = REPORT_DIR / "predictions.csv"

    if not metrics_path.exists():
        st.warning(
            "Результати оцінювання ще не знайдено. "
            "Спочатку потрібно запустити evaluate.py."
        )
        return

    try:
        metrics_text = metrics_path.read_text(encoding="utf-8")
    except Exception as error:
        st.error(f"Не вдалося прочитати метрики: {error}")
        return

    count_match = re.search(
        r"Кількість фото:\s*(\d+)",
        metrics_text
    )

    accuracy_match = re.search(
        r"Accuracy:\s*([0-9]*\.?[0-9]+)",
        metrics_text
    )

    weighted_match = re.search(
        r"weighted avg\s+([0-9.]+)\s+([0-9.]+)\s+([0-9.]+)",
        metrics_text
    )

    count = count_match.group(1) if count_match else "—"

    accuracy = (
        f"{float(accuracy_match.group(1)) * 100:.1f}%"
        if accuracy_match else "—"
    )

    if weighted_match:
        precision = f"{float(weighted_match.group(1)) * 100:.1f}%"
        recall = f"{float(weighted_match.group(2)) * 100:.1f}%"
        f1 = f"{float(weighted_match.group(3)) * 100:.1f}%"
    else:
        precision = recall = f1 = "—"

    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Accuracy", accuracy)
    col2.metric("Precision", precision)
    col3.metric("Recall", recall)
    col4.metric("F1-score", f1)

    st.caption(f"Кількість тестових фотографій: {count}")

    st.markdown(
        '<div class="admin-section">Матриця невідповідностей</div>',
        unsafe_allow_html=True
    )

    if matrix_path.exists():
        st.image(
            str(matrix_path),
            caption="Confusion Matrix — результати класифікації зачісок",
            width="stretch"
        )
    else:
        st.warning("Файл confusion_matrix.png не знайдено.")

    with st.expander("Детальний звіт класифікації"):
        st.code(metrics_text)

    if predictions_path.exists():
        with st.expander("Результати розпізнавання фотографій"):
            try:
                predictions = pd.read_csv(predictions_path)
                st.dataframe(
                    predictions,
                    width="stretch",
                    hide_index=True
                )
            except Exception as error:
                st.error(
                    f"Не вдалося відкрити predictions.csv: {error}"
                )


# --------------------------------------------------
# ГОЛОВНА ФУНКЦІЯ АДМІНПАНЕЛІ
# --------------------------------------------------

def render_admin_tab():
    admin_styles()

    st.markdown(
        '<div class="admin-title">Кабінет адміністратора</div>',
        unsafe_allow_html=True
    )

    st.markdown(
        '<div class="admin-subtitle">'
        'HAIRVISION • AI BEAUTY STUDIO • ADMIN PANEL'
        '</div>',
        unsafe_allow_html=True
    )

    bookings_section()

    st.markdown("---")

    analytics_section()
