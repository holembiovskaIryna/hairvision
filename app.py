import base64
import random
from datetime import date, timedelta
from pathlib import Path

import pandas as pd
import streamlit as st
import streamlit.components.v1 as components

from database import create_booking, get_available_slots, get_service_info
from model import predict_hairstyle, preload

st.set_page_config(
    page_title="HairVision — AI Salon Website",
    page_icon="💇‍♀️",
    layout="wide",
)


def get_base64_image(image_path: str) -> str:
    path = Path(__file__).resolve().parent / image_path
    if not path.exists():
        return ""
    return base64.b64encode(path.read_bytes()).decode()


bg_base64 = get_base64_image("backround.jpg")
heart_base64 = get_base64_image("pinkheart.webp")


@st.cache_resource(show_spinner="Завантаження моделі CLIP...")
def load_clip_resources() -> bool:
    preload()
    return True


@st.cache_data(show_spinner=False)
def cached_predict(image_bytes: bytes):
    load_clip_resources()
    return predict_hairstyle(image_bytes)


def show_pink_hearts() -> None:
    """Запускає 65 рожевих сердечок по всьому екрану від лівого до правого краю."""
    hearts_items = []
    for _ in range(65):
        left = round(random.uniform(0.5, 96.5), 1)
        delay = round(random.uniform(0.0, 1.8), 2)
        duration = round(random.uniform(2.8, 4.8), 2)
        size = random.randint(24, 48)
        if heart_base64:
            hearts_items.append(
                f'<img src="data:image/webp;base64,{heart_base64}" '
                f'style="position:fixed; bottom:-60px; left:{left}vw; width:{size}px; height:auto; '
                f'pointer-events:none; user-select:none; mix-blend-mode:multiply; '
                f'animation: floatHeartsGlobal {duration}s ease-out {delay}s forwards;" />'
            )
        else:
            hearts_items.append(
                f'<div style="position:fixed; bottom:-60px; left:{left}vw; font-size:{size}px; '
                f'pointer-events:none; user-select:none; '
                f'animation: floatHeartsGlobal {duration}s ease-out {delay}s forwards;">🩷</div>'
            )

    html_content = "".join(hearts_items)
    components.html(
        f"""
        <script>
        (function() {{
            const parentDoc = window.parent.document;
            const oldOverlay = parentDoc.getElementById('pink-hearts-global-overlay');
            if (oldOverlay) oldOverlay.remove();

            if (!parentDoc.getElementById('pink-hearts-keyframes')) {{
                const style = parentDoc.createElement('style');
                style.id = 'pink-hearts-keyframes';
                style.innerHTML = `
                    @keyframes floatHeartsGlobal {{
                        0% {{ transform: translateY(0) scale(0.75) rotate(-12deg); opacity: 0; }}
                        12% {{ opacity: 0.95; }}
                        85% {{ opacity: 0.95; }}
                        100% {{ transform: translateY(-112vh) scale(1.2) rotate(16deg); opacity: 0; }}
                    }}
                `;
                parentDoc.head.appendChild(style);
            }}

            const overlay = parentDoc.createElement('div');
            overlay.id = 'pink-hearts-global-overlay';
            overlay.style.cssText = 'position:fixed; inset:0; width:100vw; height:100vh; pointer-events:none; z-index:999999; overflow:hidden;';
            overlay.innerHTML = `{html_content}`;
            parentDoc.body.appendChild(overlay);

            setTimeout(() => overlay.remove(), 7000);
        }})();
        </script>
        """,
        height=0,
        width=0,
    )


st.markdown(
    f"""
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&family=Playfair+Display:ital,wght@0,600;0,700;0,900;1,500&display=swap');

    /* Перебиваємо системну червону тему Streamlit на пудрово-рожеву */
    :root {{
        --primary-color: #F3C6CC !important;
    }}

    /* Фонове зображення на весь екран */
    .stApp {{
        background-image: url("data:image/jpeg;base64,{bg_base64}");
        background-size: cover;
        background-position: center top;
        background-attachment: fixed;
        font-family: 'Inter', sans-serif;
        color: #1F1B1C;
    }}

    /* Ховаємо системну панель Streamlit */
    header[data-testid="stHeader"],
    div[data-testid="stToolbar"],
    .stDeployButton {{
        display: none !important;
    }}

    /* Відступи контейнера */
    .block-container {{
        padding-top: 0.9rem !important;
        padding-bottom: 1rem !important;
        padding-left: 1.5% !important;
        padding-right: 1.5% !important;
        max-width: 100% !important;
    }}

    /* Верхні пігулки */
    .top-bar {{
        display: flex;
        justify-content: space-between;
        align-items: center;
        width: 100%;
        font-size: 0.72rem;
        font-weight: 700;
        letter-spacing: 0.08em;
        text-transform: uppercase;
        color: #231F20;
        margin-bottom: 0.5rem;
    }}
    .top-group-left {{
        display: flex;
        align-items: center;
        gap: 160px;
        margin-left: 110px;
    }}
    .top-group-right {{
        display: flex;
        align-items: center;
        gap: 65px;
        margin-right: 14px;
    }}
    .pill-badge {{
        background: rgba(255, 255, 255, 0.92);
        backdrop-filter: blur(10px);
        border: 1px solid rgba(182, 118, 124, 0.5);
        border-radius: 999px;
        padding: 5px 16px;
        display: inline-block;
        white-space: nowrap;
        box-shadow: 0 4px 12px rgba(0, 0, 0, 0.04);
    }}

    /* Лівий блок */
    .editorial-left {{
        font-family: 'Playfair Display', serif;
        font-size: 2.45rem;
        font-weight: 600;
        line-height: 1.05;
        color: #1F1B1C;
        margin-top: 235px;
        text-align: left;
        text-shadow: 0 2px 14px rgba(255, 255, 255, 0.95);
    }}
    .editorial-underline {{
        width: 185px;
        height: 2.5px;
        background: #B6767C;
        margin: 12px 0 14px 0;
    }}
    .editorial-sub {{
        font-family: 'Inter', sans-serif;
        font-size: 0.86rem;
        font-weight: 500;
        line-height: 1.5;
        color: #231F20;
        max-width: 265px;
        background: rgba(255, 255, 255, 0.85);
        padding: 12px 15px;
        border-radius: 16px;
        backdrop-filter: blur(8px);
        box-shadow: 0 6px 20px rgba(0, 0, 0, 0.04);
    }}

    /* Правий блок */
    .editorial-right {{
        font-family: 'Playfair Display', serif;
        font-size: 2.45rem;
        font-weight: 600;
        line-height: 1.05;
        color: #1F1B1C;
        text-align: right;
        margin-top: 235px;
        text-shadow: 0 2px 14px rgba(255, 255, 255, 0.95);
    }}
    .rate-card {{
        background: rgba(255, 255, 255, 0.86);
        backdrop-filter: blur(12px);
        border: 1px solid rgba(182, 118, 124, 0.35);
        border-radius: 22px;
        padding: 14px 18px;
        margin-top: 26px;
        margin-left: auto;
        margin-right: 0;
        max-width: 215px;
        color: #1F1B1C;
        text-align: center;
        box-shadow: 0 10px 28px rgba(0, 0, 0, 0.06);
    }}
    .rate-number {{
        font-family: 'Playfair Display', serif;
        font-size: 2.8rem;
        font-weight: 600;
        line-height: 1;
        margin-top: 8px;
        color: #1F1B1C;
        text-align: center;
    }}

    /* Центральна картка */
    div[data-testid="stVerticalBlockBorderWrapper"],
    div[data-testid="stLayoutWrapper"] > div[data-testid="stVerticalBlock"] {{
        background-color: rgba(255, 255, 255, 0.08) !important;
        backdrop-filter: blur(4px) !important;
        -webkit-backdrop-filter: blur(4px) !important;
        border-radius: 26px !important;
        border: 1.5px solid rgba(255, 255, 255, 0.72) !important;
        box-shadow: 0 14px 36px rgba(35, 31, 32, 0.08) !important;
        padding: 1.3rem 1.5rem !important;
        margin-top: 165px;
    }}

    /* Текст усередині прозорого боксу */
    div[data-testid="stVerticalBlockBorderWrapper"] label,
    div[data-testid="stVerticalBlockBorderWrapper"] h3 {{
        color: #141112 !important;
        font-weight: 600;
        text-shadow: 0 0 14px rgba(255, 255, 255, 1), 0 1px 4px rgba(255, 255, 255, 0.95);
    }}

    /* Вкладки: великі, максимально жирні (900), чорні у спокої та дуже ніжно-рожеві (#F3C6CC) при підсвічуванні */
    button[role="tab"] {{
        background: transparent !important;
        padding-bottom: 8px !important;
        border: none !important;
    }}
    button[role="tab"] p,
    button[role="tab"] span,
    button[role="tab"] div {{
        font-family: 'Playfair Display', serif !important;
        font-size: 1.48rem !important;
        font-weight: 900 !important;
        letter-spacing: 0.01em !important;
        color: #141112 !important;
        text-shadow: 0 0 12px rgba(255, 255, 255, 1) !important;
        transition: color 0.2s ease !important;
    }}
    button[role="tab"]:hover p,
    button[role="tab"]:hover span,
    button[role="tab"]:hover div,
    button[role="tab"][aria-selected="true"] p,
    button[role="tab"][aria-selected="true"] span,
    button[role="tab"][aria-selected="true"] div {{
        color: #F3C6CC !important;
        text-shadow: 0 1px 8px rgba(35, 31, 32, 0.35), 0 0 12px rgba(255, 255, 255, 0.9) !important;
    }}
    div[data-baseweb="tab-highlight"] {{
        background-color: #F3C6CC !important;
        height: 3.5px !important;
    }}
    div[data-baseweb="tab-border"] {{
        background-color: rgba(243, 198, 204, 0.45) !important;
    }}

    /* Поле завантаження файлу напівпрозоре */
    section[data-testid="stFileUploaderDropzone"] {{
        background-color: rgba(255, 255, 255, 0.65) !important;
        backdrop-filter: blur(5px);
        border-radius: 14px !important;
    }}

    /* Чергування плашок */
    .tag-light {{
        background-color: rgba(244, 228, 230, 0.90);
        color: #1F1B1C;
        padding: 9px 15px;
        border-radius: 10px;
        font-size: 0.86rem;
        font-weight: 500;
        margin-bottom: 8px;
    }}
    .tag-dark {{
        background-color: rgba(38, 35, 36, 0.90);
        color: #FFFFFF;
        padding: 9px 15px;
        border-radius: 10px;
        font-size: 0.86rem;
        font-weight: 400;
        margin-bottom: 8px;
    }}

    /* Кнопки */
    .stButton > button, div[data-testid="stFormSubmitButton"] > button {{
        background-color: #262324 !important;
        color: #FFFFFF !important;
        border-radius: 12px !important;
        border: none !important;
        padding: 0.55rem 1.2rem !important;
        font-weight: 500 !important;
        width: 100%;
        transition: all 0.2s ease;
    }}
    .stButton > button:hover, div[data-testid="stFormSubmitButton"] > button:hover {{
        background-color: #D4959B !important;
        color: #FFFFFF !important;
    }}

    /* Оверлей на весь екран, щоб сердечка літали по всій ширині, а не лише в центральній картці */
    .hearts-fullscreen-overlay {{
        position: fixed !important;
        inset: 0 !important;
        width: 100vw !important;
        height: 100vh !important;
        pointer-events: none !important;
        z-index: 999999 !important;
        overflow: hidden !important;
    }}

    @keyframes floatHeartsUp {{
        0% {{
            transform: translateY(0) scale(0.75) rotate(-12deg);
            opacity: 0;
        }}
        12% {{
            opacity: 0.95;
        }}
        85% {{
            opacity: 0.95;
        }}
        100% {{
            transform: translateY(-112vh) scale(1.2) rotate(16deg);
            opacity: 0;
        }}
    }}

    .floating-heart-img {{
        position: fixed;
        bottom: -60px;
        pointer-events: none;
        user-select: none;
        mix-blend-mode: multiply;
        animation-name: floatHeartsUp;
        animation-timing-function: ease-out;
        animation-fill-mode: forwards;
    }}
    </style>
    """,
    unsafe_allow_html=True,
)

# Верхня панель із таблетками
st.markdown(
    """
    <div class="top-bar">
        <div class="top-group-left">
            <span class="pill-badge">📍 LVIV • AI BEAUTY STUDIO</span>
            <span class="pill-badge">CLIP VISION AI</span>
        </div>
        <div class="top-group-right">
            <span class="pill-badge">ONLINE BOOKING</span>
            <span class="pill-badge">2026 EDITION</span>
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)

# 3-колонкова композиція
col_left, col_center, col_right = st.columns([1.15, 1.35, 1.15], gap="large")

with col_left:
    st.markdown(
        """
        <div class="editorial-left">
            Premium hair<br>styling
        </div>
        <div class="editorial-underline"></div>
        <div class="editorial-sub">
            Завантажте фото бажаної зачіски — нейромережа миттєво визначить техніку укладки та підбере вільний час у майстра.
        </div>
        """,
        unsafe_allow_html=True,
    )

with col_center:
    with st.container(border=True):
        st.markdown(
            """
            <div style="text-align: center; margin-bottom: 8px;">
                <span class="pill-badge" style="font-size: 0.74rem; background: rgba(255,255,255,0.92);">
                    ↗ HairVision AI Studio
                </span>
            </div>
            """,
            unsafe_allow_html=True,
        )

        tab_client, tab_admin = st.tabs(["Запис за фото", "Кабінет адміністратора"])

        with tab_client:
            uploaded_file = st.file_uploader(
                "Оберіть референс зачіски (JPG, PNG, WEBP)",
                type=["jpg", "jpeg", "png", "webp"],
                label_visibility="collapsed",
            )

            if uploaded_file is None:
                st.markdown(
                    """
                    <h3 style="font-family: 'Playfair Display', serif; font-size: 1.35rem; margin: 10px 0 12px 0;">
                        Як працює підбір
                    </h3>
                    <div class="tag-light">✦ Завантаження фото-референсу</div>
                    <div class="tag-dark">✦ Розпізнавання стилю моделлю CLIP</div>
                    <div class="tag-light">✦ Підбір майстра та розрахунок вартості</div>
                    <div class="tag-dark">✦ Миттєве бронювання вільного вікна</div>
                    """,
                    unsafe_allow_html=True,
                )
            else:
                st.image(uploaded_file, use_container_width=True)

                load_clip_resources()
                with st.spinner("Аналізуємо структуру зачіски..."):
                    result = cached_predict(uploaded_file.getvalue())

                probs_df = pd.DataFrame(
                    {
                        "Категорія": list(result["probabilities"].keys()),
                        "Впевненість (%)": [
                            round(v * 100, 1) for v in result["probabilities"].values()
                        ],
                    }
                ).set_index("Категорія")

                if result["status"] != "ok":
                    st.error(
                        f"{result['message']} "
                        f"(найближчий варіант: {result['best_guess']} — {result['confidence']:.0%}). "
                        "Спробуйте інше фото."
                    )
                    with st.expander("Розподіл ймовірностей по класах"):
                        st.bar_chart(probs_df, color="#D4959B")
                else:
                    class_id = result["class_id"]
                    confidence = result["confidence"] * 100

                    st.markdown(
                        f"""
                        <div class="tag-light">
                            ✦ Категорія: <b>{result['name']}</b> • Впевненість: <b>{confidence:.1f}%</b>
                        </div>
                        """,
                        unsafe_allow_html=True,
                    )
                    st.caption("Ймовірності по класах (%)")
                    st.bar_chart(probs_df, color="#D4959B")

                    # БЛОК ВІКИ (База знань + форма бронювання)
                    service = get_service_info(class_id)
                    if service:
                        st.markdown(
                            f"""
                            <h3 style="font-family: 'Playfair Display', serif; margin: 8px 0 10px 0;">
                                {result['name']} ({confidence:.0f}%)
                            </h3>
                            <div class="tag-light">✦ Послуга: <b>{service['procedure_name']}</b></div>
                            <div class="tag-dark">✦ Майстер: {service['master']}</div>
                            <div class="tag-light">✦ Тривалість: {service['duration_min']} хв</div>
                            <div class="tag-dark">✦ Вартість: <b>{service['price_uah']} грн</b></div>
                            """,
                            unsafe_allow_html=True,
                        )

                        selected_date = st.date_input(
                            "Дата візиту",
                            min_value=date.today(),
                            value=date.today() + timedelta(days=1),
                        )
                        date_str = selected_date.strftime("%Y-%m-%d")
                        slots = get_available_slots(date_str, class_id)

                        if not slots:
                            st.warning("На цю дату вільних вікон немає.")
                        else:
                            with st.form("booking_form"):
                                selected_time = st.selectbox("Вільний час", slots)
                                client_name = st.text_input("Ваше ім'я", placeholder="Наприклад, Вікторія")
                                client_phone = st.text_input("Телефон", placeholder="+380...")
                                submitted = st.form_submit_button("Записатися на процедуру")

                                if submitted:
                                    try:
                                        ticket = create_booking(
                                            client_name=client_name,
                                            client_phone=client_phone,
                                            hairstyle=class_id,
                                            booking_date=date_str,
                                            start_time=selected_time,
                                        )
                                        show_pink_hearts()
                                        st.success(f"Запис #{ticket['booking_id']} підтверджено!")
                                        st.markdown(
                                            f"""
                                            <div class="tag-dark">
                                                Талон #{ticket['booking_id']} • {ticket['client_name']}<br>
                                                {ticket['booking_date']} о {ticket['start_time']}–{ticket['end_time']} • {ticket['price_uah']} грн
                                            </div>
                                            """,
                                            unsafe_allow_html=True,
                                        )
                                    except ValueError as e:
                                        st.error(str(e))

        with tab_admin:
            st.info("Тут буде таблиця записів та графіки точності моделі (додасть Марія).")

with col_right:
    st.markdown(
        """
        <div class="editorial-right">
            salon<br>website
        </div>
        <div class="rate-card">
            <div style="color:#B6767C; font-size:1.15rem; font-weight:700;">✳</div>
            <div style="font-weight:700; font-size:0.95rem; margin-top:2px;">Client Rate</div>
            <div style="font-size:0.74rem; color:#4A3F41; line-height:1.35; margin-top:4px;">
                Точний підбір зачіски за фото менш ніж за 5 секунд
            </div>
            <div class="rate-number">4,9</div>
        </div>
        """,
        unsafe_allow_html=True,
    )