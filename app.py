import streamlit as st
from model import MovieRecommender

st.set_page_config(
    page_title="КиноГид",
    page_icon="🎬",
    layout="wide"
)

st.markdown("""
<style>
    .stApp {
        background-color: #111318;
    }
    h1, h2, h3, p {
        color: #ffffff;
    }
    .movie-card {
        background-color: #20232b;
        padding: 18px;
        border-radius: 12px;
        margin-bottom: 10px;
    }
</style>
""", unsafe_allow_html=True)


@st.cache_resource
def load_recommender():
    return MovieRecommender()


st.title("🎬 КиноГид")
st.subheader("Персональные рекомендации фильмов")

st.write(
    "Подберите фильмы на основе предпочтений "
    "пользователей со схожими вкусами."
)

st.divider()

try:
    with st.spinner("Загружаем рекомендательную модель..."):
        recommender = load_recommender()

    st.success("Модель успешно загружена!")

except Exception as error:
    st.error(f"Ошибка загрузки модели: {error}")
    st.stop()


user_ids = recommender.user_movie_matrix.index.tolist()

selected_user = st.selectbox(
    "Выберите пользователя:",
    user_ids,
    index=user_ids.index(1) if 1 in user_ids else 0
)

st.caption(
    "Демонстрация проводится на данных открытого датасета MovieLens 100K."
)

if st.button("Подобрать фильмы", type="primary"):

    with st.spinner("Анализируем предпочтения и формируем рекомендации..."):
        recommendations = recommender.recommend(
            user_id=selected_user,
            n=10
        )

    if recommendations.empty:
        st.warning("Не удалось сформировать рекомендации.")

    else:
        st.subheader(
            f"Рекомендации для пользователя №{selected_user}"
        )

        for index, row in recommendations.iterrows():
            rating = float(row["predicted_rating"])

            st.markdown(
                f"""
                <div class="movie-card">
                    <h3>{index + 1}. {row['title']}</h3>
                    <p>
                        Прогнозируемая оценка:
                        <b>{rating:.2f} / 5</b>
                    </p>
                </div>
                """,
                unsafe_allow_html=True
            )

        st.caption(
            "Оценки являются прогнозами модели, "
            "а не реальными оценками пользователей."
        )