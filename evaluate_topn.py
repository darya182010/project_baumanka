import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.neighbors import NearestNeighbors


# 1. Загружаем данные
ratings = pd.read_csv(
    "data/ml-100k/u.data",
    sep="\t",
    names=["user_id", "movie_id", "rating", "timestamp"]
)

# 2. Делим данные на обучающую и тестовую выборки
train, test = train_test_split(
    ratings,
    test_size=0.2,
    random_state=42
)

# 3. Создаём матрицу оценок только на обучающей выборке
matrix = train.pivot_table(
    index="user_id",
    columns="movie_id",
    values="rating"
).fillna(0)

user_means = train.groupby("user_id")["rating"].mean()
movie_means = train.groupby("movie_id")["rating"].mean()

# Средние оценки в том же порядке, что и строки матрицы
user_mean_array = user_means.reindex(matrix.index).values
movie_mean_array = movie_means.reindex(
    matrix.columns
).fillna(train["rating"].mean()).values

# 4. Центрируем оценки пользователей
centered = matrix.copy()

for user_id in centered.index:
    rated = centered.loc[user_id] > 0
    centered.loc[user_id, rated] -= user_means[user_id]

# 5. Обучаем KNN
model = NearestNeighbors(
    metric="cosine",
    algorithm="brute"
)

model.fit(centered)

# 6. Подготавливаем тестовые фильмы,
# которым пользователи поставили 4 или 5
relevant = (
    test[test["rating"] >= 4]
    .groupby("user_id")["movie_id"]
    .apply(set)
    .to_dict()
)

# 7. Генерируем рекомендации
k = min(31, len(matrix))

distances, indices = model.kneighbors(
    centered,
    n_neighbors=k
)

matrix_values = matrix.values
recommendation_lists = {}

for user_position, user_id in enumerate(matrix.index):

    # Находим похожих пользователей
    neighbor_positions = indices[user_position]
    similarities = 1 - distances[user_position]

    # Исключаем самого пользователя
    mask = neighbor_positions != user_position

    neighbor_positions = neighbor_positions[mask]
    similarities = similarities[mask]

    # Оставляем только положительное сходство
    positive = similarities > 0
    neighbor_positions = neighbor_positions[positive]
    similarities = similarities[positive]

    neighbor_ratings = matrix_values[neighbor_positions]
    neighbor_means = user_mean_array[neighbor_positions]

    # Фильмы, которые пользователь ещё не оценивал
    user_ratings = matrix_values[user_position]
    candidate_positions = np.where(user_ratings == 0)[0]

    predictions = []

    for movie_position in candidate_positions:

        # Оценки соседей для данного фильма
        ratings_for_movie = neighbor_ratings[:, movie_position]
        rated_mask = ratings_for_movie > 0

        if rated_mask.sum() >= 3:

            relevant_ratings = ratings_for_movie[rated_mask]
            relevant_similarities = similarities[rated_mask]
            relevant_means = neighbor_means[rated_mask]

            deviations = relevant_ratings - relevant_means

            prediction = user_mean_array[user_position] + (
                np.sum(deviations * relevant_similarities)
                / (np.sum(relevant_similarities) + 5)
            )

        else:
            # Если оценок похожих пользователей недостаточно,
            # используем среднюю оценку самого пользователя
            prediction = user_mean_array[user_position]

        predictions.append(prediction)

    predictions = np.clip(predictions, 1, 5)

    # При одинаковых прогнозах учитываем среднюю популярность фильма
    movie_popularity = movie_mean_array[candidate_positions]

    order = np.lexsort((
        matrix.columns.values[candidate_positions],
        movie_popularity,
        predictions
    ))[::-1]

    top_positions = candidate_positions[order[:10]]

    recommendation_lists[user_id] = set(
        matrix.columns.values[top_positions]
    )


# 8. Считаем метрики качества
precisions = []
recalls = []
hits = []

users_with_relevant = 0

for user_id, recommendations in recommendation_lists.items():

    true_movies = relevant.get(user_id, set())

    # Сколько действительно понравившихся фильмов попало в топ-10
    found = len(recommendations & true_movies)

    precisions.append(found / 10)

    hits.append(1 if found > 0 else 0)

    if len(true_movies) > 0:
        recalls.append(found / len(true_movies))
        users_with_relevant += 1


precision_at_10 = np.mean(precisions)
recall_at_10 = np.mean(recalls) if recalls else 0
hit_rate_at_10 = np.mean(hits)

print("\n========== ОЦЕНКА ТОП-10 РЕКОМЕНДАЦИЙ ==========")

print(f"Пользователей проверено: {len(recommendation_lists)}")
print(f"Пользователей с понравившимися фильмами в тесте: {users_with_relevant}")

print(f"\nPrecision@10: {precision_at_10:.4f}")
print(f"Recall@10: {recall_at_10:.4f}")
print(f"HitRate@10: {hit_rate_at_10:.4f}")

print("\n========== В ПРОЦЕНТАХ ==========")

print(f"Precision@10: {precision_at_10 * 100:.2f}%")
print(f"Recall@10: {recall_at_10 * 100:.2f}%")
print(f"HitRate@10: {hit_rate_at_10 * 100:.2f}%")