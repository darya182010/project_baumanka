import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.neighbors import NearestNeighbors
from sklearn.metrics import mean_squared_error, mean_absolute_error


# 1. Загружаем данные
ratings = pd.read_csv(
    "data/ml-100k/u.data",
    sep="\t",
    names=["user_id", "movie_id", "rating", "timestamp"]
)

# 2. Делим данные на обучение и тест
train, test = train_test_split(
    ratings,
    test_size=0.2,
    random_state=42
)

print("Обучающая выборка:", len(train))
print("Тестовая выборка:", len(test))


# 3. Создаём матрицу оценок
matrix = train.pivot_table(
    index="user_id",
    columns="movie_id",
    values="rating"
).fillna(0)

matrix = matrix.reindex(
    columns=ratings["movie_id"].unique(),
    fill_value=0
)

global_mean = train["rating"].mean()

# Средние оценки пользователей считаем только по обучающим данным
user_means = train.groupby("user_id")["rating"].mean()


# ==========================================
# МОДЕЛЬ 1. ОБЫЧНЫЙ KNN
# ==========================================

old_model = NearestNeighbors(
    metric="cosine",
    algorithm="brute"
)

old_model.fit(matrix)

old_predictions = []


# ==========================================
# МОДЕЛЬ 2. KNN С ЦЕНТРИРОВАНИЕМ И РЕГУЛЯРИЗАЦИЕЙ
# ==========================================

centered_matrix = matrix.copy()

for user_id in centered_matrix.index:
    rated = centered_matrix.loc[user_id] > 0
    centered_matrix.loc[user_id, rated] -= user_means[user_id]

new_model = NearestNeighbors(
    metric="cosine",
    algorithm="brute"
)

new_model.fit(centered_matrix)

new_predictions = []
fallback_count = 0


# ==========================================
# ПРОВЕРКА ОБЕИХ МОДЕЛЕЙ
# ==========================================

for user_id, user_test in test.groupby("user_id"):

    user_mean = user_means.get(user_id, global_mean)

    # Находим соседей для старой модели
    old_distances, old_indices = old_model.kneighbors(
        matrix.loc[[user_id]],
        n_neighbors=min(31, len(matrix))
    )

    old_neighbor_ids = matrix.index[old_indices[0]]
    old_similarities = 1 - old_distances[0]

    old_mask = old_neighbor_ids != user_id
    old_neighbor_ids = old_neighbor_ids[old_mask]
    old_similarities = old_similarities[old_mask]

    # Находим соседей для новой модели
    new_distances, new_indices = new_model.kneighbors(
        centered_matrix.loc[[user_id]],
        n_neighbors=min(31, len(matrix))
    )

    new_neighbor_ids = matrix.index[new_indices[0]]
    new_similarities = (1 - new_distances[0]).clip(min=0)

    new_mask = new_neighbor_ids != user_id
    new_neighbor_ids = new_neighbor_ids[new_mask]
    new_similarities = new_similarities[new_mask]

    for row in user_test.itertuples():

        movie_id = row.movie_id

        # ---------- СТАРАЯ МОДЕЛЬ ----------

        old_ratings = matrix.loc[old_neighbor_ids, movie_id]
        old_weights = old_similarities

        old_rated_mask = old_ratings > 0

        old_ratings = old_ratings[old_rated_mask]
        old_weights = old_weights[old_rated_mask]

        if len(old_ratings) > 0 and old_weights.sum() > 0:
            old_prediction = (
                (old_ratings * old_weights).sum()
                / old_weights.sum()
            )
        else:
            old_prediction = user_mean

        old_predictions.append(old_prediction)

        # ---------- НОВАЯ МОДЕЛЬ ----------

        neighbor_ratings = matrix.loc[new_neighbor_ids, movie_id]

        rated_mask = neighbor_ratings > 0

        relevant_ratings = neighbor_ratings[rated_mask]
        relevant_similarities = new_similarities[rated_mask]
        relevant_users = relevant_ratings.index

        # Если оценок недостаточно, используем среднее пользователя
        if (
            len(relevant_ratings) < 3
            or relevant_similarities.sum() == 0
        ):
            new_prediction = user_mean
            fallback_count += 1

        else:
            deviations = (
                relevant_ratings
                - user_means.loc[relevant_users]
            )

            new_prediction = user_mean + (
                (deviations * relevant_similarities).sum()
                / (relevant_similarities.sum() + 5)
            )

        new_predictions.append(new_prediction)


# ==========================================
# СРАВНЕНИЕ РЕЗУЛЬТАТОВ
# ==========================================

old_rmse = mean_squared_error(
    test["rating"], old_predictions
) ** 0.5

new_rmse = mean_squared_error(
    test["rating"], new_predictions
) ** 0.5

old_mae = mean_absolute_error(
    test["rating"], old_predictions
)

new_mae = mean_absolute_error(
    test["rating"], new_predictions
)

print("\n========== СРАВНЕНИЕ МОДЕЛЕЙ ==========")

print("\nОБЫЧНЫЙ KNN:")
print("RMSE:", round(old_rmse, 4))
print("MAE:", round(old_mae, 4))

print("\nУЛУЧШЕННЫЙ KNN:")
print("RMSE:", round(new_rmse, 4))
print("MAE:", round(new_mae, 4))

print("\nДополнительная информация:")
print("Проверено оценок:", len(test))
print("Использовано средних оценок вместо прогноза:", fallback_count)

if new_rmse < old_rmse:
    improvement = (old_rmse - new_rmse) / old_rmse * 100
    print("\nНовая модель лучше по RMSE на", round(improvement, 2), "%")
else:
    difference = (new_rmse - old_rmse) / old_rmse * 100
    print("\nНовая модель хуже по RMSE на", round(difference, 2), "%")