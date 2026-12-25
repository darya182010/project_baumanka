import pandas as pd
from sklearn.neighbors import NearestNeighbors


class MovieRecommender:

    def __init__(self):
        # Загружаем оценки
        self.ratings = pd.read_csv(
            "data/ml-100k/u.data",
            sep="\t",
            names=["user_id", "movie_id", "rating", "timestamp"]
        )

        # Загружаем названия фильмов
        self.movies = pd.read_csv(
            "data/ml-100k/u.item",
            sep="|",
            encoding="latin-1",
            header=None,
            usecols=[0, 1],
            names=["movie_id", "title"]
        )

        # Создаём матрицу оценок
        self.user_movie_matrix = self.ratings.pivot_table(
            index="user_id",
            columns="movie_id",
            values="rating"
        ).fillna(0)

        # Считаем среднюю оценку каждого пользователя
        self.user_means = self.ratings.groupby(
            "user_id"
        )["rating"].mean()

        # Центрируем оценки относительно среднего пользователя
        centered_matrix = self.user_movie_matrix.copy()

        for user_id in centered_matrix.index:
            rated = centered_matrix.loc[user_id] > 0
            centered_matrix.loc[user_id, rated] -= self.user_means[user_id]

        # Ищем похожих пользователей по их предпочтениям
        self.model = NearestNeighbors(
            metric="cosine",
            algorithm="brute"
        )

        self.model.fit(centered_matrix)
        self.centered_matrix = centered_matrix

    def recommend(self, user_id, n=10):

        if user_id not in self.user_movie_matrix.index:
            print("Такого пользователя нет в базе.")
            return pd.DataFrame()

        user_index = self.user_movie_matrix.index.get_loc(user_id)

        # Находим 30 ближайших пользователей
        k = min(31, len(self.user_movie_matrix))

        distances, indices = self.model.kneighbors(
            self.centered_matrix.iloc[[user_index]],
            n_neighbors=k
        )

        similarities = 1 - distances[0]

        # Исключаем самого пользователя
        neighbor_ids = self.user_movie_matrix.index[indices[0][1:]]
        similarities = similarities[1:]

        # Учитываем только положительное сходство
        similarities = similarities.clip(min=0)

        user_mean = self.user_means[user_id]

        # Получаем оценки соседей
        neighbors = self.user_movie_matrix.loc[neighbor_ids]

        predictions = {}

        for movie_id in self.user_movie_matrix.columns:

            # Не рекомендуем уже оценённые фильмы
            if self.user_movie_matrix.loc[user_id, movie_id] > 0:
                continue

            # Выбираем соседей, которые смотрели этот фильм
            movie_ratings = neighbors[movie_id]
            mask = movie_ratings > 0

            if not mask.any():
                continue

            relevant_ratings = movie_ratings[mask]
            relevant_similarities = similarities[mask.values]
            relevant_users = relevant_ratings.index

            # Не учитываем фильмы, которые оценили менее
            # трёх похожих пользователей
            if len(relevant_ratings) < 3:
                continue

            # Считаем отклонение от обычной оценки соседей
            deviations = (
                relevant_ratings
                - self.user_means.loc[relevant_users]
            )

            denominator = relevant_similarities.sum()

            if denominator == 0:
                continue

            # Регуляризация: уменьшаем влияние малого количества оценок
            prediction = user_mean + (
                (deviations * relevant_similarities).sum()
                / (denominator + 5)
            )

            predictions[movie_id] = prediction

        if not predictions:
            return pd.DataFrame(
                columns=["title", "predicted_rating"]
            )

        scores = pd.Series(predictions)

        print("\nПроверка прогнозов:")
        print("Минимальная оценка:", round(scores.min(), 2))
        print("Максимальная оценка:", round(scores.max(), 2))
        print("Средняя оценка:", round(scores.mean(), 2))
        print("Оценок выше 5:", (scores > 5).sum())
        print("Оценок ниже 1:", (scores < 1).sum())

        recommendations = scores.sort_values(
            ascending=False
        ).head(n)

        result = recommendations.reset_index()
        result.columns = ["movie_id", "predicted_rating"]

        result = result.merge(
            self.movies,
            on="movie_id"
        )

        return result[["title", "predicted_rating"]]