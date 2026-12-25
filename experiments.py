import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.neighbors import NearestNeighbors
from sklearn.metrics import mean_squared_error

# Загружаем данные
ratings = pd.read_csv(
    "data/ml-100k/u.data",
    sep="\t",
    names=["user_id", "movie_id", "rating", "timestamp"]
)

# Делим данные
train, test = train_test_split(
    ratings,
    test_size=0.2,
    random_state=42
)

# Создаём матрицу оценок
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

# Проверяем разные значения K
for k in [200, 300, 400, 500]:

    model = NearestNeighbors(
        metric="cosine",
        algorithm="brute"
    )

    model.fit(matrix)

    predictions = []

    for user_id, user_test in test.groupby("user_id"):

        distances, indices = model.kneighbors(
            matrix.loc[[user_id]],
            n_neighbors=k + 1
        )

        neighbor_ids = matrix.index[indices[0]]
        similarities = 1 - distances[0]

        mask = neighbor_ids != user_id
        neighbor_ids = neighbor_ids[mask]
        similarities = similarities[mask]

        for row in user_test.itertuples():

            movie_id = row.movie_id

            neighbor_ratings = matrix.loc[
                neighbor_ids, movie_id
            ]

            rated_mask = neighbor_ratings > 0

            ratings_from_neighbors = neighbor_ratings[rated_mask]
            weights = similarities[rated_mask]

            if len(ratings_from_neighbors) > 0 and weights.sum() > 0:
                prediction = (
                    ratings_from_neighbors * weights
                ).sum() / weights.sum()
            else:
                prediction = matrix.loc[user_id].mean()

                if prediction == 0:
                    prediction = global_mean

            predictions.append(prediction)

    rmse = mean_squared_error(
        test["rating"],
        predictions
    ) ** 0.5

    print(f"K = {k}, RMSE = {rmse:.4f}")