from model import MovieRecommender

recommender = MovieRecommender()

print("\nРекомендации для пользователя №1:")
recommendations_1 = recommender.recommend(user_id=1, n=10)
print(recommendations_1)

print("\nРекомендации для пользователя №2:")
recommendations_2 = recommender.recommend(user_id=2, n=10)
print(recommendations_2)