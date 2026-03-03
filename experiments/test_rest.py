import pandas as pd
res = pd.read_csv("data/raw/restaurants.csv")
cart = pd.read_csv("data/raw/cart_sessions.csv")
print("res.csv rest ids:")
print(res['restaurant_id'].head())

print("cart.csv rest ids:")
print(cart['restaurant_id'].head())

print("Is 20320607 in res.csv? ", 20320607 in res['restaurant_id'].values)

