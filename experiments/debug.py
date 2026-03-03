import pandas as pd

print("Loading users...")
users = pd.read_csv("data/raw/users.csv")
print(f"Users shape: {users.shape}")
print("Users head:")
print(users.head(2))

print("\nLoading stats...")
stats = pd.read_csv("data/raw/user_order_stats.csv")
print(f"Stats shape: {stats.shape}")
print("Stats head:")
print(stats.head(2))

# Check for duplicates before merge!
u_dupes = users['user_id'].duplicated().sum()
s_dupes = stats['user_id'].duplicated().sum()
print(f"\nDuplicates in users: {u_dupes}")
print(f"Duplicates in stats: {s_dupes}")
