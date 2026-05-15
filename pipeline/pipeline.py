import sys
import pandas as pd
print("Arguments: ", sys.argv)
month = int(sys.argv[1])
df = pd.DataFrame({"day": [1, 2], "number_of_passengers": [3, 4]})
df['month'] = month
df.to_parquet(f"output_day_{sys.argv[1]}.parquet")