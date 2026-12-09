import pandas as pd

file = pd.read_csv("cleaned_indian_property_2.csv")

#print(file.isnull().sum().sum())

#print((file.isnull().mean() * 100).sort_values(ascending=False))

'''total_cells = file.size  # total cells in the dataframe
total_missing = file.isnull().sum().sum()  # total missing
clean_percent = ((total_cells - total_missing) / total_cells) * 100

print(f"Dataset is {clean_percent:.2f}% clean")
'''

print(file['locality'].info())