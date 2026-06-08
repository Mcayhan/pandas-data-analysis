import pandas as pd
import matplotlib.pyplot as plt
import numpy as np

print("=== PANDAS DATA MANIPULATION ===")

# Question 1: Load the dataset using Pandas
# Adding column names since the original dataset lacks a header row
column_names = ['Age', 'Gender', 'Total_Bilirubin', 'Direct_Bilirubin',
                'Alkaline_Phosphotase', 'Alamine_Aminotransferase',
                'Aspartate_Aminotransferase', 'Total_Proteins',
                'Albumin', 'Albumin_and_Globulin_Ratio', 'Dataset']

df = pd.read_csv('Indian Liver Patient Dataset (ILPD)_1_new.csv', header=None, names=column_names)

# Question 2: Display the first 8, 12 and 25 rows separately
print("\n--- First 8 Rows ---")
print(df.head(8))
print("\n--- First 12 Rows ---")
print(df.head(12))
print("\n--- First 25 Rows ---")
print(df.head(25))

# Question 3: Check the data type of at least 5 rows separately
# Note: Using map() for newer Pandas versions instead of the deprecated applymap()
print("\n--- Data Types of the First 5 Rows ---")
print(df.iloc[:5].map(type))

# Question 4: Check the data type of the whole columns
print("\n--- Data Types of All Columns ---")
print(df.dtypes)

# Question 5: List the columns names of the data frame
print("\n--- Column Names ---")
print(df.columns.tolist())

# Question 6: Copy your data frame to a new data frame and change data types
df_copy = df.copy()

# 6a: Change integer into float
int_columns = df_copy.select_dtypes(include=['int64', 'int32']).columns
df_copy[int_columns] = df_copy[int_columns].astype(float)

# 6b: Change float into integer (Filling NaN with 0 first to avoid errors)
float_columns = df_copy.select_dtypes(include=['float64']).columns
df_copy[float_columns] = df_copy[float_columns].fillna(0).astype(int)

print("\n--- Data Types After Conversion on Copied DataFrame ---")
print(df_copy.dtypes)

# Question 7: Create a new data frame that consists of columns which are not numeric
df_non_numeric = df.select_dtypes(exclude=[np.number])
print("\n--- Non-Numeric Columns (First 5 Rows) ---")
print(df_non_numeric.head())

# Question 8: Display those whose value is >, >=, <, <= , == a specific column’s value
print("\n--- Filtering Based on Specific Criteria (First 2 Rows) ---")
print("Age > 50:\n", df[df['Age'] > 50].head(2))
print("\nTotal Proteins >= 7.0:\n", df[df['Total_Proteins'] >= 7.0].head(2))
print("\nAge < 30:\n", df[df['Age'] < 30].head(2))
print("\nAlbumin <= 3.0:\n", df[df['Albumin'] <= 3.0].head(2))
print("\nGender == 'Male':\n", df[df['Gender'] == 'Male'].head(2))

# Question 9: Perform groupings (at least 4 kinds), based on criteria with aggregation
print("\n--- Grouping 1: Average Age by Gender ---")
print(df.groupby('Gender')['Age'].mean())

print("\n--- Grouping 2: Maximum Total Proteins by Dataset ---")
print(df.groupby('Dataset')['Total_Proteins'].max())

print("\n--- Grouping 3: Minimum Albumin by Gender ---")
print(df.groupby('Gender')['Albumin'].min())

print("\n--- Grouping 4: Alkaline Phosphotase Statistics by Gender ---")
print(df.groupby('Gender')['Alkaline_Phosphotase'].agg(['mean', 'max', 'min']))

# Question 10: Display range of rows (1-5) and first, second, fourth, sixth columns.
print("\n--- Rows 1-5 and Columns 1, 2, 4, 6 ---")
print(df.iloc[1:6, [0, 1, 3, 5]])

# Question 11: Display third through tenth rows and the first four columns
print("\n--- Rows 3-10 and First 4 Columns ---")
print(df.iloc[2:10, 0:4])

# Question 12: Perform filtering setting your own criteria based on your dataset
print("\n--- Custom Filtering (Age > 40 & Female) ---")
my_filter = df[(df['Age'] > 40) & (df['Gender'] == 'Female')]
print(my_filter.head())

# Question 13 & 14: Perform slicing using index and column names / index only
print("\n--- Slicing Using Index and Column Names (loc) ---")
print(df.loc[10:15, ['Age', 'Gender', 'Total_Bilirubin']])

print("\n--- Slicing Using Index Only (iloc) ---")
print(df.iloc[10:15, 0:3])

# Question 15: Check null values for each column separately
print("\n--- Null Values per Column ---")
print(df.isnull().sum())

# Question 16: Display the total number null values (missing values) all columns
print("\n--- Total Null Values in the Dataset ---")
print(df.isnull().sum().sum())

# Question 17: Identify columns having missed or null values and replace them
# Replace missing values in 'Age' with Mean
df['Age'] = df['Age'].fillna(df['Age'].mean())

# Replace missing values in 'Albumin' with Minimum
df['Albumin'] = df['Albumin'].fillna(df['Albumin'].min())

# Replace missing values in remaining numeric columns with Maximum
numeric_cols = df.select_dtypes(include=[np.number]).columns
for col in numeric_cols:
    df[col] = df[col].fillna(df[col].max())

# Replace missing values in 'Gender' with the Mode (most frequent value)
df['Gender'] = df['Gender'].fillna(df['Gender'].mode()[0])

print("\n--- Null Values After Replacement (Should all be 0) ---")
print(df.isnull().sum())

# Question 18: Export the filled data frame to a new CSV file
export_filename = 'ilpd_Muhammed.csv'
df.to_csv(export_filename, index=False)
print(f"\n--- Cleaned data successfully exported as '{export_filename}'! ---")

print("\n=== MATPLOTLIB VISUALIZATION ===")
# Question 19: Using the exported file, create various visualizations

# Read the newly created clean dataset
df_clean = pd.read_csv('ilpd_Muhammed.csv')

# Set figure size for better visibility
plt.figure(figsize=(16, 10))

# 1. Histogram - Age Distribution
plt.subplot(2, 2, 1)
plt.hist(df_clean['Age'], bins=20, color='skyblue', edgecolor='black')
plt.title('Age Distribution (Histogram)')
plt.xlabel('Age')
plt.ylabel('Frequency')

# 2. Pie Chart - Gender Distribution
plt.subplot(2, 2, 2)
gender_counts = df_clean['Gender'].value_counts()
plt.pie(gender_counts, labels=gender_counts.index, autopct='%1.1f%%', colors=['lightcoral', 'lightblue'], startangle=90)
plt.title('Gender Distribution (Pie Chart)')

# 3. Bar Chart - Average Age by Dataset (Patient vs Healthy)
plt.subplot(2, 2, 3)
avg_age_by_dataset = df_clean.groupby('Dataset')['Age'].mean()
plt.bar(['Patient (1)', 'Healthy (2)'], avg_age_by_dataset.values, color=['red', 'green'])
plt.title('Average Age by Disease Status (Bar Chart)')
plt.ylabel('Average Age')

# 4. Line Graph - Age and Total Proteins Trend for First 50 Records
plt.subplot(2, 2, 4)
plt.plot(df_clean.index[:50], df_clean['Age'][:50], label='Age', color='blue', marker='o', markersize=4)
plt.plot(df_clean.index[:50], df_clean['Total_Proteins'][:50] * 10, label='Total Proteins (x10)', color='orange',
         marker='s', markersize=4)
plt.title('First 50 Patients: Age and Protein Trends (Line Graph)')
plt.xlabel('Index')
plt.legend()

plt.tight_layout()
print("Generating plots, please check the new window...")
plt.show()