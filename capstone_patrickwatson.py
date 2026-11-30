"""
ISM2411 Capstone — IT Help Desk Tickets Analysis
Author: Patrick Watson
Date:   [Submission Date]

Business Questions:
  1. Which ticket types take longest, and which miss their deadline most?
  2. Which support channel has the happiest clients?
  3. Which day of the week is busiest, and did anything unusual happen in the fall?

AI Disclosure: [fill in at the end]
"""

import os
import pandas as pd
import matplotlib.pyplot as plt

os.makedirs("charts", exist_ok=True)   # create charts/ if it doesn't exist

# ── 1. LOAD ───────────────────────────────────────────────────
data_file = "data/capstone_it_helpdesk.csv"
df = pd.read_csv(data_file)
print("Raw shape:", df.shape)
print(df.head())
df.info()
print(df.isnull().sum())
print(df.describe()) #
print(df["Category"].value_counts()) 
print("Duplicate rows:", df.duplicated().sum()) #check how many duplicated rows exist

# DATA QUALITY ISSUES OBSERVED:
# Catagories like "Opened Date" should not have spaces, should be "opened_date"
# resolution hours maximum is very high : 9999. This high value can mess with the averages and other calculations.
# Weird spaces in the category names that make them unevenly placed in the category counts (Trailing, etc).
print("=" * 40) #dividers to make the output easier to read
# -- 2. CLEAN ───────────────────────────────────────────────────
# Document every decision with a comment explaining WHY.

# Standardize column names
#reason: makes it easier to work with the data, and avoids errors when referencing columns.
df.columns = df.columns.str.strip().str.lower().str.replace(" ", "_") # Strip extra spaces on ends, lowecase letters, and replace the spaces with underscores to standardize the names.
print(df.columns) #print to verify the changes
print("=" * 40)
#Fix category typos: like netwrok, and hard ware. Will also standardize and remove extra spaces.


# Drop rows missing essential identifiers
# Reason: cannot attribute to analysis without opened_date
df = df.dropna(subset="opened_date") #drop rows that are missing the opened_date value since it is essential to analysis. 
print(df.isnull().sum()) #verify the changes
print("=" * 40)


# Parse order_date — coerce bad dates to NaT
df["opened_date"] = pd.to_datetime(df["opened_date"], errors="coerce") #convert the opened_date column to datetime format, and coerce any bad dates to NaT (Not a Time) so they can be handled later.
df.info() #verify the changes; that date becomes datetime64 

# Fix unit_price: strip "$" and ",", convert to float


# Exclude returns (negative unit_price)
# Reason: question focuses on forward sales; returns analyzed separately

# Remove impossible values that describe() reveals
# Reason: a quantity of 9999 is a placeholder someone typed, not a real order

# Fill missing Satisfaction and channel with median 

# Fix category typos: case and spaces first, then the misspellings
# that value_counts() shows

# Remove duplicates