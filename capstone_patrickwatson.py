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
#checking other columns for data quality issues like they are in "category"
for col in ["Priority", "Channel", "Client Size"]: #checking the value counts for these columns to see if there are any data quality issues like in "Category"
    print(df[col].value_counts(dropna=False))

# DATA QUALITY ISSUES OBSERVED:
# Categories like "Opened Date" should not have spaces, should be "opened_date"
# resolution hours maximum is very high : 9999. This high value can mess with the averages and other calculations.
# Weird spaces in the category names that make them unevenly placed in the category counts (Trailing, etc).
print("=" * 40) #dividers to make the output easier to read
# -- 2. CLEAN ───────────────────────────────────────────────────
# Document every decision with a comment explaining WHY.

# Standardize column names
#reason: makes it easier to work with the data, and avoids errors when referencing columns.
df.columns = df.columns.str.strip().str.lower().str.replace(" ", "_") # Strip extra spaces on ends, lowercase letters, and replace the spaces with underscores to standardize the names.
print(df.columns) #print to verify the changes
print("=" * 40)

# Parse order_date — coerce bad dates to NaT
df["opened_date"] = pd.to_datetime(df["opened_date"], errors="coerce") #convert the opened_date column to datetime format, and coerce any bad dates to NaT (Not a Time) so they can be handled later.
df.info() #verify the changes; that date becomes datetime64 

# Drop rows missing essential identifiers
# Reason: cannot attribute to analysis without opened_date
df = df.dropna(subset="opened_date") #drop rows that are missing the opened_date value since it is essential to analysis. 
print(df.isnull().sum()) #verify the changes
print("=" * 40)


# Fix billed_amount: strip "$" and ",", convert to float
df["billed_amount"] = df["billed_amount"].str.replace("$", "", regex=False).str.replace(",","", regex=False).astype(float) #remove the $ and , from the billed_amount column, and convert it to float so it can be used in calculations.
print(df["billed_amount"].describe()) #verify the changes; that billed_amount becomes float64, etc. 
# I am keeping the negative amounts because they are likely refunds, and I want to see how many refunds there are and how much they are.

# Remove impossible values that describe() reveals
# Reason: a resolution hour of 9999 is clearly an error(or placeholder), if these tickets were opened in 2025, there is not enough time for 9999 hours to have passed. This will skew the averages and other calculations, so it is better to remove them/replace them with unknown.
import numpy as np
df["resolution_hours"] = df["resolution_hours"].replace(9999, np.nan) #replace the extreme values with NAN to avoid skewing averages, etc. 
print(df["resolution_hours"].describe()) #verify the changes; that resolution_hours has been replaced with NaN, and the max is now 100.0 instead of 9999.0

# Fill missing channel values with "unknown"
# Reason: channel is important to analysis, and "unknown" is better than dropping the row


# Fix category typos: case and spaces first, then the misspellings
# that value_counts() shows



# Remove duplicates