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
import numpy as np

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
print("---Standardizing column names---") #adding print statements for the different tasks to make the output easier to read and analyze.
#reason: makes it easier to work with the data, and avoids errors when referencing columns.
df.columns = df.columns.str.strip().str.lower().str.replace(" ", "_") # Strip extra spaces on ends, lowercase letters, and replace the spaces with underscores to standardize the names.
print(df.columns) #print to verify the changes
print("=" * 40)

print("---Changing opened_date to datetime and changing bad dates to NaT---")#adding print statements for the different tasks to make the output easier to read and analyze.
# Parse opened_date — coerce bad dates to NaT
df["opened_date"] = pd.to_datetime(df["opened_date"], errors="coerce") #convert the opened_date column to datetime format, and coerce any bad dates to NaT (Not a Time) so they can be handled later.
df.info() #verify the changes; that date becomes datetime64 


print("---Dropping rows with missing opened_date values---")#adding print statements for the different tasks to make the output easier to read and analyze.
# Drop rows missing essential identifiers
# Reason: cannot attribute to analysis without opened_date
df = df.dropna(subset="opened_date") #drop rows that are missing the opened_date value since it is essential to analysis. 
print(df.isnull().sum()) #verify the changes


# Fix billed_amount: strip "$" and ",", convert to float
print("---Fixing billed_amount---")#adding print statements for the different tasks to make the output easier to read and analyze.
df["billed_amount"] = df["billed_amount"].str.replace("$", "", regex=False).str.replace(",","", regex=False).astype(float) #remove the $ and , from the billed_amount column, and convert it to float so it can be used in calculations.
print(df["billed_amount"].describe()) #verify the changes; that billed_amount becomes float64, etc. 
# I am keeping the negative amounts because they are likely refunds, and I want to see how many refunds there are and how much they are.

# Remove impossible values that describe() reveals
# Reason: a resolution hour of 9999 is clearly an error(or placeholder), if these tickets were opened in 2025, there is not enough time for 9999 hours to have passed. This will skew the averages and other calculations, so it is better to remove them/replace them with unknown.
print("---Removing impossible values in resolution_hours---")#adding print statements for the different tasks to make the output easier to read and analyze.
print(df[["resolution_hours"]].describe()) # before changes
df["resolution_hours"] = df["resolution_hours"].replace(9999, np.nan) #replace the extreme values with NAN to avoid skewing averages, etc. 
print(df[["resolution_hours"]].describe()) #verify the changes; that resolution_hours has been replaced with NaN
#It can be seen that after replacing the 9999 with nan, the mean and standard deviation changed by a large amount. 


# Fill missing channel values with "unknown"
print("---Filling missing channel values with 'unknown'---")#adding print statements for the different tasks to make the output easier to read and analyze.
# Reason: channel is important to analysis, and "unknown" is better than dropping the row
df["channel"] = df["channel"].fillna("unknown") #this should fill any missing values in the channel column with "unknown" so that they can be included in analysis instead of dropping them.
print(df["channel"].value_counts(dropna=False)) #verify the changes; that the missing values have been filled with "unknown"


# Fix category typos: case and spaces first, then the misspellings
# that value_counts() shows
print("---Fixing category typos---")
df["category"] = df["category"].str.strip().str.lower().str.replace(" ", "_") #this should fix the all caps, random spaces, and make the spaces in between "_". It will also automatically combine all the groups once they're standardized
df["category"] = df["category"].replace("netwrok", "network").replace("hard_ware","hardware") #fix the two misspelled categories
print(df["category"].value_counts(dropna=False)) #verify the changes; that the category values have been standardized

# Remove duplicates
print("---Removing duplicates---")#adding print statements for the different tasks to make the output easier to read and analyze.
df = df.drop_duplicates(subset=["ticket_id"]) #drop any duplicate rows based on the ticket_id column, since it is a unique identifier for each ticket.
print("Duplicate rows:", df.duplicated().sum()) #verify the changes; that there



# ── 3. DERIVED COLUMNS ────────────────────────────────────────
print("---Creating derived columns---")#adding print statements for the different tasks to make the output easier to read and analyze.

#Creatine deadline hours to see who misses their deadlines the most.
for p in ["Low", "Medium", "High", "Critical"]: #print a describe table for each othe priorities so I can figure out what I should set the deadlines to.
    print(f"\n---{p}---") #print labels
    print(df[df["priority"] == p]["resolution_hours"].describe()) #describe tables
deadline_hours = {"Critical": 4, "High": 8, "Medium": 24, "Low": 48} #Setting baseline deadline hours. Critical ones should be completed quickly so I set it to 4, then gradually rased based on degree.
df["missed_deadline"] = (df["resolution_hours"] > df["priority"].map(deadline_hours)).astype(float).where(df["resolution_hours"].notna()) #adding a column to indicate if the ticket missed its deadline based on the criteria I made previously. The where part is to make sure that if the resolution hours is NAN, the missed deadline is NAN too. So theres no sneaky outputs giving false averages, etc. 

df["month"] = df["opened_date"].dt.month #adding months so I can answer question 3 when it asks about the fall seasons.

df["is_fall"] = df["month"].isin([9, 10, 11]) #adding a boolean column to indicate if the ticket was opened in the fall season (September, October, November) to help answer question 3 which asks about the fall season.

df["day_of_week"] = df["opened_date"].dt.day_name() #adding day of week to help answer question 3 which asks about the busiest day of the week. 


# ── 4. DESCRIPTIVE SUMMARY ───────────────────────────────────
print("\nDescriptive stats (clean):")
print(df.describe())
#print("\nRevenue by :")
#print(df.groupby("region")["revenue"].sum().sort_values(ascending=False))

# ── 5. BUSINESS QUESTION 1 ────────────────────────────────────
# Which ticket types take longest, and which miss their deadline most?
# [Your analysis code here]
# [Your chart code here — with title, axis labels, savefig, show]
# [Write a one-sentence finding in a comment]

# ── 6. BUSINESS QUESTION 2 ────────────────────────────────────
# Which support channel has the happiest clients?
# [Analysis + chart]

# ── 7. BUSINESS QUESTION 3 ────────────────────────────────────
# Which day of the week is busiest, and did anything unusual happen in the fall?
# [Analysis + chart]

# ── 8. SAVE CLEAN DATA ────────────────────────────────────────
#df.to_csv("data/clean_data.csv", index=False)
#print("\nCapstone complete. Clean data saved to data/clean_data.csv")