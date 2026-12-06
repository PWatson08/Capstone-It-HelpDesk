"""
ISM2411 Capstone — IT Help Desk Tickets Analysis
Author: Patrick Watson
Date:   [Submission Date]

Business Questions:
  1. Which ticket types take longest, and which miss their deadline most?
  2. Which support channel has the happiest clients?
  3. Which day of the week is busiest, and did anything unusual happen in the fall?

AI Disclosure: AI was used as a guide in this process. When I ran into code issues that confused me, claude helped me troubleshoot and explain what I did wrong. There were also times where I used AI to check on my current workflow, making sure everything was in line with the goal of the project.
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
df["missed_deadline"] = (df["resolution_hours"] > df["priority"].map(deadline_hours)).astype(float).where(df["resolution_hours"].notna()) 
#adding a column to indicate if the ticket missed its deadline based on the criteria I made previously. The where part is to make sure that if the resolution hours is NAN, the missed deadline is NAN too. So theres no sneaky outputs giving false averages, etc.

df["month"] = df["opened_date"].dt.month #adding months so I can answer question 3 when it asks about the fall seasons.

df["is_fall"] = df["month"].isin([9, 10, 11]) #adding a boolean column to indicate if the ticket was opened in the fall season (September, October, November) to help answer question 3 which asks about the fall season.

df["day_of_week"] = df["opened_date"].dt.day_name() #adding day of week to help answer question 3 which asks about the busiest day of the week. 


# ── 4. DESCRIPTIVE SUMMARY ───────────────────────────────────
print("---Descriptive Summary---") # label to make output easier
print("\nDescriptive stats (clean):") #label for the descriptive stats of the clean data
print(df.describe()) #describe table printed
print("\nRevenue by category:") # label for revenue by category
print(df.groupby("category")["billed_amount"].sum().sort_values(ascending=False)) # prints the total revenue of each category in descending order

# ── 5. BUSINESS QUESTION 1 ────────────────────────────────────
print("---Business Question 1---") # label to make output easier
# Which ticket types take longest, and which miss their deadline most?
print(df.groupby("category")[["resolution_hours", "missed_deadline"]].mean().sort_values(by="resolution_hours", ascending = False)) #Grouping by category then sorting them by their average resolution time to see which takes the longest.
avg_hours = df.groupby("category")["resolution_hours"].mean().sort_values(ascending = False)

plt.figure(figsize=(10, 6))
plt.bar(avg_hours.index, avg_hours.values, color = "purple") # bar chart of average resolution hours by category; bar is best because it easily shows the different groups and which is higher.
plt.title("Average Resolution Hours by Category") #name for chart
plt.xlabel("Category") #x-axis label
plt.ylabel("Average Resolution Hours") # y-axis label
plt.tight_layout() #no clipped labels
plt.savefig("charts/avg_res_hours_by_category.png", dpi = 150, bbox_inches = "tight")
plt.show()

avg_pct = df.groupby("category")["missed_deadline"].mean().sort_values(ascending = False) #creating an average missed deadling percentage by category variable to call in my plot code.
plt.figure(figsize=(10, 6))
plt.bar(avg_pct.index, avg_pct.values, color = "orange") # bar chart of average missed deadline percentage by category
plt.title("Average Missed Deadline Percentage by Category") #name for chart
plt.xlabel("Category") #label for x-axis
plt.ylabel("Average Missed Deadline Percentage") #label for y-axis
plt.tight_layout() #ensure theres no clipped labels
plt.savefig("charts/avg_missed_deadline_by_category.png",dpi = 150, bbox_inches = "tight") #save the chart to the charts folder with a dpi of 150 and tight bounding box to avoid clipping
plt.show()
# Upon analysis, it can be seen that security has longest average resolution hours of 29.16 hours and highest missed deadline percentage of 78.7%.

print(df["missed_deadline"].mean()) #printing the overall average missed deadline percentage.
print(avg_hours.mean()) #printing the overall average resolution hours.
# ── 6. BUSINESS QUESTION 2 ────────────────────────────────────
print("---Business Question 2---") # label to make output easier
# Which support channel has the happiest clients?
by_happiness = df.groupby("channel")["satisfaction"].mean().sort_values(ascending=False) #grouping by channel and getting average satisfaction score to see which channel has the happiest clients.
print(by_happiness) #print the average satisfaction by channel to see which is the highest along with the chart

plt.figure(figsize=(10, 6))
plt.bar(by_happiness.index, by_happiness.values, color = "green") # bar chart of average satisfaction by channel
plt.title("Average Satisfaction by Channel") #name for chart
plt.xlabel("Channel") #label for x-axis
plt.ylabel("Average Satisfaction") #label for y-axis
plt.tight_layout() #ensure theres no clipped labels
plt.savefig("charts/happiness_by_channel.png", dpi = 150, bbox_inches = "tight") #save the chart to the charts folder with a dpi of 150 and tight bounding box to avoid clipping
plt.show()

#The happiest clients were those who used the chat channel, with an average satisfaction score of 4.5, which was 0.34 higher than the next highest, email (we disregard unknwon from this since it is not a real channel).
# ── 7. BUSINESS QUESTION 3 ────────────────────────────────────
print("---Business Question 3---") # label to make output easier
# Which day of the week is busiest, and did anything unusual happen in the fall?
# [Analysis + chart]
day_of_week = df.groupby("day_of_week")["ticket_id"].count().sort_values(ascending=False) #grouping by day of the week then counting how many tickets were on those days
print(day_of_week) #printing ticket counts by day of week to see which day is busiest in the output along with chart.
plt.figure(figsize=(10, 6))
plt.bar(day_of_week.index, day_of_week.values, color = "blue") #bar chart to show the different days of the week in descending order. 
plt.title("Ticket Count by Day of the Week") #name for chart
plt.xlabel("Day of the Week") #label for x-axis
plt.ylabel("Ticket Count") #label for y-axis
plt.tight_layout() #ensure theres no clipped labels
plt.savefig("charts/by_day_of_week.png", dpi = 150, bbox_inches = "tight") #save the chart to the charts folder with a dpi of 150 and
plt.show()

fall = df[df["is_fall"]].groupby("month")["ticket_id"].count() #grouping by month and counting how many tickets were opened in the fall season (September, October, November) to see if anything unusual happened in the fall.
print(fall) #printing the ticket counts by month in the fall season to see.
monthly_count = df.groupby("month")["ticket_id"].count() #grouping by month and counting how many tickets were opened in each month to see if anything unusual happened in the fall.
print(monthly_count)
print(monthly_count.mean())
plt.figure(figsize=(10, 6))
plt.bar(fall.index, fall.values, color = "red") #bar chart to show the different months in the fall season
plt.title("Ticket Count by Month in Fall") #name for chart
plt.xlabel("Month") #label for x-axis
plt.ylabel("Ticket Count") #label for y-axis
plt.xticks([9, 10, 11], ["September", "October", "November"]) #change the x-axis labels to the month names instead of numbers
plt.tight_layout()
plt.savefig("charts/fall_ticket_count.png", dpi = 150, bbox_inches = "tight") #save the chart to the charts folder with a dpi of 150 and tight bounding box to avoid clipping
plt.show()

#The busiest day of the week was mondays with 1043 tickets, which was 21.5% of total tickets.
#The amount of tickets in the fall decreased by month, with september having 559 tickets, 507 in october, and 386 in november.
# ── 8. SAVE CLEAN DATA ────────────────────────────────────────
df.to_csv("data/clean_data.csv", index=False)
print("\nCapstone complete. Clean data saved to data/clean_data.csv")
df_2 = pd.read_csv("data/clean_data.csv")
print(df_2.shape) #seeing the shape of finished product