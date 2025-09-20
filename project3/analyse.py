import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import ast
import json
from example_script import load_data

train_data = pd.read_csv("train.csv")
test_data = pd.read_csv("test.csv")

# 'DAY_TYPE'
day_type_count_train = train_data['DAY_TYPE'].value_counts()
print(day_type_count_train)
day_type_count_test = test_data['DAY_TYPE'].value_counts()
print(day_type_count_test)
print("There are only type 'A'.")

# 'MISSING_DATA'
missing_count = train_data['MISSING_DATA'].sum()
print(f"There are {missing_count} trips with missing data")

train_data["POLYLINE"] = train_data["POLYLINE"].apply(lambda polyline: json.loads(polyline))

# 'TIMESTAMP'
# impossible to use that way, can distinguish the days, weeks, months,...
train_data['TIMESTAMP'] = pd.to_datetime(train_data['TIMESTAMP'], unit='s')
# Time data preparation
train_data['YEAR'] = train_data['TIMESTAMP'].dt.year
train_data['MONTH'] = train_data['TIMESTAMP'].dt.month
train_data['DAY'] = train_data['TIMESTAMP'].dt.day
train_data['HOUR'] = train_data['TIMESTAMP'].dt.hour
train_data['MINUTE'] = train_data['TIMESTAMP'].dt.minute
train_data['WEEKDAY'] = train_data['TIMESTAMP'].dt.weekday
train_data = train_data.drop('TIMESTAMP', axis=1)

# Extract trip duration (GPS coordinates are recorded every 15 seconds)
train_data['DURATION'] = train_data['POLYLINE'].apply(lambda x: len(x) / 4)

# Get the distribution plots of the duration in relation to the features derived from timestamp
year = [2013,2014]
fig, axs = plt.subplots(nrows=1, ncols=2, figsize=(12,10))
plt.suptitle('Distribution of the duration for the years')
axs = axs.flatten()
for i, year in enumerate(year):
    data = train_data.loc[train_data.YEAR == year,:]
    sns.distplot(data.DURATION, ax=axs[i])
    axs[i].set_xlim([0, 100])
    #axs[i].set_title(f'Distribution of the duration for the year {year}')
plt.show()

months = list(range(1, 12 + 1))
fig, axs = plt.subplots(nrows=4, ncols=3, figsize=(20,10))
plt.suptitle('Distribution of the duration for the months')
axs = axs.flatten()
for i, month in enumerate(months):
    data = train_data.loc[train_data.MONTH == month,:]
    sns.distplot(data.DURATION, ax=axs[i])
    axs[i].set_xlim([0, 60])
    #axs[i].set_title(f'Distribution of duration for the month {month}')
plt.show()

hours = list(range(0, 23 + 1))
fig, axs = plt.subplots(nrows=6, ncols=4, figsize=(20,10))
plt.suptitle('Distribution of the duration for the hours')
axs = axs.flatten()
for i, hour in enumerate(hours):
    data = train_data.loc[train_data.HOUR == hour,:]
    sns.distplot(data.DURATION, ax=axs[i])
    axs[i].set_xlim([0, 100])
    #axs[i].set_title(f'Distribution of duration for the hour {hour}')
plt.show()

"""
minutes = list(range(0, 60 + 1))
fig, axs = plt.subplots(nrows=4, ncols=3, figsize=(20,10))
plt.suptitle('Distribution of the duration for the minutes')
axs = axs.flatten()
for i, minute in enumerate(minutes):
    data = train_data.loc[train_data.MINUTE == minute,:]
    sns.distplot(data.DURATION, ax=axs[i])
    axs[i].set_xlim([0, 100])
    #axs[i].set_title(f'Distribution of duration for the minute {minute}')
plt.show()
"""

weekday = [0,1,2,3,4,5,6]
fig, axs = plt.subplots(nrows=3, ncols=3, figsize=(20,15))
plt.suptitle('Distribution of the duration for the weekdays')
axs = axs.flatten()
for i, day in enumerate(weekday):
    data2 = train_data.loc[train_data.WEEKDAY == day,:]
    sns.distplot(data2.DURATION, ax=axs[i])
    axs[i].set_xlim([0, 100])
    #axs[i].set_title(f'Distribution of duration for the weekday {day}')
plt.show()

# Get correlation matrix
train_data, _ = load_data("encoded_label_encoding.csv")
train_data_numeric = train_data.apply(pd.to_numeric, errors='coerce')
correlation = train_data_numeric.corr()
sns.heatmap(correlation, cmap="Blues", annot=True)
plt.show()