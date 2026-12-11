#!/usr/bin/env python
# coding: utf-8

# ## Introduction

# In[1]:


from mpl_toolkits.mplot3d import Axes3D
from sklearn.preprocessing import StandardScaler
import matplotlib.pyplot as plt # plotting
import numpy as np # linear algebra
import os # accessing directory structure
from pathlib import Path
import pandas as pd # data processing, CSV file I/O (e.g. pd.read_csv)
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression, RidgeClassifier
from sklearn.metrics import accuracy_score,classification_report,confusion_matrix,mean_squared_error
import warnings

if 'get_ipython' in globals():
    get_ipython().run_line_magic('matplotlib', 'inline')


# In[2]:


data_path = Path(os.environ.get("CREDIT_DATA_PATH", "data/credit.csv"))
if not data_path.is_file():
    raise FileNotFoundError("Set CREDIT_DATA_PATH to the approved credit dataset CSV")
df1 = pd.read_csv(data_path)
nRow, nCol = df1.shape
print(f'There are {nRow} rows and {nCol} columns')


# we copy this dataset df1 into another defaulters dataset which will be used for all further computations
# First look at some of the data to check if data has been read correctly

# In[3]:


defaulters = df1.copy()
print(defaulters.shape)
defaulters.head()


# Variables
# ID: ID of each client
# 
# LIMIT_BAL: Amount of given credit in NT dollars (includes individual and family/supplementary credit)
# 
# SEX: Gender (1=male, 2=female)
# 
# EDUCATION: (1=graduate school, 2=university, 3=high school, 4=others, 5=unknown, 6=unknown)
# 
# MARRIAGE: Marital status (1=married, 2=single, 3=others)
# 
# AGE: Age in years
# 
# PAY_0: Repayment status in September, 2005 (-1=pay duly, 1=payment delay for one month, 2=payment delay for two months, ... 8=payment delay for eight months, 9=payment delay for nine months and above)
# 
# PAY_2: Repayment status in August, 2005 (scale same as above)
# 
# PAY_3: Repayment status in July, 2005 (scale same as above)
# 
# PAY_4: Repayment status in June, 2005 (scale same as above)
# 
# PAY_5: Repayment status in May, 2005 (scale same as above)
# 
# PAY_6: Repayment status in April, 2005 (scale same as above)
# 
# BILL_AMT1: Amount of bill statement in September, 2005 (NT dollar)
# 
# BILL_AMT2: Amount of bill statement in August, 2005 (NT dollar)
# 
# BILL_AMT3: Amount of bill statement in July, 2005 (NT dollar)
# 
# BILL_AMT4: Amount of bill statement in June, 2005 (NT dollar)
# 
# BILL_AMT5: Amount of bill statement in May, 2005 (NT dollar)
# 
# BILL_AMT6: Amount of bill statement in April, 2005 (NT dollar)
# 
# PAY_AMT1: Amount of previous payment in September, 2005 (NT dollar)
# 
# PAY_AMT2: Amount of previous payment in August, 2005 (NT dollar)
# 
# PAY_AMT3: Amount of previous payment in July, 2005 (NT dollar)
# 
# PAY_AMT4: Amount of previous payment in June, 2005 (NT dollar)
# 
# PAY_AMT5: Amount of previous payment in May, 2005 (NT dollar)
# 
# PAY_AMT6: Amount of previous payment in April, 2005 (NT dollar)
# 
# default.payment.next.month: Default payment (1=yes, 0=no)

# In[4]:


defaulters = defaulters.rename(columns = {'default payment next month':'defaulter'})


# In[5]:


defaulters.MARRIAGE.value_counts()


# In[6]:


defaulters.SEX.value_counts()


# In[7]:


defaulters.EDUCATION.value_counts()


# In[8]:


defaulters['MARRIAGE']=defaulters['MARRIAGE'].replace([3,0],3)
defaulters['EDUCATION']=defaulters['EDUCATION'].replace([6,4,0,5],4)


# In[9]:


marital = {1:'married', 2:'single', 3:'others'}
defaulters['MARRIAGE'] = defaulters['MARRIAGE'].map(marital)


# In[10]:


sex_mapping = {1:'Male', 2:'Female'}
defaulters['SEX'] = defaulters['SEX'].map(sex_mapping)


# In[11]:


education_mapping = {1: 'Graduate School', 2: 'University', 3: 'High School', 4: 'Others'}
defaulters['EDUCATION'] = defaulters['EDUCATION'].map(education_mapping)


# In[12]:


bins = [20,30,40,50,60,70,80]
age_interval = ['21-30', '31-40', '41-50', '51-60', '61-70', '71-80']
defaulters['age_bin'] = pd.cut(x=defaulters.AGE, bins = bins, labels=age_interval, right=True)

age_cnt = defaulters.age_bin.value_counts()
age_0 = (defaulters.age_bin[defaulters['defaulter'] == 0].value_counts())
age_1 = (defaulters.age_bin[defaulters['defaulter'] == 1].value_counts())

plt.subplots(figsize=(8,5))
# sns.barplot(data=defaulters, x='age_bin', y='LIMIT_BAL', hue='defaulter', ci=0)
plt.bar(age_0.index, age_0.values, color='orange', label='0')
plt.bar(age_1.index, age_1.values, color='steelblue', label='1')
for x,y in zip(age_interval, age_0):
    plt.text(x,y,y,fontsize=12)
for x,y in zip(age_interval, age_1):
    plt.text(x,y,y,fontsize=12)   
plt.xticks(fontsize=12)
plt.yticks(fontsize=12)
plt.title('Number of clients in each age group', fontsize=15)
plt.legend(loc='upper right', fontsize=15)
plt.show()


# In[13]:


# Pairplot to visualize relationships between numerical variables
sns.pairplot(defaulters, vars=['LIMIT_BAL', 'AGE', 'BILL_AMT1', 'PAY_AMT1'], hue='defaulter', diag_kind='kde')
plt.show()

# Count plot to visualize the distribution of categorical variables
plt.figure(figsize=(12, 6))
sns.countplot(data=defaulters, x='EDUCATION', hue='defaulter')
plt.title('Education Level Distribution')
plt.show()

# Box plot to visualize credit limit distribution by default status
plt.figure(figsize=(10, 6))
sns.boxplot(data=defaulters, x='defaulter', y='LIMIT_BAL')
plt.title('Credit Limit Distribution by Defaulter')
plt.show()

# Correlation heatmap
corr_matrix = defaulters.select_dtypes(include='number').corr()
plt.figure(figsize=(12, 8))
sns.heatmap(corr_matrix, annot=True, cmap='coolwarm', vmin=-1, vmax=1)
plt.title('Correlation Heatmap')
plt.show()


# In[14]:


sns.kdeplot(defaulters, x='LIMIT_BAL', hue='defaulter', fill=True, common_norm=False)
# Add labels and title
plt.xlabel('Credit Limit (LIMIT_BAL)')
plt.ylabel('Density')
plt.title('Density of Credit Limits by Defaulter')

# Show legend
plt.legend(title='Defaulter', labels=['Default', 'Non-default'])

# Show the plot
plt.show()


# When the credit amount is approx below 150k the prob of default is greater than that of non-default. This shows that when credit amt is low, there may be more defaulters.

# In[15]:


sns.kdeplot(defaulters, x='AGE', hue='defaulter', fill=True, common_norm=False)
# Add labels and title
plt.xlabel('Age')
plt.ylabel('Density')
plt.title('Density of Age')

# Show legend
plt.legend(title='Defaulter', labels=['Default', 'Non-default'])

# Show the plot
plt.show()


# the prob of non-default of age bet approx 25 and 40 is higher, which indicates that the consumers in this this age grp are more capable of repaying credit card loans. This may be because of financial stability.

# In[16]:


sns.histplot(defaulters, x='LIMIT_BAL', hue='SEX', multiple='stack', bins=20)

plt.xlabel('Credit Limit (LIMIT_BAL)')
plt.ylabel('count')
plt.title('Stacked Histogram of Credit Limits by Sex')
plt.legend(title='Sex', labels=['Male', 'Female'])


# Most the male having credit limit less than 2lac where as count of female is less than the male for the same credit limit.

# In[17]:


# sns.countplot(data=defaulters, x='SEX', hue='defaulter', palette='Set1')

# # Add labels and title
# plt.xlabel('Sex')
# plt.ylabel('Count')
# plt.title('Distribution of Default Status by Sex')
# plt.legend(title='Default Status', labels=['Non-default', 'Default'])

# # Improve grid lines visibility
# plt.grid(axis='y', linestyle='--', alpha=0.7)

# # Show the plot
# plt.show()


# whether it is male or female, the proportion of default consumer is still relatively low which is expected. 

# In[18]:


default=(defaulters['defaulter']==1).mean()*100
non_default=(defaulters['defaulter']==0).mean()*100
sizes=[non_default, default]
plt.pie(sizes, labels=['Non-defaulter', 'Defaulter'], autopct='%.1f%%', startangle=140, colors=['lightblue', 'lightcoral'])
plt.show()


# In[19]:


a= defaulters['EDUCATION'].value_counts(normalize=True)*100
labels = a.index
sizes = a.values
plt.title('Number of clients in each category')
plt.pie(sizes, labels=labels , autopct='%.1f%%', startangle=140, colors=[
        # matplotlib named colors 
         'cornflowerblue', 'gold', 'orchid', 
        # any color using the color codes
        "#77BFE2"])
plt.show()


# In[20]:


a= defaulters['MARRIAGE'].value_counts(normalize=True)*100
labels = a.index
sizes = a.values
plt.title('Number of clients in each category')
plt.pie(sizes, labels=labels , autopct='%.1f%%', startangle=140, colors=[
        # matplotlib named colors 
        'tomato','green', 
        # any color using the color codes
        "#77BFE2"])
plt.show()


# In[30]:


a= defaulters['SEX'].value_counts(normalize=True)*100
labels = a.index
sizes = a.values
plt.title('Number of clients in each category')
plt.pie(sizes, labels=labels , autopct='%.1f%%', startangle=140, colors=sns.color_palette('Set2'))
plt.show()


# In[22]:


a = sns.countplot(data=defaulters, x='EDUCATION', hue='defaulter', palette='flare')
a.set_xlabel('Educational Background')
a.set_ylabel('Number of Clients')
a.set_xticks([0,1,2,3])
a.set_xticklabels(['Grad School', 'University', 'High School', 'Others'])
plt.title('Educational Background Distribution by Default Status')

for p in a.patches:
    a.annotate(int(p.get_height()), (p.get_x() + 0.12, p.get_height() + 100))

plt.show()


# In[23]:


a = sns.countplot(data=defaulters, x='MARRIAGE', hue='defaulter', palette='cubehelix')
a.set_xlabel('Marital Status')
a.set_ylabel('Number of Clients')
a.set_xticks([0, 1, 2])
a.set_xticklabels(['Married', 'Single', 'Others'])
plt.title('Marital Status Distribution by Default Status')

for p in a.patches:
    a.annotate(int(p.get_height()), (p.get_x() + 0.12, p.get_height() + 100))

plt.show()


# In[24]:


a = sns.countplot(data=defaulters, x='SEX', hue='defaulter', palette='viridis')
a.set_xlabel('Gender')
a.set_ylabel('Number of Clients')
a.set_xticks([0, 1 ])
a.set_xticklabels(['Male', 'Female'])
plt.title('Gender Distribution by Default Status')

for p in a.patches:
    a.annotate(int(p.get_height()), (p.get_x() + 0.12, p.get_height() + 100))

plt.show()


# In[25]:


plt.figure(figsize=(12,6))
a = sns.barplot(x='SEX',y='defaulter',hue='MARRIAGE', data=defaulters, palette= 'ch:s=-.3,r=.7', errorbar = None)
plt.ylabel("% of Default")

for p in a.patches:
    a.annotate("%.2f" %(p.get_height()), (p.get_x()+0.06, p.get_height()+0.001), fontsize=12)

plt.show()


# In[26]:


plt.figure(figsize=(12,8))
a = sns.barplot(x='SEX',y='defaulter',hue='EDUCATION', data=defaulters, palette= 'rocket', errorbar = None)
plt.ylabel("% of Default")

for p in a.patches:
    a.annotate("%.2f" %(p.get_height()), (p.get_x()+0.06, p.get_height()+0.001), fontsize=12)

plt.show()


# In[27]:


plt.figure(figsize=(14,10))
a = sns.barplot(x='MARRIAGE',y='defaulter',hue='EDUCATION', data=defaulters, palette= 'coolwarm', errorbar = None)
plt.ylabel("% of Default")

for p in a.patches:
    a.annotate("%.2f" %(p.get_height()), (p.get_x()+0.06, p.get_height()+0.001), fontsize=12)

plt.show()


# In[ ]:




