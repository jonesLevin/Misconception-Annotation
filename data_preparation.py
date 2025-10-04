import pandas as pd
import numpy as np
from typing import List

from sklearn.preprocessing import LabelEncoder

le = LabelEncoder()

def format_input(row):
    x = "Yes"
    if not row['is_correct']:
        x = "No"
    return (
        f"Question: {row['QuestionText']}\n"
        f"Answer: {row['MC_Answer']}\n"
        f"Correct? {x}\n"
        f"Student Explanation: {row['StudentExplanation']}"
    )

def prep_train(df_train: pd.DataFrame, df_test: pd.DataFrame):
    df_train = df_train.Misconception = df_train.Misconception.fillna('NA')
    df_train['target'] = df_train.Category+":"+df_train.Misconception
    df_train['label'] = le.fit_transform(df_train['target'])
    target_classes = le.classes_
    n_classes = len(target_classes)
    print(f"Train shape: {df_train.shape} with {n_classes} target classes")
    idx = df_train.apply(lambda row: row.Category.split('_')[0],axis=1)=='True'
    correct = df_train.loc[idx].copy()
    correct['c'] = correct.groupby(['QuestionId','MC_Answer']).MC_Answer.transform('count')
    correct = correct.sort_values('c',ascending=False)
    correct = correct.drop_duplicates(['QuestionId'])
    correct = correct[['QuestionId','MC_Answer']]
    correct['is_correct'] = 1
    
    df_test = df_test.merge(correct, on=['QuestionId','MC_Answer'], how='left')
    df_test.is_correct = df_test.is_correct.fillna(0)
    df_test['text'] = df_test.apply(format_input, axis=1)

    return df_train, df_test, n_classes


