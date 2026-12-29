"""Предобработка данных: пропуски, новые признаки, кодирование категориальных признаков"""

import pandas as pd

from src.config import CAT_FEATURES, TARGET # type: ignore

MAIN_TITLES = ['Mr', 'Mrs', 'Miss', 'Master']
TITLE_SYNONYMS = {'Mlle': 'Miss', 'Mme': 'Mrs', 'Ms': 'Miss'}
DROP_COLUMNS = ['Name', 'PassengerId', 'Ticket', 'Fare', 'Cabin']
ORDINAL_CODES = {'Sex': {'male': 0, 'female': 1},
                 'Embarked': {'S': 0, 'C': 1, 'Q': 2},
                 'Title': {'Mr': 0, 'Master': 1, 'Miss': 2, 'Mrs': 3, 'Rare': 4}
}


def extract_title(name):
    """Достает обращение из имени и объединяет редкие обращения в 'Rare'"""
    titles = name.str.extract(r'([A-Za-z]+)\.', expand=False)
    titles = titles.replace(TITLE_SYNONYMS)
    return titles.where(titles.isin(MAIN_TITLES), 'Rare')


def clean_data(train_df, test_df):
    """Заполняет пропуски, создает новые признаки и удаляет ненужные столбцы"""
    train_df, test_df = train_df.copy(), test_df.copy()
    
    for df in (train_df, test_df):
        df['Title'] = extract_title(df['Name'])
        
    age_by_title = train_df.groupby('Title')['Age'].median()
    embarked_mode = train_df['Embarked'].mode()[0]
    fare_by_class = train_df.groupby('Pclass')['Fare'].median()
    ticket_counts = pd.concat([train_df['Ticket'], test_df['Ticket']]).value_counts()
    
    for df in (train_df, test_df):
        df['Age'] = df['Age'].fillna(df['Title'].map(age_by_title))
        df['Embarked'] = df['Embarked'].fillna(embarked_mode)
        df['Fare'] = df['Fare'].fillna(df['Pclass'].map(fare_by_class))
        df['TicketGroupSize'] = df['Ticket'].map(ticket_counts)
        df['FarePerPerson'] = df['Fare'] / df['TicketGroupSize']
        df['HasCabin'] = df['Cabin'].notna().astype(int)
    
    test_ids = test_df['PassengerId']    
    return train_df.drop(columns=DROP_COLUMNS), test_df.drop(columns=DROP_COLUMNS), test_ids


def encode_one_hot(train_df, test_df):
    """One-hot кодирование категориальных признаков"""
    train_ohe = pd.get_dummies(train_df, columns=CAT_FEATURES, dtype=int)
    test_ohe = pd.get_dummies(test_df, columns=CAT_FEATURES, dtype=int)
    test_ohe = test_ohe.reindex(columns=train_ohe.columns.drop(TARGET), fill_value=0)
    return train_ohe, test_ohe


def encode_ordinal(train_df, test_df):
    """Ordinal кодирование категориальных признаков"""
    train_ord, test_ord = train_df.copy(), test_df.copy()
    for column, codes in ORDINAL_CODES.items():
        train_ord[column] = train_ord[column].map(codes)
        test_ord[column] = test_ord[column].map(codes)
    return train_ord, test_ord