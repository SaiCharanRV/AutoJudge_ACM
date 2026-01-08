import re
import pandas as pd

def clean_text(text):
    if not isinstance(text, str): return ""
    text = re.sub(r'[^a-z0-9\s\+\-\*\/\%\=\<\>]', '', text.lower())
    return text

def preprocess_dataset(df):
    print("Preprocessing dataset...")
    df['text'] = (df['title'] + " " + df['description'] + " " + 
                  df['input_description'] + " " + df['output_description']).apply(clean_text)
    return df
