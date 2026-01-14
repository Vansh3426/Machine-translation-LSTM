import torch 
import csv
import transformers
from transformers import AutoTokenizer
import pandas as pd
import spacy

# device = 'cuda'  if torch.cuda.is_available else 'cpu'

nlp = spacy.load("en_core_web_md" )

path ="seq2seq/data/Dataset_English_Hindi.csv"
df = pd.read_csv(path)

text =(df["English"].astype(str)).tolist()
text =text[:100]

target =(df['Hindi'].astype(str)).tolist()
target=text[:100]

vocab ={ '<pad>':0, '<unk>':1, '<sos>':2, '<eos>':3}

def dictionary(list,vocab):
    
    for sent in list:
        doc = nlp(sent)
        for token in doc:
            if not token.is_punct and not token.is_quote and not token.is_space:
                    token =token.text.lower()
                    if token not in vocab:
                        vocab[token] = len(vocab)
                    
    return vocab

vocab = dictionary(text,vocab)


def tokenize(text_list):
    tokenized_sent =[]
    for sent in text_list:
        doc=nlp(sent)
        tokenized_words = []
        
        for token in doc:
            if not token.is_punct and not token.is_quote and not token.is_space:
                tokenized_words.append(token.lower_)
        
        tokenized_sent.append(tokenized_words)
    return tokenized_sent

tokenized_sentence = tokenize(text)


def text_to_index(list_sentences):
    
    tokenize_sentence_to_index =[]
    for sentence in list_sentences:
        sentence_to_index =[]
        tokenize_sentence_to_index.append(sentence_to_index)
        for token in sentence:
            token = vocab[token]
            sentence_to_index.append(token)

    return tokenize_sentence_to_index

index_sentence =text_to_index(tokenized_sentence)

