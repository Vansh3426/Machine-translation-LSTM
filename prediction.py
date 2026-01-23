import torch
from torch import nn
import pathlib
from main import seq2seq 
from preprocessing import hin_vocab ,eng_max_length, eng_vocab ,tokenize,padding ,text_to_index ,nlp_en 

device = "cuda" if torch.cuda.is_available() else "cpu"

torch.manual_seed(42)
torch.cuda.manual_seed(34)

src = ["i forget"]

src = tokenize(src,nlp_en)
src = text_to_index(src ,eng_vocab)
# print(src)
src = padding(eng_max_length,src)
# print(src)
src =torch.tensor(src).to(device)


model =seq2seq().to(device)
model.load_state_dict(torch.load('Sequence_model/seq2seq(1).pth'))
model.eval()

max_length=30
SOS_idx =2
EOS_idx =3
PAD_IDX = 0

def Index_to_key(hin_vocab):
    reverse_hin_vocab ={}
     
    for key,value in hin_vocab.items():
        
       reverse_hin_vocab[value]=key
    
    return reverse_hin_vocab

idx_to_word_vocab =Index_to_key(hin_vocab)
        
    


def prediction(src ,SOS_idx ,EOS_idx):
    
    
    
    
    with torch.inference_mode():
        
        output,hidden,cell = model.encoder(src)
        
        input_token = torch.tensor([[SOS_idx]],device=device)
        
        generated_tokens =[]
        
        for i in range(max_length):
            
            logits ,hidden,cell =model.decoder(input_token,hidden,cell)
            
            
            pred = torch.argmax(logits,dim=-1)
            
            
            next_token = pred
            token_idx = next_token.item()  
            
            if token_idx in [ EOS_idx ,PAD_IDX]:
                
                break
            generated_tokens.append(token_idx)
            
            input_token = next_token
            
    return generated_tokens


token_list = prediction(src,SOS_idx,EOS_idx)

def tokens_to_words(token_list, idx_to_word_vocab, EOS_idx):
    words = []

    for idx in token_list:
        if idx == EOS_idx:
            break
        words.append(idx_to_word_vocab.get(idx, "<unk>"))

    return words
            
            
sentences = tokens_to_words(token_list,idx_to_word_vocab,EOS_idx)

output =" ".join(sentences)

        
print(output)