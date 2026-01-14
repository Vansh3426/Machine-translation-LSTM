import torch 
from torch import nn 
import transformers
from transformers import AutoTokenizer


vocab_size =10

class Encoder(nn.Module):
    def __init__(self):
        super().__init__()
        
        self.embeddings =nn.Embedding()
        self.lstm  =nn.LSTM()
        
    def forward(self,X):
        
        embeddings = self.embeddings(X)
        Eoutput ,(Ehidden_state ,Ecell_state) =self.lstm(embeddings)
        
        
        return Eoutput , Ehidden_state ,Ecell_state
    

class Decoder(nn.Module):
    
    def __init__(self):
        super().__init__()
        
        self.embeddings =nn.Embedding()
        self.lstm  =nn.LSTM()
        
    
    def forward(self, x ,hidden  , cell):
        
        
        embeddings = self.embeddings(x)
        Doutputs ,(Dhidden_state ,Dcell_state) =self.lstm(embeddings,(hidden ,cell))
        pred = Doutputs
    
        return pred ,Dhidden_state ,Dcell_state


class seq2seq(nn.Module):
      
    def __init__(self):
        super().__init__()
          
        self.encoder =Encoder()
        self.decoder =Decoder()
    
    def forward(self ,src ,trg):
        
        Eoutput ,( EHidden ,Ecell)  = self.encoder(src) 
        pred ,(Dhidden ,Dcell) = self.decoder(trg ,(EHidden ,Ecell))  
     
        
    
    pass
