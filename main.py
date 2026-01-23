import torch 
from torch import nn 
from preprocessing import dataloader ,eng_vocab_size , hin_vocab_size

device = "cuda" if torch.cuda.is_available() else "cpu"

torch.manual_seed(42)
torch.cuda.manual_seed(34)



PAD_IDX = 0



class Encoder(nn.Module):
    def __init__(self):
        super().__init__()
        
        self.embeddings =nn.Embedding(num_embeddings=eng_vocab_size,embedding_dim=256, padding_idx=PAD_IDX)
      
        self.lstm  =nn.LSTM(input_size=256,hidden_size=512,
                            num_layers=2,batch_first=True)
        
    def forward(self,X):
        
        embeddings = self.embeddings(X)
        # print(f"encoder embeddings shape : {embeddings.shape}")
        
        Eoutput ,(Ehidden_state ,Ecell_state) =self.lstm(embeddings)
        
        # print(f"encoder lstm Eoutput Ehidden Ecell shape : {Eoutput.shape}")
        
        return Eoutput , Ehidden_state ,Ecell_state
    

class Decoder(nn.Module):
    
    def __init__(self):
        super().__init__()
        
        self.embeddings =nn.Embedding(num_embeddings=hin_vocab_size,embedding_dim=256, padding_idx=PAD_IDX)

        self.lstm  =nn.LSTM(input_size=256,hidden_size=512,
                            num_layers=2,batch_first=True)
        self.linear =nn.Linear(in_features=512 ,out_features=hin_vocab_size)
    
    def forward(self, x ,hidden  , cell):
        
        
        embeddings = self.embeddings(x)
        # print(f"decoder embeddings shape : {embeddings.shape}")
        
        Doutputs ,(Dhidden_state ,Dcell_state) =self.lstm(embeddings,(hidden ,cell))
        
        # print(f"Encoder lstm Eoutput Ehidden Ecell shape : {Doutputs.shape}")

        
        pred = self.linear(Doutputs)
        
    
        return pred ,Dhidden_state ,Dcell_state


class seq2seq(nn.Module):
      
    def __init__(self):
        super().__init__()
          
        self.encoder =Encoder()
        self.decoder =Decoder()
        
    
    def forward(self ,src ,trg):
        
        Eoutput ,EHidden ,Ecell  = self.encoder(src) 
        
        decoder_input =trg[:,:-1]
        # print(f' deocder input shape : {decoder_input.shape}')
        decoder_target = trg[:,1:]
        # print(f' deocder target shape : {decoder_target.shape}')
        
        pred ,Dhidden ,Dcell = self.decoder(decoder_input ,EHidden ,Ecell)  
        # print(f" decoder pred shape {pred.shape}")
       
        return pred ,decoder_target
    
    
     

model = seq2seq().to(device)



loss_fn = nn.CrossEntropyLoss(ignore_index=PAD_IDX)

optimizer =torch.optim.Adam(params=model.parameters(),lr=0.001)


if __name__  == '__main__':
    
    epochs =20
    
    best_loss = float("inf")
    
    for epoch in range(epochs):
        
        total_loss =0
        total_batch =0
        
        for batch,(X,y) in enumerate(dataloader):
        
            X ,y = X.to(device) ,y.to(device)
            
            optimizer.zero_grad()
            
            pred , real_decoder_target=model(X ,y)
            
            
            pred = pred.reshape(-1, pred.size(-1))    # (32*7, 153)
            target = real_decoder_target.reshape(-1)               # (32*7)

            
            loss =loss_fn(pred ,target)
            total_loss += loss
            
            total_batch +=1
            
            loss.backward()
            
            optimizer.step()
            
    
        print(f'Epoch :{epoch}  |  loss : {total_loss/total_batch}')
        
        avg_loss = total_loss / total_batch

        if avg_loss < best_loss:
            best_loss = avg_loss
            torch.save(model.state_dict(), "Sequence_model/seq2seq(1).pth")

        
        