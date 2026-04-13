from net import create_model
from utils import create_loader
import torch as th
from rich.progress import track
from rich import print
import pandas as pd

from typing import Literal
from contextlib import nullcontext

def get_device(device:str)->Literal['cpu','mps','cuda']:

    if device=='cpu':
        return 'cpu'
    elif device=='cuda':
        if th.cuda.is_available():
            return 'cuda'
        
        else:
            return 'cpu'
    else:
        if th.backends.mps.is_available():
            return 'mps'
        else:
            return 'cpu'
  
class Trainer:
    def __init__(self,device:str,
                      df:pd.DataFrame,
                      col_name:str
                      ):

        self.device=get_device(device)
        self.df=df
        self.col_name=col_name

    def fit(self,epochs:int,
                 batch_size:int,
                 cnn_hidden:int,
                 lstm_hidden:int):
        '''
        训练就是常规训练 用了一个nullcontext上下文的装饰器 复用训练和验证时的重复代码
        '''
        
        train_loader,val_loader,scaler=create_loader(self.df,self.col_name,batch_size)
        ins=len(self.df.columns)
        self.net,self.criterion,self.optimizer=create_model(ins,cnn_hidden,lstm_hidden)
        self.net.to(self.device)

        init_loss=float('inf')
        for i in range(epochs):
            print(f"{i+1}/{epochs} train")
            train_loss=self._train_one_epoch(train_loader,True)
            val_loss=self._train_one_epoch(val_loader,False)
            print(f'train_loss: {train_loss},val_loss: {val_loss}')
            if val_loss<init_loss:
                init_loss=val_loss
                self._save_model(scaler)
        

    def _train_one_epoch(self,loader,is_train:bool=True):

        self.net.train(is_train)
        desc='training' if is_train else 'valing'
        ctx=nullcontext() if is_train else th.no_grad()

        total_loss,total_num=0.0,0
        with ctx:
            for tensor,label,mask in track(loader,description=desc):
                tensor,label,mask=( tensor.to(self.device),
                                    label.to(self.device),
                                    mask.to(self.device))
                if is_train:
                    self.optimizer.zero_grad()
                pred=self.net(tensor)
                num=mask.sum().item()  # 统计掩码的数量
                loss=self.criterion(pred[mask],label[mask]) # 计算淹没位置的损失
                if is_train:
                    loss.backward() 
                    self.optimizer.step()
                total_loss+=loss.item()*num #计算一个batch内的总损失并累加到一个epoch内
                total_num+=num # 计算总的掩码数量 
            
            avg_loss=round(total_loss/total_num,5) #计算平均损失
        
        return avg_loss
    
    def _save_model(self,scaler):
        check={'net':self.net.state_dict(),
               'scaler':scaler}
        th.save(check,'best.pt')
        
        
if __name__ == '__main__':

    device=get_device('mps')
    df=pd.read_csv('dataset.csv').iloc[:,1:]
    train=Trainer(device,df,'a01')
    train.fit(200,64,64,128)
