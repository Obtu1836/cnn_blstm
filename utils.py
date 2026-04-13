    
import numpy as np
from numpy.typing import NDArray
import torch as th
import pandas as pd
from typing import cast
from torch.utils.data import Dataset,DataLoader
from sklearn.preprocessing import StandardScaler
from tsmoothie.utils_func import create_windows

def load_continuous_df(df:pd.DataFrame,
                       col_name:str,
                       not_empty:bool=True):
    '''
    将连续数据分组 通过not_empty控制 计算非空/空 通过分组 保证时间步内的数据是
    连续的
    '''

    if not_empty:
        mask=df[col_name]!=0
    else:
        mask=df[col_name]==0
    dt=df[mask]
    ind=(dt.index.to_series().diff().fillna(1)!=1).cumsum()
    groups=[g for _,g in dt.groupby(ind)]
    return groups

def calculate_win_length(max_empty_length:int,min_notempty_length:int):
    '''
    计算时间步的大小 通过比较非空的组的最小长度以及 空组的最大长度
    时间步的取值策略是 空组的最大长度<win_size<非空的最小长度 取2的n次方倍
    因为要预测空组的a01列 所以必须保证 一个窗口内能容下缺失的长度,并且 还有需要有在训练时
    有足够的上下文保障网络能收到有效的信息 
    该策略并不完善 只是简单的方法 并且没有写意外条件   
    '''
    if max_empty_length>min_notempty_length or min_notempty_length<1:
        return None
    k=min_notempty_length.bit_length()-1
    p=1<<k
    return p if p>=max(1,max_empty_length) else None


def split_train_val(groups:list[pd.DataFrame],
                    win_size:int,
                    frac:float=0.8):
    '''
    
    通过遍历每个连续的非空数据分组 保证一个训练窗口(时间步)内 所有的数据都是连续的
    然后划分训练和验证
    '''
    train,val=[],[]
    for group in groups:
        arr=group.to_numpy()
        length=len(arr)
        split_idx=int(length*frac)
        if split_idx<win_size:
            continue

        train_arr=arr[:split_idx]
        train.append(train_arr)

        val_arr=arr[split_idx:]
        if len(val_arr)>=win_size:
            val.append(val_arr)

    return train,val

def standar(train,val,win_size:int):
    ''
    tra=np.concatenate(train,axis=0)
    scaler=StandardScaler()
    scaler.fit(tra)

    scaled_train,scaled_val=[],[]
    for g_data in train:
        scaled_data=scaler.transform(g_data)
        scaled_window=create_windows(scaled_data,win_size)
        scaled_train.append(scaled_window)
    
    for g_val in val:
        scaled_dat=scaler.transform(g_val)
        scaled_win=create_windows(scaled_dat,win_size)
        scaled_val.append(scaled_win)

    return (np.concatenate(scaled_train,axis=0),
            np.concatenate(scaled_val,axis=0),
            scaler)

class BuildDataset(Dataset):
    def __init__(self,scaled_data,
                 col_index:int,# 要预测的列 的索引 
                 win_size:int, #时间步
                 max_data_length:int, # 验证时的数据长度 本例中取得是空数据分组的最大长度
                 mask_prob:float,
                 is_train:bool=True
                 ):
        
        self.scaled_data=th.FloatTensor(scaled_data)# 标准化后的数据
        self.col_inedx=col_index # 列名索引
        self.win_size=win_size # 时间步
        self.max_data_length=max_data_length #验证集中有效数据的长度
        self.mask_prob=mask_prob # 掩码概率
        self.is_train=is_train # 训练/验证 标识
    
    def __len__(self):
        return len(self.scaled_data)

    def __getitem__(self,ind):

        mask=th.zeros(self.win_size,dtype=th.bool)
        x=self.scaled_data[ind].clone()
        y=x[:,self.col_inedx].clone()
        '''
        训练时 在一个时间步内的数据中 随机生成块状掩码 将掩码内的数据职位0 训练
        网络通过上下文的学习能力 本例中 随机生成的块状 长度len在(win_size//4,win_size//2)
        起始位置 max(0,win_size-len) 同时将位置标记在mask中 用于计算掩码处的损失

        验证时 在一个时间步内 尽量保证掩码在win_size中心位置 长度尽量和实际要预测的空数组接近
        本例中 选择了空组最大长度 作为验证时的长度 保证验证和推理时 的环境尽量一致 
        '''

        if self.is_train:
            if th.rand(1)<self.mask_prob:
                mask_len=int(th.randint(self.win_size//4,self.win_size//2,(1,)))
                mask_start=int(th.randint(0,self.win_size-mask_len,(1,)))
                x[mask_start:mask_start+mask_len]=0
                mask[mask_start:mask_start+mask_len]=True
        else:
            mask_len=self.max_data_length
            mask_start=(self.win_size-mask_len)//2
            x[mask_start:mask_start+mask_len]=0
            mask[mask_start:mask_start+mask_len]=True
        
        return x,y,mask


def create_loader(df:pd.DataFrame,
                  col_name:str,
                  batch_size:int,):

    not_empty_dfs=load_continuous_df(df,col_name)
    empty_dfs=load_continuous_df(df,col_name,not_empty=False)
    minst_notempty_length = min(map(len, not_empty_dfs))
    maxst_empty_length = max(map(len, empty_dfs))

    win_size=calculate_win_length(maxst_empty_length,minst_notempty_length)
    # win_size=win_size if win_size else minst_notempty_length*2
    assert win_size is not None,'需手动设置win_size'
    train,val=split_train_val(not_empty_dfs,win_size)

    scaled_train,scaled_val,scaler=standar(train,val,win_size)
    col_idx=cast(int,df.columns.get_loc(col_name))
    train_dataset=BuildDataset(scaled_train,col_idx,win_size,maxst_empty_length,1)
    val_dataset=BuildDataset(scaled_val,col_idx,win_size,maxst_empty_length,1,False)

    train_loader=DataLoader(train_dataset,batch_size=batch_size,shuffle=True,drop_last=True)
    val_loader=DataLoader(val_dataset,batch_size,shuffle=False,drop_last=True)

    return train_loader,val_loader,scaler
    
if __name__ == '__main__':
    df=pd.read_csv('dataset.csv').iloc[:,1:]

    a,b,c=create_loader(df,'a01',batch_size=64)

    for tensor,label,mask in a:
        print(tensor.shape,label.shape)
   