import torch as th
from torch import nn
from torch.optim import Adam

class Net(nn.Module):

    def __init__(self,in_feature:int,cnn_hidden:int,
                 lstm_hidden):
        super().__init__()

        self.cnn=nn.Sequential(
            nn.Conv1d(in_feature,cnn_hidden,3,1,1),
            nn.BatchNorm1d(cnn_hidden),
            nn.ReLU(),

            nn.Conv1d(cnn_hidden,128,3,1,1),
            nn.BatchNorm1d(128),
            nn.ReLU()
        )

        self.lstm=nn.Sequential(
            nn.LSTM(128,lstm_hidden,num_layers=2,
                    batch_first=True,bidirectional=True)
        )

        self.fc=nn.Sequential(
            nn.Linear(lstm_hidden*2,64),
            nn.Dropout(0.2),
            nn.Linear(64,1)            
        )

    def forward(self,x):

        out=th.transpose(x,1,2)
        out=self.cnn(out)
        out=th.transpose(out,1,2)
        x,_=self.lstm(out)
        x=self.fc(x)
        return th.squeeze(x,-1)
    
def create_model(ins,cnn_hidden,lstm_hidden,lr=1e-3):
    net=Net(ins,cnn_hidden,lstm_hidden)
    criter=nn.MSELoss()
    optimier=Adam(net.parameters(),lr)
    return net,criter,optimier
    
if __name__ == '__main__':
    data=th.rand(32,64,10)
    net=Net(10,64,128)
    res=net(data)

    print(res.shape)
