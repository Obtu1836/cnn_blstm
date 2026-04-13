from net import Net
import torch as th
from torch import nn
import pandas as pd
import numpy as np
from numpy.typing import NDArray
from sklearn.preprocessing import StandardScaler
from utils import load_continuous_df
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error
from rich.table import Table
from rich.console import Console
import matplotlib.pyplot as plt
from train import get_device


class Predictor:
    def __init__(self, df: pd.DataFrame, net: nn.Module,
                 scaler: StandardScaler, win_size: int = 64, device='cuda'):

        self.df = df
        self.net = net
        self.scaler = scaler
        self.win_size = win_size
        self.device = device

        self.mean = scaler.mean_[0]  # type: ignore
        self.std = scaler.scale_[0]  # type: ignore

        self.net.to(self.device)
        self.net.eval()

    def predict(self, index: NDArray):
        '''
        传入 一个数组 数组的元素为索引片段 用于计算 该片段内 预测的数值

        '''
        start = index[0]  # 记录索引起始位置
        length = len(index)  # 记录索引的长度 也就是要预测数据的数量

        # 计算居中窗口 保持和验证时一致
        base_win_start = max(0, start - (self.win_size - length) // 2)
        '''
        设置多个偏移量 通过偏移量 多次进行预测 平滑最终的预测结果
        通过 offsets 让同一个缺失段处于窗口的不同位置（左侧、中心、右侧）
        '''
        offsets = [-2, 0, 2]

        all_preds = []
        for offset in offsets:
            win_start = base_win_start + offset
            win_end = win_start + self.win_size

            # 边界修正 防止越界
            if win_start < 0:
                win_start = 0
                win_end = self.win_size
            if win_end > len(self.df):
                win_end = len(self.df)
                win_start = win_end - self.win_size

            # 确定当前窗口中缺失段的相对win_size中的位置
            relative_start = start - win_start

            # 提取数据并处理
            arr = self.df.iloc[win_start:win_end, :].to_numpy()
            scaled_data = self.scaler.transform(arr)
            # 将缺失部分置为 0 (均值) 因为标准化了 所以填充0 就是均值 同时和验证时
            # 保持一致
            scaled_data[relative_start: relative_start + length, :] = 0

            # 模型推理
            input_tensor = th.FloatTensor(
                scaled_data)[None, ...].to(self.device)
            with th.no_grad():
                output = self.net(input_tensor)

            # 获取网络的输出并转numpy
            pred = th.squeeze(output, 0).cpu().numpy()
            # 截取对应缺失索引的那一段
            target_pred = pred[relative_start: relative_start + length]
            all_preds.append(target_pred)

        # 多次预测取平均值
        avg_pred = np.mean(all_preds, axis=0)
        result = avg_pred * self.std + self.mean  # 执行反归一化

        return result

    def predict_all_miss(self, df: pd.DataFrame, col_name: str):
        '''
        对每个空数据的分组 进行预测 
        predict方法 是根据索引片段 预测该片段内的数值  
        load_continuous_df 是获取每个空数据的分组 
        遍历每个空数据 获取索引片段  使用predict 预测该分组的数值
        '''
        empty_groups = load_continuous_df(df, col_name, False)

        all_miss_data = []
        for group in empty_groups:
            index = group.index.to_numpy()
            preds = self.predict(index)
            pred_series = pd.Series(preds, index=index)
            all_miss_data.append(pred_series)

        return all_miss_data

    def paint(self, miss_data):
        # 画图
        plt.plot(self.df.iloc[-1000:, 0])
        for series in miss_data:
            plt.plot(series)
        plt.savefig('img1.png')
        plt.show()


def load_params(ins: int, cnn_hidden: int, lstm_hidden: int,device:str):
    net = Net(ins, cnn_hidden, lstm_hidden)
    check = th.load('best.pt', map_location=device, weights_only=False)
    net.load_state_dict(check['net'])
    scaler: StandardScaler = check['scaler']

    return net, scaler


def predict_custom_index(df: pd.DataFrame, ins, index: NDArray,device:str):
    '''
    预测自定义的索引 观察指标
    '''
    net, scaler = load_params(ins, 128, 256,device)
    predict = Predictor(df, net, scaler)
    pred = predict.predict(index)
    arr = df.iloc[index, 0]
    label = arr.to_numpy()

    r2 = round(r2_score(label, pred), 4)
    mse = round(mean_squared_error(label, pred), 4)

    console = Console()
    data_table = Table(title=f"比较", show_header=True)
    data_table.add_column("Index", style="dim")
    data_table.add_column("Label", justify="right", style="green")
    data_table.add_column("Predict", justify="right", style="yellow")

    for i, idx in enumerate(index):
        data_table.add_row(str(idx), f"{label[i]:.4f}", f"{pred[i]:.4f}")

    console.print(data_table)
    print(f'r2: {r2}, mse: {mse}')


def main(df: pd.DataFrame, ins: int, col_name: str):
    device=get_device('mps')
    net, scaler = load_params(ins, 64, 128,device)
    predict = Predictor(df, net, scaler,device=device)
    miss = predict.predict_all_miss(df, col_name)
    predict.paint(miss)


if __name__ == '__main__':
    df = pd.read_csv('dataset.csv').iloc[:, 1:]
    ins = len(df.columns)
    main(df, ins, 'a01')  # 传入参数

    '这一部分代码是用来自定义一段索引 查看指标'
    # start=1836
    # end=start+26 # 预测长度尽量和验证保持一致
    # index=np.arange(start,end)
    # predict_custom_index(df,ins,index,device)
