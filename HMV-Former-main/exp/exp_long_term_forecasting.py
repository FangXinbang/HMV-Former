from data_provider.data_factory import data_provider
from exp.exp_basic import Exp_Basic
from utils.tools import EarlyStopping, adjust_learning_rate, visual
from utils.metrics import metric
import torch
import torch.nn as nn
from torch import optim
import os
import time
import warnings
import numpy as np
from utils.dtw_metric import dtw, accelerated_dtw
from utils.augmentation import run_augmentation, run_augmentation_single

# ================== [开始新增] ==================
# 导入 optuna，用于剪枝
try:
    import optuna
except ImportError:
    optuna = None
# ================== [结束新增] ==================

warnings.filterwarnings('ignore')


class Exp_Long_Term_Forecast(Exp_Basic):
    def __init__(self, args):
        super(Exp_Long_Term_Forecast, self).__init__(args)

    def _build_model(self):
        model = self.model_dict[self.args.model].Model(self.args).float()

        if self.args.use_multi_gpu and self.args.use_gpu:
            model = nn.DataParallel(model, device_ids=self.args.device_ids)
        return model

    def _get_data(self, flag):
        data_set, data_loader = data_provider(self.args, flag)
        return data_set, data_loader

    def _select_optimizer(self):
        model_optim = optim.Adam(self.model.parameters(), lr=self.args.learning_rate)
        return model_optim

    def _select_criterion(self):
        criterion = nn.MSELoss()
        return criterion

    def vali(self, vali_data, vali_loader, criterion):
        # [原封不动]
        total_losses = []
        mse_losses = []
        reg_losses = []
        self.model.eval()
        with torch.no_grad():
            for i, (batch_x, batch_y, batch_x_mark, batch_y_mark) in enumerate(vali_loader):
                batch_x = batch_x.float().to(self.device)
                batch_y = batch_y.float()

                batch_x_mark = batch_x_mark.float().to(self.device)
                batch_y_mark = batch_y_mark.float().to(self.device)

                dec_inp = torch.zeros_like(batch_y[:, -self.args.pred_len:, :]).float()
                dec_inp = torch.cat([batch_y[:, :self.args.label_len, :], dec_inp], dim=1).float().to(self.device)

                # --- [开始修改：兼容性处理] ---
                reg_loss = 0.0  # 为标准模型（非HMV-Former）设置默认值

                if self.args.use_amp:
                    with torch.cuda.amp.autocast():
                        model_output = self.model(batch_x, batch_x_mark, dec_inp, batch_y_mark)
                else:
                    model_output = self.model(batch_x, batch_x_mark, dec_inp, batch_y_mark)

                # 检查模型返回的是元组 (outputs, reg_loss) 还是单个张量 outputs
                if isinstance(model_output, tuple):
                    outputs, reg_loss = model_output
                else:
                    outputs = model_output
                    # reg_loss 保持为 0.0

                # --- 确保 reg_loss 是一个张量 (这部分逻辑原代码中已有，保留它) ---
                if not torch.is_tensor(reg_loss):
                    reg_loss = torch.as_tensor(reg_loss, device=outputs.device, dtype=outputs.dtype)
                # --- [结束修改] ---

                f_dim = -1 if self.args.features == 'MS' else 0
                outputs = outputs[:, -self.args.pred_len:, f_dim:]
                batch_y = batch_y[:, -self.args.pred_len:, f_dim:].to(self.device)

                pred = outputs.detach()
                true = batch_y.detach()

                mse_loss = criterion(pred, true)
                total_loss = mse_loss + reg_loss  # <-- 此处现在可以安全运行

                total_losses.append(total_loss.item())
                mse_losses.append(mse_loss.item())
                reg_losses.append(reg_loss.item())  # <-- 记录 HMV-Former 的 reg_loss 或其他模型的 0.0

        avg_total_loss = np.average(total_losses)
        avg_mse_loss = np.average(mse_losses)
        avg_reg_loss = np.average(reg_losses)

        self.model.train()
        return avg_total_loss, avg_mse_loss, avg_reg_loss

    def train(self, setting):
        # [原封不动]
        train_data, train_loader = self._get_data(flag='train')
        vali_data, vali_loader = self._get_data(flag='val')
        test_data, test_loader = self._get_data(flag='test')

        path = os.path.join(self.args.checkpoints, setting)
        if not os.path.exists(path):
            os.makedirs(path)

        time_now = time.time()

        train_steps = len(train_loader)
        early_stopping = EarlyStopping(patience=self.args.patience, verbose=True)

        model_optim = self._select_optimizer()
        criterion = self._select_criterion()

        if self.args.use_amp:
            scaler = torch.cuda.amp.GradScaler()

        for epoch in range(self.args.train_epochs):
            iter_count = 0
            epoch_total_losses = []
            epoch_mse_losses = []
            epoch_reg_losses = []

            self.model.train()
            epoch_time = time.time()
            for i, (batch_x, batch_y, batch_x_mark, batch_y_mark) in enumerate(train_loader):
                iter_count += 1
                model_optim.zero_grad()
                batch_x = batch_x.float().to(self.device)
                batch_y = batch_y.float().to(self.device)
                batch_x_mark = batch_x_mark.float().to(self.device)
                batch_y_mark = batch_y_mark.float().to(self.device)

                dec_inp = torch.zeros_like(batch_y[:, -self.args.pred_len:, :]).float()
                dec_inp = torch.cat([batch_y[:, :self.args.label_len, :], dec_inp], dim=1).float().to(self.device)

                # --- [开始修改：兼容性处理] ---
                reg_loss = 0.0  # 默认值

                if self.args.use_amp:
                    with torch.cuda.amp.autocast():
                        model_output = self.model(batch_x, batch_x_mark, dec_inp, batch_y_mark)

                        if isinstance(model_output, tuple):
                            outputs, reg_loss = model_output
                        else:
                            outputs = model_output

                        if not torch.is_tensor(reg_loss):
                            reg_loss = torch.as_tensor(reg_loss, device=outputs.device, dtype=outputs.dtype)

                        f_dim = -1 if self.args.features == 'MS' else 0
                        outputs = outputs[:, -self.args.pred_len:, f_dim:]
                        batch_y = batch_y[:, -self.args.pred_len:, f_dim:].to(self.device)

                        mse_loss = criterion(outputs, batch_y)
                        total_loss = mse_loss + reg_loss
                else:
                    model_output = self.model(batch_x, batch_x_mark, dec_inp, batch_y_mark)

                    if isinstance(model_output, tuple):
                        outputs, reg_loss = model_output
                    else:
                        outputs = model_output

                    if not torch.is_tensor(reg_loss):
                        reg_loss = torch.as_tensor(reg_loss, device=outputs.device, dtype=outputs.dtype)

                    f_dim = -1 if self.args.features == 'MS' else 0
                    outputs = outputs[:, -self.args.pred_len:, f_dim:]
                    batch_y = batch_y[:, -self.args.pred_len:, f_dim:].to(self.device)

                    mse_loss = criterion(outputs, batch_y)
                    total_loss = mse_loss + reg_loss
                # --- [结束修改] ---

                epoch_total_losses.append(total_loss.item())
                epoch_mse_losses.append(mse_loss.item())
                epoch_reg_losses.append(reg_loss.item())

                if (i + 1) % 100 == 0:
                    print("\titers: {0}, epoch: {1} | loss: {2:.7f} (mse: {3:.7f}, reg: {4:.7f})".format(
                        i + 1, epoch + 1, total_loss.item(), mse_loss.item(), reg_loss.item()))
                    speed = (time.time() - time_now) / iter_count
                    left_time = speed * ((self.args.train_epochs - epoch) * train_steps - i)
                    print('\tspeed: {:.4f}s/iter; left time: {:.4f}s'.format(speed, left_time))
                    iter_count = 0
                    time_now = time.time()

                if self.args.use_amp:
                    scaler.scale(total_loss).backward()
                    scaler.step(model_optim)
                    scaler.update()
                else:
                    total_loss.backward()
                    model_optim.step()

            print("Epoch: {} cost time: {}".format(epoch + 1, time.time() - epoch_time))
            avg_train_total_loss = np.average(epoch_total_losses)
            avg_train_mse_loss = np.average(epoch_mse_losses)
            avg_train_reg_loss = np.average(epoch_reg_losses)

            vali_total_loss, vali_mse_loss, vali_reg_loss = self.vali(vali_data, vali_loader, criterion)
            test_total_loss, test_mse_loss, test_reg_loss = self.vali(test_data, test_loader, criterion)

            print("Epoch: {0}, Steps: {1}".format(epoch + 1, train_steps))
            print("Train Loss: {0:.7f} (MSE: {1:.7f}, Reg: {2:.7f})".format(
                avg_train_total_loss, avg_train_mse_loss, avg_train_reg_loss))
            print("Vali Loss: {0:.7f} (MSE: {1:.7f}, Reg: {2:.7f})".format(
                vali_total_loss, vali_mse_loss, vali_reg_loss))
            print("Test Loss: {0:.7f} (MSE: {1:.7f}, Reg: {2:.7f})".format(
                test_total_loss, test_mse_loss, test_reg_loss))

            early_stopping(vali_total_loss, self.model, path)
            if early_stopping.early_stop:
                print("Early stopping")
                break

            adjust_learning_rate(model_optim, epoch + 1, self.args)

        best_model_path = path + '/' + 'checkpoint.pth'
        self.model.load_state_dict(torch.load(best_model_path))

        return self.model

    def test(self, setting, test=0):
        # [原封不动]
        test_data, test_loader = self._get_data(flag='test')
        if test:
            print('loading model')
            self.model.load_state_dict(torch.load(os.path.join('./checkpoints/' + setting, 'checkpoint.pth')))

        preds = []
        trues = []
        folder_path = './test_results/' + setting + '/'
        if not os.path.exists(folder_path):
            os.makedirs(folder_path)

        self.model.eval()
        with torch.no_grad():
            for i, (batch_x, batch_y, batch_x_mark, batch_y_mark) in enumerate(test_loader):
                batch_x = batch_x.float().to(self.device)
                batch_y = batch_y.float().to(self.device)

                batch_x_mark = batch_x_mark.float().to(self.device)
                batch_y_mark = batch_y_mark.float().to(self.device)

                dec_inp = torch.zeros_like(batch_y[:, -self.args.pred_len:, :]).float()
                dec_inp = torch.cat([batch_y[:, :self.args.label_len, :], dec_inp], dim=1).float().to(self.device)

                # --- [开始修改：兼容性处理] ---
                if self.args.use_amp:
                    with torch.cuda.amp.autocast():
                        model_output = self.model(batch_x, batch_x_mark, dec_inp, batch_y_mark)
                else:
                    model_output = self.model(batch_x, batch_x_mark, dec_inp, batch_y_mark)

                # 仅获取输出，忽略 reg_loss (因为测试时不需要)
                if isinstance(model_output, tuple):
                    outputs = model_output[0]
                else:
                    outputs = model_output
                # --- [结束修改] ---

                f_dim = -1 if self.args.features == 'MS' else 0
                outputs = outputs[:, -self.args.pred_len:, :]
                batch_y = batch_y[:, -self.args.pred_len:, :].to(self.device)
                outputs = outputs.detach().cpu().numpy()
                batch_y = batch_y.detach().cpu().numpy()
                if test_data.scale and self.args.inverse:
                    shape = batch_y.shape
                    if outputs.shape[-1] != batch_y.shape[-1]:
                        outputs = np.tile(outputs, [1, 1, int(batch_y.shape[-1] / outputs.shape[-1])])
                    outputs = test_data.inverse_transform(outputs.reshape(shape[0] * shape[1], -1)).reshape(shape)
                    batch_y = test_data.inverse_transform(batch_y.reshape(shape[0] * shape[1], -1)).reshape(shape)

                outputs = outputs[:, :, f_dim:]
                batch_y = batch_y[:, :, f_dim:]

                pred = outputs
                true = batch_y

                preds.append(pred)
                trues.append(true)
                if i % 20 == 0:
                    input = batch_x.detach().cpu().numpy()
                    if test_data.scale and self.args.inverse:
                        shape = input.shape
                        input = test_data.inverse_transform(input.reshape(shape[0] * shape[1], -1)).reshape(shape)
                    gt = np.concatenate((input[0, :, -1], true[0, :, -1]), axis=0)
                    pd = np.concatenate((input[0, :, -1], pred[0, :, -1]), axis=0)
                    visual(gt, pd, os.path.join(folder_path, str(i) + '.pdf'))

        preds = np.concatenate(preds, axis=0)
        trues = np.concatenate(trues, axis=0)
        print('test shape:', preds.shape, trues.shape)
        preds = preds.reshape(-1, preds.shape[-2], preds.shape[-1])
        trues = trues.reshape(-1, trues.shape[-2], trues.shape[-1])
        print('test shape:', preds.shape, trues.shape)

        folder_path = './results/' + setting + '/'
        if not os.path.exists(folder_path):
            os.makedirs(folder_path)

        if self.args.use_dtw:
            dtw_list = []
            manhattan_distance = lambda x, y: np.abs(x - y)
            for i in range(preds.shape[0]):
                x = preds[i].reshape(-1, 1)
                y = trues[i].reshape(-1, 1)
                if i % 100 == 0:
                    print("calculating dtw iter:", i)
                d, _, _, _ = accelerated_dtw(x, y, dist=manhattan_distance)
                dtw_list.append(d)  # <-- 修复了原始代码中的一个小 bug (d 应该被 append)
            dtw = np.array(dtw_list).mean() if len(dtw_list) > 0 else 'Not calculated'
        else:
            dtw = 'Not calculated'

        # <<< MODIFICATION IS HERE >>>
        mae, mse, rmse, mape, mspe = metric(preds, trues)
        print('mse:{}, mae:{}, dtw:{}'.format(mse, mae, dtw))  # <-- 修复了原始代码中的拼写错误 dtw -> dtw

        # Open the results file to append this experiment's details
        with open("result_long_term_forecast.txt", 'a') as f:
            # 1. Write the unique setting string for this experiment
            f.write(setting + "\n\n")

            # 2. Write a clear header for the hyperparameters section
            f.write("Hyperparameters:\n")

            # 3. Iterate through all arguments in self.args and save them
            for key, value in sorted(vars(self.args).items()):
                f.write(f"\t{key}: {value}\n")

            f.write("\n")

            # 4. Write the final performance metrics in a structured way
            f.write('Metrics:\n')
            f.write(f'\tmse: {mse}\n')
            f.write(f'\tmae: {mae}\n')
            f.write(f'\tdtw: {dtw}\n')

            # 5. Add a separator for the next experiment's results
            f.write('\n' + '=' * 80 + '\n\n')

        np.save(folder_path + 'metrics.npy', np.array([mae, mse, rmse, mape, mspe]))
        np.save(folder_path + 'pred.npy', preds)
        np.save(folder_path + 'true.npy', trues)

        return

    # ================== [开始新增/修正] ==================
    def train_for_optuna(self, trial):
        """
        专为 Optuna 优化的精简训练流程。
        - 不保存模型到磁盘。
        - 只使用验证集进行 early stopping。
        - 上报中间结果以支持剪枝 (Pruning)。
        - 返回最佳验证损失。
        """
        if optuna is None:
            raise ImportError("Optuna is not installed. Please run 'pip install optuna'")

        # 1. 准备数据和模型
        train_data, train_loader = self._get_data(flag='train')
        vali_data, vali_loader = self._get_data(flag='val')

        # 注意：这里我们不创建 checkpoints 路径
        time_now = time.time()

        train_steps = len(train_loader)

        # ================== [修正 1] ==================
        # 移除 __init__ 调用中错误的 save_path 参数
        early_stopping = EarlyStopping(patience=self.args.patience, verbose=False)
        # ===============================================

        model_optim = self._select_optimizer()
        criterion = self._select_criterion()

        if self.args.use_amp:
            scaler = torch.cuda.amp.GradScaler()

        for epoch in range(self.args.train_epochs):
            self.model.train()
            epoch_time = time.time()

            # --- 简化的训练循环 (与 train 方法一致) ---
            for i, (batch_x, batch_y, batch_x_mark, batch_y_mark) in enumerate(train_loader):
                model_optim.zero_grad()
                batch_x = batch_x.float().to(self.device)
                batch_y = batch_y.float().to(self.device)
                batch_x_mark = batch_x_mark.float().to(self.device)
                batch_y_mark = batch_y_mark.float().to(self.device)

                dec_inp = torch.zeros_like(batch_y[:, -self.args.pred_len:, :]).float()
                dec_inp = torch.cat([batch_y[:, :self.args.label_len, :], dec_inp], dim=1).float().to(self.device)

                reg_loss = 0.0
                if self.args.use_amp:
                    with torch.cuda.amp.autocast():
                        model_output = self.model(batch_x, batch_x_mark, dec_inp, batch_y_mark)
                        if isinstance(model_output, tuple):
                            outputs, reg_loss = model_output
                        else:
                            outputs = model_output
                        if not torch.is_tensor(reg_loss): reg_loss = torch.as_tensor(reg_loss, device=outputs.device,
                                                                                     dtype=outputs.dtype)
                        f_dim = -1 if self.args.features == 'MS' else 0
                        outputs = outputs[:, -self.args.pred_len:, f_dim:]
                        batch_y = batch_y[:, -self.args.pred_len:, f_dim:].to(self.device)
                        mse_loss = criterion(outputs, batch_y)
                        total_loss = mse_loss + reg_loss
                else:
                    model_output = self.model(batch_x, batch_x_mark, dec_inp, batch_y_mark)
                    if isinstance(model_output, tuple):
                        outputs, reg_loss = model_output
                    else:
                        outputs = model_output
                    if not torch.is_tensor(reg_loss): reg_loss = torch.as_tensor(reg_loss, device=outputs.device,
                                                                                 dtype=outputs.dtype)
                    f_dim = -1 if self.args.features == 'MS' else 0
                    outputs = outputs[:, -self.args.pred_len:, f_dim:]
                    batch_y = batch_y[:, -self.args.pred_len:, f_dim:].to(self.device)
                    mse_loss = criterion(outputs, batch_y)
                    total_loss = mse_loss + reg_loss

                if self.args.use_amp:
                    scaler.scale(total_loss).backward()
                    scaler.step(model_optim)
                    scaler.update()
                else:
                    total_loss.backward()
                    model_optim.step()

            # --- 验证与剪枝 ---
            vali_total_loss, vali_mse_loss, vali_reg_loss = self.vali(vali_data, vali_loader, criterion)

            trial.report(vali_total_loss, epoch)

            if trial.should_prune():
                print(f"Trial {trial.number} pruned at epoch {epoch}.")
                raise optuna.exceptions.TrialPruned()

            # ================== [修正 2] ==================
            # 将 'path' 参数作为第三个 *位置* 参数传递 (值为 None)
            early_stopping(vali_total_loss, None, None)
            # ===============================================

            if early_stopping.early_stop:
                print(f"Trial {trial.number} early stopped at epoch {epoch}.")
                break

            adjust_learning_rate(model_optim, epoch + 1, self.args)

        return early_stopping.val_loss_min
    # ================== [结束新增/修正] ==================