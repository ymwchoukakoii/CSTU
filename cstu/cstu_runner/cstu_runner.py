import torch
import numpy as np

from basicts.runners import BaseTimeSeriesForecastingRunner
from basicts.metrics import masked_mae, masked_rmse, masked_mape
from basicts.data import SCALER_REGISTRY


class CSTURunner(BaseTimeSeriesForecastingRunner):
    def __init__(self, cfg: dict):
        super().__init__(cfg)
        self.metrics = cfg.get("METRICS", {"MAE": masked_mae, "RMSE": masked_rmse, "MAPE": masked_mape})
        self.forward_features = cfg["MODEL"].get("FORWARD_FEATURES", None)
        self.target_features = cfg["MODEL"].get("TARGET_FEATURES", None)
        self.horizon_weighting = cfg["TRAIN"].get("HORIZON_WEIGHTING", None)
        self.gate_balance_regularization = cfg["TRAIN"].get("GATE_BALANCE_REGULARIZATION", None)

    def weighted_masked_mae(self, preds: torch.Tensor, labels: torch.Tensor, weights: torch.Tensor) -> torch.Tensor:
        labels = torch.where(labels < 1e-4, torch.zeros_like(labels), labels)
        if np.isnan(self.null_val):
            mask = ~torch.isnan(labels)
        else:
            mask = labels != self.null_val
        mask = mask.float()
        mask /= torch.mean(mask)
        mask = torch.where(torch.isnan(mask), torch.zeros_like(mask), mask)

        weights = weights.to(preds.device, preds.dtype).view(1, -1, 1, 1)
        weights = weights / weights.mean().clamp_min(1e-6)
        loss = torch.abs(preds - labels) * mask * weights
        loss = torch.where(torch.isnan(loss), torch.zeros_like(loss), loss)
        return torch.mean(loss)

    def select_input_features(self, data: torch.Tensor) -> torch.Tensor:
        """Select input features and reshape data to fit the target model.

        Args:
            data (torch.Tensor): input history data, shape [B, L, N, C].

        Returns:
            torch.Tensor: reshaped data
        """

        # select feature using self.forward_features
        if self.forward_features is not None:
            data = data[:, :, :, self.forward_features]
        return data

    def select_target_features(self, data: torch.Tensor) -> torch.Tensor:
        """Select target features and reshape data back to the BasicTS framework

        Args:
            data (torch.Tensor): prediction of the model with arbitrary shape.

        Returns:
            torch.Tensor: reshaped data with shape [B, L, N, C]
        """

        # select feature using self.target_features
        data = data[:, :, :, self.target_features]
        return data

    def forward(self, data: tuple, epoch:int = None, iter_num: int = None, train:bool = True, **kwargs) -> tuple:
        """feed forward process for train, val, and test. Note that the outputs are NOT re-scaled.

        Args:
            data (tuple): data (future data, history data). [B, L, N, C] for each of them
            epoch (int, optional): epoch number. Defaults to None.
            iter_num (int, optional): iteration number. Defaults to None.
            train (bool, optional): if in the training process. Defaults to True.

        Returns:
            tuple: (prediction, real_value)
        """

        future_data, history_data, long_history_data = data
        history_data        = self.to_running_device(history_data)      # B, L, N, C
        long_history_data   = self.to_running_device(long_history_data) # B, L, N, C
        future_data         = self.to_running_device(future_data)       # B, L, N, C

        history_data = self.select_input_features(history_data)
        long_history_data = self.select_input_features(long_history_data)

        # feed forward
        model_return = self.model(history_data=history_data, long_history_data=long_history_data, future_data=None, batch_seen=iter_num, epoch=epoch)
        if isinstance(model_return, tuple):
            prediction = model_return[0]
            extra_return = model_return[1:]
        else:
            prediction = model_return
            extra_return = ()

        batch_size, length, num_nodes, _ = future_data.shape
        assert list(prediction.shape)[:3] == [batch_size, length, num_nodes], \
            "error shape of the output, edit the forward function to reshape it to [B, L, N, C]"

        # post process
        prediction = self.select_target_features(prediction)
        real_value = self.select_target_features(future_data)
        if extra_return:
            return (prediction, real_value) + extra_return
        return prediction, real_value

    def gate_balance_weight(self, epoch: int) -> float:
        if not self.gate_balance_regularization or not self.gate_balance_regularization.get("enabled", False):
            return 0.0
        base_weight = float(self.gate_balance_regularization.get("weight", 1e-3))
        warm_epochs = int(self.gate_balance_regularization.get("warm_epochs", 100))
        if warm_epochs <= 0:
            return base_weight
        return base_weight * max(0.0, 1.0 - float(epoch - 1) / float(warm_epochs))

    def train_iters(self, epoch: int, iter_index: int, data) -> torch.Tensor:
        iter_num = (epoch - 1) * self.iter_per_epoch + iter_index
        forward_return = list(self.forward(data=data, epoch=epoch, iter_num=iter_num, train=True))

        prediction_rescaled = SCALER_REGISTRY.get(self.scaler["func"])(forward_return[0], **self.scaler["args"])
        real_value_rescaled = SCALER_REGISTRY.get(self.scaler["func"])(forward_return[1], **self.scaler["args"])

        if self.cl_param:
            cl_length = self.curriculum_learning(epoch=epoch)
            prediction_for_loss = prediction_rescaled[:, :cl_length, :, :]
            real_value_for_loss = real_value_rescaled[:, :cl_length, :, :]
        else:
            prediction_for_loss = prediction_rescaled
            real_value_for_loss = real_value_rescaled

        if self.horizon_weighting and self.horizon_weighting.get("enabled", False):
            weights = torch.as_tensor(self.horizon_weighting["weights"][:prediction_for_loss.size(1)])
            loss = self.weighted_masked_mae(prediction_for_loss, real_value_for_loss, weights)
        else:
            loss = self.metric_forward(self.loss, [prediction_for_loss, real_value_for_loss])

        if len(forward_return) >= 3:
            gate = forward_return[2]
            gate_weight = self.gate_balance_weight(epoch)
            if gate_weight > 0:
                target = float(self.gate_balance_regularization.get("target", 0.5))
                loss = loss + gate_weight * torch.mean((gate - target) ** 2)

        for metric_name, metric_func in self.metrics.items():
            metric_item = self.metric_forward(metric_func, [prediction_for_loss, real_value_for_loss])
            self.update_epoch_meter("train_" + metric_name, metric_item.item())
        return loss
