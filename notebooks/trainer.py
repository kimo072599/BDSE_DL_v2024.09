import torch


def dice_coefficient(pred, target):
    smooth = 1.0  # avoid division by zero

    pred = (pred > 0.5).float()

    intersection = (pred * target).sum(dim=[1, 2, 3])
    union = pred.sum(dim=[1, 2, 3]) + target.sum(dim=[1, 2, 3])

    dice = (2.0 * intersection + smooth) / (union + smooth)
    return dice.mean()


class SimpleTrainer:
    """A model trainer for classification models."""

    def __init__(self, model, loss_fn, optimizer, device="cuda:0"):

        self.loss_fn = loss_fn
        self.optimizer = optimizer
        self.device = device
        self.model = self.to_gpu(model)

    def to_gpu(self, obj):
        """將張量或模型送至GPU。"""
        return obj.to(self.device)

    def train_step(self, dataloader, metrics_list):
        self.model.train()
        metrics_sum = {metric: 0 for metric in metrics_list}
        total_samples = 0

        for batch_x, batch_y in dataloader:
            batch_x, batch_y = self.to_gpu(batch_x), self.to_gpu(batch_y)
            self.optimizer.zero_grad()

            outputs = self.model(batch_x)

            loss = self.loss_fn(outputs, batch_y)

            loss.backward()
            self.optimizer.step()

            total_samples += batch_x.shape[0]

            if "loss" in metrics_list:
                metrics_sum["loss"] += loss.item() * batch_x.shape[0]

            if "acc" in metrics_list:
                metrics_sum["acc"] += (
                    (outputs.argmax(1) == batch_y).float().sum().item()
                )
            if "dice" in metrics_list:
                metrics_sum["dice"] += (
                    dice_coefficient(outputs, batch_y) * batch_x.shape[0]
                )

        return {metric: metrics_sum[metric] / total_samples for metric in metrics_list}

    def test_step(self, dataloader, metrics_list):
        self.model.eval()
        total_samples = 0
        metrics_sum = {metric: 0 for metric in metrics_list}

        with torch.no_grad():
            for batch_x, batch_y in dataloader:
                batch_x, batch_y = self.to_gpu(batch_x), self.to_gpu(batch_y)
                outputs = self.model(batch_x)
                total_samples += batch_x.shape[0]

                for metric in metrics_list:
                    if metric == "loss":
                        metrics_sum["loss"] += (
                            self.loss_fn(outputs, batch_y).item() * batch_x.shape[0]
                        )
                    if metric == "acc":
                        metrics_sum["acc"] += (
                            (outputs.argmax(1) == batch_y).float().sum().item()
                        )
                    if metric == "dice":
                        metrics_sum["dice"] += (
                            dice_coefficient(outputs, batch_y) * batch_x.shape[0]
                        )

        return {metric: metrics_sum[metric] / total_samples for metric in metrics_list}

    def fit(self, dataloader_train, dataloader_test, num_epochs, metrics_list):

        metrics = {metric: {"train": [], "test": []} for metric in metrics_list}
        for epoch in range(num_epochs):
            results_train = self.train_step(dataloader_train, metrics_list)
            results_test = self.test_step(dataloader_test, metrics_list)

            for metric in metrics_list:
                metrics[metric]["train"].append(results_train[metric])
                metrics[metric]["test"].append(results_test[metric])

            print(
                f"Epoch {epoch}: "
                + ", ".join(
                    [
                        f"{metric} train={results_train[metric]}, test={results_test[metric]}"
                        for metric in metrics_list
                    ]
                )
            )
        return metrics

    def __call__(self, x):
        self.model.eval()  # 啟動推理 (Inference) 模式
        return self.model(x)  # 執行推理
