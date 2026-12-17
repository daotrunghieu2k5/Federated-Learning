"""Flower ClientApp: nhận mô hình toàn cục, huấn luyện cục bộ và gửi cập nhật."""
import torch
from flwr.client import ClientApp, NumPyClient
from flwr.common import Context

from data import load_client_data
from task import IDSNet, get_weights, set_seed, set_weights, test, train_local


class IDSClient(NumPyClient):
    def __init__(self, model, trainloader, valloader, local_epochs, lr):
        self.model = model
        self.trainloader = trainloader
        self.valloader = valloader
        self.local_epochs = local_epochs
        self.lr = lr
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    def fit(self, parameters, config):
        # parameters là w_t nhận từ Server ở đầu vòng liên kết.
        set_weights(self.model, parameters)
        mu = float(config.get("proximal_mu", 0.0))
        loss = train_local(
            self.model,
            self.trainloader,
            epochs=self.local_epochs,
            lr=self.lr,
            device=self.device,
            global_params=parameters,
            mu=mu,
        )
        return (
            get_weights(self.model),
            len(self.trainloader.dataset),
            {"train_loss": float(loss)},
        )

    def evaluate(self, parameters, config):
        set_weights(self.model, parameters)
        loss, metrics = test(self.model, self.valloader, self.device)
        return float(loss), len(self.valloader.dataset), metrics


def client_fn(context: Context):
    partition_id = int(context.node_config["partition-id"])
    num_partitions = int(context.node_config["num-partitions"])
    cfg = context.run_config

    epochs = int(cfg.get("local-epochs", 3))
    lr = float(cfg.get("learning-rate", 0.01))
    batch_size = int(cfg.get("batch-size", 64))
    task_mode = str(cfg.get("task-mode", "binary"))
    partition_type = str(cfg.get("partition-type", "iid"))
    alpha = float(cfg.get("alpha", 0.5))
    seed = int(cfg.get("seed", 42))
    data_dir = str(cfg.get("data-dir", "data/processed"))
    set_seed(seed + partition_id)

    trainloader, valloader, in_dim, n_classes = load_client_data(
        partition_id=partition_id,
        num_partitions=num_partitions,
        task_mode=task_mode,
        partition_type=partition_type,
        alpha=alpha,
        batch_size=batch_size,
        seed=seed,
        data_dir=data_dir,
    )
    model = IDSNet(in_dim, n_classes)
    return IDSClient(model, trainloader, valloader, epochs, lr).to_client()


app = ClientApp(client_fn=client_fn)
