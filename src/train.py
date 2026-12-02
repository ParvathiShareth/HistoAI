import os
import csv
import random
import argparse
import yaml
import numpy as np
import torch
import torch.nn as nn

from torch.utils.data import DataLoader, Subset
from pcam_dataset import PCamDataset
from models.custom_cnn import CustomCNN


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def run_epoch(model, loader, criterion, optimizer, device, training):
    model.train() if training else model.eval()

    total_loss = 0.0
    correct = 0
    total = 0

    context = torch.enable_grad() if training else torch.no_grad()

    with context:
        for images, labels in loader:
            images = images.to(device)
            labels = labels.to(device)

            if training:
                optimizer.zero_grad(set_to_none=True)

            outputs = model(images)
            loss = criterion(outputs, labels)

            if training:
                loss.backward()
                optimizer.step()

            batch_size = labels.size(0)
            total_loss += loss.item() * batch_size

            predictions = outputs.argmax(dim=1)
            correct += (predictions == labels).sum().item()
            total += batch_size

    return total_loss / total, correct / total


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--config",
        default="configs/training_config.yaml"
    )
    parser.add_argument(
        "--train-limit",
        type=int,
        default=2048
    )
    parser.add_argument(
        "--val-limit",
        type=int,
        default=512
    )
    args = parser.parse_args()

    with open(args.config, "r") as file:
        config = yaml.safe_load(file)

    seed = config["project"]["seed"]
    set_seed(seed)

    torch.set_num_threads(config["training"]["cpu_threads"])
    device = torch.device("cpu")

    batch_size = config["training"]["batch_size"]

    print("Device:", device)
    print("Training limit:", args.train_limit)
    print("Validation limit:", args.val_limit)

    train_dataset = PCamDataset(
        config["data"]["train_images"],
        config["data"]["train_labels"]
    )

    val_dataset = PCamDataset(
        config["data"]["val_images"],
        config["data"]["val_labels"]
    )

    if args.train_limit > len(train_dataset):
        raise ValueError("Training limit exceeds dataset size")

    if args.val_limit > len(val_dataset):
        raise ValueError("Validation limit exceeds dataset size")

    train_indices = np.random.default_rng(seed).choice(
        len(train_dataset),
        size=args.train_limit,
        replace=False
    )

    val_indices = np.random.default_rng(seed + 1).choice(
        len(val_dataset),
        size=args.val_limit,
        replace=False
    )

    train_subset = Subset(train_dataset, train_indices.tolist())
    val_subset = Subset(val_dataset, val_indices.tolist())

    train_loader = DataLoader(
        train_subset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=0,
        pin_memory=False
    )

    val_loader = DataLoader(
        val_subset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=0,
        pin_memory=False
    )

    model = CustomCNN().to(device)

    criterion = nn.CrossEntropyLoss()

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=config["training"]["learning_rate"],
        weight_decay=config["training"]["weight_decay"]
    )

    checkpoint_dir = config["output"]["checkpoint_dir"]
    log_dir = config["output"]["log_dir"]

    os.makedirs(checkpoint_dir, exist_ok=True)
    os.makedirs(log_dir, exist_ok=True)

    log_path = os.path.join(log_dir, "custom_cnn_training.csv")
    checkpoint_path = os.path.join(
        checkpoint_dir,
        "custom_cnn_best.pt"
    )

    best_val_loss = float("inf")

    with open(log_path, "w", newline="") as csvfile:
        writer = csv.writer(csvfile)
        writer.writerow([
            "epoch",
            "train_loss",
            "train_accuracy",
            "val_loss",
            "val_accuracy"
        ])

        for epoch in range(config["training"]["epochs"]):
            train_loss, train_acc = run_epoch(
                model, train_loader, criterion,
                optimizer, device, True
            )

            val_loss, val_acc = run_epoch(
                model, val_loader, criterion,
                optimizer, device, False
            )

            writer.writerow([
                epoch + 1,
                train_loss,
                train_acc,
                val_loss,
                val_acc
            ])
            csvfile.flush()

            print(
                f"Epoch {epoch + 1}: "
                f"Train loss={train_loss:.4f}, "
                f"Train accuracy={train_acc:.4f}, "
                f"Val loss={val_loss:.4f}, "
                f"Val accuracy={val_acc:.4f}"
            )

            if val_loss < best_val_loss:
                best_val_loss = val_loss

                torch.save({
                    "epoch": epoch + 1,
                    "model_state_dict": model.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "val_loss": val_loss,
                    "val_accuracy": val_acc,
                    "seed": seed
                }, checkpoint_path)

                print("Best checkpoint saved:", checkpoint_path)

    print("\nTraining completed.")
    print("Training log:", log_path)


if __name__ == "__main__":
    main()
