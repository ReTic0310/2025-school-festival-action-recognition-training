"""
VideoMAE v2 学習スクリプト

VideoMAE v2モデルを使用してジェスチャー認識モデルを学習します。
Hugging Face Trainers APIを使用して、混合精度学習、
Gradient Accumulation、Early Stoppingなどをサポートします。
"""

import argparse
import yaml
from pathlib import Path
import sys
import numpy as np
import torch
from torch.utils.data import Dataset
from transformers import (
    VideoMAEImageProcessor,
    VideoMAEForVideoClassification,
    TrainingArguments,
    Trainer,
    EarlyStoppingCallback,
)
from transformers import set_seed
import evaluate
from tqdm import tqdm

# utilsモジュールをインポート
sys.path.append(str(Path(__file__).parent.parent))
from utils.dataset_utils import load_csv_dataset, load_class_names
from utils.video_utils import preprocess_video


class VideoMAEDataset(Dataset):
    """VideoMAE用のカスタムDataset"""
    
    def __init__(
        self,
        csv_path: Path,
        dataset_root: Path,
        processor: VideoMAEImageProcessor,
        num_frames: int = 16,
        is_training: bool = False,
        temporal_shift: bool = False,
        temporal_shift_ratio: float = 0.3,
    ):
        self.dataset_path = Path(dataset_root)
        self.df = load_csv_dataset(csv_path, dataset_root)
        self.processor = processor
        self.num_frames = num_frames
        self.is_training = is_training
        self.temporal_shift = temporal_shift
        self.temporal_shift_ratio = temporal_shift_ratio
    
    def __len__(self):
        return len(self.df)
    
    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        video_path = Path(row['video_path'])
        label = int(row['label_id'])
        
        try:
            # 動画を前処理
            # 訓練時: 時間的シフトを使用（設定されている場合）
            # 検証/テスト時: 常にuniformサンプリング
            if self.is_training and self.temporal_shift:
                sampling_method = "random_window"
            elif self.is_training:
                sampling_method = "random"
            else:
                sampling_method = "uniform"
            
            frames = preprocess_video(
                video_path,
                num_frames=self.num_frames,
                image_size=224,
                sampling_method=sampling_method,
                normalize=False,  # processorが正規化するのでFalse
                temporal_shift_ratio=self.temporal_shift_ratio,
            )
            
            # [0, 1]範囲に変換（processorが期待する形式）
            if frames.max() > 1.0:
                frames = frames / 255.0
            
            # (T, H, W, C) -> (T, C, H, W)
            frames = np.transpose(frames, (0, 3, 1, 2))
            
            # processorで処理（リスケールは不要）
            inputs = self.processor(
                list(frames),
                return_tensors="pt",
                do_rescale=False,  # 既に0-1の範囲に正規化済み
            )
            
            # pixel_valuesを抽出
            pixel_values = inputs['pixel_values'].squeeze(0)
            
            return {
                'pixel_values': pixel_values,
                'labels': torch.tensor(label, dtype=torch.long),
            }
        
        except Exception as e:
            print(f"\n警告: 動画の読み込みに失敗: {video_path}, エラー: {e}")
            # ダミーデータを返す（正しい形状: [C, T, H, W]）
            dummy_frames = torch.zeros((3, self.num_frames, 224, 224), dtype=torch.float32)
            return {
                'pixel_values': dummy_frames,
                'labels': torch.tensor(label, dtype=torch.long),  # 正しいラベルを使用
            }


def collate_fn(batch):
    """バッチのコレーション関数"""
    pixel_values = torch.stack([item['pixel_values'] for item in batch])
    labels = torch.stack([item['labels'] for item in batch])
    
    return {
        'pixel_values': pixel_values,
        'labels': labels,
    }


def compute_metrics(eval_pred):
    """評価指標の計算"""
    metric = evaluate.load("accuracy")
    
    logits, labels = eval_pred
    predictions = np.argmax(logits, axis=-1)
    
    accuracy = metric.compute(predictions=predictions, references=labels)
    
    return accuracy


def load_config(config_path: Path) -> dict:
    """設定ファイルを読み込む"""
    with open(config_path, 'r', encoding='utf-8') as f:
        config = yaml.safe_load(f)
    
    return config


def main():
    parser = argparse.ArgumentParser(
        description="VideoMAE v2モデルの学習"
    )
    parser.add_argument(
        '--config',
        type=str,
        required=True,
        help="設定ファイルのパス",
    )
    parser.add_argument(
        '--output_dir',
        type=str,
        required=True,
        help="モデル保存先ディレクトリ",
    )
    parser.add_argument(
        '--resume_from_checkpoint',
        type=str,
        default=None,
        help="チェックポイントから再開する場合のパス",
    )
    
    args = parser.parse_args()
    
    # 設定を読み込む
    config_path = Path(args.config)
    if not config_path.exists():
        print(f"エラー: 設定ファイルが見つかりません: {config_path}")
        return
    
    config = load_config(config_path)
    
    # シード値を設定
    seed = config.get('seed', 42)
    set_seed(seed)
    
    # パスを設定
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    dataset_root = Path(config['data']['dataset_path'])
    train_csv = dataset_root / config['data']['train_csv']
    val_csv = dataset_root / config['data']['val_csv']
    class_names_path = dataset_root / config['data']['class_names']
    
    # クラス名を読み込む
    class_names = load_class_names(class_names_path)
    num_labels = len(class_names)
    
    print(f"\n{'='*60}")
    print("VideoMAE v2 学習")
    print(f"{'='*60}")
    print(f"設定ファイル: {config_path}")
    print(f"出力先: {output_dir}")
    print(f"クラス数: {num_labels}")
    print(f"クラス名: {', '.join(class_names)}")
    print(f"{'='*60}\n")
    
    # デバイスの確認
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"使用デバイス: {device}")
    if torch.cuda.is_available():
        print(f"GPU: {torch.cuda.get_device_name(0)}")
        print(f"CUDA Version: {torch.version.cuda}")
    print()
    
    # Image Processorを初期化
    print("Image Processorを初期化中...")
    processor = VideoMAEImageProcessor.from_pretrained(
        config['model']['name']
    )
    
    # データ拡張設定を取得
    augmentation_config = config['data'].get('augmentation', {})
    temporal_shift = augmentation_config.get('temporal_shift', False)
    temporal_shift_ratio = augmentation_config.get('temporal_shift_ratio', 0.3)
    
    # データセットを作成
    print("データセットを読み込み中...")
    print(f"  時間的拡張: {'有効' if temporal_shift else '無効'}")
    if temporal_shift:
        print(f"  時間的シフト割合: {temporal_shift_ratio}")
    
    train_dataset = VideoMAEDataset(
        csv_path=train_csv,
        dataset_root=dataset_root,
        processor=processor,
        num_frames=config['model']['num_frames'],
        is_training=True,
        temporal_shift=temporal_shift,
        temporal_shift_ratio=temporal_shift_ratio,
    )
    
    val_dataset = VideoMAEDataset(
        csv_path=val_csv,
        dataset_root=dataset_root,
        processor=processor,
        num_frames=config['model']['num_frames'],
        is_training=False,
        temporal_shift=False,  # 検証時は常にFalse
        temporal_shift_ratio=temporal_shift_ratio,
    )
    
    print(f"学習データ: {len(train_dataset)} サンプル")
    print(f"検証データ: {len(val_dataset)} サンプル")
    print()
    
    # モデルを初期化
    print("モデルを初期化中...")
    model = VideoMAEForVideoClassification.from_pretrained(
        config['model']['name'],
        num_labels=num_labels,
        id2label={i: label for i, label in enumerate(class_names)},
        label2id={label: i for i, label in enumerate(class_names)},
        ignore_mismatched_sizes=True,
    )
    
    print(f"モデル: {config['model']['name']}")
    print(f"パラメータ数: {sum(p.numel() for p in model.parameters()) / 1e6:.2f}M")
    print()
    
    # Training Argumentsを設定
    training_config = config['training']
    
    # ラベルスムージングの設定を取得
    label_smoothing_factor = training_config.get('label_smoothing_factor', 0.0)
    
    training_args = TrainingArguments(
        output_dir=str(output_dir),
        num_train_epochs=training_config['num_epochs'],
        per_device_train_batch_size=training_config['batch_size'],
        per_device_eval_batch_size=training_config['batch_size'],
        learning_rate=training_config['learning_rate'],
        weight_decay=training_config['weight_decay'],
        warmup_ratio=training_config['warmup_ratio'],
        gradient_accumulation_steps=training_config['gradient_accumulation_steps'],
        fp16=training_config['fp16'] and torch.cuda.is_available(),
        logging_dir=str(output_dir / "logs"),
        logging_steps=training_config['logging_steps'],
        eval_strategy="steps",
        eval_steps=training_config['eval_steps'],
        save_strategy="steps",
        save_steps=training_config['save_steps'],
        save_total_limit=training_config['save_total_limit'],
        load_best_model_at_end=True,
        metric_for_best_model=training_config['metric_for_best_model'],
        greater_is_better=training_config['greater_is_better'],
        report_to="tensorboard",
        remove_unused_columns=False,
        dataloader_num_workers=config['inference'].get('num_workers', 4),
        seed=seed,
        max_grad_norm=training_config.get('max_grad_norm', 1.0),
        lr_scheduler_type=training_config.get('lr_scheduler_type', 'cosine'),
        label_smoothing_factor=label_smoothing_factor,  # ラベルスムージング追加
    )
    
    print(f"学習設定:")
    print(f"  エポック数: {training_config['num_epochs']}")
    print(f"  バッチサイズ: {training_config['batch_size']}")
    print(f"  学習率: {training_config['learning_rate']}")
    print(f"  重み減衰: {training_config['weight_decay']}")
    print(f"  ラベルスムージング: {label_smoothing_factor}")
    print()
    
    # Trainerを初期化
    print("Trainerを初期化中...")
    callbacks = []
    
    # Early Stoppingを追加
    if 'early_stopping_patience' in training_config:
        callbacks.append(
            EarlyStoppingCallback(
                early_stopping_patience=training_config['early_stopping_patience'],
                early_stopping_threshold=training_config.get('early_stopping_threshold', 0.0),
            )
        )
    
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=val_dataset,
        compute_metrics=compute_metrics,
        data_collator=collate_fn,
        callbacks=callbacks,
    )
    
    # 学習を開始
    print(f"\n{'='*60}")
    print("学習を開始します...")
    print(f"{'='*60}\n")
    
    try:
        train_result = trainer.train(
            resume_from_checkpoint=args.resume_from_checkpoint
        )
        
        # 学習結果を保存
        trainer.save_model()
        
        # Processorも保存（推論時に必要）
        processor.save_pretrained(output_dir)
        
        trainer.log_metrics("train", train_result.metrics)
        trainer.save_metrics("train", train_result.metrics)
        trainer.save_state()
        
        print(f"\n{'='*60}")
        print("学習が完了しました！")
        print(f"{'='*60}")
        
        # 最終評価
        print("\n最終評価を実行中...")
        eval_metrics = trainer.evaluate()
        trainer.log_metrics("eval", eval_metrics)
        trainer.save_metrics("eval", eval_metrics)
        
        print(f"\n最終評価結果:")
        for key, value in eval_metrics.items():
            print(f"  {key}: {value:.4f}")
        
        print(f"\nモデルが保存されました: {output_dir}")
        print(f"\n次のステップ:")
        print(f"1. TensorBoardで学習を確認:")
        print(f"   uv run tensorboard --logdir {output_dir}/logs")
        print(f"\n2. モデルを評価:")
        print(f"   uv run python scripts/evaluate_model.py \\")
        print(f"     --model {output_dir} \\")
        print(f"     --test_csv {dataset_root}/test.csv \\")
        print(f"     --output_dir results/evaluation")
        print(f"\n3. 推論を実行:")
        print(f"   uv run python scripts/inference_videomae.py \\")
        print(f"     --model {output_dir} \\")
        print(f"     --video data/input_videos/test.mp4")
    
    except KeyboardInterrupt:
        print("\n\n学習が中断されました。")
        print(f"チェックポイントから再開するには:")
        print(f"  uv run python scripts/train_videomae.py \\")
        print(f"    --config {config_path} \\")
        print(f"    --output_dir {output_dir} \\")
        print(f"    --resume_from_checkpoint {output_dir}/checkpoint-XXXX")
    
    except Exception as e:
        print(f"\nエラーが発生しました: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    main()

