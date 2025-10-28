"""
モデル評価スクリプト

学習済みVideoMAE v2モデルをテストデータで評価し、
混同行列、クラス別精度、ROC曲線などの詳細な評価レポートを生成します。
"""

import argparse
from pathlib import Path
import sys
import numpy as np
import torch
from transformers import VideoMAEImageProcessor, VideoMAEForVideoClassification
from tqdm import tqdm
import json

# utilsモジュールをインポート
sys.path.append(str(Path(__file__).parent.parent))
from utils.dataset_utils import load_csv_dataset, load_class_names
from utils.video_utils import preprocess_video
from utils.metrics import (
    compute_accuracy,
    compute_f1_scores,
    compute_confusion_matrix,
    compute_classification_report,
    plot_confusion_matrix,
    plot_classification_report,
    compute_roc_auc_multiclass,
    plot_roc_curves,
    save_evaluation_results,
    print_evaluation_summary,
)


class ModelEvaluator:
    """モデル評価クラス"""
    
    def __init__(
        self,
        model_path: str,
        device: str = "cuda",
    ):
        self.device = torch.device(device if torch.cuda.is_available() else "cpu")
        
        print(f"モデルを読み込み中: {model_path}")
        
        # processorは元のモデルから読み込む（チェックポイントに保存されていない場合があるため）
        try:
            self.processor = VideoMAEImageProcessor.from_pretrained(model_path)
        except (OSError, IndexError):
            print("チェックポイントからprocessorを読み込めませんでした。元のモデルから読み込みます...")
            self.processor = VideoMAEImageProcessor.from_pretrained("MCG-NJU/videomae-base")
        
        self.model = VideoMAEForVideoClassification.from_pretrained(model_path)
        self.model.to(self.device)
        self.model.eval()
        
        self.id2label = self.model.config.id2label
        self.label2id = self.model.config.label2id
        self.num_frames = self.model.config.num_frames
        self.num_classes = len(self.id2label)
        
        print(f"デバイス: {self.device}")
        print(f"クラス数: {self.num_classes}")
        print(f"クラス: {list(self.id2label.values())}")
    
    def predict_video(self, video_path: Path):
        """単一動画の推論"""
        try:
            # 動画を前処理
            frames = preprocess_video(
                video_path,
                num_frames=self.num_frames,
                image_size=224,
                sampling_method="uniform",
                normalize=False,
            )
            
            # [0, 1]範囲に変換
            if frames.max() > 1.0:
                frames = frames / 255.0
            
            # (T, H, W, C) -> (T, C, H, W)
            frames = np.transpose(frames, (0, 3, 1, 2))
            
            # processorで処理（リスケールは不要）
            inputs = self.processor(list(frames), return_tensors="pt", do_rescale=False)
            pixel_values = inputs['pixel_values'].to(self.device)
            
            # 推論
            with torch.no_grad():
                outputs = self.model(pixel_values=pixel_values)
                logits = outputs.logits
                probs = torch.nn.functional.softmax(logits, dim=-1)
                probs = probs.cpu().numpy()[0]
            
            pred_idx = np.argmax(probs)
            
            return pred_idx, probs
        
        except Exception as e:
            print(f"\n警告: 動画の推論に失敗: {video_path}, エラー: {e}")
            return None, None
    
    def evaluate_dataset(
        self,
        test_csv: Path,
        dataset_root: Path,
    ):
        """
        テストデータセットで評価
        
        Args:
            test_csv: テストCSVのパス
            dataset_root: データセットのルートパス
            
        Returns:
            evaluation_results: 評価結果の辞書
        """
        # テストデータを読み込む
        df = load_csv_dataset(test_csv, dataset_root)
        
        print(f"\nテストデータ: {len(df)} サンプル")
        print("評価を実行中...")
        
        y_true = []
        y_pred = []
        y_scores = []
        failed_videos = []
        
        for idx, row in tqdm(df.iterrows(), total=len(df), desc="推論中"):
            video_path = Path(row['video_path'])
            true_label_id = int(row['label_id'])
            
            pred_label_id, probs = self.predict_video(video_path)
            
            if pred_label_id is not None:
                y_true.append(true_label_id)
                y_pred.append(pred_label_id)
                y_scores.append(probs)
            else:
                failed_videos.append(str(video_path))
        
        if len(y_true) == 0:
            print("エラー: 評価可能なサンプルがありませんでした")
            return None
        
        # numpy配列に変換
        y_true = np.array(y_true)
        y_pred = np.array(y_pred)
        y_scores = np.array(y_scores)
        
        # 評価指標を計算
        print("\n評価指標を計算中...")
        
        accuracy = compute_accuracy(y_true, y_pred)
        f1_scores = compute_f1_scores(y_true, y_pred)
        cm = compute_confusion_matrix(y_true, y_pred)
        cm_normalized = compute_confusion_matrix(y_true, y_pred, normalize='true')
        
        class_names = [self.id2label[i] for i in range(self.num_classes)]
        class_report = compute_classification_report(
            y_true,
            y_pred,
            class_names=class_names,
            output_dict=True,
        )
        
        # ROC曲線を計算
        roc_data = compute_roc_auc_multiclass(y_true, y_scores, self.num_classes)
        
        # 結果を構築
        evaluation_results = {
            'accuracy': float(accuracy),
            'f1_scores': {k: float(v) for k, v in f1_scores.items()},
            'confusion_matrix': cm.tolist(),
            'confusion_matrix_normalized': cm_normalized.tolist(),
            'classification_report': class_report,
            'roc_auc': roc_data,
            'class_names': class_names,
            'num_samples': len(y_true),
            'num_failed': len(failed_videos),
            'failed_videos': failed_videos,
        }
        
        return evaluation_results


def main():
    parser = argparse.ArgumentParser(
        description="VideoMAE v2モデルの評価"
    )
    parser.add_argument(
        '--model',
        type=str,
        required=True,
        help="学習済みモデルのパス",
    )
    parser.add_argument(
        '--test_csv',
        type=str,
        required=True,
        help="テストCSVのパス",
    )
    parser.add_argument(
        '--output_dir',
        type=str,
        required=True,
        help="結果保存先ディレクトリ",
    )
    parser.add_argument(
        '--device',
        type=str,
        default="cuda",
        help="使用デバイス（cuda/cpu）",
    )
    
    args = parser.parse_args()
    
    # パスを変換
    model_path = Path(args.model)
    test_csv = Path(args.test_csv)
    output_dir = Path(args.output_dir)
    
    # 入力確認
    if not model_path.exists():
        print(f"エラー: モデルが見つかりません: {model_path}")
        return
    
    if not test_csv.exists():
        print(f"エラー: テストCSVが見つかりません: {test_csv}")
        return
    
    # 出力ディレクトリを作成
    output_dir.mkdir(parents=True, exist_ok=True)
    
    print(f"\n{'='*60}")
    print("モデル評価")
    print(f"{'='*60}")
    print(f"モデル: {model_path}")
    print(f"テストCSV: {test_csv}")
    print(f"出力先: {output_dir}")
    print(f"{'='*60}\n")
    
    # データセットのルートパスを推定
    dataset_root = test_csv.parent
    
    # 評価クラスを初期化
    evaluator = ModelEvaluator(
        model_path=str(model_path),
        device=args.device,
    )
    
    # 評価を実行
    results = evaluator.evaluate_dataset(
        test_csv=test_csv,
        dataset_root=dataset_root,
    )
    
    if results is None:
        print("評価に失敗しました")
        return
    
    # 評価サマリーを表示
    print_evaluation_summary(
        accuracy=results['accuracy'],
        f1_scores=results['f1_scores'],
        class_report=results['classification_report'],
    )
    
    # 混同行列を可視化
    print("混同行列を生成中...")
    cm = np.array(results['confusion_matrix'])
    cm_normalized = np.array(results['confusion_matrix_normalized'])
    class_names = results['class_names']
    
    plot_confusion_matrix(
        cm,
        class_names,
        output_path=output_dir / "confusion_matrix.png",
        normalize=False,
        title="混同行列",
    )
    
    plot_confusion_matrix(
        cm_normalized,
        class_names,
        output_path=output_dir / "confusion_matrix_normalized.png",
        normalize=False,  # 既に正規化済み
        title="混同行列（正規化）",
    )
    
    # クラス別レポートを可視化
    print("分類レポートを生成中...")
    plot_classification_report(
        results['classification_report'],
        output_path=output_dir / "classification_report.png",
    )
    
    # ROC曲線を可視化
    print("ROC曲線を生成中...")
    plot_roc_curves(
        results['roc_auc'],
        class_names,
        output_path=output_dir / "roc_curves.png",
    )
    
    # 結果をJSONとして保存
    print("評価結果を保存中...")
    save_evaluation_results(
        results,
        output_path=output_dir / "evaluation_results.json",
    )
    
    # テキストレポートを保存
    report_path = output_dir / "evaluation_report.txt"
    with open(report_path, 'w', encoding='utf-8') as f:
        f.write("="*60 + "\n")
        f.write("VideoMAE v2 評価レポート\n")
        f.write("="*60 + "\n\n")
        
        f.write(f"モデル: {model_path}\n")
        f.write(f"テストCSV: {test_csv}\n")
        f.write(f"サンプル数: {results['num_samples']}\n")
        f.write(f"失敗数: {results['num_failed']}\n\n")
        
        f.write(f"全体精度: {results['accuracy']:.4f} ({results['accuracy']*100:.2f}%)\n\n")
        
        f.write("F1スコア:\n")
        for key, value in results['f1_scores'].items():
            f.write(f"  {key}: {value:.4f}\n")
        
        f.write("\n" + "="*60 + "\n")
        f.write("クラス別詳細\n")
        f.write("="*60 + "\n\n")
        
        f.write(f"{'クラス':<20} {'精度':<10} {'再現率':<10} {'F1':<10} {'サンプル数':<10}\n")
        f.write("-"*60 + "\n")
        
        for class_name in class_names:
            if class_name in results['classification_report']:
                metrics = results['classification_report'][class_name]
                f.write(f"{class_name:<20} "
                       f"{metrics['precision']:<10.4f} "
                       f"{metrics['recall']:<10.4f} "
                       f"{metrics['f1-score']:<10.4f} "
                       f"{int(metrics['support']):<10}\n")
        
        f.write("\n" + "="*60 + "\n")
        f.write("ROC AUC\n")
        f.write("="*60 + "\n\n")
        
        for i, class_name in enumerate(class_names):
            class_key = f'class_{i}'
            if class_key in results['roc_auc']:
                auc_value = results['roc_auc'][class_key]['auc']
                f.write(f"{class_name}: {auc_value:.4f}\n")
        
        if 'micro_avg' in results['roc_auc']:
            auc_value = results['roc_auc']['micro_avg']['auc']
            f.write(f"\nマイクロ平均: {auc_value:.4f}\n")
    
    print(f"レポートを保存しました: {report_path}")
    
    print(f"\n{'='*60}")
    print("✅ 評価が完了しました！")
    print(f"{'='*60}")
    print(f"\n出力ファイル:")
    print(f"  - 混同行列: {output_dir}/confusion_matrix.png")
    print(f"  - 混同行列（正規化）: {output_dir}/confusion_matrix_normalized.png")
    print(f"  - 分類レポート: {output_dir}/classification_report.png")
    print(f"  - ROC曲線: {output_dir}/roc_curves.png")
    print(f"  - 評価結果（JSON）: {output_dir}/evaluation_results.json")
    print(f"  - 評価レポート（テキスト）: {output_dir}/evaluation_report.txt")
    
    if results['num_failed'] > 0:
        print(f"\n⚠️  {results['num_failed']}個のサンプルの処理に失敗しました")
        print(f"   詳細はevaluation_results.jsonを確認してください")


if __name__ == "__main__":
    main()

