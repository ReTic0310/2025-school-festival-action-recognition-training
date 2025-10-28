"""
評価指標計算ユーティリティ

このモジュールは精度、F1スコア、混同行列などの
評価指標の計算と可視化機能を提供します。
"""

import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from typing import List, Dict, Tuple, Optional, Union
from pathlib import Path
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report,
    roc_curve,
    auc,
)
from sklearn.preprocessing import label_binarize
import json

# 日本語フォント設定（警告を回避）
import matplotlib
import matplotlib.font_manager as fm

# 日本語フォントを検索して設定
japanese_fonts = [f.name for f in fm.fontManager.ttflist if 'CJK' in f.name or 'Noto Sans' in f.name]
if japanese_fonts:
    matplotlib.rcParams['font.sans-serif'] = [japanese_fonts[0]] + ['DejaVu Sans']
else:
    # フォールバック
    matplotlib.rcParams['font.sans-serif'] = ['DejaVu Sans']
matplotlib.rcParams['axes.unicode_minus'] = False


def compute_accuracy(
    y_true: np.ndarray,
    y_pred: np.ndarray,
) -> float:
    """
    精度を計算
    
    Args:
        y_true: 正解ラベル
        y_pred: 予測ラベル
        
    Returns:
        accuracy: 精度
    """
    return accuracy_score(y_true, y_pred)


def compute_precision(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    average: str = "macro",
) -> float:
    """
    適合率（Precision）を計算
    
    Args:
        y_true: 正解ラベル
        y_pred: 予測ラベル
        average: 平均方法（'macro', 'micro', 'weighted'）
        
    Returns:
        precision: 適合率
    """
    return precision_score(y_true, y_pred, average=average, zero_division=0)


def compute_recall(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    average: str = "macro",
) -> float:
    """
    再現率（Recall）を計算
    
    Args:
        y_true: 正解ラベル
        y_pred: 予測ラベル
        average: 平均方法（'macro', 'micro', 'weighted'）
        
    Returns:
        recall: 再現率
    """
    return recall_score(y_true, y_pred, average=average, zero_division=0)


def compute_f1_scores(
    y_true: np.ndarray,
    y_pred: np.ndarray,
) -> Dict[str, float]:
    """
    F1スコア（マクロ・マイクロ・重み付き）を計算
    
    Args:
        y_true: 正解ラベル
        y_pred: 予測ラベル
        
    Returns:
        scores: F1スコアの辞書
    """
    scores = {
        'f1_macro': f1_score(y_true, y_pred, average='macro', zero_division=0),
        'f1_micro': f1_score(y_true, y_pred, average='micro', zero_division=0),
        'f1_weighted': f1_score(y_true, y_pred, average='weighted', zero_division=0),
    }
    
    return scores


def compute_confusion_matrix(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    normalize: Optional[str] = None,
) -> np.ndarray:
    """
    混同行列を計算
    
    Args:
        y_true: 正解ラベル
        y_pred: 予測ラベル
        normalize: 正規化方法（None, 'true', 'pred', 'all'）
        
    Returns:
        cm: 混同行列
    """
    return confusion_matrix(y_true, y_pred, normalize=normalize)


def plot_confusion_matrix(
    cm: np.ndarray,
    class_names: List[str],
    output_path: Optional[Union[str, Path]] = None,
    normalize: bool = False,
    title: str = "混同行列",
    figsize: Tuple[int, int] = (10, 8),
    cmap: str = "Blues",
) -> None:
    """
    混同行列を可視化
    
    Args:
        cm: 混同行列
        class_names: クラス名のリスト
        output_path: 保存先のパス（Noneの場合は表示のみ）
        normalize: 正規化するかどうか
        title: グラフのタイトル
        figsize: 図のサイズ
        cmap: カラーマップ
    """
    if normalize:
        cm = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis]
        fmt = '.2f'
    else:
        # 整数に変換してからフォーマット
        cm = cm.astype('int')
        fmt = 'd'
    
    plt.figure(figsize=figsize)
    sns.heatmap(
        cm,
        annot=True,
        fmt=fmt,
        cmap=cmap,
        xticklabels=class_names,
        yticklabels=class_names,
        cbar_kws={'label': '正規化された値' if normalize else 'サンプル数'},
    )
    
    plt.title(title, fontsize=16, pad=20)
    plt.ylabel('正解ラベル', fontsize=12)
    plt.xlabel('予測ラベル', fontsize=12)
    plt.tight_layout()
    
    if output_path:
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(output_path, dpi=300, bbox_inches='tight')
        print(f"混同行列を保存しました: {output_path}")
    else:
        plt.show()
    
    plt.close()


def compute_classification_report(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    class_names: Optional[List[str]] = None,
    output_dict: bool = False,
) -> Union[str, Dict]:
    """
    詳細な分類レポートを生成
    
    Args:
        y_true: 正解ラベル
        y_pred: 予測ラベル
        class_names: クラス名のリスト
        output_dict: 辞書形式で出力するかどうか
        
    Returns:
        report: 分類レポート（文字列または辞書）
    """
    return classification_report(
        y_true,
        y_pred,
        target_names=class_names,
        output_dict=output_dict,
        zero_division=0,
    )


def plot_classification_report(
    report_dict: Dict,
    output_path: Optional[Union[str, Path]] = None,
    title: str = "クラス別評価指標",
    figsize: Tuple[int, int] = (12, 6),
) -> None:
    """
    分類レポートを可視化
    
    Args:
        report_dict: 分類レポートの辞書
        output_path: 保存先のパス
        title: グラフのタイトル
        figsize: 図のサイズ
    """
    # マクロ平均などを除外
    classes = [k for k in report_dict.keys() if k not in ['accuracy', 'macro avg', 'weighted avg']]
    
    metrics = ['precision', 'recall', 'f1-score']
    data = {metric: [report_dict[cls][metric] for cls in classes] for metric in metrics}
    
    x = np.arange(len(classes))
    width = 0.25
    
    plt.figure(figsize=figsize)
    
    for i, metric in enumerate(metrics):
        plt.bar(x + i * width, data[metric], width, label=metric.capitalize())
    
    plt.xlabel('クラス', fontsize=12)
    plt.ylabel('スコア', fontsize=12)
    plt.title(title, fontsize=16, pad=20)
    plt.xticks(x + width, classes, rotation=45, ha='right')
    plt.ylim(0, 1.1)
    plt.legend()
    plt.grid(axis='y', alpha=0.3)
    plt.tight_layout()
    
    if output_path:
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(output_path, dpi=300, bbox_inches='tight')
        print(f"分類レポートを保存しました: {output_path}")
    else:
        plt.show()
    
    plt.close()


def compute_roc_auc_multiclass(
    y_true: np.ndarray,
    y_scores: np.ndarray,
    n_classes: int,
) -> Dict:
    """
    マルチクラス分類のROC曲線とAUCを計算
    
    Args:
        y_true: 正解ラベル
        y_scores: 予測確率（クラスごと）
        n_classes: クラス数
        
    Returns:
        roc_data: ROC曲線データの辞書
    """
    # ラベルをバイナリ化
    y_true_bin = label_binarize(y_true, classes=range(n_classes))
    
    roc_data = {}
    
    # クラスごとのROC曲線を計算
    for i in range(n_classes):
        fpr, tpr, _ = roc_curve(y_true_bin[:, i], y_scores[:, i])
        roc_auc = auc(fpr, tpr)
        
        roc_data[f'class_{i}'] = {
            'fpr': fpr.tolist(),
            'tpr': tpr.tolist(),
            'auc': float(roc_auc),
        }
    
    # マイクロ平均
    fpr_micro, tpr_micro, _ = roc_curve(y_true_bin.ravel(), y_scores.ravel())
    roc_auc_micro = auc(fpr_micro, tpr_micro)
    
    roc_data['micro_avg'] = {
        'fpr': fpr_micro.tolist(),
        'tpr': tpr_micro.tolist(),
        'auc': float(roc_auc_micro),
    }
    
    return roc_data


def plot_roc_curves(
    roc_data: Dict,
    class_names: List[str],
    output_path: Optional[Union[str, Path]] = None,
    title: str = "ROC曲線（マルチクラス）",
    figsize: Tuple[int, int] = (10, 8),
) -> None:
    """
    ROC曲線を可視化
    
    Args:
        roc_data: ROC曲線データの辞書
        class_names: クラス名のリスト
        output_path: 保存先のパス
        title: グラフのタイトル
        figsize: 図のサイズ
    """
    plt.figure(figsize=figsize)
    
    # クラスごとのROC曲線
    for i, class_name in enumerate(class_names):
        class_key = f'class_{i}'
        if class_key in roc_data:
            data = roc_data[class_key]
            plt.plot(
                data['fpr'],
                data['tpr'],
                label=f'{class_name} (AUC = {data["auc"]:.2f})',
                linewidth=2,
            )
    
    # マイクロ平均
    if 'micro_avg' in roc_data:
        data = roc_data['micro_avg']
        plt.plot(
            data['fpr'],
            data['tpr'],
            label=f'マイクロ平均 (AUC = {data["auc"]:.2f})',
            linewidth=3,
            linestyle='--',
            color='navy',
        )
    
    # 対角線（ランダム予測）
    plt.plot([0, 1], [0, 1], 'k--', linewidth=1, label='ランダム')
    
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel('偽陽性率 (False Positive Rate)', fontsize=12)
    plt.ylabel('真陽性率 (True Positive Rate)', fontsize=12)
    plt.title(title, fontsize=16, pad=20)
    plt.legend(loc='lower right', fontsize=10)
    plt.grid(alpha=0.3)
    plt.tight_layout()
    
    if output_path:
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(output_path, dpi=300, bbox_inches='tight')
        print(f"ROC曲線を保存しました: {output_path}")
    else:
        plt.show()
    
    plt.close()


def save_evaluation_results(
    results: Dict,
    output_path: Union[str, Path],
) -> None:
    """
    評価結果をJSONファイルとして保存
    
    Args:
        results: 評価結果の辞書
        output_path: 保存先のパス
    """
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    
    with open(output_path, 'w', encoding='utf-8') as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    
    print(f"評価結果を保存しました: {output_path}")


def print_evaluation_summary(
    accuracy: float,
    f1_scores: Dict[str, float],
    class_report: Dict,
) -> None:
    """
    評価サマリーを見やすく表示
    
    Args:
        accuracy: 精度
        f1_scores: F1スコアの辞書
        class_report: クラス別レポート
    """
    print("\n" + "="*60)
    print("評価結果サマリー")
    print("="*60)
    
    print(f"\n全体精度: {accuracy:.4f} ({accuracy*100:.2f}%)")
    
    print(f"\nF1スコア:")
    print(f"  マクロ平均:     {f1_scores['f1_macro']:.4f}")
    print(f"  マイクロ平均:   {f1_scores['f1_micro']:.4f}")
    print(f"  重み付き平均:   {f1_scores['f1_weighted']:.4f}")
    
    print(f"\nクラス別詳細:")
    print(f"{'クラス':<20} {'精度':<10} {'再現率':<10} {'F1':<10} {'サンプル数':<10}")
    print("-"*60)
    
    for class_name, metrics in class_report.items():
        if class_name not in ['accuracy', 'macro avg', 'weighted avg']:
            print(f"{class_name:<20} "
                  f"{metrics['precision']:<10.4f} "
                  f"{metrics['recall']:<10.4f} "
                  f"{metrics['f1-score']:<10.4f} "
                  f"{int(metrics['support']):<10}")
    
    print("-"*60)
    
    if 'macro avg' in class_report:
        print(f"{'マクロ平均':<20} "
              f"{class_report['macro avg']['precision']:<10.4f} "
              f"{class_report['macro avg']['recall']:<10.4f} "
              f"{class_report['macro avg']['f1-score']:<10.4f} "
              f"{int(class_report['macro avg']['support']):<10}")
    
    if 'weighted avg' in class_report:
        print(f"{'重み付き平均':<20} "
              f"{class_report['weighted avg']['precision']:<10.4f} "
              f"{class_report['weighted avg']['recall']:<10.4f} "
              f"{class_report['weighted avg']['f1-score']:<10.4f} "
              f"{int(class_report['weighted avg']['support']):<10}")
    
    print("="*60 + "\n")


def plot_training_history(
    history: Dict[str, List[float]],
    output_path: Optional[Union[str, Path]] = None,
    title: str = "学習履歴",
    figsize: Tuple[int, int] = (12, 5),
) -> None:
    """
    学習履歴（損失・精度）を可視化
    
    Args:
        history: 学習履歴の辞書（'train_loss', 'val_loss', 'train_acc', 'val_acc'）
        output_path: 保存先のパス
        title: グラフのタイトル
        figsize: 図のサイズ
    """
    fig, axes = plt.subplots(1, 2, figsize=figsize)
    
    # 損失のプロット
    if 'train_loss' in history:
        axes[0].plot(history['train_loss'], label='Train Loss', linewidth=2)
    if 'val_loss' in history:
        axes[0].plot(history['val_loss'], label='Val Loss', linewidth=2)
    
    axes[0].set_xlabel('エポック', fontsize=12)
    axes[0].set_ylabel('損失', fontsize=12)
    axes[0].set_title('学習損失', fontsize=14)
    axes[0].legend()
    axes[0].grid(alpha=0.3)
    
    # 精度のプロット
    if 'train_acc' in history:
        axes[1].plot(history['train_acc'], label='Train Accuracy', linewidth=2)
    if 'val_acc' in history:
        axes[1].plot(history['val_acc'], label='Val Accuracy', linewidth=2)
    
    axes[1].set_xlabel('エポック', fontsize=12)
    axes[1].set_ylabel('精度', fontsize=12)
    axes[1].set_title('学習精度', fontsize=14)
    axes[1].legend()
    axes[1].grid(alpha=0.3)
    
    plt.suptitle(title, fontsize=16, y=1.02)
    plt.tight_layout()
    
    if output_path:
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(output_path, dpi=300, bbox_inches='tight')
        print(f"学習履歴を保存しました: {output_path}")
    else:
        plt.show()
    
    plt.close()


if __name__ == "__main__":
    # テスト用コード
    np.random.seed(42)
    
    # ダミーデータを生成
    n_samples = 100
    n_classes = 4
    
    y_true = np.random.randint(0, n_classes, n_samples)
    y_pred = y_true.copy()
    # 20%を誤分類
    errors = np.random.choice(n_samples, size=int(n_samples * 0.2), replace=False)
    y_pred[errors] = np.random.randint(0, n_classes, len(errors))
    
    class_names = ['advance', 'hold', 'release', 'reverse']
    
    # 評価指標を計算
    accuracy = compute_accuracy(y_true, y_pred)
    f1_scores = compute_f1_scores(y_true, y_pred)
    cm = compute_confusion_matrix(y_true, y_pred)
    report = compute_classification_report(y_true, y_pred, class_names, output_dict=True)
    
    # サマリーを表示
    print_evaluation_summary(accuracy, f1_scores, report)
    
    # 混同行列を可視化（表示のみ）
    plot_confusion_matrix(cm, class_names)

