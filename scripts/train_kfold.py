#!/usr/bin/env python3
"""
k-fold Cross-Validation for VideoMAE v2
動画ベースのGroup k-foldを使用してデータリークを防ぐ
"""

import argparse
import yaml
import os
import pandas as pd
import numpy as np
from pathlib import Path
import re
from sklearn.model_selection import GroupKFold
import json
import subprocess
import shutil

def extract_video_group(video_path):
    """
    クリップのファイル名から元動画のグループIDを推定
    例: advance_0015.mp4 → グループ1（動画2）
    """
    match = re.search(r'_(\d+)\.mp4', video_path)
    if match:
        num = int(match.group(1))
        # 各動画から約50個のクリップが生成されると仮定
        # 0-12: 動画0, 13-24: 動画1, 25-36: 動画2, 37-49: 動画3
        if num <= 12:
            return 0
        elif num <= 24:
            return 1
        elif num <= 36:
            return 2
        else:
            return 3
    return 0

def create_kfold_splits(dataset_dir, n_splits=4):
    """
    動画ベースのk-fold分割を作成
    """
    print(f'\n{"="*70}')
    print(f'k-fold Cross-Validation Setup (k={n_splits})')
    print(f'{"="*70}')
    
    # 既存のCSVを結合
    train_csv = Path(dataset_dir) / 'train.csv'
    val_csv = Path(dataset_dir) / 'val.csv'
    test_csv = Path(dataset_dir) / 'test.csv'
    
    dfs = []
    for csv_file in [train_csv, val_csv, test_csv]:
        if csv_file.exists():
            dfs.append(pd.read_csv(csv_file))
    
    if not dfs:
        raise ValueError(f'CSVファイルが見つかりません: {dataset_dir}')
    
    # 全データを結合
    all_data = pd.concat(dfs, ignore_index=True)
    print(f'\n📊 データセット情報:')
    print(f'  合計サンプル数: {len(all_data)}')
    
    # 動画グループを抽出
    all_data['video_group'] = all_data['video_path'].apply(extract_video_group)
    
    print(f'\n📹 動画グループごとのサンプル数:')
    for group in sorted(all_data['video_group'].unique()):
        count = len(all_data[all_data['video_group'] == group])
        print(f'  動画グループ{group}: {count} サンプル')
    
    print(f'\n📂 クラスごとのサンプル数:')
    for label in sorted(all_data['label'].unique()):
        count = len(all_data[all_data['label'] == label])
        print(f'  {label}: {count} サンプル')
    
    # Group k-fold分割
    gkf = GroupKFold(n_splits=n_splits)
    
    folds = []
    for fold_idx, (train_idx, test_idx) in enumerate(gkf.split(all_data, groups=all_data['video_group'])):
        train_data = all_data.iloc[train_idx]
        test_data = all_data.iloc[test_idx]
        
        # 訓練データからさらに検証データを分割（20%）
        train_groups = train_data['video_group'].unique()
        if len(train_groups) > 1:
            # 1つのグループを検証用に
            val_group = train_groups[0]
            val_data = train_data[train_data['video_group'] == val_group]
            train_data = train_data[train_data['video_group'] != val_group]
        else:
            # グループが1つしかない場合はランダムに分割
            val_size = int(len(train_data) * 0.2)
            val_data = train_data.sample(n=val_size, random_state=42)
            train_data = train_data.drop(val_data.index)
        
        print(f'\n✅ Fold {fold_idx + 1}:')
        print(f'  訓練: {len(train_data)} サンプル (動画グループ: {sorted(train_data["video_group"].unique())})')
        print(f'  検証: {len(val_data)} サンプル (動画グループ: {sorted(val_data["video_group"].unique())})')
        print(f'  テスト: {len(test_data)} サンプル (動画グループ: {sorted(test_data["video_group"].unique())})')
        
        folds.append({
            'fold': fold_idx + 1,
            'train': train_data[['video_path', 'label', 'label_id']],
            'val': val_data[['video_path', 'label', 'label_id']],
            'test': test_data[['video_path', 'label', 'label_id']]
        })
    
    return folds

def train_fold(fold_idx, fold_data, config_path, base_output_dir, original_dataset_dir):
    """
    1つのfoldで学習を実行
    """
    print(f'\n{"="*70}')
    print(f'Training Fold {fold_idx}')
    print(f'{"="*70}')
    
    # Fold用のディレクトリを作成
    fold_dir = Path(base_output_dir) / f'fold_{fold_idx}'
    fold_data_dir = fold_dir / 'data'
    fold_model_dir = fold_dir / 'model'
    
    fold_data_dir.mkdir(parents=True, exist_ok=True)
    fold_model_dir.mkdir(parents=True, exist_ok=True)
    
    # CSVを保存（パスを元のデータディレクトリからの相対パスに変換）
    original_dataset_path = Path(original_dataset_dir).resolve()
    
    for split_name, split_data in [('train', fold_data['train']), 
                                    ('val', fold_data['val']), 
                                    ('test', fold_data['test'])]:
        # パスを絶対パスに変換
        split_data_copy = split_data.copy()
        split_data_copy['video_path'] = split_data_copy['video_path'].apply(
            lambda x: str(original_dataset_path / x)
        )
        split_data_copy.to_csv(fold_data_dir / f'{split_name}.csv', index=False)
    
    # class_names.txtをコピー
    src_class_names = Path(original_dataset_dir) / 'class_names.txt'
    if src_class_names.exists():
        shutil.copy(src_class_names, fold_data_dir / 'class_names.txt')
    
    # 設定ファイルを読み込んで、データパスを変更
    with open(config_path, 'r', encoding='utf-8') as f:
        config = yaml.safe_load(f)
    
    config['data']['dataset_path'] = str(fold_data_dir)
    
    # Fold用の設定ファイルを保存
    fold_config_path = fold_dir / 'config.yaml'
    with open(fold_config_path, 'w', encoding='utf-8') as f:
        yaml.dump(config, f, allow_unicode=True)
    
    # 学習を実行
    cmd = [
        'python', 'scripts/train_videomae.py',
        '--config', str(fold_config_path),
        '--output_dir', str(fold_model_dir)
    ]
    
    print(f'\n🚀 実行コマンド: {" ".join(cmd)}')
    
    try:
        result = subprocess.run(cmd, capture_output=False, text=True, check=False)
        
        if result.returncode != 0:
            print(f'⚠️ Fold {fold_idx}の学習でエラーが発生しました (終了コード: {result.returncode})')
            return None
    except Exception as e:
        print(f'❌ Fold {fold_idx}の学習で例外が発生しました: {e}')
        return None
    
    # モデルが正しく保存されたか確認
    model_files = list(fold_model_dir.glob('*.safetensors')) + list(fold_model_dir.glob('pytorch_model.bin'))
    if not model_files:
        print(f'⚠️ Fold {fold_idx}のモデルファイルが見つかりません。学習が失敗した可能性があります。')
        return None
    
    # 評価を実行
    print(f'\n📊 Fold {fold_idx}の評価を実行中...')
    eval_output_dir = fold_dir / 'evaluation'
    eval_output_dir.mkdir(exist_ok=True)
    
    eval_cmd = [
        'python', 'scripts/evaluate_model.py',
        '--model', str(fold_model_dir),
        '--test_csv', str(fold_data_dir / 'test.csv'),
        '--output_dir', str(eval_output_dir)
    ]
    
    try:
        subprocess.run(eval_cmd, capture_output=False, text=True, check=False)
    except Exception as e:
        print(f'⚠️ Fold {fold_idx}の評価で例外が発生しました: {e}')
        return None
    
    # 結果を読み込み
    results_file = eval_output_dir / 'evaluation_results.json'
    if results_file.exists():
        with open(results_file, 'r') as f:
            results = json.load(f)
        return {
            'fold': fold_idx,
            'accuracy': results['accuracy'],
            'f1_macro': results['f1_scores']['f1_macro'],
            'f1_micro': results['f1_scores']['f1_micro'],
            'f1_weighted': results['f1_scores']['f1_weighted']
        }
    
    return None

def summarize_results(all_results, output_dir, n_splits):
    """
    全foldの結果を集計
    """
    print(f'\n{"="*70}')
    print('k-fold Cross-Validation Results Summary')
    print(f'{"="*70}')
    
    if not all_results:
        print(f'❌ 結果がありません。{n_splits}個のfoldのうち、成功したfoldがありませんでした。')
        print('\n考えられる原因:')
        print('  1. データセットのパスが正しくない')
        print('  2. GPU メモリ不足')
        print('  3. 設定ファイルの問題')
        return
    
    if len(all_results) < n_splits:
        print(f'⚠️ 警告: {n_splits}個のfoldのうち、{len(all_results)}個のみ成功しました')
        print(f'  失敗したfold: {n_splits - len(all_results)}個\n')
    
    # DataFrameに変換
    results_df = pd.DataFrame(all_results)
    
    print(f'\n📊 Fold別の結果:')
    print(results_df.to_string(index=False))
    
    # 統計を計算
    print(f'\n📈 統計サマリー:')
    print(f'{"指標":<20} {"平均":<12} {"標準偏差":<12} {"最小":<12} {"最大":<12}')
    print('-' * 70)
    
    for metric in ['accuracy', 'f1_macro', 'f1_micro', 'f1_weighted']:
        values = results_df[metric].values
        mean_val = np.mean(values)
        std_val = np.std(values)
        min_val = np.min(values)
        max_val = np.max(values)
        
        print(f'{metric:<20} {mean_val:<12.4f} {std_val:<12.4f} {min_val:<12.4f} {max_val:<12.4f}')
    
    # 結果を保存
    summary_file = Path(output_dir) / 'kfold_summary.json'
    summary = {
        'n_folds': len(all_results),
        'fold_results': all_results,
        'statistics': {
            'accuracy': {
                'mean': float(np.mean(results_df['accuracy'])),
                'std': float(np.std(results_df['accuracy'])),
                'min': float(np.min(results_df['accuracy'])),
                'max': float(np.max(results_df['accuracy']))
            },
            'f1_macro': {
                'mean': float(np.mean(results_df['f1_macro'])),
                'std': float(np.std(results_df['f1_macro'])),
                'min': float(np.min(results_df['f1_macro'])),
                'max': float(np.max(results_df['f1_macro']))
            }
        }
    }
    
    with open(summary_file, 'w') as f:
        json.dump(summary, f, indent=2)
    
    print(f'\n✅ サマリーを保存: {summary_file}')
    
    # 解釈
    print(f'\n🔍 結果の解釈:')
    mean_acc = np.mean(results_df['accuracy'])
    std_acc = np.std(results_df['accuracy'])
    
    if std_acc < 0.05:
        print(f'  • 標準偏差が小さい ({std_acc:.4f}) → 安定した性能')
    else:
        print(f'  • 標準偏差が大きい ({std_acc:.4f}) → foldによって性能が変動')
    
    if mean_acc > 0.95:
        print(f'  • 平均精度が高い ({mean_acc:.4f}) → 過学習の可能性')
    elif mean_acc > 0.80:
        print(f'  • 平均精度が良好 ({mean_acc:.4f}) → 健全な学習')
    else:
        print(f'  • 平均精度が低い ({mean_acc:.4f}) → 改善の余地あり')

def main():
    parser = argparse.ArgumentParser(description='k-fold Cross-Validation')
    parser.add_argument('--config', type=str, 
                       default='configs/videomae_config_finetuning.yaml',
                       help='設定ファイル')
    parser.add_argument('--dataset_dir', type=str,
                       default='data/training_dataset',
                       help='データセットディレクトリ')
    parser.add_argument('--n_splits', type=int, default=4,
                       help='foldの数（デフォルト: 4）')
    parser.add_argument('--output_dir', type=str,
                       default='models/kfold_cv',
                       help='出力ディレクトリ')
    
    args = parser.parse_args()
    
    print('='*70)
    print('k-fold Cross-Validation for VideoMAE v2')
    print('='*70)
    print(f'\n設定:')
    print(f'  設定ファイル: {args.config}')
    print(f'  データセット: {args.dataset_dir}')
    print(f'  Fold数: {args.n_splits}')
    print(f'  出力先: {args.output_dir}')
    
    # k-fold分割を作成
    folds = create_kfold_splits(args.dataset_dir, args.n_splits)
    
    # 各foldで学習
    all_results = []
    for fold_data in folds:
        fold_idx = fold_data['fold']
        result = train_fold(fold_idx, fold_data, args.config, args.output_dir, args.dataset_dir)
        if result:
            all_results.append(result)
    
    # 結果をまとめる
    summarize_results(all_results, args.output_dir, args.n_splits)
    
    print(f'\n{"="*70}')
    print('✅ k-fold Cross-Validation完了')
    print(f'{"="*70}')

if __name__ == '__main__':
    main()

