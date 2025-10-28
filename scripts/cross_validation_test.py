#!/usr/bin/env python3
"""
クロスバリデーションで精度の安定性を確認

異なるランダムシードで5回データセットを分割し、
それぞれで学習・評価することで、精度が安定しているか確認します。
"""

import subprocess
import json
from pathlib import Path


def run_cross_validation(n_folds=5):
    """
    クロスバリデーション（シード違い）を実行
    
    Args:
        n_folds: 試行回数
    """
    seeds = [42, 123, 456, 789, 2024][:n_folds]
    results = []
    
    for i, seed in enumerate(seeds, 1):
        print(f"\n{'='*70}")
        print(f"Fold {i}/{n_folds} (seed={seed})")
        print(f"{'='*70}\n")
        
        # データセット作成
        dataset_dir = f"data/cv_fold_{i}"
        model_dir = f"models/cv_fold_{i}"
        eval_dir = f"results/cv_fold_{i}"
        
        print(f"ステップ1: データセット作成（seed={seed}）")
        cmd_dataset = [
            "uv", "run", "python", "scripts/create_unified_dataset.py",
            "--sources", "generated",
            "--classes", "backward", "forward", "down", "up", "left", "right", "grab", "release",
            "--output_dir", dataset_dir,
            "--train_ratio", "0.60",
            "--val_ratio", "0.15",
            "--test_ratio", "0.25",
            "--seed", str(seed),
        ]
        subprocess.run(cmd_dataset, check=True)
        
        print(f"\nステップ2: モデル学習")
        cmd_train = [
            "uv", "run", "python", "scripts/train_videomae.py",
            "--config", "configs/videomae_config_robust_8classes.yaml",
            "--output_dir", model_dir,
        ]
        # 設定ファイルのdataset_pathを一時的に上書き
        # （簡易実装のため、ここでは手動で設定変更が必要）
        
        print("\n注意: configs/videomae_config_robust_8classes.yaml の")
        print(f"      dataset_path を '{dataset_dir}' に変更してください")
        print("\n続行しますか？ [Enter]を押して続行...")
        input()
        
        subprocess.run(cmd_train, check=True)
        
        print(f"\nステップ3: 評価")
        cmd_eval = [
            "uv", "run", "python", "scripts/evaluate_model.py",
            "--model", model_dir,
            "--test_csv", f"{dataset_dir}/test.csv",
            "--output_dir", eval_dir,
        ]
        subprocess.run(cmd_eval, check=True)
        
        # 結果を収集
        eval_results_path = Path(eval_dir) / "evaluation_results.json"
        with open(eval_results_path, 'r') as f:
            eval_data = json.load(f)
        
        accuracy = eval_data['accuracy']
        results.append({
            'fold': i,
            'seed': seed,
            'accuracy': accuracy,
        })
        
        print(f"\nFold {i} 精度: {accuracy:.4f} ({accuracy*100:.2f}%)")
    
    # 結果のサマリー
    print(f"\n{'='*70}")
    print("クロスバリデーション結果")
    print(f"{'='*70}\n")
    
    accuracies = [r['accuracy'] for r in results]
    mean_acc = sum(accuracies) / len(accuracies)
    std_acc = (sum((x - mean_acc)**2 for x in accuracies) / len(accuracies)) ** 0.5
    
    print(f"平均精度: {mean_acc:.4f} ± {std_acc:.4f}")
    print(f"最小精度: {min(accuracies):.4f}")
    print(f"最大精度: {max(accuracies):.4f}")
    print()
    
    for result in results:
        print(f"  Fold {result['fold']} (seed={result['seed']:4d}): {result['accuracy']:.4f}")
    
    # 結果を保存
    output_path = Path("results/cross_validation_summary.json")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    
    with open(output_path, 'w') as f:
        json.dump({
            'results': results,
            'mean_accuracy': mean_acc,
            'std_accuracy': std_acc,
            'min_accuracy': min(accuracies),
            'max_accuracy': max(accuracies),
        }, f, indent=2)
    
    print(f"\n結果を保存しました: {output_path}")
    
    # 判定
    print(f"\n{'='*70}")
    if std_acc < 0.02:  # 標準偏差が2%未満
        print("✅ 精度は安定しています（過学習の兆候なし）")
    else:
        print("⚠️ 精度にバラツキがあります（過学習の可能性）")
    print(f"{'='*70}\n")


if __name__ == "__main__":
    print("クロスバリデーションテスト")
    print("異なるランダムシードで5回学習・評価を行います")
    print("推定時間: 約10-15時間\n")
    
    confirm = input("開始しますか？ (y/N): ")
    if confirm.lower() == 'y':
        run_cross_validation(n_folds=5)
    else:
        print("キャンセルしました")

