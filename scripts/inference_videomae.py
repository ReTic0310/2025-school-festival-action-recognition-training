"""
VideoMAE v2 推論スクリプト

学習済みVideoMAE v2モデルを使用して動画分類の推論を実行します。
単一動画、バッチ推論、リアルタイム推論（Webカメラ）をサポートします。
"""

import argparse
from pathlib import Path
import sys
import numpy as np
import torch
from transformers import VideoMAEImageProcessor, VideoMAEForVideoClassification
from datetime import datetime
import cv2
from collections import deque
from tqdm import tqdm

# utilsモジュールをインポート
sys.path.append(str(Path(__file__).parent.parent))
from utils.video_utils import preprocess_video, get_video_info


class VideoMAEInference:
    """VideoMAE推論クラス"""
    
    def __init__(
        self,
        model_path: str,
        device: str = "cuda",
        fp16: bool = False,
    ):
        self.device = torch.device(device if torch.cuda.is_available() else "cpu")
        self.fp16 = fp16 and torch.cuda.is_available()
        
        print(f"モデルを読み込み中: {model_path}")
        
        # processorは元のモデルから読み込む（チェックポイントに保存されていない場合があるため）
        try:
            self.processor = VideoMAEImageProcessor.from_pretrained(model_path)
        except (OSError, IndexError):
            print("チェックポイントからprocessorを読み込めませんでした。元のモデルから読み込みます...")
            self.processor = VideoMAEImageProcessor.from_pretrained("MCG-NJU/videomae-base")
        
        self.model = VideoMAEForVideoClassification.from_pretrained(model_path)
        self.model.to(self.device)
        
        if self.fp16:
            self.model.half()
        
        self.model.eval()
        
        self.id2label = self.model.config.id2label
        self.label2id = self.model.config.label2id
        self.num_frames = self.model.config.num_frames
        
        print(f"デバイス: {self.device}")
        print(f"FP16: {self.fp16}")
        print(f"クラス数: {len(self.id2label)}")
        print(f"クラス: {list(self.id2label.values())}")
    
    def predict_video(
        self,
        video_path: Path,
        top_k: int = 1,
    ) -> dict:
        """
        単一動画の推論
        
        Args:
            video_path: 動画ファイルのパス
            top_k: 上位K個の予測を返す
            
        Returns:
            result: 推論結果の辞書
        """
        start_time = datetime.now()
        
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
        
        if self.fp16:
            pixel_values = pixel_values.half()
        
        # 推論
        with torch.no_grad():
            outputs = self.model(pixel_values=pixel_values)
            logits = outputs.logits
            
            # ソフトマックスで確率に変換
            probs = torch.nn.functional.softmax(logits, dim=-1)
            probs = probs.cpu().numpy()[0]
        
        # Top-K予測を取得
        top_indices = np.argsort(probs)[::-1][:top_k]
        top_probs = probs[top_indices]
        top_labels = [self.id2label[idx] for idx in top_indices]
        
        # 処理時間を計算
        processing_time = (datetime.now() - start_time).total_seconds()
        
        # 結果を構築
        result = {
            'video_path': str(video_path),
            'predicted_label': top_labels[0],
            'confidence': float(top_probs[0]),
            'top_k_labels': top_labels,
            'top_k_probs': top_probs.tolist(),
            'all_probs': {self.id2label[i]: float(probs[i]) for i in range(len(probs))},
            'processing_time': processing_time,
            'timestamp': datetime.now().isoformat(),
        }
        
        return result
    
    def predict_batch(
        self,
        video_dir: Path,
        output_dir: Path,
        extensions: list = ['.mp4', '.avi', '.mov'],
    ) -> list:
        """
        バッチ推論
        
        Args:
            video_dir: 動画ディレクトリ
            output_dir: 結果保存先
            extensions: 動画拡張子リスト
            
        Returns:
            results: 推論結果のリスト
        """
        # 動画ファイルを取得
        video_files = []
        for ext in extensions:
            video_files.extend(video_dir.glob(f"*{ext}"))
        
        video_files = sorted(video_files)
        
        print(f"\n{len(video_files)}個の動画を処理します...")
        
        results = []
        failed = []
        
        for video_path in tqdm(video_files, desc="推論中"):
            try:
                result = self.predict_video(video_path, top_k=3)
                results.append(result)
            except Exception as e:
                print(f"\n警告: {video_path.name} の推論に失敗: {e}")
                failed.append(str(video_path))
        
        # 結果を保存
        output_dir.mkdir(parents=True, exist_ok=True)
        
        # CSVとして保存
        import csv
        csv_path = output_dir / "predictions.csv"
        
        with open(csv_path, 'w', newline='', encoding='utf-8') as f:
            writer = csv.writer(f)
            writer.writerow([
                'video_name',
                'predicted_class',
                'confidence',
                'processing_time',
            ])
            
            for result in results:
                writer.writerow([
                    Path(result['video_path']).name,
                    result['predicted_label'],
                    f"{result['confidence']:.4f}",
                    f"{result['processing_time']:.4f}",
                ])
        
        print(f"\n結果を保存しました: {csv_path}")
        
        # サマリーを表示
        print(f"\nバッチ推論サマリー:")
        print(f"  成功: {len(results)}")
        print(f"  失敗: {len(failed)}")
        if len(results) > 0:
            avg_time = np.mean([r['processing_time'] for r in results])
            print(f"  平均処理時間: {avg_time:.4f}秒")
        
        return results
    
    def predict_video_realtime(
        self,
        video_path: Path,
        window_size: int = 16,
        display_size: tuple = (1280, 720),
        confidence_threshold: float = 0.40,
        playback_speed: float = 1.0,
        headless: bool = False,
        output_video: str = None,
    ):
        """
        動画ファイルをリアルタイムで推論（再生しながら推論）
        
        Args:
            video_path: 動画ファイルのパス
            window_size: 推論に使用するフレーム数
            display_size: 表示ウィンドウサイズ
            confidence_threshold: 表示する最小信頼度（デフォルト: 40%）
            playback_speed: 再生速度（1.0 = 通常、2.0 = 2倍速）
            headless: GUIなしで実行（ターミナルのみ）
            output_video: 結果動画の保存先パス（Noneの場合は保存しない）
        """
        print(f"\n動画ファイルをリアルタイム推論します...")
        print(f"動画: {video_path}")
        print(f"信頼度閾値: {confidence_threshold:.0%}")
        print(f"モード: {'ヘッドレス（ターミナルのみ）' if headless else 'GUI表示'}")
        if output_video:
            print(f"出力動画: {output_video}")
        if not headless:
            print(f"再生速度: {playback_speed}x")
            print(f"操作: 'q'=終了, 'p'=一時停止/再開, スペース=一時停止/再開")
        print(f"\n{'='*70}")
        print(f"リアルタイム推論結果:")
        print(f"{'='*70}")
        
        cap = cv2.VideoCapture(str(video_path))
        
        if not cap.isOpened():
            print(f"エラー: 動画ファイル {video_path} を開けませんでした")
            return
        
        # 動画情報を取得
        fps = cap.get(cv2.CAP_PROP_FPS)
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        duration = total_frames / fps if fps > 0 else 0
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        
        print(f"\n動画情報:")
        print(f"  解像度: {width}x{height}")
        print(f"  FPS: {fps:.2f}")
        print(f"  総フレーム数: {total_frames}")
        print(f"  長さ: {duration:.2f}秒")
        print(f"{'='*70}\n")
        
        # 動画出力の準備（必要な場合）
        video_writer = None
        if output_video:
            fourcc = cv2.VideoWriter_fourcc(*'mp4v')
            video_writer = cv2.VideoWriter(
                output_video,
                fourcc,
                fps,
                display_size,
            )
            print(f"📹 出力動画を準備しました: {output_video}\n")
        
        # フレームバッファ
        frame_buffer = deque(maxlen=window_size)
        
        # 表示用変数
        current_prediction = "---"
        current_confidence = 0.0
        current_probs = {}
        
        # 推論カウンター
        inference_count = 0
        last_prediction = None
        frame_count = 0
        paused = False
        
        # 再生速度に応じた待機時間（ミリ秒）
        wait_time = int((1000 / fps) / playback_speed) if fps > 0 else 30
        
        # 進捗表示用（ヘッドレスモード）
        last_progress_percent = -1
        
        while True:
            if not paused:
                ret, frame = cap.read()
                
                if not ret:
                    print("\n✅ 動画の最後に到達しました")
                    break
                
                frame_count += 1
                
                # フレームをRGBに変換
                frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                
                # リサイズ
                frame_resized = cv2.resize(frame_rgb, (224, 224))
                
                # バッファに追加
                frame_buffer.append(frame_resized)
                
                # バッファが満たされたら推論
                if len(frame_buffer) == window_size:
                    try:
                        # フレームを準備
                        frames = np.array(list(frame_buffer))
                        frames = frames.astype(np.float32) / 255.0
                        frames = np.transpose(frames, (0, 3, 1, 2))
                        
                        # 推論（リスケールは不要）
                        inputs = self.processor(list(frames), return_tensors="pt", do_rescale=False)
                        pixel_values = inputs['pixel_values'].to(self.device)
                        
                        if self.fp16:
                            pixel_values = pixel_values.half()
                        
                        with torch.no_grad():
                            outputs = self.model(pixel_values=pixel_values)
                            logits = outputs.logits
                            probs = torch.nn.functional.softmax(logits, dim=-1)
                            probs = probs.cpu().numpy()[0]
                        
                        # 予測結果を更新
                        pred_idx = np.argmax(probs)
                        current_prediction = self.id2label[pred_idx]
                        current_confidence = float(probs[pred_idx])
                        
                        # 閾値以上の確率のみを保持
                        current_probs = {
                            self.id2label[i]: float(probs[i]) 
                            for i in range(len(probs))
                            if float(probs[i]) >= confidence_threshold
                        }
                        
                        # ターミナルに結果を表示（予測が変わった時のみ）
                        inference_count += 1
                        current_time = frame_count / fps if fps > 0 else 0
                        
                        if current_prediction != last_prediction:
                            print(f"\n[{current_time:.2f}秒 / 推論 #{inference_count}] 🎯 {current_prediction} ({current_confidence:.1%})")
                            
                            # 閾値以上の候補を表示
                            if len(current_probs) > 1:
                                print(f"  他の候補（{confidence_threshold:.0%}以上）:")
                                for label, prob in sorted(current_probs.items(), key=lambda x: x[1], reverse=True):
                                    if label != current_prediction:
                                        print(f"    - {label}: {prob:.1%}")
                            
                            last_prediction = current_prediction
                        
                        # ヘッドレスモードでの進捗表示（10%刻み）
                        if headless:
                            progress_percent = int((frame_count / total_frames) * 100) if total_frames > 0 else 0
                            if progress_percent // 10 > last_progress_percent // 10:
                                print(f"📊 進捗: {progress_percent}% ({frame_count}/{total_frames} フレーム)")
                                last_progress_percent = progress_percent
                        
                    except Exception as e:
                        print(f"\n❌ 推論エラー: {e}")
            
            # ヘッドレスモードの場合は画面表示をスキップ
            if headless and not output_video:
                continue
            
            # 結果を表示用のフレームを作成
            display_frame = cv2.resize(frame, display_size)
            
            # 進捗バーを描画
            progress = frame_count / total_frames if total_frames > 0 else 0
            bar_width = display_size[0] - 40
            bar_filled = int(bar_width * progress)
            
            cv2.rectangle(
                display_frame,
                (20, display_size[1] - 80),
                (20 + bar_width, display_size[1] - 60),
                (50, 50, 50),
                -1,
            )
            cv2.rectangle(
                display_frame,
                (20, display_size[1] - 80),
                (20 + bar_filled, display_size[1] - 60),
                (0, 255, 0),
                -1,
            )
            
            # 時間情報を描画
            current_time = frame_count / fps if fps > 0 else 0
            time_text = f"{current_time:.1f}s / {duration:.1f}s"
            cv2.putText(
                display_frame,
                time_text,
                (20, display_size[1] - 90),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (255, 255, 255),
                2,
            )
            
            # 予測結果を描画
            text_y = 50
            cv2.putText(
                display_frame,
                f"Prediction: {current_prediction}",
                (20, text_y),
                cv2.FONT_HERSHEY_SIMPLEX,
                1.5,
                (0, 255, 0),
                3,
            )
            
            text_y += 50
            cv2.putText(
                display_frame,
                f"Confidence: {current_confidence:.2%}",
                (20, text_y),
                cv2.FONT_HERSHEY_SIMPLEX,
                1.0,
                (0, 255, 0),
                2,
            )
            
            # 各クラスの確率を描画（閾値以上のみ）
            text_y += 60
            for label, prob in sorted(current_probs.items(), key=lambda x: x[1], reverse=True):
                # 40%以上の候補のみ表示
                if prob >= confidence_threshold:
                    bar_length = int(prob * 300)
                    # 最高確率は緑、それ以外は黄色
                    bar_color = (0, 255, 0) if label == current_prediction else (0, 255, 255)
                    
                    cv2.rectangle(
                        display_frame,
                        (20, text_y - 20),
                        (20 + bar_length, text_y),
                        bar_color,
                        -1,
                    )
                    cv2.putText(
                        display_frame,
                        f"{label}: {prob:.2%}",
                        (330, text_y - 5),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.6,
                        (255, 255, 255),
                        2,
                    )
                    text_y += 40
            
            # 一時停止状態の表示
            if paused:
                cv2.putText(
                    display_frame,
                    "PAUSED",
                    (display_size[0] // 2 - 100, display_size[1] // 2),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    2.0,
                    (0, 0, 255),
                    4,
                )
            
            # 操作説明を描画（GUIモードのみ）
            if not headless:
                cv2.putText(
                    display_frame,
                    "q: Quit | p/Space: Pause",
                    (20, display_size[1] - 20),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    (255, 255, 255),
                    2,
                )
            
            # 動画出力に書き込み
            if video_writer is not None:
                video_writer.write(display_frame)
            
            # ヘッドレスモードでない場合のみGUI表示
            if not headless:
                cv2.imshow('VideoMAE Video Realtime Inference', display_frame)
                
                # キー入力処理
                key = cv2.waitKey(wait_time) & 0xFF
                if key == ord('q'):
                    break
                elif key == ord('p') or key == ord(' '):
                    paused = not paused
                    if paused:
                        print("\n⏸  一時停止")
                    else:
                        print("▶  再開")
        
        cap.release()
        
        # 動画出力のクリーンアップ
        if video_writer is not None:
            video_writer.release()
            print(f"\n✅ 出力動画を保存しました: {output_video}")
        
        # GUIウィンドウのクリーンアップ（GUIモードのみ）
        if not headless:
            cv2.destroyAllWindows()
        
        print(f"\n{'='*70}")
        print("動画のリアルタイム推論を終了しました")
        print(f"総フレーム数: {frame_count}")
        print(f"総推論回数: {inference_count}")
        print(f"{'='*70}")
    
    def predict_realtime(
        self,
        camera_id: int = 0,
        window_size: int = 16,
        display_size: tuple = (1280, 720),
        confidence_threshold: float = 0.40,
    ):
        """
        リアルタイム推論（Webカメラ）
        
        Args:
            camera_id: カメラデバイスID
            window_size: 推論に使用するフレーム数
            display_size: 表示ウィンドウサイズ
            confidence_threshold: 表示する最小信頼度（デフォルト: 40%）
        """
        print(f"\nWebカメラからのリアルタイム推論を開始します...")
        print(f"カメラID: {camera_id}")
        print(f"信頼度閾値: {confidence_threshold:.0%}")
        print(f"終了: 'q'キー")
        print(f"\n{'='*70}")
        print(f"リアルタイム推論結果:")
        print(f"{'='*70}")
        
        cap = cv2.VideoCapture(camera_id)
        
        if not cap.isOpened():
            print(f"エラー: カメラ{camera_id}を開けませんでした")
            return
        
        # フレームバッファ
        frame_buffer = deque(maxlen=window_size)
        
        # 表示用変数
        current_prediction = "---"
        current_confidence = 0.0
        current_probs = {}
        
        # 推論カウンター
        inference_count = 0
        last_prediction = None
        
        while True:
            ret, frame = cap.read()
            
            if not ret:
                print("フレームの取得に失敗しました")
                break
            
            # フレームをRGBに変換
            frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            
            # リサイズ
            frame_resized = cv2.resize(frame_rgb, (224, 224))
            
            # バッファに追加
            frame_buffer.append(frame_resized)
            
            # バッファが満たされたら推論
            if len(frame_buffer) == window_size:
                try:
                    # フレームを準備
                    frames = np.array(list(frame_buffer))
                    frames = frames.astype(np.float32) / 255.0
                    frames = np.transpose(frames, (0, 3, 1, 2))
                    
                    # 推論（リスケールは不要）
                    inputs = self.processor(list(frames), return_tensors="pt", do_rescale=False)
                    pixel_values = inputs['pixel_values'].to(self.device)
                    
                    if self.fp16:
                        pixel_values = pixel_values.half()
                    
                    with torch.no_grad():
                        outputs = self.model(pixel_values=pixel_values)
                        logits = outputs.logits
                        probs = torch.nn.functional.softmax(logits, dim=-1)
                        probs = probs.cpu().numpy()[0]
                    
                    # 予測結果を更新
                    pred_idx = np.argmax(probs)
                    current_prediction = self.id2label[pred_idx]
                    current_confidence = float(probs[pred_idx])
                    
                    # 閾値以上の確率のみを保持
                    current_probs = {
                        self.id2label[i]: float(probs[i]) 
                        for i in range(len(probs))
                        if float(probs[i]) >= confidence_threshold
                    }
                    
                    # ターミナルに結果を表示（予測が変わった時のみ）
                    inference_count += 1
                    if current_prediction != last_prediction:
                        print(f"\n[推論 #{inference_count}] 🎯 {current_prediction} ({current_confidence:.1%})")
                        
                        # 閾値以上の候補を表示
                        if len(current_probs) > 1:
                            print(f"  他の候補（{confidence_threshold:.0%}以上）:")
                            for label, prob in sorted(current_probs.items(), key=lambda x: x[1], reverse=True):
                                if label != current_prediction:
                                    print(f"    - {label}: {prob:.1%}")
                        
                        last_prediction = current_prediction
                    
                except Exception as e:
                    print(f"\n❌ 推論エラー: {e}")
            
            # 結果を表示
            display_frame = cv2.resize(frame, display_size)
            
            # 予測結果を描画
            text_y = 50
            cv2.putText(
                display_frame,
                f"Prediction: {current_prediction}",
                (20, text_y),
                cv2.FONT_HERSHEY_SIMPLEX,
                1.5,
                (0, 255, 0),
                3,
            )
            
            text_y += 50
            cv2.putText(
                display_frame,
                f"Confidence: {current_confidence:.2%}",
                (20, text_y),
                cv2.FONT_HERSHEY_SIMPLEX,
                1.0,
                (0, 255, 0),
                2,
            )
            
            # 各クラスの確率を描画（閾値以上のみ）
            text_y += 60
            for label, prob in sorted(current_probs.items(), key=lambda x: x[1], reverse=True):
                # 40%以上の候補のみ表示
                if prob >= confidence_threshold:
                    bar_length = int(prob * 300)
                    # 最高確率は緑、それ以外は黄色
                    bar_color = (0, 255, 0) if label == current_prediction else (0, 255, 255)
                    
                    cv2.rectangle(
                        display_frame,
                        (20, text_y - 20),
                        (20 + bar_length, text_y),
                        bar_color,
                        -1,
                    )
                    cv2.putText(
                        display_frame,
                        f"{label}: {prob:.2%}",
                        (330, text_y - 5),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.6,
                        (255, 255, 255),
                        2,
                    )
                    text_y += 40
            
            # 操作説明を描画
            cv2.putText(
                display_frame,
                "Press 'q' to quit",
                (20, display_size[1] - 20),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (255, 255, 255),
                2,
            )
            
            cv2.imshow('VideoMAE Realtime Inference', display_frame)
            
            # キー入力処理
            key = cv2.waitKey(1) & 0xFF
            if key == ord('q'):
                break
        
        cap.release()
        cv2.destroyAllWindows()
        print("リアルタイム推論を終了しました")


def print_result(result: dict, confidence_threshold: float = 0.40):
    """
    推論結果を表示（40%以下の候補は表示しない）
    
    Args:
        result: 推論結果の辞書
        confidence_threshold: 表示する最小信頼度
    """
    print(f"\n{'='*60}")
    print(f"動画: {result['video_path']}")
    print(f"予測: {result['predicted_label']} ({result['confidence']:.2%})")
    print(f"\n確率分布（{confidence_threshold:.0%}以上のみ表示）:")
    
    # 閾値以上の候補のみを表示
    filtered_probs = {
        label: prob 
        for label, prob in result['all_probs'].items()
        if prob >= confidence_threshold
    }
    
    for i, (label, prob) in enumerate(sorted(filtered_probs.items(), key=lambda x: x[1], reverse=True), 1):
        print(f"  {i}. {label:20s}: {prob:.2%}")
    
    print(f"\n処理時間: {result['processing_time']:.4f}秒")
    print(f"タイムスタンプ: {result['timestamp']}")
    print(f"{'='*60}\n")


def main():
    parser = argparse.ArgumentParser(
        description="VideoMAE v2モデルで推論"
    )
    parser.add_argument(
        '--model',
        type=str,
        required=True,
        help="学習済みモデルのパス",
    )
    parser.add_argument(
        '--video',
        type=str,
        default=None,
        help="推論する動画ファイルのパス",
    )
    parser.add_argument(
        '--video_dir',
        type=str,
        default=None,
        help="動画ディレクトリ（バッチ推論用）",
    )
    parser.add_argument(
        '--output_dir',
        type=str,
        default="results",
        help="結果保存先ディレクトリ",
    )
    parser.add_argument(
        '--realtime',
        action='store_true',
        help="リアルタイム推論モード（Webカメラ）",
    )
    parser.add_argument(
        '--video-realtime',
        action='store_true',
        help="動画ファイルをリアルタイムで推論（再生しながら推論）",
    )
    parser.add_argument(
        '--camera_id',
        type=int,
        default=0,
        help="カメラデバイスID（リアルタイムモード用）",
    )
    parser.add_argument(
        '--playback-speed',
        type=float,
        default=1.0,
        help="動画再生速度（video-realtimeモード用、1.0=通常速度、2.0=2倍速）",
    )
    parser.add_argument(
        '--headless',
        action='store_true',
        help="ヘッドレスモード（GUIなし、ターミナルのみ）",
    )
    parser.add_argument(
        '--output-video',
        type=str,
        default=None,
        help="推論結果を含む動画の出力先パス（video-realtimeモード用）",
    )
    parser.add_argument(
        '--device',
        type=str,
        default="cuda",
        help="使用デバイス（cuda/cpu）",
    )
    parser.add_argument(
        '--fp16',
        action='store_true',
        help="FP16推論を有効化",
    )
    parser.add_argument(
        '--top_k',
        type=int,
        default=1,
        help="表示する上位K個の予測",
    )
    
    args = parser.parse_args()
    
    # 推論クラスを初期化
    inferencer = VideoMAEInference(
        model_path=args.model,
        device=args.device,
        fp16=args.fp16,
    )
    
    # モードに応じて推論を実行
    if args.video_realtime:
        # 動画ファイルのリアルタイム推論
        if not args.video:
            print("エラー: --video-realtimeには --video が必要です")
            parser.print_help()
            return
        
        video_path = Path(args.video)
        if not video_path.exists():
            print(f"エラー: 動画ファイルが見つかりません: {video_path}")
            return
        
        inferencer.predict_video_realtime(
            video_path=video_path,
            window_size=inferencer.num_frames,
            playback_speed=args.playback_speed,
            headless=args.headless,
            output_video=args.output_video,
        )
    
    elif args.realtime:
        # Webカメラリアルタイム推論
        inferencer.predict_realtime(
            camera_id=args.camera_id,
            window_size=inferencer.num_frames,
        )
    
    elif args.video_dir:
        # バッチ推論
        video_dir = Path(args.video_dir)
        output_dir = Path(args.output_dir)
        
        if not video_dir.exists():
            print(f"エラー: ディレクトリが見つかりません: {video_dir}")
            return
        
        inferencer.predict_batch(
            video_dir=video_dir,
            output_dir=output_dir,
        )
    
    elif args.video:
        # 単一動画推論
        video_path = Path(args.video)
        
        if not video_path.exists():
            print(f"エラー: 動画が見つかりません: {video_path}")
            return
        
        result = inferencer.predict_video(video_path, top_k=args.top_k)
        print_result(result)
    
    else:
        print("エラー: --video, --video_dir, または --realtimeを指定してください")
        parser.print_help()


if __name__ == "__main__":
    main()

