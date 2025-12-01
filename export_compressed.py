#!/usr/bin/env python3
"""
Utility to automate collecting compressed outputs from the pipeline.

Features:
- Optionally run the pipeline for a patient (calls main.py --mode process)
- Find compressed videos under output/<patient_id>/compressed/
- Optionally extract decoded frames (PNG) from the videos using ffmpeg
- Optionally convert extracted frames to JPEG with a chosen quality

Usage examples:
  # Extract frames (decoded) for a single patient (assumes outputs already exist)
  python export_compressed.py --patient-id BraTS20_Sample_001 --extract-frames

  # Run pipeline for a patient and then extract frames + convert to JPEG (quality 85)
  python export_compressed.py --patient-id BraTS20_Sample_001 --model models\best_model_epoch_1.pth --extract-frames --jpeg-quality 85

  # Process all patients (runs main.py for each) and extract frames
  python export_compressed.py --all --model models\best_model_epoch_1.pth --extract-frames

"""
import argparse
import subprocess
import shutil
from pathlib import Path
import sys
import os
from typing import List


def check_ffmpeg():
    try:
        subprocess.run(['ffmpeg', '-version'], capture_output=True, text=True, timeout=5, check=True)
        return True
    except Exception:
        return False


def run_pipeline_for_patient(patient_id: str, data_dir: str, model_path: str):
    cmd = [sys.executable, 'main.py', '--mode', 'process', '--data_dir', data_dir, '--model_path', model_path, '--patient_id', patient_id]
    print('Running pipeline:', ' '.join(cmd))
    subprocess.run(cmd, check=True)


def find_compressed_videos(patient_id: str) -> List[Path]:
    comp_dir = Path('output') / patient_id / 'compressed'
    if not comp_dir.exists():
        return []
    videos = list(comp_dir.glob('*_compressed.*'))
    return videos


def extract_frames_from_video(video_path: Path, out_dir: Path):
    out_dir.mkdir(parents=True, exist_ok=True)
    cmd = ['ffmpeg', '-y', '-i', str(video_path), str(out_dir / 'frame_%04d.png')]
    print('Extracting frames with ffmpeg:', ' '.join(cmd))
    subprocess.run(cmd, check=True)


def convert_pngs_to_jpeg(src_dir: Path, dst_dir: Path, quality: int = 85):
    try:
        from PIL import Image
    except Exception:
        raise RuntimeError('Pillow is required to convert PNGs to JPEG. Install with: pip install Pillow')

    dst_dir.mkdir(parents=True, exist_ok=True)
    for png in sorted(src_dir.glob('*.png')):
        with Image.open(png) as im:
            rgb = im.convert('RGB')
            out_path = dst_dir / (png.stem + '.jpg')
            rgb.save(out_path, format='JPEG', quality=quality)


def process_patient(patient_id: str, args):
    data_dir = args.data_dir
    if args.model and args.run_pipeline:
        run_pipeline_for_patient(patient_id, data_dir, args.model)

    videos = find_compressed_videos(patient_id)
    if not videos:
        print(f'No compressed videos found for {patient_id} in output/{patient_id}/compressed')
        return

    target_base = Path(args.output_dir) / patient_id
    (target_base).mkdir(parents=True, exist_ok=True)

    # Copy video files to target
    for v in videos:
        dst = target_base / v.name
        print(f'Copying {v} -> {dst}')
        shutil.copy2(v, dst)

        if args.extract_frames:
            frames_dir = target_base / (v.stem + '_frames')
            if not check_ffmpeg():
                print('ffmpeg not found in PATH; cannot extract frames.')
            else:
                extract_frames_from_video(dst, frames_dir)
                if args.jpeg_quality is not None:
                    jpeg_dir = target_base / (v.stem + '_jpg')
                    convert_pngs_to_jpeg(frames_dir, jpeg_dir, quality=args.jpeg_quality)


def list_patients_in_data(data_dir: str) -> List[str]:
    p = Path(data_dir)
    if not p.exists():
        return []
    patients = [d.name for d in p.iterdir() if d.is_dir()]
    return sorted(patients)


def main():
    parser = argparse.ArgumentParser(description='Export compressed outputs and optionally extract frames')
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument('--patient-id', type=str, help='Patient id to process (folder name in data dir)')
    group.add_argument('--all', action='store_true', help='Process all patients found under data dir')

    parser.add_argument('--model', type=str, default=None, help='Path to trained model checkpoint (if pipeline should be run)')
    parser.add_argument('--run-pipeline', action='store_true', help='Run main.py pipeline before collecting compressed outputs')
    parser.add_argument('--extract-frames', action='store_true', help='Extract decoded frames from compressed videos (requires ffmpeg)')
    parser.add_argument('--jpeg-quality', type=int, default=None, help='If set, convert extracted PNGs to JPEG with this quality (0-100)')
    parser.add_argument('--data-dir', type=str, default=str(Path('data') / 'brats2020'), help='BRaTS data dir (default: data/brats2020)')
    parser.add_argument('--output-dir', type=str, default='exported_compressed', help='Where to copy videos and frames')

    args = parser.parse_args()

    patients = []
    if args.all:
        patients = list_patients_in_data(args.data_dir)
    else:
        patients = [args.patient_id]

    for pid in patients:
        print('\n=== Processing patient:', pid)
        try:
            process_patient(pid, args)
        except subprocess.CalledProcessError as e:
            print('Error running pipeline or ffmpeg:', e)
        except Exception as e:
            print('Error:', e)


if __name__ == '__main__':
    main()
