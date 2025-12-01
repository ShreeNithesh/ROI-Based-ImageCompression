import multiprocessing
from main import ROIMedicalCompressionPipeline
from config import config
import torch
import argparse


def main():
    """Entry point for short training run used for quick validation."""
    # Force a short run to validate real-data training
    config.NUM_EPOCHS = 1
    # Override some config values for a quick smoke test
    config.BATCH_SIZE = 4
    config.IMAGE_SIZE = 64
    # Limit number of samples to keep the run fast
    config.MAX_SAMPLES = 200
    pipeline = ROIMedicalCompressionPipeline(config)

    # Use the configured DATA_DIR
    data_dir = config.DATA_DIR

    print(f"Starting short real-data training run (epochs={config.NUM_EPOCHS}) on: {data_dir}")
    try:
        history = pipeline.train_model(data_dir, max_samples=config.MAX_SAMPLES)
        print('Short training history:', history)
    except Exception as e:
        print('Training failed with exception:', e)
        raise

def run_quick_training(args):
    # Apply overrides from CLI args
    if args.epochs is not None:
        config.NUM_EPOCHS = args.epochs
    if args.batch_size is not None:
        config.BATCH_SIZE = args.batch_size
    if args.image_size is not None:
        config.IMAGE_SIZE = args.image_size
    if args.max_samples is not None:
        config.MAX_SAMPLES = args.max_samples

    pipeline = ROIMedicalCompressionPipeline(config)
    data_dir = args.data_dir or config.DATA_DIR

    print(f"Starting training run (epochs={config.NUM_EPOCHS}, batch_size={config.BATCH_SIZE}, image_size={config.IMAGE_SIZE}) on: {data_dir}")
    try:
        history = pipeline.train_model(data_dir, max_samples=config.MAX_SAMPLES)
        print('Training history:', history)
    except Exception as e:
        print('Training failed with exception:', e)
        raise


if __name__ == '__main__':
    # Required on Windows to safely spawn worker processes
    multiprocessing.freeze_support()
    parser = argparse.ArgumentParser(description='Quick training runner')
    parser.add_argument('--data-dir', type=str, default=None, help='Path to data directory')
    parser.add_argument('--max-samples', type=int, default=None, help='Limit number of samples for quick runs')
    parser.add_argument('--image-size', type=int, default=None, help='Override image size')
    parser.add_argument('--batch-size', type=int, default=None, help='Override batch size')
    parser.add_argument('--epochs', type=int, default=1, help='Number of epochs for quick run')
    parser.add_argument('--num-workers', type=int, default=None, help='DataLoader num_workers (optional)')

    args = parser.parse_args()

    run_quick_training(args)
