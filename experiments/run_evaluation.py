import yaml
import pandas as pd
from chembedder.datasets import DatasetLoader
from chembedder.evaluation import EmbeddingEvaluator

def main():
    """
    Main function to run the evaluation pipeline based on a config file.
    """
    print("Loading configuration from config.yaml...")
    with open('config.yaml', 'r') as f:
        config = yaml.safe_load(f)

    print(f"Loading datasets: {config['datasets_to_load']}...")

    loader = DatasetLoader()
    datasets = loader.load_specific_datasets(config['datasets_to_load'])
    print(f"\nLoaded {len(datasets)} datasets successfully.")

    print("\nStarting model evaluation pipeline...")
    evaluator = EmbeddingEvaluator(config, datasets)
    results_df = evaluator.evaluate()

    print("\nEvaluation Complete. Final Results:")
    print(results_df)
    
    output_filename = f"{config['run_settings']['experiment_name']}_results.csv"
    results_df.to_csv(output_filename)
    print(f"\nResults saved to {output_filename}")

if __name__ == "__main__":
    main()