# import os
# import pandas as pd
# import numpy as np
# import matplotlib.pyplot as plt

# def analyze_acceleration_deltas(directory):
#     # Initialize lists to store all deltas
#     all_deltas = {'AccX': [], 'AccY': [], 'AccZ': []}
    
#     # Process each CSV file in the directory
#     for filename in os.listdir(directory):
#         if filename.endswith('.csv'):
#             filepath = os.path.join(directory, filename)
#             try:
#                 # Load CSV file
#                 df = pd.read_csv(filepath)
                
#                 # Check if required columns exist
#                 required_cols = ['AccX', 'AccY', 'AccZ']
#                 if all(col in df.columns for col in required_cols):
#                     # Calculate deltas (differences between consecutive values)
#                     deltas = df[required_cols].diff().dropna()
                    
#                     # Append to our collection
#                     for col in required_cols:
#                         all_deltas[col].extend(deltas[col].values)
#                 else:
#                     print(f"Warning: Missing columns in {filename}")
#             except Exception as e:
#                 print(f"Error processing {filename}: {str(e)}")
    
#     # Convert to numpy arrays for analysis
#     delta_stats = {}
#     for col in all_deltas:
#         if all_deltas[col]:  # Only process if we have data
#             deltas = np.array(all_deltas[col])
#             delta_stats[col] = {
#                 'mean': np.mean(deltas),
#                 'std': np.std(deltas),
#                 'min': np.min(deltas),
#                 'max': np.max(deltas),
#                 'median': np.median(deltas),
#                 'percentiles': np.percentile(deltas, [5, 25, 50, 75, 95])
#             }
    
#     # Plot histograms
#     plt.figure(figsize=(15, 5))
#     for i, col in enumerate(all_deltas.keys(), 1):
#         plt.subplot(1, 3, i)
#         plt.hist(all_deltas[col], bins=50, alpha=0.7)
#         plt.title(f'Delta {col} Distribution')
#         plt.xlabel('Delta Value')
#         plt.ylabel('Frequency')
#         if delta_stats.get(col):
#             stats = delta_stats[col]
#             plt.axvline(stats['mean'], color='r', linestyle='--', label=f"Mean: {stats['mean']:.2f}")
#             plt.axvline(stats['median'], color='g', linestyle=':', label=f"Median: {stats['median']:.2f}")
#             plt.legend()
#     plt.tight_layout()
#     plt.show()
    
#     return delta_stats

# # Usage example
# directory_path = '/common/home/users/a/architm/Chunking_x_Streaming_SNNs/datasets/kfall_dataset/train'
# stats = analyze_acceleration_deltas(directory_path)

# # Print statistics
# for col, data in stats.items():
#     print(f"\nStatistics for {col}:")
#     for stat, value in data.items():
#         if stat == 'percentiles':
#             print(f"  5th: {value[0]:.4f}, 25th: {value[1]:.4f}, 50th: {value[2]:.4f}, "
#                   f"75th: {value[3]:.4f}, 95th: {value[4]:.4f}")
#         else:
#             print(f"  {stat}: {value:.4f}")


import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

def save_delta_histograms(directory, output_dir='delta_histograms'):
    # Create output directory if it doesn't exist
    os.makedirs(output_dir, exist_ok=True)
    
    # Initialize storage for all deltas
    all_deltas = {'AccX': [], 'AccY': [], 'AccZ': []}
    
    # Process each CSV file
    for filename in os.listdir(directory):
        if filename.endswith('.csv'):
            filepath = os.path.join(directory, filename)
            try:
                df = pd.read_csv(filepath)
                required_cols = ['AccX', 'AccY', 'AccZ']
                
                if all(col in df.columns for col in required_cols):
                    deltas = df[required_cols].diff().dropna()
                    for col in required_cols:
                        all_deltas[col].extend(deltas[col].values)
            except Exception as e:
                print(f"Skipping {filename}: {str(e)}")
    
    # Plot and save histograms for each axis
    for col in all_deltas:
        if not all_deltas[col]:
            continue
            
        plt.figure(figsize=(10, 6))
        plt.hist(all_deltas[col], bins=50, color='skyblue', edgecolor='black')
        
        # Calculate and plot statistics
        deltas_array = np.array(all_deltas[col])
        mean = np.mean(deltas_array)
        std = np.std(deltas_array)
        
        plt.axvline(mean, color='red', linestyle='--', linewidth=1.5, label=f'Mean: {mean:.2f}')
        plt.axvline(mean + std, color='orange', linestyle=':', linewidth=1, label=f'±1σ: {std:.2f}')
        plt.axvline(mean - std, color='orange', linestyle=':', linewidth=1)
        
        plt.title(f'Distribution of Δ{col} Values', fontsize=14)
        plt.xlabel(f'Δ{col} (Change between consecutive samples)', fontsize=12)
        plt.ylabel('Number of Samples', fontsize=12)
        plt.grid(True, alpha=0.3)
        plt.legend()
        
        # Save the figure
        output_path = os.path.join(output_dir, f'delta_{col}_distribution.png')
        plt.savefig(output_path, dpi=300, bbox_inches='tight')
        plt.close()
        print(f"Saved histogram for {col} to {output_path}")
    
    return all_deltas

# Usage
csv_directory = '/common/home/users/a/architm/Chunking_x_Streaming_SNNs/datasets/kfall_dataset/train'  # Replace with your directory
delta_data = save_delta_histograms(csv_directory)