#!/usr/bin/env python3
"""
Example script demonstrating the Python SNAPHU implementation

This script shows how to use the SNAPHU class to perform phase unwrapping
on interferogram data.
"""

import os
import sys

import numpy as np

sys.path.append(os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))))
from modules.snaphu.py.snaphu import DEFO, SMOOTH, SNAPHU, TOPO, SNAPHUConfig


def create_test_data(nrows=256, ncols=256, filename="test_interferogram.bin"):
    """
    Create a test interferogram for demonstration
    
    Args:
        nrows: Number of rows
        ncols: Number of columns
        filename: Output filename
    """
    print(f"Creating test interferogram: {nrows}x{ncols}")
    
    # Create synthetic interferogram
    x = np.linspace(-1, 1, ncols)
    y = np.linspace(-1, 1, nrows)
    X, Y = np.meshgrid(x, y)
    
    # Create synthetic phase with some discontinuities
    phase = 2 * np.pi * (X**2 + Y**2) + np.sin(4 * np.pi * X) * np.cos(4 * np.pi * Y)
    
    # Add some noise
    noise = 0.1 * np.random.randn(nrows, ncols)
    phase += noise
    
    # Wrap the phase to [-pi, pi]
    wrapped_phase = ((phase + np.pi) % (2 * np.pi)) - np.pi
    
    # Create magnitude (amplitude)
    magnitude = np.ones_like(wrapped_phase) + 0.1 * np.random.randn(nrows, ncols)
    magnitude = np.abs(magnitude)  # Ensure positive
    
    # Create complex interferogram
    interferogram = magnitude * np.exp(1j * wrapped_phase)
    
    # Save to file
    interferogram.astype(np.complex64).tofile(filename)
    
    print(f"Test interferogram saved to: {filename}")
    print(f"Dimensions: {nrows}x{ncols}")

    # INSERT_YOUR_CODE
    import matplotlib.pyplot as plt

    fig, axs = plt.subplots(1, 3, figsize=(15, 4))
    im0 = axs[0].imshow(np.angle(interferogram), cmap='hsv')
    axs[0].set_title("Wrapped Phase")
    plt.colorbar(im0, ax=axs[0], fraction=0.046, pad=0.04)

    im1 = axs[1].imshow(magnitude, cmap='gray')
    axs[1].set_title("Magnitude")
    plt.colorbar(im1, ax=axs[1], fraction=0.046, pad=0.04)

    im2 = axs[2].imshow(np.abs(interferogram), cmap='gray')
    axs[2].set_title("Abs(Interferogram)")
    plt.colorbar(im2, ax=axs[2], fraction=0.046, pad=0.04)

    for ax in axs:
        ax.axis('off')
    plt.tight_layout()
    plt.show()
    
    return wrapped_phase, magnitude, interferogram


def example_basic_unwrapping():
    """Example of basic phase unwrapping"""
    print("\n=== Basic Phase Unwrapping Example ===")
    
    # Create test data
    wrapped_phase, magnitude, interferogram = create_test_data(128, 128, "test_ifg.bin")
    
    # Create SNAPHU configuration
    config = SNAPHUConfig()
    config.verbose = True
    config.costmode = SMOOTH  # Use smooth mode for simple example
    
    # Create SNAPHU instance
    snaphu = SNAPHU(config)
    
    # Perform unwrapping
    results = snaphu.unwrap(
        infile="test_ifg.bin",
        outfile="unwrapped_phase.bin",
        linelen=128
    )
    
    print(f"Unwrapping completed in {results['elapsed_time']:.2f} seconds")
    print(f"Output saved to: unwrapped_phase.bin")
    
    # Print statistics
    stats = results['statistics']
    print(f"Flow statistics:")
    print(f"  Mean flow: {stats['mean_flow']:.3f}")
    print(f"  Std flow: {stats['std_flow']:.3f}")
    print(f"  Total flow: {stats['total_flow']:.0f}")
    
    print(f"Phase statistics:")
    print(f"  Mean phase diff: {stats['mean_phase_diff']:.3f}")
    print(f"  Std phase diff: {stats['std_phase_diff']:.3f}")


def example_tiled_unwrapping():
    """Example of tiled phase unwrapping for large datasets"""
    print("\n=== Tiled Phase Unwrapping Example ===")
    
    # Create larger test data
    wrapped_phase, magnitude, interferogram = create_test_data(512, 512, "large_test_ifg.bin")
    
    # Create SNAPHU configuration with tiling
    config = SNAPHUConfig()
    config.verbose = True
    config.costmode = TOPO  # Use topography mode
    config.ntilerow = 2     # 2 tiles in row direction
    config.ntilecol = 2     # 2 tiles in column direction
    config.rowovrlp = 20    # 20 pixel overlap
    config.colovrlp = 20    # 20 pixel overlap
    config.nthreads = 2     # Use 2 threads
    
    # Create SNAPHU instance
    snaphu = SNAPHU(config)
    
    # Perform unwrapping
    results = snaphu.unwrap(
        infile="large_test_ifg.bin",
        outfile="large_unwrapped_phase.bin",
        linelen=512
    )
    
    print(f"Tiled unwrapping completed in {results['elapsed_time']:.2f} seconds")
    print(f"Output saved to: large_unwrapped_phase.bin")


def example_with_correlation():
    """Example using correlation data"""
    print("\n=== Unwrapping with Correlation Example ===")
    
    # Create test data
    wrapped_phase, magnitude, interferogram = create_test_data(256, 256, "corr_test_ifg.bin")
    
    # Create synthetic correlation
    correlation = 0.8 + 0.2 * np.random.rand(256, 256)
    correlation = np.clip(correlation, 0.1, 1.0)  # Ensure valid range
    
    # Save correlation to file
    correlation.astype(np.float32).tofile("test_correlation.bin")
    
    # Create SNAPHU configuration
    config = SNAPHUConfig()
    config.verbose = True
    config.costmode = DEFO  # Use deformation mode
    
    # Create SNAPHU instance
    snaphu = SNAPHU(config)
    
    # Perform unwrapping with correlation
    results = snaphu.unwrap(
        infile="corr_test_ifg.bin",
        outfile="corr_unwrapped_phase.bin",
        linelen=256,
        correlation_file="test_correlation.bin"
    )
    
    print(f"Unwrapping with correlation completed in {results['elapsed_time']:.2f} seconds")
    print(f"Output saved to: corr_unwrapped_phase.bin")


def example_configuration_methods():
    """Example showing different configuration methods"""
    print("\n=== Configuration Methods Example ===")
    
    # Create test data
    wrapped_phase, magnitude, interferogram = create_test_data(128, 128, "config_test_ifg.bin")
    
    # Method 1: Create config and pass to constructor
    config = SNAPHUConfig()
    config.verbose = True
    config.costmode = SMOOTH
    config.nthreads = 2
    
    snaphu1 = SNAPHU(config)
    
    # Method 2: Use default config and modify after creation
    snaphu2 = SNAPHU()
    snaphu2.set_cost_mode('smooth')
    snaphu2.set_parallel_processing(2)
    snaphu2.set_verbose(True)
    
    # Method 3: Set tiling parameters
    snaphu3 = SNAPHU()
    snaphu3.set_tiling(ntilerow=2, ntilecol=2, rowovrlp=10, colovrlp=10)
    snaphu3.set_cost_mode('topo')
    snaphu3.set_verbose(True)
    
    # All three methods should produce the same configuration
    print("Configuration comparison:")
    print(f"snaphu1 cost mode: {snaphu1.config.costmode}")
    print(f"snaphu2 cost mode: {snaphu2.config.costmode}")
    print(f"snaphu3 cost mode: {snaphu3.config.costmode}")
    
    # Perform unwrapping with one of them
    results = snaphu1.unwrap(
        infile="config_test_ifg.bin",
        outfile="config_unwrapped_phase.bin",
        linelen=128
    )
    
    print(f"Configuration example completed in {results['elapsed_time']:.2f} seconds")


def create_stamps_cost_file(nrows=128, ncols=128, filename="test_stamps_costs.bin"):
    """Create a test StaMPS-style cost file for demonstration"""
    print(f"Creating StaMPS-style cost file: {nrows}x{ncols}")
    
    # Create synthetic cost data in StaMPS format
    # Row costs: shape ((nrows-1), ncols * 4)
    # Col costs: shape (nrows, (ncols-1) * 4)
    # Components: [offset, sigsq, maxshort, stats_flag]
    
    maxshort = 32000
    nshortcycle = 256
    
    # Row costs
    rowcost = np.zeros(((nrows-1), ncols * 4), dtype=np.int16)
    # Offset (cycles * nshortcycle)
    rowcost[:, 0::4] = np.random.randint(-10, 11, size=(nrows-1, ncols)) * 10
    # Variance (sigsq)
    rowcost[:, 1::4] = np.random.randint(10, 100, size=(nrows-1, ncols))
    # Large cost flag
    rowcost[:, 2::4] = maxshort
    # Stats flag (1 for valid, -1-maxshort for invalid)
    valid_mask = np.random.rand(nrows-1, ncols) > 0.1  # 90% valid
    rowcost[:, 3::4] = np.where(valid_mask, 1, -1 - maxshort)
    
    # Column costs
    colcost = np.zeros((nrows, (ncols-1) * 4), dtype=np.int16)
    # Offset (cycles * nshortcycle)  
    colcost[:, 0::4] = np.random.randint(-10, 11, size=(nrows, ncols-1)) * 10
    # Variance (sigsq)
    colcost[:, 1::4] = np.random.randint(10, 100, size=(nrows, ncols-1))
    # Large cost flag
    colcost[:, 2::4] = maxshort
    # Stats flag (1 for valid, -1-maxshort for invalid)
    valid_mask = np.random.rand(nrows, ncols-1) > 0.1  # 90% valid
    colcost[:, 3::4] = np.where(valid_mask, 1, -1 - maxshort)
    
    # Write to binary file (StaMPS format: rowcost followed by colcost)
    with open(filename, 'wb') as f:
        rowcost.astype(np.int16).tofile(f)
        colcost.astype(np.int16).tofile(f)
    
    print(f"StaMPS cost file saved to: {filename}")
    print(f"Row costs: {(nrows-1)}x{ncols} arcs")
    print(f"Col costs: {nrows}x{(ncols-1)} arcs")
    print(f"Valid row arcs: {np.sum(valid_mask)}")
    print(f"Valid col arcs: {np.sum(colcost[:, 3::4] == 1)}")
    
    return filename


def example_stamps_cost_input():
    """Example using StaMPS-style precomputed costs"""
    print("\n=== StaMPS Cost Input Example ===")
    
    # Create test data
    wrapped_phase, magnitude, interferogram = create_test_data(128, 128, "stamps_test_ifg.bin")
    
    # Create StaMPS-style cost file
    cost_file = create_stamps_cost_file(128, 128, "test_stamps_costs.bin")
    
    # Create SNAPHU configuration
    config = SNAPHUConfig()
    config.verbose = True
    config.costmode = DEFO  # Deformation mode (matches StaMPS usage)
    
    # Create SNAPHU instance
    snaphu = SNAPHU(config)
    
    # Perform unwrapping with precomputed StaMPS costs
    results = snaphu.unwrap(
        infile="stamps_test_ifg.bin",
        outfile="stamps_unwrapped_phase.bin",
        linelen=128,
        costinfile="test_stamps_costs.bin"  # Use StaMPS costs
    )
    
    print(f"StaMPS cost unwrapping completed in {results['elapsed_time']:.2f} seconds")
    print(f"Output saved to: stamps_unwrapped_phase.bin")
    
    # Compare with normal cost computation
    print("\nComparing with computed costs...")
    results_computed = snaphu.unwrap(
        infile="stamps_test_ifg.bin",
        outfile="computed_unwrapped_phase.bin",
        linelen=128
        # No costinfile - will compute costs
    )
    
    print(f"Computed cost unwrapping completed in {results_computed['elapsed_time']:.2f} seconds")
    
    # Show the difference
    stats_stamps = results['statistics']
    stats_computed = results_computed['statistics']
    
    print(f"\nComparison:")
    print(f"StaMPS costs - Total flow: {stats_stamps['total_flow']:.0f}")
    print(f"Computed costs - Total flow: {stats_computed['total_flow']:.0f}")
    print(f"Flow difference: {abs(stats_stamps['total_flow'] - stats_computed['total_flow']):.0f}")


def cleanup_test_files():
    """Clean up test files"""
    test_files = [
        "test_interferogram.bin",
        "test_ifg.bin",
        "unwrapped_phase.bin",
        "large_test_ifg.bin",
        "large_unwrapped_phase.bin",
        "corr_test_ifg.bin",
        "test_correlation.bin",
        "corr_unwrapped_phase.bin",
        "config_test_ifg.bin",
        "config_unwrapped_phase.bin",
        "stamps_test_ifg.bin",
        "test_stamps_costs.bin",
        "stamps_unwrapped_phase.bin",
        "computed_unwrapped_phase.bin"
    ]
    
    for filename in test_files:
        if os.path.exists(filename):
            os.remove(filename)
            print(f"Removed: {filename}")


def main():
    """Run all examples"""
    print("Python SNAPHU Examples")
    print("======================")
    
    try:
        # Run examples
        # example_basic_unwrapping()
        # example_tiled_unwrapping()
        # example_with_correlation()
        # example_configuration_methods()
        example_stamps_cost_input()
        
        print("\n=== All Examples Completed Successfully ===")
        
    except Exception as e:
        print(f"Error running examples: {e}")
        return 1
    
    finally:
        # Clean up test files
        print("\nCleaning up test files...")
        cleanup_test_files()
    
    return 0


if __name__ == "__main__":
    exit(main())
