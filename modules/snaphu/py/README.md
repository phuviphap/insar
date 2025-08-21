# Python SNAPHU Implementation

This is a Python port of the original C implementation of SNAPHU (Statistical-Cost, Network-Flow Algorithm for Phase Unwrapping). SNAPHU is a sophisticated algorithm for unwrapping interferometric phase data using network flow optimization.

## Overview

The Python implementation provides the same core functionality as the original C version, with the following key features:

- **Statistical Cost Models**: Topography, deformation, and smooth modes
- **Network Flow Optimization**: Uses NetworkX for minimum cost flow algorithms
- **Parallel Processing**: Multi-threading support for large datasets
- **Tiling Strategy**: Process large datasets in tiles with overlap
- **Multiple File Formats**: Support for complex, float, and alternate line/sample formats

## Installation

### Prerequisites

- Python 3.7 or higher
- NumPy >= 1.20.0
- NetworkX >= 2.5
- SciPy >= 1.7.0

### Install Dependencies

```bash
pip install -r requirements.txt
```

## Quick Start

### Basic Usage

```python
from snaphu import SNAPHU, SNAPHUConfig

# Create configuration
config = SNAPHUConfig()
config.verbose = True
config.costmode = 'smooth'  # or 'topo', 'defo'

# Create SNAPHU instance
snaphu = SNAPHU(config)

# Perform unwrapping
results = snaphu.unwrap(
    infile="interferogram.bin",
    outfile="unwrapped_phase.bin",
    linelen=1024
)

print(f"Unwrapping completed in {results['elapsed_time']:.2f} seconds")
```

### Command Line Usage

```bash
python snaphu.py interferogram.bin 1024 -o unwrapped_phase.bin -s -v
```

## Configuration

### Cost Modes

- **Topography Mode (`topo`)**: Optimized for topographic phase unwrapping
- **Deformation Mode (`defo`)**: Optimized for deformation monitoring
- **Smooth Mode (`smooth`)**: Simple smooth solution (fastest)

### Tiling Parameters

For large datasets, you can use tiling to process data in chunks:

```python
config.ntilerow = 2      # Number of tiles in row direction
config.ntilecol = 2      # Number of tiles in column direction
config.rowovrlp = 20     # Row overlap in pixels
config.colovrlp = 20     # Column overlap in pixels
config.nthreads = 4      # Number of parallel threads
```

### File Formats

The implementation supports multiple input file formats:

- **Complex Data**: Complex64 format (real, imaginary pairs)
- **Float Data**: Float32 format (phase only)
- **Alternate Line**: Magnitude and phase in alternating lines
- **Alternate Sample**: Magnitude and phase in alternating samples

## API Reference

### SNAPHU Class

#### Constructor

```python
SNAPHU(config: Optional[SNAPHUConfig] = None)
```

#### Main Methods

```python
def unwrap(self, infile: str, outfile: str, linelen: int,
           magnitude_file: Optional[str] = None,
           correlation_file: Optional[str] = None,
           weight_file: Optional[str] = None,
           estimate_file: Optional[str] = None) -> Dict[str, Any]
```

#### Configuration Methods

```python
def set_cost_mode(self, mode: str)  # 'topo', 'defo', 'smooth'
def set_tiling(self, ntilerow: int, ntilecol: int, rowovrlp: int = 0, colovrlp: int = 0)
def set_parallel_processing(self, nthreads: int)
def set_verbose(self, verbose: bool)
```

### SNAPHUConfig Class

The configuration class contains all parameters for the unwrapping process:

```python
@dataclass
class SNAPHUConfig:
    # SAR and geometry parameters
    orbitradius: float = 7153000.0
    altitude: float = 0.0
    earthradius: float = 6378000.0
    bperp: float = 0.0
    lambda: float = 0.0565647
    
    # Algorithm parameters
    costmode: int = TOPO
    verbose: bool = False
    nthreads: int = 1
    
    # Tiling parameters
    ntilerow: int = 1
    ntilecol: int = 1
    rowovrlp: int = 0
    colovrlp: int = 0
```

## Examples

### Example 1: Basic Unwrapping

```python
from snaphu import SNAPHU, SNAPHUConfig, SMOOTH

# Simple configuration
config = SNAPHUConfig()
config.verbose = True
config.costmode = SMOOTH

snaphu = SNAPHU(config)
results = snaphu.unwrap("input.bin", "output.bin", 512)
```

### Example 2: Tiled Processing

```python
from snaphu import SNAPHU, SNAPHUConfig, TOPO

# Configuration for large dataset
config = SNAPHUConfig()
config.costmode = TOPO
config.ntilerow = 4
config.ntilecol = 4
config.rowovrlp = 50
config.colovrlp = 50
config.nthreads = 8
config.verbose = True

snaphu = SNAPHU(config)
results = snaphu.unwrap("large_input.bin", "large_output.bin", 2048)
```

### Example 3: With Correlation Data

```python
from snaphu import SNAPHU, SNAPHUConfig, DEFO

config = SNAPHUConfig()
config.costmode = DEFO
config.verbose = True

snaphu = SNAPHU(config)
results = snaphu.unwrap(
    infile="interferogram.bin",
    outfile="unwrapped.bin",
    linelen=1024,
    correlation_file="correlation.bin"
)
```

## Performance Considerations

### Memory Usage

- The implementation loads entire datasets into memory
- For very large datasets (>4GB), use tiling
- Consider using memory-mapped files for extremely large datasets

### Processing Speed

- **Smooth mode**: Fastest, suitable for simple unwrapping
- **Topography mode**: Medium speed, best for topographic data
- **Deformation mode**: Slower, optimized for deformation monitoring

### Parallel Processing

- Tiling automatically enables parallel processing
- Set `nthreads` to the number of CPU cores available
- Memory usage scales with number of threads

## File Format Specifications

### Input File Formats

1. **Complex Data** (default):
   - Format: Complex64 (8 bytes per pixel)
   - Structure: Real, imaginary pairs
   - Magnitude and phase extracted automatically

2. **Float Data**:
   - Format: Float32 (4 bytes per pixel)
   - Structure: Phase values only
   - Magnitude set to unity

3. **Alternate Line**:
   - Format: Float32
   - Structure: Magnitude lines, then phase lines
   - Total lines = 2 × nlines

4. **Alternate Sample**:
   - Format: Float32
   - Structure: Magnitude samples, then phase samples
   - Total samples per line = 2 × linelen

### Output File Formats

The output format follows the same conventions as input formats, with the unwrapped phase replacing the wrapped phase.

## Limitations and Differences from C Version

### Current Limitations

1. **Performance**: Python implementation is slower than C version
2. **Memory**: Higher memory usage due to Python overhead
3. **CS2 Algorithm**: Simplified network flow solver (not full CS2 implementation)
4. **Advanced Features**: Some advanced features not yet implemented

### Planned Improvements

1. **Cython Optimization**: Critical loops will be optimized with Cython
2. **Full CS2 Implementation**: Complete CS2 minimum cost flow solver
3. **Memory Mapping**: Support for memory-mapped files
4. **GPU Acceleration**: CUDA/OpenCL support for large datasets

## Troubleshooting

### Common Issues

1. **Memory Error**: Use tiling for large datasets
2. **File Format Error**: Check file format and dimensions
3. **Slow Performance**: Use smooth mode or reduce tile size
4. **Convergence Issues**: Try different cost modes or parameters

### Debug Mode

Enable verbose output for debugging:

```python
config.verbose = True
config.dumpall = True  # Write intermediate files
```

## Contributing

This is a work in progress. Contributions are welcome:

1. Report bugs and issues
2. Suggest improvements
3. Contribute code optimizations
4. Add new features

## License

This Python implementation follows the same license as the original SNAPHU C implementation (Stanford University license).

## References

- Chen, C. W., & Zebker, H. A. (2001). Two-dimensional phase unwrapping with use of statistical models for cost functions in nonlinear optimization. Journal of the Optical Society of America A, 18(2), 338-351.
- Chen, C. W., & Zebker, H. A. (2002). Phase unwrapping for large SAR interferograms: Statistical segmentation and generalized network models. IEEE Transactions on Geoscience and Remote Sensing, 40(8), 1709-1719.

## Acknowledgments

- Original SNAPHU implementation by Curtis W. Chen
- NetworkX library for graph algorithms
- NumPy and SciPy communities for numerical computing tools
