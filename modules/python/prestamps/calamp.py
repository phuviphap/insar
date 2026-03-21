import numpy as np

class SLCAmplitudeCalibrator:
    def __init__(self, width, precision='f', byteswap=False, maskfile=None):
        """
        Parameters
        ----------
        width : int
            Width of SLC image (number of pixels per row).
        precision : str
            'f' = complex float32 (default), 's' = complex int16.
        byteswap : bool
            Whether to swap bytes for endian correction.
        maskfile : str or None
            Optional mask file path (binary). One byte per pixel per row.
        """
        self.width = width
        self.precision = precision
        self.byteswap = byteswap
        self.maskfile = maskfile

    def compute(self, filename):
        """
        Compute mean amplitude, number of non-zero and zero pixels.
        Filters out NaN amplitudes automatically.
        """
        # dtype based on precision
        if self.precision == 's':
            dtype = np.dtype([('r', np.int16), ('i', np.int16)])
        else:
            dtype = np.dtype([('r', np.float32), ('i', np.float32)])

        if self.byteswap:
            dtype = dtype.newbyteorder('S')

        # Read entire file at once and vectorize all computations
        with open(filename, 'rb') as f:
            data = np.frombuffer(f.read(), dtype=dtype)

        camp = data['r'].astype(np.float32) + 1j * data['i'].astype(np.float32)
        amp = np.abs(camp)

        if self.maskfile:
            mask = np.fromfile(self.maskfile, dtype=np.uint8)
            n = min(len(amp), len(mask))
            amp = amp[:n]
            mask = mask[:n]
            valid = (~np.isnan(amp)) & (amp > 0.001) & (mask == 0)
        else:
            valid = (~np.isnan(amp)) & (amp > 0.001)

        sumamp = float(amp[valid].sum())
        nof_pixels = int(np.count_nonzero(valid))
        nof_zero_pixels = int(np.count_nonzero(~valid))

        calib_factor = sumamp / nof_pixels if nof_pixels > 0 else 0.0

        return {
            "filename": filename,
            "mean_amplitude": calib_factor,
            "non_zero_pixels": nof_pixels,
            "zero_pixels": nof_zero_pixels
        }